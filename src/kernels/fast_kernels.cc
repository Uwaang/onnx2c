/* This file is part of onnx2c.
 *
 * C source for the optimized kernels. See fast_kernels.h
 */
#include "fast_kernels.h"
#include "options.h"

#include <string>

namespace toC {

static const char* const restrict_code = R"C(
#if defined(__cplusplus) || defined(__GNUC__)
#define O2C_RESTRICT __restrict__
#elif __STDC_VERSION__ >= 199901L
#define O2C_RESTRICT restrict
#else
#define O2C_RESTRICT
#endif
)C";

static const char* const vector_code = R"C(
/* Vector abstraction. Define ONNX2C_NO_SIMD to use plain C only.
 * O2C_VL: floats in a vector, O2C_NV: vectors processed in parallel by the kernels. */
#if !defined(ONNX2C_NO_SIMD) && defined(__ARM_NEON) && !defined(__aarch64__) && !defined(__ARM_BIG_ENDIAN)
/* GCC does not emit 32-bit NEON for float arithmetics without -ffast-math, unless
 * intrinsics are used. */
#include <arm_neon.h>
#define O2C_VL 4
#define O2C_NV 2
typedef float32x4_t o2c_vf;
#define O2C_LOAD(p) vld1q_f32(p)
#define O2C_STORE(p, v) vst1q_f32(p, v)
#define O2C_ADD(a, b) vaddq_f32(a, b)
#define O2C_SUB(a, b) vsubq_f32(a, b)
#define O2C_SCALE(a, s) vmulq_n_f32(a, s)
#if defined(__ARM_FEATURE_FMA)
#define O2C_MLA(a, x, s) vfmaq_f32(a, x, vdupq_n_f32(s))
#else
#define O2C_MLA(a, x, s) vmlaq_n_f32(a, x, s)
#endif
#else
#if !defined(ONNX2C_NO_SIMD) && defined(__GNUC__) && (defined(__SSE2__) || defined(__aarch64__))
#if defined(__AVX512F__)
#define O2C_VL 16
#define O2C_NV 3
#elif defined(__AVX__)
#define O2C_VL 8
#if defined(__FMA__)
#define O2C_NV 3
#else
#define O2C_NV 2
#endif
#elif defined(__aarch64__)
#define O2C_VL 4
#define O2C_NV 4
#else
#define O2C_VL 4
#define O2C_NV 2
#endif
typedef float o2c_vf __attribute__((vector_size(4 * O2C_VL)));
typedef float o2c_vfu __attribute__((vector_size(4 * O2C_VL), aligned(4), may_alias));
#define O2C_LOAD(p) ((o2c_vf) * (const o2c_vfu*)(p))
#define O2C_STORE(p, v) (*(o2c_vfu*)(p) = (v))
#else
#define O2C_VL 1
#define O2C_NV 4
typedef float o2c_vf;
#define O2C_LOAD(p) (*(p))
#define O2C_STORE(p, v) (*(p) = (v))
#endif
#define O2C_ADD(a, b) ((a) + (b))
#define O2C_SUB(a, b) ((a) - (b))
#define O2C_SCALE(a, s) ((a) * (s))
#define O2C_MLA(a, x, s) ((a) + (x) * (s))
#endif
#define O2C_NR (O2C_VL * O2C_NV)

/* Integer kernel. Computes O2C_QNR outputs of 4 channels in parallel. */
#if !defined(ONNX2C_NO_SIMD) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#define O2C_QNEON
#if defined(__aarch64__)
#define O2C_QNR 16
#else
#define O2C_QNR 8
#endif
#elif !defined(ONNX2C_NO_SIMD) && defined(__GNUC__) && defined(__SSE2__)
#include <immintrin.h>
#define O2C_QX86
#if defined(__AVX512BW__)
#define O2C_QVL 16
typedef __m512i o2c_vi;
#define O2C_QLOAD(p) _mm512_loadu_si512((const void*)(p))
#define O2C_QSTORE(p, v) _mm512_storeu_si512((void*)(p), v)
#define O2C_QSET(x) _mm512_set1_epi32(x)
#if defined(__AVX512VNNI__)
#define O2C_QMLA(a, p, w) _mm512_dpwssd_epi32(a, p, w)
#else
#define O2C_QMLA(a, p, w) _mm512_add_epi32(a, _mm512_madd_epi16(p, w))
#endif
#elif defined(__AVX2__)
#define O2C_QVL 8
typedef __m256i o2c_vi;
#define O2C_QLOAD(p) _mm256_loadu_si256((const __m256i*)(p))
#define O2C_QSTORE(p, v) _mm256_storeu_si256((__m256i*)(p), v)
#define O2C_QSET(x) _mm256_set1_epi32(x)
#define O2C_QMLA(a, p, w) _mm256_add_epi32(a, _mm256_madd_epi16(p, w))
#else
#define O2C_QVL 4
typedef __m128i o2c_vi;
#define O2C_QLOAD(p) _mm_loadu_si128((const __m128i*)(p))
#define O2C_QSTORE(p, v) _mm_storeu_si128((__m128i*)(p), v)
#define O2C_QSET(x) _mm_set1_epi32(x)
#define O2C_QMLA(a, p, w) _mm_add_epi32(a, _mm_madd_epi16(p, w))
#endif
#define O2C_QNR (2 * O2C_QVL)
#else
#define O2C_QNR 4
#endif

/* Number of outputs that work memory is reserved for */
#define O2C_LANES (O2C_NR > O2C_QNR ? O2C_NR : O2C_QNR)

/* Convolutions run in ONNX2C_THREADS threads when compiled with OpenMP. */
#if defined(_OPENMP)
#include <omp.h>
#ifndef ONNX2C_THREADS
#define ONNX2C_THREADS 4
#endif
#define O2C_PARALLEL_FOR _Pragma("omp parallel for num_threads(ONNX2C_THREADS) schedule(static)")
#define O2C_THREAD omp_get_thread_num()
#else
#undef ONNX2C_THREADS
#define ONNX2C_THREADS 1
#define O2C_PARALLEL_FOR
#define O2C_THREAD 0
#endif

/* Bytes of work memory for one thread */
#define O2C_SCRATCH_SIZE(per_lane, fixed) (((per_lane) * O2C_LANES + (fixed) + 63) / 64 * 64)
#if defined(__GNUC__)
#define O2C_ALIGN __attribute__((aligned(64)))
#else
#define O2C_ALIGN
#endif

typedef struct {
	int32_t C, H, W;    /* input channels (per group), height, width */
	int32_t M, O0, O1;  /* output channels (per group), height, width */
	int32_t K0, K1, S0, S1, P0, P1, D0, D1; /* kernel, stride, begin padding, dilation */
	int32_t KC;         /* depth of the packing buffer */
	int32_t scratch;    /* bytes of work memory per thread */
} o2c_conv;
)C";

/* Micro kernel: Y[r][j] += sum_k W[k][r] * P[k][j], for 4 rows and n vectors of columns.
 * One function for each n lets the C compiler keep all accumulators in registers. */
static void print_float_kernels(std::ostream& dst, bool edges)
{
	auto N = [](int i) { return std::to_string(i); };
	dst << std::endl;
	dst << "/* Y[r][j] += sum_k W[k][r] * P[k][j] for 4 rows, 1-4 vectors of columns.*/" << std::endl;
	for (int n = 1; n <= 4; n++) {
		if (n > 1) dst << "#if O2C_NV >= " << n << std::endl;
		dst << "FUNC_PREFIX void o2c_kernel" << n << "(int32_t K, const float* O2C_RESTRICT W, const float* O2C_RESTRICT P, int32_t ps, float* O2C_RESTRICT Y, int32_t ys)" << std::endl;
		dst << "{" << std::endl;
		for (int r = 0; r < kernel_rows; r++)
			for (int v = 0; v < n; v++)
				dst << "\to2c_vf a" << r << v << " = O2C_LOAD(Y + " << r << " * ys + " << v << " * O2C_VL);" << std::endl;
		dst << "\tfor( ; K > 0; K--, W += 4, P += ps ) {" << std::endl;
		for (int v = 0; v < n; v++)
			dst << "\t\tconst o2c_vf p" << v << " = O2C_LOAD(P + " << v << " * O2C_VL);" << std::endl;
		for (int r = 0; r < kernel_rows; r++)
			for (int v = 0; v < n; v++) {
				std::string a = "a" + N(r) + N(v);
				dst << "\t\t" << a << " = O2C_MLA(" << a << ", p" << v << ", W[" << r << "]);" << std::endl;
			}
		dst << "\t}" << std::endl;
		for (int r = 0; r < kernel_rows; r++)
			for (int v = 0; v < n; v++)
				dst << "\tO2C_STORE(Y + " << r << " * ys + " << v << " * O2C_VL, a" << r << v << ");" << std::endl;
		dst << "}" << std::endl;
		if (n > 1) dst << "#endif" << std::endl;
	}
	dst << R"C(
FUNC_PREFIX void o2c_kernel(int32_t nv, int32_t K, const float* W, const float* P, int32_t ps, float* Y, int32_t ys)
{
	switch( nv ) {
		case 1: o2c_kernel1(K, W, P, ps, Y, ys); break;
#if O2C_NV >= 2
		case 2: o2c_kernel2(K, W, P, ps, Y, ys); break;
#endif
#if O2C_NV >= 3
		case 3: o2c_kernel3(K, W, P, ps, Y, ys); break;
#endif
#if O2C_NV >= 4
		case 4: o2c_kernel4(K, W, P, ps, Y, ys); break;
#endif
	}
}
)C";
	if (edges)
		dst << R"C(
/* As above, but only the 'rows' x 'n' first elements of Y exist. */
FUNC_PREFIX void o2c_kernel_edge(int32_t rows, int32_t n, int32_t nv, int32_t K, const float* W, const float* P, int32_t ps, float* Y, int32_t ys)
{
	float t[4 * O2C_NR];
	int32_t r, j;
	memset(t, 0, sizeof(t));
	for( r=0; r<rows; r++ )
		for( j=0; j<n; j++ )
			t[r * O2C_NR + j] = Y[r * ys + j];
	o2c_kernel(nv, K, W, P, ps, t, O2C_NR);
	for( r=0; r<rows; r++ )
		for( j=0; j<n; j++ )
			Y[r * ys + j] = t[r * O2C_NR + j];
}
)C";
}

/* Collect the inputs of 'n' output positions starting from 'j' into a dense buffer (i.e. im2col).
 * The float and integer versions differ only in the layout and in the conversion of
 * the elements, and are generated from this same source. */
static std::string pack_code(const std::string& name, const std::string& xtype, const std::string& ptype,
                             const std::string& args, const std::string& depth, const std::string& dst_ptr,
                             const std::string& step, const std::string& value)
{
	std::string s = R"C(
FUNC_PREFIX void @NAME(const o2c_conv* a, const @XT* x, int32_t kb, int32_t kc, int32_t j, int32_t n, int32_t ps, @PT* O2C_RESTRICT P@ARGS)
{
	int32_t q, k, t, len;
	for( q=0; q<n; q+=len ) {
		const int32_t o0 = (j + q) / a->O1, o1 = (j + q) % a->O1;
		const int32_t i1 = o1 * a->S1 - a->P1;
		int32_t c = kb / (a->K0 * a->K1), k0 = kb / a->K1 % a->K0, k1 = kb % a->K1;
		int inside;
		len = a->O1 - o1 < n - q ? a->O1 - o1 : n - q;
		inside = i1 >= 0 && i1 + (len - 1) * a->S1 + (a->K1 - 1) * a->D1 < a->W;
		for( k=0; k<kc; k++ ) {
			const int32_t ii0 = o0 * a->S0 - a->P0 + k0 * a->D0;
			const int32_t ii1 = i1 + k1 * a->D1;
			@PT* O2C_RESTRICT p = @DST;
			if( ii0 < 0 || ii0 >= a->H ) {
				for( t=0; t<len; t++ )
					p[t@STEP] = 0;
			}
			else {
				const @XT* O2C_RESTRICT xr = x + (size_t)(c * a->H + ii0) * a->W;
				if( inside && a->S1 == 1 && len == @LANES ) {
					for( t=0; t<@LANES; t++ ) {
						const @XT v = xr[ii1 + t];
						p[t@STEP] = @VALUE;
					}
				}
				else {
					for( t=0; t<len; t++ ) {
						const int32_t i = ii1 + t * a->S1;
						if( inside || (i >= 0 && i < a->W) ) {
							const @XT v = xr[i];
							p[t@STEP] = @VALUE;
						}
						else
							p[t@STEP] = 0;
					}
				}
			}
			if( ++k1 == a->K1 ) {
				k1 = 0;
				if( ++k0 == a->K0 ) {
					k0 = 0;
					c++;
				}
			}
		}
	}
}
)C";
	auto sub = [&s](const std::string& from, const std::string& to) {
		for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size()))
			s.replace(p, from.size(), to);
	};
	sub("@NAME", name);
	sub("@XT", xtype);
	sub("@PT", ptype);
	sub("@ARGS", args);
	sub("@DST", dst_ptr);
	sub("@STEP", step);
	sub("@LANES", depth);
	sub("@VALUE", value);
	return s;
}

static const char* const conv_code = R"C(
/* 2D convolution as a matrix multiplication of constant, reordered weights
 * and input collected by o2c_pack(). The order in which the products are
 * added to each output is the same as in the textbook implementation. */
FUNC_PREFIX void o2c_conv2d(const o2c_conv* a, const float* x, const float* w, const float* bias, float* y, char* scratch)
{
	const int32_t N = a->O0 * a->O1, K = a->C * a->K0 * a->K1;
	int32_t j;
	O2C_PARALLEL_FOR
	for( j=0; j<N; j+=O2C_NR ) {
		float* P = (float*)(scratch + (size_t)O2C_THREAD * a->scratch);
		const int32_t n = N - j < O2C_NR ? N - j : O2C_NR;
		const int32_t nv = (n + O2C_VL - 1) / O2C_VL, ps = nv * O2C_VL;
		int32_t m, kb, t;
		for( m=0; m<a->M; m++ )
			for( t=0; t<n; t++ )
				y[(size_t)m * N + j + t] = bias ? bias[m] : 0;
		if( n < ps )
			memset(P, 0, sizeof(float) * ps * a->KC);
		for( kb=0; kb<K; kb+=a->KC ) {
			const int32_t kc = K - kb < a->KC ? K - kb : a->KC;
			o2c_pack(a, x, kb, kc, j, n, ps, P);
			for( m=0; m<a->M; m+=4 ) {
				const int32_t rows = a->M % 4 && a->M - m < 4 ? a->M % 4 : 4;
				const float* wp = w + (size_t)m * K + kb * rows;
				float* yp = y + (size_t)m * N + j;
				if( a->M % 4 && rows < 4 ) {
					/* The last channels are stored without padding. */
					float* full = P + a->KC * O2C_NR;
					int32_t r;
					for( t=0; t<kc; t++ )
						for( r=0; r<4; r++ )
							full[t * 4 + r] = r < rows ? wp[t * rows + r] : 0;
					wp = full;
				}
				if( n == ps && rows == 4 )
					o2c_kernel(nv, kc, wp, P, ps, yp, N);
				else
					o2c_kernel_edge(rows, n, nv, kc, wp, P, ps, yp, N);
			}
		}
	}
}
)C";

static void print_quantized_conv(std::ostream& dst)
{
	auto N = [](int i) { return std::to_string(i); };
	dst << R"C(
/* Y[r][j] += sum_k W[k][r][0] * P[k][j][0] + W[k][r][1] * P[k][j][1] for 4 rows, O2C_QNR columns */
FUNC_PREFIX void o2c_qkernel(int32_t K, const int8_t* O2C_RESTRICT W, const int16_t* O2C_RESTRICT P, int32_t* O2C_RESTRICT Y)
{
#if defined(O2C_QNEON)
)C";
	for (int half = 0; half < 2; half++) {
		if (half) dst << "#if O2C_QNR == 16" << std::endl;
		for (int r = 0; r < 4; r++)
			for (int v = 2 * half; v < 2 * half + 2; v++)
				dst << "\tint32x4_t a" << r << v << " = vld1q_s32(Y + " << r << " * O2C_QNR + " << v * 4 << ");" << std::endl;
		if (half) dst << "#endif" << std::endl;
	}
	dst << "\tfor( ; K > 0; K--, W += 8, P += 2 * O2C_QNR ) {" << std::endl;
	dst << "\t\tconst int16x8_t w = vmovl_s8(vld1_s8(W));" << std::endl;
	dst << "\t\tconst int16x4_t w0 = vget_low_s16(w), w1 = vget_high_s16(w);" << std::endl;
	for (int half = 0; half < 2; half++) {
		if (half) dst << "#if O2C_QNR == 16" << std::endl;
		dst << "\t\tconst int16x8x2_t p" << half << " = vld2q_s16(P + " << 16 * half << ");" << std::endl;
		for (int e = 0; e < 2; e++)
			for (int r = 0; r < 4; r++)
				for (int v = 0; v < 2; v++) {
					std::string a = "a" + N(r) + N(2 * half + v);
					dst << "\t\t" << a << " = vmlal_lane_s16(" << a << ", vget_" << (v ? "high" : "low") << "_s16(p" << half << ".val[" << e << "]), w" << r / 2 << ", " << (r % 2) * 2 + e << ");" << std::endl;
				}
		if (half) dst << "#endif" << std::endl;
	}
	dst << "\t}" << std::endl;
	for (int half = 0; half < 2; half++) {
		if (half) dst << "#if O2C_QNR == 16" << std::endl;
		for (int r = 0; r < 4; r++)
			for (int v = 2 * half; v < 2 * half + 2; v++)
				dst << "\tvst1q_s32(Y + " << r << " * O2C_QNR + " << v * 4 << ", a" << r << v << ");" << std::endl;
		if (half) dst << "#endif" << std::endl;
	}
	dst << "#elif defined(O2C_QX86)" << std::endl;
	for (int r = 0; r < 4; r++)
		for (int v = 0; v < 2; v++)
			dst << "\to2c_vi a" << r << v << " = O2C_QLOAD(Y + " << r << " * O2C_QNR + " << v << " * O2C_QVL);" << std::endl;
	dst << "\tfor( ; K > 0; K--, W += 8, P += 2 * O2C_QNR ) {" << std::endl;
	dst << "\t\tconst o2c_vi p0 = O2C_QLOAD(P), p1 = O2C_QLOAD(P + 2 * O2C_QVL);" << std::endl;
	dst << "\t\to2c_vi w;" << std::endl;
	for (int r = 0; r < 4; r++) {
		dst << "\t\tw = O2C_QSET((int32_t)((uint32_t)(uint16_t)W[" << 2 * r << "] | (uint32_t)(uint16_t)W[" << 2 * r + 1 << "] << 16));" << std::endl;
		for (int v = 0; v < 2; v++)
			dst << "\t\ta" << r << v << " = O2C_QMLA(a" << r << v << ", p" << v << ", w);" << std::endl;
	}
	dst << "\t}" << std::endl;
	for (int r = 0; r < 4; r++)
		for (int v = 0; v < 2; v++)
			dst << "\tO2C_QSTORE(Y + " << r << " * O2C_QNR + " << v << " * O2C_QVL, a" << r << v << ");" << std::endl;
	dst << R"C(#else
	for( ; K > 0; K--, W += 8, P += 2 * O2C_QNR ) {
		int32_t r, j;
		for( r=0; r<4; r++ ) {
			const int32_t w0 = W[2 * r], w1 = W[2 * r + 1];
			for( j=0; j<O2C_QNR; j++ )
				Y[r * O2C_QNR + j] += P[2 * j] * w0 + P[2 * j + 1] * w1;
		}
	}
#endif
}

/* Quantized 2D convolution. x and y point to 8-bit data, 'x_flip' and 'x_zero' map the bytes
 * in x to their value: (byte ^ x_flip) - x_zero. */
FUNC_PREFIX void o2c_qconv2d(const o2c_conv* a, const uint8_t* x, uint8_t x_flip, int32_t x_zero, const int8_t* w, const int32_t* bias,
	float x_scale, const float* w_scale, int per_channel, float y_scale, int32_t y_zero, int32_t y_min, int32_t y_max, uint8_t* y, char* scratch)
{
	const int32_t N = a->O0 * a->O1, K = a->C * a->K0 * a->K1, K2 = (K + 1) / 2 * 2;
	const int32_t M4 = (a->M + 3) / 4 * 4;
	int32_t j;
	O2C_PARALLEL_FOR
	for( j=0; j<N; j+=O2C_QNR ) {
		int32_t* acc = (int32_t*)(scratch + (size_t)O2C_THREAD * a->scratch);
		int16_t* P = (int16_t*)(acc + M4 * O2C_QNR);
		const int32_t n = N - j < O2C_QNR ? N - j : O2C_QNR;
		int32_t m, kb, t;
		for( m=0; m<M4; m++ )
			for( t=0; t<O2C_QNR; t++ )
				acc[m * O2C_QNR + t] = bias && m < a->M ? bias[m] : 0;
		if( n < O2C_QNR )
			memset(P, 0, sizeof(int16_t) * O2C_QNR * a->KC);
		for( kb=0; kb<K; kb+=a->KC ) {
			const int32_t kc = K - kb < a->KC ? K - kb : a->KC;
			if( kc & 1 )
				for( t=0; t<O2C_QNR; t++ )
					P[(kc - 1) * O2C_QNR + 2 * t + 1] = 0;
			o2c_qpack(a, x, kb, kc, j, n, O2C_QNR, P, x_flip, x_zero);
			for( m=0; m<M4; m+=4 ) {
				const int32_t rows = a->M % 4 && a->M - m < 4 ? a->M % 4 : 4;
				const int8_t* wp = w + (size_t)m * K2 + kb * rows;
				if( a->M % 4 && rows < 4 ) {
					/* The last channels are stored without padding. */
					int8_t* full = (int8_t*)(P + a->KC * O2C_QNR);
					int32_t r;
					for( t=0; t<(kc + 1) / 2; t++ )
						for( r=0; r<8; r++ )
							full[t * 8 + r] = r < 2 * rows ? wp[t * 2 * rows + r] : 0;
					wp = full;
				}
				o2c_qkernel((kc + 1) / 2, wp, P, acc + m * O2C_QNR);
			}
		}
		for( m=0; m<a->M; m++ ) {
			const float scale = x_scale * w_scale[per_channel ? m : 0] / y_scale;
			const float lo = (float)(y_min - y_zero), hi = (float)(y_max - y_zero);
			const int32_t* O2C_RESTRICT ap = acc + m * O2C_QNR;
			int32_t tmp[O2C_QNR];
			for( t=0; t<O2C_QNR; t++ ) {
				/* Adding 1.5*2^23 leaves the value, rounded half to even, in the low bits */
				union { float f; int32_t i; } u;
				float s = (float)ap[t] * scale;
				s = s < lo ? lo : s;
				s = s > hi ? hi : s;
				u.f = s + 12582912.0f;
				tmp[t] = u.i - 0x4B400000 + y_zero;
			}
			for( t=0; t<n; t++ )
				y[(size_t)m * N + j + t] = (uint8_t)tmp[t];
		}
	}
}
)C";
}

static const char* const winograd2_code = R"C(
/* Winograd F(2x2,3x3) transforms of one row or column */
FUNC_PREFIX void o2c_wino2_in(const o2c_vf* i, int32_t s, o2c_vf* o, int32_t os)
{
	const o2c_vf a = i[0], b = i[s], c = i[2 * s], d = i[3 * s];
	o[0] = O2C_SUB(a, c);
	o[os] = O2C_ADD(b, c);
	o[2 * os] = O2C_SUB(c, b);
	o[3 * os] = O2C_SUB(d, b);
}
FUNC_PREFIX void o2c_wino2_out(const o2c_vf* i, int32_t s, o2c_vf* o, int32_t os)
{
	const o2c_vf a = i[0], b = i[s], c = i[2 * s], d = i[3 * s];
	o[0] = O2C_ADD(O2C_ADD(a, b), c);
	o[os] = O2C_ADD(O2C_SUB(b, c), d);
}
)C";

static const char* const winograd4_code = R"C(
/* Winograd F(4x4,3x3) transforms of one row or column */
FUNC_PREFIX void o2c_wino4_in(const o2c_vf* i, int32_t s, o2c_vf* o, int32_t os)
{
	const o2c_vf a = i[0], b = i[s], c = i[2 * s], d = i[3 * s], e = i[4 * s], f = i[5 * s];
	const o2c_vf t0 = O2C_MLA(e, c, -4.0f), t1 = O2C_MLA(d, b, -4.0f);
	const o2c_vf t2 = O2C_SUB(e, c), t3 = O2C_SCALE(O2C_SUB(d, b), 2.0f);
	o[0] = O2C_ADD(O2C_MLA(O2C_SCALE(a, 4.0f), c, -5.0f), e);
	o[os] = O2C_ADD(t0, t1);
	o[2 * os] = O2C_SUB(t0, t1);
	o[3 * os] = O2C_ADD(t2, t3);
	o[4 * os] = O2C_SUB(t2, t3);
	o[5 * os] = O2C_ADD(O2C_MLA(O2C_SCALE(b, 4.0f), d, -5.0f), f);
}
FUNC_PREFIX void o2c_wino4_out(const o2c_vf* i, int32_t s, o2c_vf* o, int32_t os)
{
	const o2c_vf a = i[0], f = i[5 * s];
	const o2c_vf p1 = O2C_ADD(i[s], i[2 * s]), m1 = O2C_SUB(i[s], i[2 * s]);
	const o2c_vf p2 = O2C_ADD(i[3 * s], i[4 * s]), m2 = O2C_SUB(i[3 * s], i[4 * s]);
	o[0] = O2C_ADD(O2C_ADD(a, p1), p2);
	o[os] = O2C_MLA(m1, m2, 2.0f);
	o[2 * os] = O2C_MLA(p1, p2, 4.0f);
	o[3 * os] = O2C_ADD(O2C_MLA(m1, m2, 8.0f), f);
}
)C";

/* T: outputs per tile dimension. (T+2)^2 is the number of transformed elements */
static std::string winograd_conv_code(int T)
{
	std::string s = R"C(
/* 3x3, stride 1 convolution with @Tx@T output tiles. O2C_NR tiles are calculated in parallel. */
FUNC_PREFIX void o2c_wino@T_conv2d(const o2c_conv* a, const float* x, const float* w, const float* bias, float* y, char* scratch)
{
	enum { T = @T, E = @T + 2, EE = E * E };
	const int32_t T0 = (a->O0 + T - 1) / T, T1 = (a->O1 + T - 1) / T, N = T0 * T1;
	const int32_t M4 = (a->M + 3) / 4 * 4;
	int32_t j;
	O2C_PARALLEL_FOR
	for( j=0; j<N; j+=O2C_NR ) {
		const int32_t n = N - j < O2C_NR ? N - j : O2C_NR;
		const int32_t nv = (n + O2C_VL - 1) / O2C_VL, ps = nv * O2C_VL;
		float* d = (float*)(scratch + (size_t)O2C_THREAD * a->scratch);
		float* X = d + EE * O2C_NR;
		float* Y = X + (size_t)EE * a->C * O2C_NR;
		o2c_vf t0[EE], t1[EE];
		int32_t c, m, e, l, v, r, s;
		if( n < ps )
			memset(d, 0, sizeof(float) * EE * ps);
		for( c=0; c<a->C; c++ ) {
			const float* xc = x + (size_t)c * a->H * a->W;
			for( l=0; l<n; l++ ) {
				const int32_t i0 = (j + l) / T1 * T - a->P0, i1 = (j + l) % T1 * T - a->P1;
				if( i0 >= 0 && i1 >= 0 && i0 + E <= a->H && i1 + E <= a->W ) {
					for( r=0; r<E; r++ )
						for( s=0; s<E; s++ )
							d[(r * E + s) * ps + l] = xc[(i0 + r) * a->W + i1 + s];
				}
				else {
					for( r=0; r<E; r++ )
						for( s=0; s<E; s++ )
							d[(r * E + s) * ps + l] = i0 + r >= 0 && i0 + r < a->H && i1 + s >= 0 && i1 + s < a->W ? xc[(i0 + r) * a->W + i1 + s] : 0;
				}
			}
			for( v=0; v<nv; v++ ) {
				for( e=0; e<EE; e++ )
					t0[e] = O2C_LOAD(d + e * ps + v * O2C_VL);
				for( r=0; r<E; r++ )
					o2c_wino@T_in(t0 + r, E, t1 + r, E);
				for( r=0; r<E; r++ )
					o2c_wino@T_in(t1 + r * E, 1, t0 + r * E, 1);
				for( e=0; e<EE; e++ )
					O2C_STORE(X + ((size_t)e * a->C + c) * ps + v * O2C_VL, t0[e]);
			}
		}
		memset(Y, 0, sizeof(float) * EE * M4 * ps);
		for( e=0; e<EE; e++ )
			for( m=0; m<M4; m+=4 )
				o2c_kernel(nv, a->C, w + ((size_t)e * M4 + m) * a->C, X + (size_t)e * a->C * ps, ps, Y + ((size_t)e * M4 + m) * ps, ps);
		for( m=0; m<a->M; m++ ) {
			float o[T * T * O2C_VL];
			const float b = bias ? bias[m] : 0;
			for( v=0; v<nv; v++ ) {
				for( e=0; e<EE; e++ )
					t0[e] = O2C_LOAD(Y + ((size_t)e * M4 + m) * ps + v * O2C_VL);
				for( r=0; r<E; r++ )
					o2c_wino@T_out(t0 + r, E, t1 + r, E);
				for( r=0; r<T; r++ )
					o2c_wino@T_out(t1 + r * E, 1, t0 + r * T, 1);
				for( e=0; e<T * T; e++ )
					O2C_STORE(o + e * O2C_VL, t0[e]);
				for( l=v * O2C_VL; l<n && l<(v + 1) * O2C_VL; l++ ) {
					const int32_t o0 = (j + l) / T1 * T, o1 = (j + l) % T1 * T;
					for( r=0; r<T && o0 + r<a->O0; r++ )
						for( s=0; s<T && o1 + s<a->O1; s++ )
							y[((size_t)m * a->O0 + o0 + r) * a->O1 + o1 + s] = o[(r * T + s) * O2C_VL + l - v * O2C_VL] + b;
				}
			}
		}
	}
}
)C";
	for (size_t p = s.find("@T"); p != std::string::npos; p = s.find("@T", p))
		s.replace(p, 2, std::to_string(T));
	return s;
}

static const char* const matmul_code = R"C(
/* Y = A * B. Element (i,k) of A is A[i*ars + k*acs]. */
FUNC_PREFIX void o2c_matmul(const float* A, int32_t ars, int32_t acs, const float* O2C_RESTRICT B, float* O2C_RESTRICT Y, int32_t I, int32_t K, int32_t J, char* scratch)
{
	enum { KC = 256 };
	float* W = (float*)scratch;
	float* P = W + 4 * KC;
	const int32_t I4 = I / 4 * 4;
	int32_t i, j, k, kb, r;
	for( i=0; i<I; i++ )
		for( j=0; j<J; j++ )
			Y[(size_t)i * J + j] = 0;
	for( kb=0; kb<K && I4>0; kb+=KC ) {
		const int32_t kc = K - kb < KC ? K - kb : KC;
		const float* Bk = B + (size_t)kb * J;
		const int32_t J1 = J / O2C_NR * O2C_NR, n = J - J1;
		const int32_t nv = (n + O2C_VL - 1) / O2C_VL, ps = nv * O2C_VL;
		for( k=0; k<kc && n>0; k++ )
			for( j=0; j<ps; j++ )
				P[k * ps + j] = j < n ? Bk[(size_t)k * J + J1 + j] : 0;
		for( i=0; i<I4; i+=4 ) {
			for( k=0; k<kc; k++ )
				for( r=0; r<4; r++ )
					W[k * 4 + r] = A[(size_t)(i + r) * ars + (size_t)(kb + k) * acs];
			for( j=0; j<J1; j+=O2C_NR )
				o2c_kernel(O2C_NV, kc, W, Bk + j, J, Y + (size_t)i * J + j, J);
			if( n > 0 )
				o2c_kernel_edge(4, n, nv, kc, W, P, ps, Y + (size_t)i * J + J1, J);
		}
	}
	for( i=I4; i<I; i++ ) {
		float* O2C_RESTRICT y = Y + (size_t)i * J;
		for( k=0; k<K; k++ ) {
			const float v = A[(size_t)i * ars + (size_t)k * acs];
			const float* O2C_RESTRICT b = B + (size_t)k * J;
			for( j=0; j<J; j++ )
				y[j] += v * b[j];
		}
	}
}
)C";

void print_kernel_support_code(std::ostream& dst, const KernelRequirements& req)
{
	if (!req.any_kernel() && !req.restrict_pointers)
		return;
	dst << restrict_code;
	if (!req.any_kernel())
		return;
	dst << vector_code;
	if (req.conv_float || req.matmul || req.conv_winograd2 || req.conv_winograd4)
		print_float_kernels(dst, req.conv_float || req.matmul);
	if (req.conv_float) {
		dst << pack_code("o2c_pack", "float", "float", "", "O2C_NR", "P + (size_t)k * ps + q", "", "v");
		dst << conv_code;
	}
	if (req.conv_quantized) {
		dst << pack_code("o2c_qpack", "uint8_t", "int16_t", ", uint8_t flip, int32_t zero", "O2C_QNR",
		                 "P + (size_t)(k / 2) * 2 * ps + 2 * q + (k & 1)", " * 2", "(int16_t)((v ^ flip) - zero)");
		print_quantized_conv(dst);
	}
	if (req.conv_winograd2)
		dst << winograd2_code << winograd_conv_code(2);
	if (req.conv_winograd4)
		dst << winograd4_code << winograd_conv_code(4);
	if (req.matmul)
		dst << matmul_code;
	if (!options.no_globals) {
		dst << std::endl
		    << "/* Work memory shared by all nodes */" << std::endl;
		dst << "static char o2c_scratch[ONNX2C_THREADS * O2C_SCRATCH_SIZE(" << req.scratch_per_lane << ", " << req.scratch_fixed << ")] O2C_ALIGN;" << std::endl;
	}
	dst << std::endl;
}

void print_scratch_pointer(std::ostream& dst, size_t per_lane, size_t fixed)
{
	if (options.no_globals)
		dst << "\tchar o2c_scratch[ONNX2C_THREADS * O2C_SCRATCH_SIZE(" << per_lane << ", " << fixed << ")] O2C_ALIGN;" << std::endl;
}

} // namespace toC
