/* This file is part of onnx2c.
 *
 * Select faster implementations for Conv-like and MatMul-like nodes, and
 * reorder their constant inputs to match. The generated kernels
 * are described in kernels/fast_kernels.cc
 */
#include "graph.h"
#include "nodes/abstractmatmul.h"
#include "nodes/gemm.h"
#include "nodes/spatialfilter.h"
#include "options.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

using namespace toC;

Tensor* Graph::replace_constant(Node* node, Tensor* old, const std::string& suffix, onnx::TensorProto_DataType type, const std::vector<int>& dims)
{
	Tensor* t = new Tensor;
	t->name = old->name + suffix + node->onnx_name;
	t->data_type = type;
	t->data_dim = dims;
	t->data_buffer = calloc(1, t->data_size_bytes());
	if (t->data_buffer == nullptr)
		ERROR("memory allocation failed for tensor " << t->name);
	t->initialize = true;
	t->isConst = true;
	t->consumers.push_back(node);
	tensors.push_back(t);

	node->replace_input(old, t);
	auto consumer = std::find(old->consumers.begin(), old->consumers.end(), node);
	if (consumer != old->consumers.end())
		old->consumers.erase(consumer);
	if (old->consumers.empty() && !old->isIO)
		old->generate = false;
	return t;
}

// Is the content of the tensor known now, and can it be left out from the generated code.
static bool is_plain_constant(const Tensor* t)
{
	return t->isConst && t->initialize && !t->isIO && t->data_buffer != nullptr;
}

/* Order the weights so that the kernels read them sequentially: the output channels are split to
 * panels of 'kernel_rows', padded with zeros. In each panel, step first through its
 * output channels, then the weights of a channel in their original order.
 * 'interleave' consecutive weights of an output channel are kept together. */
template <typename T, typename F>
static void pack_weights(T* packed, int maps, int groups, int depth, int interleave, F weight)
{
	const int per_group = maps / groups;
	const int panels = (per_group + kernel_rows - 1) / kernel_rows;
	const int padded_depth = (depth + interleave - 1) / interleave * interleave;
	for (int m = 0; m < maps; m++) {
		const int panel = m / per_group * panels + m % per_group / kernel_rows;
		const int row = m % per_group % kernel_rows;
		for (int k = 0; k < depth; k++) {
			size_t idx = static_cast<size_t>(panel) * padded_depth * kernel_rows;
			idx += (k / interleave * kernel_rows + row) * interleave + k % interleave;
			packed[idx] = weight(m, k);
		}
	}
}

static const double winograd2_G[] = {1, 0, 0, .5, .5, .5, .5, -.5, .5, 0, 0, 1};
static const double winograd4_G[] = {1. / 4, 0, 0, -1. / 6, -1. / 6, -1. / 6, -1. / 6, 1. / 6, -1. / 6,
                                     1. / 24, 1. / 12, 1. / 6, 1. / 24, -1. / 12, 1. / 6, 0, 0, 1};

/* Transform 3x3 kernels to E x E elements. Pack each of the elements as if it was a 1x1 convolution. */
static void winograd_weights(float* packed, const float* w, int maps, int channels, int E, const double* G)
{
	const int maps_padded = (maps + kernel_rows - 1) / kernel_rows * kernel_rows;
	for (int i = 0; i < E; i++)
		for (int j = 0; j < E; j++)
			pack_weights(packed + static_cast<size_t>(i * E + j) * maps_padded * channels, maps, 1, channels, 1, [&](int m, int c) {
				const float* kernel = w + (static_cast<size_t>(m) * channels + c) * 9;
				double sum = 0;
				for (int k = 0; k < 3; k++)
					for (int l = 0; l < 3; l++)
						sum += G[i * 3 + k] * kernel[k * 3 + l] * G[j * 3 + l];
				return static_cast<float>(sum);
			});
}

static int zero_point(const Tensor* t, int channel)
{
	return t->get_data_element(t->data_num_elem() > 1 ? channel : 0);
}

void Graph::select_conv_kernels(void)
{
	if (!options.opt_conv_interchange && !options.opt_conv_pack && !options.opt_conv_winograd)
		return;
	if (options.target_avr) {
		// The weights are in program memory, which needs special access code
		LOG(WARNING) << "Convolution optimization passes are not available for AVR" << std::endl;
		return;
	}

	LOG(DEBUG) << "Optimisation pass: select_conv_kernels" << std::endl;
	for (Node* n : nodes) {
		if (n->op_name != "Conv" && n->op_name != "ConvInteger" && n->op_name != "QLinearConv")
			continue;
		SpatialFilter* conv = dynamic_cast<SpatialFilter*>(n);
		if (!conv || conv->get_numDataDim() < 1)
			continue;
		const Tensor* X = conv->get_X();
		const Tensor* Y = conv->get_Y();
		Tensor* W = const_cast<Tensor*>(conv->get_W());
		const int maps = Y->data_dim[1];
		const int channels = X->data_dim[1];
		const int nd = conv->get_numDataDim();
		// This also checks the shapes of degenerate models
		if (conv->group < 1 || maps % conv->group || channels % conv->group || Y->data_num_elem() == 0)
			continue;

		conv->kernel = SpatialFilter::Interchange;
		if (!options.opt_conv_pack && !options.opt_conv_winograd)
			continue;
		const int maps_per_group = maps / conv->group;
		const int depth = W->data_num_elem() / maps;
		const int maps_padded = (maps_per_group + kernel_rows - 1) / kernel_rows * kernel_rows * conv->group;
		// Depthwise-like convolutions do not have enough output channels to fill a panel
		if (nd > 2 || maps_per_group < 2 || !is_plain_constant(W))
			continue;

		if (n->op_name == "Conv" && W->data_type == onnx::TensorProto_DataType_FLOAT && X->data_type == onnx::TensorProto_DataType_FLOAT) {
			const float* w = static_cast<const float*>(W->data_buffer);
			auto all = [nd](const std::vector<int64_t>& v, int64_t value) {
				return std::all_of(v.begin(), v.begin() + nd, [value](int64_t i) { return i == value; });
			};
			const bool winograd = options.opt_conv_winograd && nd == 2 && conv->group == 1 &&
			                      all(conv->kernel_shape, 3) && all(conv->strides, 1) && all(conv->dilations, 1);
			if (winograd) {
				// Larger tiles need 4x the memory for weights, and part of the tiles at the edges is
				// wasted. That does not pay off if the weights are used only for a few tiles.
				const int tiles4 = ((Y->data_dim[2] + 3) / 4) * ((Y->data_dim[3] + 3) / 4);
				const int E = (options.opt_conv_winograd == 4 && tiles4 >= 16 ? 4 : 2) + 2;
				Tensor* t = replace_constant(n, W, "_winograd_", W->data_type, {maps_padded * channels * E * E});
				winograd_weights(static_cast<float*>(t->data_buffer), w, maps, channels, E, E == 4 ? winograd2_G : winograd4_G);
				conv->kernel = E == 4 ? SpatialFilter::Winograd2 : SpatialFilter::Winograd4;
			}
			else {
				Tensor* t = replace_constant(n, W, "_packed_", W->data_type, {maps_padded * depth});
				pack_weights(static_cast<float*>(t->data_buffer), maps, conv->group, depth, 1,
				             [&](int m, int k) { return w[static_cast<size_t>(m) * depth + k]; });
				conv->kernel = SpatialFilter::Packed;
			}
		}
		else if (n->op_name == "QLinearConv") {
			const Tensor* w_zero = n->get_input_tensor(5);
			auto is_8bit = [](const Tensor* t) {
				return t->data_type == onnx::TensorProto_DataType_INT8 || t->data_type == onnx::TensorProto_DataType_UINT8;
			};
			if (!is_8bit(W) || !is_8bit(X) || !is_8bit(Y) || !is_plain_constant(w_zero) ||
			    n->get_input_tensor(1)->data_type != onnx::TensorProto_DataType_FLOAT)
				continue;
			auto weight = [&](int m, int k) {
				return static_cast<int>(W->get_data_element(static_cast<size_t>(m) * depth + k)) - zero_point(w_zero, m);
			};
			// The kernel has 8-bit weights and no weight zero point. This covers all symmetrically quantized weights.
			bool fits = true;
			for (int m = 0; m < maps && fits; m++)
				for (int k = 0; k < depth && fits; k++)
					fits = weight(m, k) >= INT8_MIN && weight(m, k) <= INT8_MAX;
			if (!fits)
				continue;
			const int padded_depth = (depth + 1) / 2 * 2;
			Tensor* t = replace_constant(n, W, "_packed_", onnx::TensorProto_DataType_INT8, {maps_padded * padded_depth});
			pack_weights(static_cast<int8_t*>(t->data_buffer), maps, conv->group, depth, 2, weight);
			conv->kernel = SpatialFilter::Packed;
		}
	}
}

void Graph::select_matmul_kernels(void)
{
	if (options.target_avr) {
		LOG(WARNING) << "The matmul optimization pass is not available for AVR" << std::endl;
		return;
	}

	LOG(DEBUG) << "Optimisation pass: select_matmul_kernels" << std::endl;
	for (Node* n : nodes) {
		if (AbstractMatMul* matmul = dynamic_cast<AbstractMatMul*>(n)) {
			matmul->interchange = matmul->get_b()->rank() > 1;
		}
		else if (Gemm* gemm = dynamic_cast<Gemm*>(n)) {
			Tensor* B = n->get_input_tensor(1);
			if (B->data_type != onnx::TensorProto_DataType_FLOAT || n->get_input_tensor(0)->data_type != B->data_type)
				continue;
			if (gemm->transB) {
				if (!is_plain_constant(B) || B == n->get_input_tensor(0))
					continue;
				const int N = B->data_dim[0], K = B->data_dim[1];
				const float* old = static_cast<const float*>(B->data_buffer);
				Tensor* t = replace_constant(n, B, "_transposed_", B->data_type, {K, N});
				for (int i = 0; i < N; i++)
					for (int k = 0; k < K; k++)
						static_cast<float*>(t->data_buffer)[static_cast<size_t>(k) * N + i] = old[static_cast<size_t>(i) * K + k];
				gemm->transB = 0;
			}
			gemm->fast = true;
		}
	}
}
