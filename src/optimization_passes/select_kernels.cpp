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

Tensor* Graph::replace_constant(const std::vector<Node*>& users, Tensor* old, const std::string& suffix, onnx::TensorProto_DataType type, const std::vector<int>& dims)
{
	Tensor* t = new Tensor;
	t->name = old->name + suffix;
	t->data_type = type;
	t->data_dim = dims;
	t->data_buffer = calloc(1, t->data_size_bytes());
	if (t->data_buffer == nullptr)
		ERROR("memory allocation failed for tensor " << t->name);
	t->initialize = true;
	t->isConst = true;
	tensors.push_back(t);

	for (Node* node : users) {
		node->replace_input(old, t);
		t->consumers.push_back(node);
	}
	old->consumers.clear();
	old->generate = false;
	return t;
}

std::vector<Node*> Graph::find_users(const Tensor* t) const
{
	std::vector<Node*> users;
	for (Node* n : nodes)
		for (unsigned i = 0; i < n->get_number_of_inputs(); i++)
			if (n->get_input_tensor(i) == t) {
				users.push_back(n);
				break;
			}
	return users;
}

// Is the content of the tensor known now, and can it be left out from the generated code.
static bool is_plain_constant(const Tensor* t)
{
	return t->isConst && t->initialize && !t->isIO && t->data_buffer != nullptr;
}

/* Order the weights so that the kernels read them sequentially: the output channels are split to
 * panels of 'kernel_rows'. In each panel, step first through its output channels, then
 * the weights of a channel in their original order. The last panel is narrower,
 * unless 'pad' is set to fill it with zeros.
 * 'interleave' consecutive weights of an output channel are kept together. */
template <typename T, typename F>
static void pack_weights(T* packed, int maps, int groups, int depth, int interleave, bool pad, F weight)
{
	const int per_group = maps / groups;
	const int stored_per_group = pad ? (per_group + kernel_rows - 1) / kernel_rows * kernel_rows : per_group;
	const int padded_depth = (depth + interleave - 1) / interleave * interleave;
	for (int m = 0; m < maps; m++) {
		const int row = m % per_group % kernel_rows;
		const int first = m % per_group - row; // of the panel
		const int width = std::min(kernel_rows, stored_per_group - first);
		T* panel = packed + static_cast<size_t>(m / per_group * stored_per_group + first) * padded_depth;
		for (int k = 0; k < depth; k++)
			panel[static_cast<size_t>(k / interleave * width + row) * interleave + k % interleave] = weight(m, k);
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
			pack_weights(packed + static_cast<size_t>(i * E + j) * maps_padded * channels, maps, 1, channels, 1, true, [&](int m, int c) {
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

/* One way to store the weights of a convolution, and the kernel that uses it. */
struct WeightLayout {
	SpatialFilter::Kernel kernel;
	const Tensor* w_zero; // the zero point is subtracted from quantized weights
	int group;
	bool operator==(const WeightLayout& o) const { return kernel == o.kernel && w_zero == o.w_zero && group == o.group; }
};

/* List the layouts that can be used for a convolution, the best first. */
static std::vector<WeightLayout> possible_layouts(const SpatialFilter* conv)
{
	std::vector<WeightLayout> layouts;
	const Tensor* X = conv->get_X();
	const Tensor* Y = conv->get_Y();
	const Tensor* W = conv->get_W();
	const int nd = conv->get_numDataDim();
	const int group = conv->group;
	const int maps = Y->data_dim[1];
	const size_t depth = W->data_num_elem() / maps;
	// Depthwise-like convolutions do not have enough output channels to fill a panel
	if (nd > 2 || maps / group < 2 || !is_plain_constant(W))
		return layouts;

	if (conv->op_name == "Conv" && W->data_type == onnx::TensorProto_DataType_FLOAT && X->data_type == onnx::TensorProto_DataType_FLOAT) {
		auto all = [nd](const std::vector<int64_t>& v, int64_t value) {
			return std::all_of(v.begin(), v.begin() + nd, [value](int64_t i) { return i == value; });
		};
		if (options.opt_conv_winograd && nd == 2 && group == 1 &&
		    all(conv->kernel_shape, 3) && all(conv->strides, 1) && all(conv->dilations, 1)) {
			// Larger tiles need 4x the memory for weights, and part of the tiles at the edges is
			// wasted. That does not pay off if the weights are used only for a few tiles.
			const int tiles4 = ((Y->data_dim[2] + 3) / 4) * ((Y->data_dim[3] + 3) / 4);
			if (options.opt_conv_winograd == 4 && tiles4 >= 16)
				layouts.push_back({SpatialFilter::Winograd4, nullptr, group});
			layouts.push_back({SpatialFilter::Winograd2, nullptr, group});
		}
		layouts.push_back({SpatialFilter::Packed, nullptr, group});
	}
	else if (conv->op_name == "QLinearConv") {
		const Tensor* w_zero = conv->get_input_tensor(5);
		auto is_8bit = [](const Tensor* t) {
			return t->data_type == onnx::TensorProto_DataType_INT8 || t->data_type == onnx::TensorProto_DataType_UINT8;
		};
		if (!is_8bit(W) || !is_8bit(X) || !is_8bit(Y) || !is_plain_constant(w_zero) ||
		    conv->get_input_tensor(1)->data_type != onnx::TensorProto_DataType_FLOAT)
			return layouts;
		// The kernel has 8-bit weights and no weight zero point. This covers all symmetrically quantized weights.
		for (int m = 0; m < maps; m++)
			for (size_t k = 0; k < depth; k++) {
				const int w = static_cast<int>(W->get_data_element(m * depth + k)) - zero_point(w_zero, m);
				if (w < INT8_MIN || w > INT8_MAX)
					return layouts;
			}
		layouts.push_back({SpatialFilter::Packed, w_zero, group});
	}
	return layouts;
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
	std::vector<SpatialFilter*> convs;
	for (Node* n : nodes) {
		if (n->op_name != "Conv" && n->op_name != "ConvInteger" && n->op_name != "QLinearConv")
			continue;
		SpatialFilter* conv = dynamic_cast<SpatialFilter*>(n);
		if (!conv || conv->get_numDataDim() < 1)
			continue;
		const int maps = conv->get_Y()->data_dim[1];
		const int channels = conv->get_X()->data_dim[1];
		// This also checks the shapes of degenerate models
		if (conv->group < 1 || maps % conv->group || channels % conv->group || conv->get_Y()->data_num_elem() == 0)
			continue;
		conv->kernel = SpatialFilter::Interchange;
		convs.push_back(conv);
	}
	if (!options.opt_conv_pack && !options.opt_conv_winograd)
		return;

	for (SpatialFilter* conv : convs) {
		if (conv->kernel != SpatialFilter::Interchange)
			continue; // done already, along with another user of the same weights

		// Weights can be shared by many nodes. Use only a layout that suits all of them, so
		// that there is no need to store the weights more than once.
		Tensor* W = const_cast<Tensor*>(conv->get_W());
		std::vector<WeightLayout> layouts = possible_layouts(conv);
		if (layouts.empty())
			continue;
		const std::vector<Node*> users = find_users(W);
		for (Node* user : users) {
			std::vector<WeightLayout> others;
			auto other = std::find(convs.begin(), convs.end(), dynamic_cast<SpatialFilter*>(user));
			if (other != convs.end() && (*other)->get_W() == W)
				others = possible_layouts(*other);
			layouts.erase(std::remove_if(layouts.begin(), layouts.end(), [&others](const WeightLayout& l) {
				              return std::find(others.begin(), others.end(), l) == others.end();
			              }),
			              layouts.end());
		}
		if (layouts.empty())
			continue;

		const WeightLayout layout = layouts[0];
		const int maps = conv->get_Y()->data_dim[1];
		const int depth = W->data_num_elem() / maps;
		const float* w = static_cast<const float*>(W->data_buffer);
		if (layout.kernel == SpatialFilter::Packed && layout.w_zero) {
			Tensor* t = replace_constant(users, W, "_packed", onnx::TensorProto_DataType_INT8, {maps * ((depth + 1) / 2 * 2)});
			pack_weights(static_cast<int8_t*>(t->data_buffer), maps, conv->group, depth, 2, false, [&](int m, int k) {
				return static_cast<int>(W->get_data_element(static_cast<size_t>(m) * depth + k)) - zero_point(layout.w_zero, m);
			});
		}
		else if (layout.kernel == SpatialFilter::Packed) {
			Tensor* t = replace_constant(users, W, "_packed", W->data_type, {maps * depth});
			pack_weights(static_cast<float*>(t->data_buffer), maps, conv->group, depth, 1, false,
			             [&](int m, int k) { return w[static_cast<size_t>(m) * depth + k]; });
		}
		else {
			const bool small_tiles = layout.kernel == SpatialFilter::Winograd2;
			const int E = small_tiles ? 4 : 6;
			const int channels = conv->get_X()->data_dim[1];
			const int maps_padded = (maps + kernel_rows - 1) / kernel_rows * kernel_rows;
			Tensor* t = replace_constant(users, W, "_winograd", W->data_type, {maps_padded * channels * E * E});
			winograd_weights(static_cast<float*>(t->data_buffer), w, maps, channels, E, small_tiles ? winograd2_G : winograd4_G);
		}
		for (Node* user : users)
			dynamic_cast<SpatialFilter*>(user)->kernel = layout.kernel;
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
				// As with convolutions, transpose only if no other node needs the original
				const std::vector<Node*> users = find_users(B);
				const bool only_gemms = std::all_of(users.begin(), users.end(), [B](Node* user) {
					const Gemm* g = dynamic_cast<const Gemm*>(user);
					return g && g->transB && g->get_input_tensor(1) == B && g->get_input_tensor(0) != B &&
					       (g->get_number_of_inputs() < 3 || g->get_input_tensor(2) != B);
				});
				if (!is_plain_constant(B) || !only_gemms)
					continue;
				const int N = B->data_dim[0], K = B->data_dim[1];
				const float* old = static_cast<const float*>(B->data_buffer);
				Tensor* t = replace_constant(users, B, "_transposed", B->data_type, {K, N});
				for (int i = 0; i < N; i++)
					for (int k = 0; k < K; k++)
						static_cast<float*>(t->data_buffer)[static_cast<size_t>(k) * N + i] = old[static_cast<size_t>(i) * K + k];
				for (Node* user : users)
					dynamic_cast<Gemm*>(user)->transB = 0;
			}
			gemm->fast = true;
		}
	}
}
