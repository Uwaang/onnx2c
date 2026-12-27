/* This file is part of onnx2c.
 *
 * Common parts of spatial filters.
 * This is a parent class for different
 * convolution and pooling nodes.
 * This class is not intended to create
 * node objects from, only to contain
 * shared code.
 */

#pragma once
#include "kernels/fast_kernels.h"
#include "node.h"
#include <algorithm>
namespace toC {

class SpatialFilter : public Node {

	public:
	SpatialFilter()
	{
		auto_pad = "NOTSET";
		group = 1;
	}

	// Attributes
	std::vector<int64_t> kernel_shape;
	std::string auto_pad;
	std::vector<int64_t> dilations;
	int group;
	std::vector<int64_t> pads;
	std::vector<int64_t> strides;

	/* Implementation to generate. Set by the Graph::select_conv_kernels() pass. */
	enum Kernel {
		Reference,   // loops as in the ONNX specification
		Interchange, // innermost loop over the output row
		Packed,      // blocked matrix multiplication, constant weights reordered
		Winograd2,   // Winograd F(2x2,3x3)
		Winograd4    // Winograd F(4x4,3x3)
	};
	Kernel kernel = Reference;

	virtual const Tensor* get_X(void) const { return get_input_tensor(0); }
	virtual const Tensor* get_W(void) const
	{
		if (get_number_of_inputs() > 1)
			return get_input_tensor(1);
		else
			return nullptr;
	}
	const Tensor* get_Y(void) const { return get_output_tensor(0); }
	uint32_t get_numDataDim(void) const { return get_X()->rank() - 2; }

	virtual void parseAttributes(onnx::NodeProto& node) override
	{
		for (const auto& a : node.attribute()) {
			if (a.name() == "auto_pad")
				auto_pad = parse_attribute_string(a);
			else if (a.name() == "dilations")
				dilations = parse_attribute_ints(a);
			else if (a.name() == "group")
				group = parse_attribute_int(a);
			else if (a.name() == "kernel_shape")
				kernel_shape = parse_attribute_ints(a);
			else if (a.name() == "pads")
				pads = parse_attribute_ints(a);
			else if (a.name() == "strides")
				strides = parse_attribute_ints(a);
		}
	}

	void resolve_strides(void)
	{
		if (strides.size() == 0)
			for (unsigned i = 0; i < get_numDataDim(); i++)
				strides.push_back(1);
		if (get_numDataDim() != strides.size())
			ERROR("Dimension of the stride do not match data dimensions");
		for (uint64_t s : strides)
			if (s == 0)
				ERROR("Stride of 0");
	}

	void resolve_kernel_shape(void)
	{
		//	if kernel shape is not given, infer from w
		if (kernel_shape.size() == 0) {
			// skip M and C/group dimensions
			for (unsigned i = 2; i < get_W()->rank(); i++)
				kernel_shape.push_back(get_W()->data_dim[i]);
		}
	}

	void resolve_dilations(void)
	{
		if (dilations.size() == 0)
			for (unsigned i = 0; i < get_numDataDim(); i++)
				dilations.push_back(1);
	}
	void resolve_pads(void)
	{
		unsigned num_data_dim = get_numDataDim();
		if (pads.size() == 0) {
			pads.resize(num_data_dim * 2);
			for (unsigned i = 0; i < num_data_dim; i++) {
				if (auto_pad == "VALID" || auto_pad == "NOTSET") {
					pads[i] = 0;
					pads[i + num_data_dim] = 0;
				}
				else {
					// TODO: diations and strides might cause need for bigger paddings
					pads[i] = kernel_shape[i] / 2;
					pads[i + num_data_dim] = kernel_shape[i] / 2;
					// TODO: handle case where uneven padding is needed
				}
			}
		}
	}

	virtual std::vector<int> resolve_output_size(void)
	{
		std::vector<int> rv;
		unsigned num_data_dim = get_numDataDim();
		rv.push_back(get_X()->data_dim[0]); //	batch size
		rv.push_back(get_W()->data_dim[0]); //"number of feature maps"

		for (unsigned dim = 0, xdim = 2;
		     dim < num_data_dim;
		     dim++, xdim++) {
			int outdim;
			// Not sure if the naming is correct. Here
			// kernel: the (number of) weights of the filter
			// filter: the spatial placement of the kernel weights
			// NB: 'dilation==1' is what is used for "no spacing in the filter"
			int filter_size = kernel_shape[dim];
			filter_size += (kernel_shape[dim] - 1) * (dilations[dim] - 1);

			// From ONNX Operators.md:
			// SAME_UPPER or SAME_LOWER mean pad the input so that the output spatial size match the input.
			// "match" here means "is equal".
			if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER")
				outdim = get_X()->data_dim[xdim];
			else if (auto_pad == "NOTSET" || auto_pad == "VALID") {
				//	padded input
				int input_size = get_X()->data_dim[xdim] + pads[dim] + pads[dim + num_data_dim];
				// [ 0 1 2 3 4 5 6 7 8 9  ]
				//                |kern=3|
				// last output=7
				int last_out = input_size - filter_size;
				outdim = last_out / strides[dim] + 1;
			}
			else {
				ERROR("Invalid option for auto_pad attribute");
			}

			rv.push_back(outdim);
		}

		return rv;
	}

	// Does output channels map one-to-one to input channels.
	// This is only true for pooling filters.
	virtual bool direct_channel_map(void) const
	{
		return false;
	}

	void print_header_info_comment(std::ostream& dst) const
	{
		INDT_1 << "/* " << op_name << std::endl;
		INDT_1 << " *" << std::endl;
		INDT_1 << " * auto_pad: " << auto_pad << std::endl;
		INDT_1 << " * dilations: ";
		for (int d : dilations)
			dst << d << " ";
		dst << std::endl;
		INDT_1 << " * group: " << group << std::endl;
		INDT_1 << " * kernel_shape: ";
		for (int k : kernel_shape)
			dst << k << " ";
		dst << std::endl;
		INDT_1 << " * pads: ";
		for (int p : pads)
			dst << p << " ";
		dst << std::endl;
		INDT_1 << " * strides: ";
		for (int s : strides)
			dst << s << " ";
		dst << std::endl;
		INDT_1 << " */" << std::endl;
	}

	/* Print the loops of the convolution.
	 * This version has checks in the innermost loop for checking when
	 * the kernel hits paddings.
	 * This (probably, unless compliers are getting *real* amazing) causes
	 * a lot of overhead. A.k.a. optmization opportunities.
	 *
	 * Three callbacks to pure virtual functions are used:
	 * - to initialize output cell
	 * - to calculate input cell / kernel cell (this is the calculation in the innermost loop)
	 * - to finalize the output cell
	 */
	virtual void print_output_cell_init(std::ostream& dst, const std::string& y_idx = "") const = 0;
	virtual void print_output_cell_calc(std::ostream& dst, const std::string& x_idx = "", const std::string& w_idx = "", const std::string& y_idx = "") const = 0;
	virtual void print_output_cell_finalize(std::ostream& dst, const std::string& y_idx = "") const = 0;

	/* Expressions needed to print the loops of a convolution in the interchanged order. */
	struct RowExpressions {
		std::string row_type;     // type of the accumulators
		bool separate_row;        // accumulate to a temporary, not directly to the output
		std::string init;         // initial value of the accumulator
		std::string weight_type;  // type to use for a weight
		std::string w_zero;       // expression to subtract from the weight, or ""
		std::string x_zero;       // expression to subtract from the input, or ""
		std::string product_cast; // cast needed for x before the multiplication, or ""
	};

	/* Print the convolution so that one weight at a time is multiplied with all the inputs that
	 * it needs to for one row of output. There is no reduction in the innermost
	 * loop, so C compilers can vectorize it also without -ffast-math. Out-of-input
	 * accesses are handled by the loop bounds.
	 * The order of additions to each output cell is that of print_loop_with_padding_checks(). */
	void print_interchanged_loops(std::ostream& dst, const RowExpressions& ex) const
	{
		const unsigned last = get_numDataDim() - 1;
		const int channels = get_X()->data_dim[1], maps = get_Y()->data_dim[1];
		const int gi = channels / group, go = maps / group;
		const int row_len = get_Y()->data_dim[2 + last];
		auto x_dim = [this](unsigned i) { return get_X()->data_dim[2 + i]; };
		auto y_dim = [this](unsigned i) { return get_Y()->data_dim[2 + i]; };
		auto reads_before = [this](unsigned i) { return pads[i] > 0; };
		auto reads_after = [&](unsigned i) {
			return -pads[i] + (y_dim(i) - 1) * strides[i] + (kernel_shape[i] - 1) * dilations[i] >= x_dim(i);
		};

		std::string x_idx = "[b][c]", y_idx = "[b][m]";
		std::string w_idx = group == 1 ? "[m][c]" : "[m][c-c0]";
		for (unsigned i = 0; i < last; i++) {
			std::string n = std::to_string(i);
			x_idx += "[ii" + n + "]";
			y_idx += "[o" + n + "]";
			w_idx += "[k" + n + "]";
		}

		/* Calculating an entire output channel for each weight has less overhead than doing it one
		 * row at a time. But this makes sense only if the channel stays in the L1 cache. */
		const size_t channel_bytes = get_Y()->data_num_elem() / maps / get_Y()->data_dim[0] * (size_t)get_Y()->data_elem_size();
		const bool row_at_a_time = ex.separate_row || channel_bytes > 16 * 1024;

		auto output_loops_begin = [&]() {
			for (unsigned i = 0; i < last; i++)
				INDT_2 << "for( int32_t o" << i << "=0; o" << i << "<" << y_dim(i) << "; o" << i << "++ ) {" << std::endl;
		};
		auto output_loops_end = [&]() {
			for (unsigned i = 0; i < last; i++)
				INDT_2 << "} /* o" << i << " */" << std::endl;
		};
		auto initialize_row = [&]() {
			INDT_3 << ex.row_type << "* O2C_RESTRICT row = " << (ex.separate_row ? "row_buffer" : "y" + y_idx) << ";" << std::endl;
			INDT_3 << "for( int32_t o=0; o<" << row_len << "; o++ )" << std::endl;
			INDT_4 << "row[o] = " << ex.init << ";" << std::endl;
		};
		auto input_index = [&](unsigned i) {
			INDT_4 << "const int32_t ii" << i << " = o" << i << " * " << strides[i] << " + k" << i << " * " << dilations[i] << " - " << pads[i] << ";" << std::endl;
			if (reads_before(i))
				INDT_4 << "if( ii" << i << " < 0 ) continue;" << std::endl;
			if (reads_after(i))
				INDT_4 << "if( ii" << i << " >= " << x_dim(i) << " ) continue;" << std::endl;
		};

		INDT_1 << "for( uint32_t b=0; b<" << get_X()->data_dim[0] << "; b++ ) {" << std::endl;
		INDT_1 << "for( uint32_t m=0; m<" << maps << "; m++ ) {" << std::endl;
		if (group != 1)
			INDT_2 << "const uint32_t c0 = m / " << go << " * " << gi << ";" << std::endl;
		output_loops_begin();
		initialize_row();
		if (!row_at_a_time)
			output_loops_end();

		if (group == 1)
			INDT_3 << "for( uint32_t c=0; c<" << channels << "; c++ ) {" << std::endl;
		else
			INDT_3 << "for( uint32_t c=c0; c<c0+" << gi << "; c++ ) {" << std::endl;
		for (unsigned i = 0; i < last; i++) {
			INDT_3 << "for( int32_t k" << i << "=0; k" << i << "<" << kernel_shape[i] << "; k" << i << "++ ) {" << std::endl;
			if (row_at_a_time)
				input_index(i);
		}
		const int st = strides[last];
		INDT_3 << "for( int32_t k=0; k<" << kernel_shape[last] << "; k++ ) {" << std::endl;
		INDT_4 << "const " << ex.weight_type << " v = w" << w_idx << "[k]" << (ex.w_zero == "" ? "" : " - " + ex.w_zero) << ";" << std::endl;
		INDT_4 << "const int32_t offs = k * " << dilations[last] << " - " << pads[last] << ";" << std::endl;
		std::string begin = "0", end = std::to_string(row_len);
		if (reads_before(last)) {
			INDT_4 << "const int32_t begin = offs < 0 ? (" << st - 1 << " - offs) / " << st << " : 0;" << std::endl;
			begin = "begin";
		}
		if (reads_after(last)) {
			INDT_4 << "const int32_t avail = " << x_dim(last) << " > offs ? (" << x_dim(last) + st - 1 << " - offs) / " << st << " : 0;" << std::endl;
			INDT_4 << "const int32_t end = avail < " << row_len << " ? avail : " << row_len << ";" << std::endl;
			end = "end";
		}
		if (!row_at_a_time) {
			output_loops_begin();
			for (unsigned i = 0; i < last; i++)
				input_index(i);
			INDT_4 << ex.row_type << "* O2C_RESTRICT row = y" << y_idx << ";" << std::endl;
		}
		std::string x = "xr[o" + (st == 1 ? "" : " * " + std::to_string(st)) + " + offs]";
		if (ex.x_zero != "")
			x = "(" + x + " - " + ex.x_zero + ")";
		INDT_4 << "const " << get_X()->data_type_str() << "* O2C_RESTRICT xr = x" << x_idx << ";" << std::endl;
		INDT_4 << "for( int32_t o=" << begin << "; o<" << end << "; o++ )" << std::endl;
		INDT_4 << "\trow[o] += " << ex.product_cast << x << " * v;" << std::endl;
		if (!row_at_a_time)
			output_loops_end();
		INDT_3 << "} /* k */" << std::endl;
		for (unsigned i = 0; i < last; i++)
			INDT_3 << "} /* k" << i << " */" << std::endl;
		INDT_3 << "} /* c */" << std::endl;
		if (ex.separate_row) {
			INDT_3 << "for( int32_t o=0; o<" << row_len << "; o++ ) {" << std::endl;
			print_output_cell_finalize(dst, y_idx + "[o]");
			INDT_3 << "}" << std::endl;
		}
		if (row_at_a_time)
			output_loops_end();
		INDT_1 << "} /* m */" << std::endl;
		INDT_1 << "} /* b */" << std::endl;
	}

	/* Number of weights per output channel processed in one go. */
	int packing_depth(void) const
	{
		int64_t depth = get_X()->data_dim[1] / group;
		for (int64_t k : kernel_shape)
			depth *= k;
		depth += depth % 2;
		return std::min<int64_t>(depth, kernel_max_depth);
	}
	/* Bytes of work memory needed for each output position calculated in parallel. */
	size_t scratch_per_lane(void) const
	{
		const size_t maps = get_Y()->data_dim[1] / group;
		const size_t maps_padded = (maps + kernel_rows - 1) / kernel_rows * kernel_rows;
		if (kernel == Winograd2 || kernel == Winograd4) {
			const size_t elements = kernel == Winograd2 ? 16 : 36;
			return sizeof(float) * elements * (1 + get_X()->data_dim[1] + maps_padded);
		}
		if (op_name == "QLinearConv")
			return sizeof(int32_t) * maps_padded + sizeof(int16_t) * packing_depth();
		return sizeof(float) * packing_depth();
	}

	/* Bytes of work memory that does not depend on the above: weights for the last output
	 * channels, if there is not enough of them to fill a panel. */
	size_t scratch_fixed(void) const
	{
		if (kernel != Packed || get_Y()->data_dim[1] / group % kernel_rows == 0)
			return 0;
		const size_t elem_size = op_name == "QLinearConv" ? sizeof(int8_t) : sizeof(float);
		return elem_size * kernel_rows * packing_depth();
	}

	/* Print the parameter struct for the kernels in kernels/fast_kernels.cc, and start of the
	 * loops over batches and groups. 1D convolutions are handled as 2D with height 1. */
	void print_kernel_call_begin(std::ostream& dst) const
	{
		const unsigned nd = get_numDataDim();
		auto pair = [nd](auto values, int first) {
			return (nd == 2 ? std::to_string(values[0]) : std::to_string(first)) + ", " + std::to_string(values[nd - 1]);
		};
		std::vector<int> x_dim(get_X()->data_dim.begin() + 2, get_X()->data_dim.end());
		std::vector<int> y_dim(get_Y()->data_dim.begin() + 2, get_Y()->data_dim.end());
		print_scratch_pointer(dst, scratch_per_lane(), scratch_fixed());
		INDT_1 << "static const o2c_conv a = {" << std::endl;
		INDT_2 << get_X()->data_dim[1] / group << ", " << pair(x_dim, 1) << ", " << get_Y()->data_dim[1] / group << ", " << pair(y_dim, 1) << "," << std::endl;
		INDT_2 << pair(kernel_shape, 1) << ", " << pair(strides, 1) << ", " << pair(pads, 0) << ", " << pair(dilations, 1) << "," << std::endl;
		INDT_2 << packing_depth() << ", O2C_SCRATCH_SIZE(" << scratch_per_lane() << ", " << scratch_fixed() << ")" << std::endl;
		INDT_1 << "};" << std::endl;
		INDT_1 << "for( uint32_t b=0; b<" << get_X()->data_dim[0] << "; b++ )" << std::endl;
		INDT_1 << "for( uint32_t g=0; g<" << group << "; g++ )" << std::endl;
	}

	/* Pointer to the start of the group g. Calculated from the start of the entire tensor, as the kernels
	 * access several channels: by the C standard, a pointer to one channel is valid only for that. */
	std::string group_pointer(const std::string& name, const std::string& type, const Tensor* t) const
	{
		const int channels = t->data_dim[1];
		const int channel_size = t->data_num_elem() / t->data_dim[0] / channels;
		return "(" + type + "*)" + name + " + (size_t)(b * " + std::to_string(channels) + " + g * " + std::to_string(channels / group) + ") * " + std::to_string(channel_size);
	}

	void print_loop_with_padding_checks(std::ostream& dst) const
	{
		unsigned n_data_dims = get_numDataDim();
		unsigned batch_size = get_X()->data_dim[0];
		unsigned channels = get_X()->data_dim[1];
		unsigned maps = get_Y()->data_dim[1];

		/* Create various indexing strings. This makes generating the loops much cleaner,
		 * and makes possible the code sharing in child classes. */
		std::string x_idx = "[b][c]";
		std::string in_kern_idxs = "[b][c]";
		std::string y_idx = "[b][m]";
		for (unsigned i = 0; i < n_data_dims; i++) {
			std::string i_str = std::to_string(i);
			x_idx += "[i" + i_str + "]";
			y_idx += "[o" + i_str + "]";
			in_kern_idxs += "[ii" + i_str + "]";
		}

		/* Create the loops over batches and channels.
		 * In case this SpatialFilter has a weights input (w), this first loop is over
		 * output channels (M). Othervise input channels==outputchannels, and it is named C
		 */
		INDT_1 << "for( uint32_t b=0; b<" << batch_size << "; b++ ) {" << std::endl;
		if (direct_channel_map())
			INDT_1 << "for( uint32_t m=0, c=0; m<" << maps << "; m++, c=m) {" << std::endl;
		else if (get_W() && group > 1) {
			INDT_1 << "uint32_t go = " << maps / group << "; // output group size, i.e. maps/group" << std::endl;
			INDT_1 << "uint32_t gi = " << channels / group << "; // inptput group size, i.e. channels/group" << std::endl;
			INDT_1 << "for( uint32_t g=0; g<" << group << "; g++) {" << std::endl;
			INDT_1 << "for( uint32_t m=go*g; m<go*(g+1); m++) {" << std::endl;
		}
		else
			INDT_1 << "for( uint32_t m=0; m<" << maps << "; m++) {" << std::endl;

		// loop over outputs and inputs
		for (unsigned i = 0; i < n_data_dims; i++) {
			std::string o_idx = "o" + std::to_string(i);
			std::string i_idx = "i" + std::to_string(i);
			INDT_2 << "for( int32_t " << o_idx << "=0, ";
			dst << i_idx << "=" << -pads[i] << "; ";
			dst << o_idx << "<" << get_Y()->data_dim[2 + i] << "; ";
			dst << o_idx << "++, " << i_idx << "+=" << strides[i] << ") {" << std::endl;
		}

		print_output_cell_init(dst, y_idx);

		if (direct_channel_map())
			;
		else if (get_W() && group > 1)
			INDT_3 << "for( int32_t c=gi*g; c<gi*(g+1); c++ ) {" << std::endl;
		else // same as above, just cleaner to read :)
			INDT_3 << "for( int32_t c=0; c<" << channels << "; c++ ) {" << std::endl;

		std::string w_idx = "[m][c]";
		if (group != 1)
			w_idx = "[m][c-(gi*g)]";
		for (unsigned i = 0; i < n_data_dims; i++) {
			std::string idx = "k" + std::to_string(i);
			INDT_3 << "for( uint32_t " << idx << "=0; ";
			dst << idx << "<" << kernel_shape[i] << "; ";
			dst << idx << "++ ) {" << std::endl;
			w_idx += "[" + idx + "]";
		}

		// check for out-of-input reading (i.e. read a pad)
		std::vector<std::string> conds;
		for (unsigned i = 0; i < n_data_dims; i++) {
			std::string i_str = std::to_string(i);
			INDT_4 << "int ii" << i_str << " = i" << i_str << "+k" << i_str << " * " << dilations[i] << ";" << std::endl;

			// We only emit checks if the `ii<n>` index can be out of bounds.
			// For this we calculate the min and max possible values of ii<n>
			// analogous to the generated loops.

			int min_ii = -pads[i];
			if (min_ii < 0)
				conds.push_back("ii" + i_str + " >= 0");

			int max_i = -pads[i] + (get_Y()->data_dim[2 + i] - 1) * strides[i];
			int max_k = kernel_shape[i] - 1;
			int max_ii = max_i + max_k * dilations[i];
			if (max_ii >= get_X()->data_dim[2 + i])
				conds.push_back("ii" + i_str + " < " + std::to_string(get_X()->data_dim[2 + i]));
		}

		if (conds.size() > 0) {
			INDT_4 << "if( ";
			for (unsigned i = 0; i < conds.size(); i++) {
				if (i > 0)
					dst << " && ";
				dst << conds[i];
			}
			dst << " ) {" << std::endl;
		}

		print_output_cell_calc(dst, in_kern_idxs, w_idx, y_idx);

		if (conds.size() > 0)
			INDT_4 << "} /* if valid */" << std::endl;

		// close kernel loop
		for (unsigned i = 0; i < n_data_dims; i++)
			INDT_3 << "} /* k */" << std::endl;

		// close input channels loop when it is separate from output channels
		if (direct_channel_map() == false)
			INDT_3 << "} /* c */" << std::endl;
		print_output_cell_finalize(dst, y_idx);

		// close output loop
		for (unsigned i = 0; i < n_data_dims; i++)
			INDT_2 << "} /* o */" << std::endl;

		// close loops over batches and output channels
		INDT_1 << "} /* m */" << std::endl;
		if (direct_channel_map() == false && group > 1)
			INDT_2 << "} /* g */" << std::endl;
		INDT_1 << "} /* b */" << std::endl;
	}
};
} // namespace toC
