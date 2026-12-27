/* This file is part of onnx2c.
 *
 * Conv
 * Calculates an "industry standard" convolution filter.
 */

#include "spatialfilter.h"
namespace toC {

class Conv : public SpatialFilter {
	public:
	Conv()
	{
		op_name = "Conv";
	}

	virtual void print_output_cell_init(std::ostream& dst, const std::string& y_idx) const override
	{
		INDT_3 << "y" << y_idx << " = ";
		if (get_number_of_inputs() < 3) // bias is the 3rd input, optional
			dst << "0;" << std::endl;
		else
			dst << "bias[m];" << std::endl;
	};
	virtual void print_output_cell_calc(
	    std::ostream& dst,
	    const std::string& x_idx,
	    const std::string& w_idx,
	    const std::string& y_idx) const override
	{
		INDT_4 << "y" << y_idx << " += x" << x_idx << " * w" << w_idx << ";" << std::endl;
	}
	virtual void print_output_cell_finalize(std::ostream& dst, const std::string& y_idx) const override
	{
	}
	virtual void print(std::ostream& dst) const override
	{
		print_header_info_comment(dst);
		if (kernel == Reference) {
			print_loop_with_padding_checks(dst);
			return;
		}
		const bool has_bias = get_number_of_inputs() == 3;
		if (kernel == Interchange) {
			std::string type = get_X()->data_type_str();
			print_interchanged_loops(dst, {type, false, has_bias ? "bias[m]" : "0", type, "", "", ""});
			return;
		}
		std::string function = kernel == Winograd2 ? "o2c_wino2_conv2d" : kernel == Winograd4 ? "o2c_wino4_conv2d"
		                                                                                      : "o2c_conv2d";
		print_kernel_call_begin(dst);
		INDT_2 << function << "(&a, " << group_pointer("x", "const float", get_X()) << ", w + g * " << get_W()->data_num_elem() / group << ", ";
		if (has_bias)
			dst << "bias + g * " << get_Y()->data_dim[1] / group;
		else
			dst << "NULL";
		dst << ", " << group_pointer("y", "float", get_Y()) << ", o2c_scratch);" << std::endl;
	}

	virtual void add_kernel_requirements(KernelRequirements& req) const override
	{
		req.restrict_pointers |= kernel == Interchange;
		req.conv_float |= kernel == Packed;
		req.conv_winograd2 |= kernel == Winograd2;
		req.conv_winograd4 |= kernel == Winograd4;
		if (kernel == Packed || kernel == Winograd2 || kernel == Winograd4)
			req.require_scratch(scratch_per_lane(), scratch_fixed());
	}

	virtual void resolve(void) override
	{
		name_input(0, "x");
		name_input(1, "w");
		if (get_number_of_inputs() == 3) {
			name_input(2, "bias");
		}

		resolve_strides();
		resolve_dilations();
		resolve_pads();
		resolve_kernel_shape();

		Tensor* rv = new Tensor;
		rv->data_dim = resolve_output_size();
		rv->data_type = get_X()->data_type;
		register_output(rv, "y");
	}
};
} // namespace toC
