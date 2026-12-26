/* This file is part of onnx2c.
 *
 * QLinearConv
 * Quantized Convolution
 */

#pragma once
#include "spatialfilter.h"

namespace toC {
class QLinearConv : public SpatialFilter {
	public:
	QLinearConv()
	{
		op_name = "QLinearConv";
	}

	const Tensor* get_X(void) const { return get_input_tensor(0); }
	const Tensor* get_W(void) const { return get_input_tensor(3); }

	void print_output_cell_init(std::ostream& dst, const std::string& y_idx) const override
	{
		INDT_3 << "int32_t a = ";
		if (get_number_of_inputs() < 9) {
			dst << "0";
		}
		else {
			dst << "bias[m]";
		}
		dst << ";" << std::endl;
	}

	void print_output_cell_calc(std::ostream& dst,
	                            const std::string& x_idx,
	                            const std::string& w_idx,
	                            const std::string& y_idx) const override
	{
		INDT_4 << "a += ((int32_t)x" << x_idx << " - x_zero_point[0]) * ((int32_t)w" << w_idx << " - w_zero_point" << per_channel_idx(5) << ");" << std::endl;
	}

	void print_output_cell_finalize(std::ostream& dst, const std::string& y_idx) const override
	{
		print_requantize(dst, "a", "y" + y_idx, "w_scale" + per_channel_idx(4), get_input_tensor(1), get_output_tensor(0));
	}

	void print(std::ostream& dst) const override
	{
		print_header_info_comment(dst);
		print_loop_with_padding_checks(dst);
	}

	// Weights may be quantized per output channel.
	std::string per_channel_idx(unsigned input_no) const
	{
		return get_input_tensor(input_no)->data_num_elem() > 1 ? "[m]" : "[0]";
	}

	void name_scalar_or_per_channel_input(unsigned input_no, std::string name)
	{
		const Tensor* t = get_input_tensor(input_no);
		if (t->rank() == 1 && t->data_dim[0] == get_W()->data_dim[0])
			name_input(input_no, name);
		else
			name_scalar_input(input_no, name);
	}

	/* Convert an int32 accumulator to the quantized output type, as specified for
	 * QuantizeLinear: round half to even, add zero point, then saturate. */
	static void print_requantize(std::ostream& dst, const std::string& acc, const std::string& y, const std::string& w_scale, const Tensor* scale, const Tensor* output)
	{
		std::string type = scale->data_type_str();
		std::string round = scale->data_type == onnx::TensorProto_DataType_DOUBLE ? "nearbyint" : "nearbyintf";
		auto [lower, upper] = output->get_type_bounds();
		INDT_3 << type << " scaled = (" << type << ")" << acc << " * (x_scale[0] * " << w_scale << " / y_scale[0]);" << std::endl;
		INDT_3 << "scaled = " << round << "(scaled) + (" << type << ")y_zero_point[0];" << std::endl;
		INDT_3 << y << " = (" << output->data_type_str() << ") MIN(MAX(scaled, " << lower << "), " << upper << ");" << std::endl;
	}

	void name_scalar_input(unsigned input_no, std::string name)
	{
		name_input(input_no, name);
		if (!(get_input_tensor(input_no)->data_dim.size() == 0 ||
		      (get_input_tensor(input_no)->data_dim.size() == 1 && get_input_tensor(input_no)->data_dim[0] == 1))) {
			ERROR(name << " must be scalar");
		}
	}

	void resolve() override
	{
		name_input(0, "x");
		name_scalar_input(1, "x_scale");
		name_scalar_input(2, "x_zero_point");

		name_input(3, "w");
		name_scalar_or_per_channel_input(4, "w_scale");
		name_scalar_or_per_channel_input(5, "w_zero_point");

		name_scalar_input(6, "y_scale");
		name_scalar_input(7, "y_zero_point");

		if (get_number_of_inputs() == 9) {
			name_input(8, "bias");
		}

		resolve_strides();
		resolve_dilations();
		resolve_pads();
		resolve_kernel_shape();

		Tensor* rv = new Tensor;
		rv->data_dim = resolve_output_size();
		rv->data_type = get_input_tensor(7)->data_type;
		register_output(rv, "y");
	}
};
} // namespace toC
