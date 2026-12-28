/* This file is part of onnx2c.
 *
 * QLinearGlobalAveragePool
 *
 * An ONNX Runtime extension (domain com.microsoft): global average
 * pooling of 8-bit quantized data. The arithmetic follows that of ONNX Runtime.
 */
#pragma once
#include "node.h"

namespace toC {

class QLinearGlobalAveragePool : public Node {
	public:
	QLinearGlobalAveragePool()
	{
		op_name = "QLinearGlobalAveragePool";
	}

	void parseAttributes(onnx::NodeProto& node) override
	{
		for (const auto& a : node.attribute()) {
			if (a.name() == "channels_last") {
				if (parse_attribute_int(a) != 0)
					ERROR("Unimplemented: QLinearGlobalAveragePool with channels_last");
			}
			else
				ERROR("Unknown attribute " << a.name());
		}
	}

	// Zero points are optional, and default to 0
	bool has_zero_point(unsigned input_no) const
	{
		return get_number_of_inputs() > input_no && get_input_tensor(input_no)->name != "";
	}

	void name_scalar_input(unsigned input_no, std::string name)
	{
		name_input(input_no, name);
		if (get_input_tensor(input_no)->rank() > 1 || get_input_tensor(input_no)->data_num_elem() != 1)
			ERROR(name << " must be scalar");
	}

	void resolve(void) override
	{
		const Tensor* x = get_input_tensor(0);
		if (x->data_type != onnx::TensorProto_DataType_INT8 && x->data_type != onnx::TensorProto_DataType_UINT8)
			ERROR("QLinearGlobalAveragePool input must be 8-bit");
		if (x->rank() < 3)
			ERROR("QLinearGlobalAveragePool input must have at least 3 dimensions");

		name_input(0, "x");
		name_scalar_input(1, "x_scale");
		if (has_zero_point(2))
			name_scalar_input(2, "x_zero_point");
		name_scalar_input(3, "y_scale");
		if (has_zero_point(4))
			name_scalar_input(4, "y_zero_point");

		Tensor* y = new Tensor;
		y->data_dim = x->data_dim;
		for (unsigned i = 2; i < x->rank(); i++)
			y->data_dim[i] = 1;
		y->data_type = x->data_type;
		register_output(y, "y");
	}

	void print(std::ostream& dst) const override
	{
		const Tensor* x = get_input_tensor(0);
		const Tensor* y = get_output_tensor(0);
		const int num = x->data_num_elem() / x->data_dim[0] / x->data_dim[1];
		auto [lower, upper] = y->get_type_bounds();

		INDT_1 << "/* " << op_name << " */" << std::endl;
		INDT_1 << "const int32_t x_zero = " << (has_zero_point(2) ? "x_zero_point[0]" : "0") << ";" << std::endl;
		INDT_1 << "const int32_t y_zero = " << (has_zero_point(4) ? "y_zero_point[0]" : "0") << ";" << std::endl;
		INDT_1 << "const float scale = x_scale[0] / (y_scale[0] * " << num << ".0f);" << std::endl;
		INDT_1 << "for( uint32_t b=0; b<" << x->data_dim[0] << "; b++ )" << std::endl;
		INDT_1 << "for( uint32_t c=0; c<" << x->data_dim[1] << "; c++ ) {" << std::endl;
		INDT_2 << "int32_t sum = 0;" << std::endl;
		std::string x_idx = "x[b][c]", y_idx = "y[b][c]";
		for (unsigned i = 2; i < x->rank(); i++) {
			std::string lv = "d" + std::to_string(i - 2);
			INDT_2 << "for( uint32_t " << lv << "=0; " << lv << "<" << x->data_dim[i] << "; " << lv << "++ )" << std::endl;
			x_idx += "[" + lv + "]";
			y_idx += "[0]";
		}
		INDT_3 << "sum += " << x_idx << ";" << std::endl;
		INDT_2 << "float scaled = nearbyintf((float)(sum - " << num << " * x_zero) * scale) + (float)y_zero;" << std::endl;
		INDT_2 << y_idx << " = (" << y->data_type_str() << ") MIN(MAX(scaled, " << lower << "), " << upper << ");" << std::endl;
		INDT_1 << "}" << std::endl;
	}
};
} // namespace toC
