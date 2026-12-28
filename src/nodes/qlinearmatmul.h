/* This file is part of onnx2c.
 *
 * QLinearMatMul
 *
 */

#include "abstractmatmul.h"

namespace toC {
class QLinearMatMul : public AbstractMatMul {
	public:
	QLinearMatMul()
	{
		op_name = "QLinearMatMul";
	}

	Tensor* get_a() const override { return get_input_tensor(0); }
	Tensor* get_b() const override { return get_input_tensor(3); }

	void print_initialize(std::ostream& dst, const std::string& y_idx) const override
	{
		INDT_3 << "int32_t x = 0;" << std::endl;
	}

	void print_multiply_accumulate(std::ostream& dst,
	                               const std::string& y_idx,
	                               const std::string& a_idx,
	                               const std::string& b_idx) const override
	{

		INDT_4 << "x += ((int32_t)" << a_idx << " - (int32_t) a_zero_point[0]) * "
		       << b_operand(b_idx) << ";" << std::endl;
	}

	std::string accumulator_type() const override { return "int32_t"; }
	bool separate_accumulator() const override { return true; }
	std::string a_operand(const std::string& a) const override { return "((int32_t)" + a + " - (int32_t) a_zero_point[0])"; }
	std::string b_operand(const std::string& b) const override { return "((int32_t)" + b + " - (int32_t) b_zero_point" + per_column_idx(5) + ")"; }

	void print_finalize(std::ostream& dst, const std::string& y_idx) const override
	{
		std::string float_dtype = get_input_tensor(1)->data_type_str();
		INDT_3 << float_dtype << " scale = (" << float_dtype << ") (a_scale[0] * b_scale" << per_column_idx(4) << ") / y_scale[0];" << std::endl;
		// Single precision here gives the same rounding as QLinearConv and ONNX Runtime
		std::string product_type = get_input_tensor(1)->data_type == onnx::TensorProto_DataType_FLOAT ? "float" : "double";
		INDT_3 << "double scaled = (" << product_type << ")x * (" << product_type << ")scale;" << std::endl;
		auto [lower, upper] = get_output_tensor(0)->get_type_bounds();
		INDT_3 << "scaled = nearbyint(scaled) + (double) y_zero_point[0];" << std::endl;
		INDT_3 << y_idx << " = (" << get_output_tensor(0)->data_type_str() << ") MIN(MAX(scaled, " << lower << "), " << upper << ");" << std::endl;
	}

	void name_scalar_input(unsigned input_no, std::string name)
	{
		name_input(input_no, name);
		if (!(get_input_tensor(input_no)->data_dim.size() == 0 ||
		      (get_input_tensor(input_no)->data_dim.size() == 1 && get_input_tensor(input_no)->data_dim[0] == 1))) {
			ERROR(name << " must be scalar");
		}
	}

	// B can be quantized per column: with a scale (and zero point) of shape [N] or [1,..,1,N].
	void name_per_column_input(unsigned input_no, std::string name)
	{
		const Tensor* t = get_input_tensor(input_no);
		if (t->data_num_elem() == 1) {
			name_scalar_input(input_no, name);
			return;
		}
		if (get_b()->rank() < 2 || t->data_dim.back() != get_b()->data_dim.back() || t->data_num_elem() != t->data_dim.back())
			ERROR(name << " must be scalar, or have one element for each column of B");
		name_input(input_no, name);
	}

	// Index to a scalar or per column input. Column number is the variable 'j'
	std::string per_column_idx(unsigned input_no) const
	{
		const Tensor* t = get_input_tensor(input_no);
		if (t->data_num_elem() == 1)
			return "[0]";
		std::string idx;
		for (unsigned i = 1; i < t->rank(); i++)
			idx += "[0]";
		return idx + "[j]";
	}

	void resolve(void) override
	{
		// TODO: Support quantizing A per row.

		name_input(0, "A");
		name_scalar_input(1, "a_scale");
		name_scalar_input(2, "a_zero_point");

		name_input(3, "B");
		name_per_column_input(4, "b_scale");
		name_per_column_input(5, "b_zero_point");

		name_input(6, "y_scale");
		name_scalar_input(7, "y_zero_point");

		Tensor* y_zero_point = get_input_tensor(7);

		Tensor* y = new Tensor;
		y->data_dim = resolve_shape();
		y->data_type = y_zero_point->data_type;
		register_output(y, "Y");
	}
};
} // namespace toC