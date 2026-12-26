/* This file is part of onnx2c.
 *
 * AbstractMatMul implementation
 */

#include "abstractmatmul.h"
#include "options.h"

namespace toC {

std::vector<int> AbstractMatMul::resolve_shape() const
{
	Tensor* a = get_a();
	Tensor* b = get_b();

	assert(a->rank() >= 1);
	assert(b->rank() >= 1);

	std::vector<int> y_dim;

	if (a->rank() > 2 || b->rank() > 2) {
		for (unsigned i = 2; i < a->rank() && i < b->rank(); i++) {
			if (a->data_dim[a->rank() - i - 1] != b->data_dim[b->rank() - i - 1] &&
			    a->data_dim[a->rank() - i - 1] != 1 &&
			    b->data_dim[b->rank() - i - 1] != 1) {
				ERROR("Invalid broadcast dimensions for MatMul");
			}
		}

		int k_dim_a = a->data_dim[a->rank() - 1];
		int k_dim_b = b->rank() > 1 ? b->data_dim[b->rank() - 2] : b->data_dim[0];
		if (k_dim_a != k_dim_b) {
			ERROR("Reduction dimension mismatch in MatMul");
		}

		if (a->data_dim.size() > b->data_dim.size()) {
			y_dim.insert(y_dim.end(), a->data_dim.begin(), a->data_dim.end() - 2);
		}
		else {
			y_dim.insert(y_dim.end(), b->data_dim.begin(), b->data_dim.end() - 2);
		}
	}

	if (a->rank() > 1) {
		y_dim.push_back(a->data_dim[a->rank() - 2]);
	}

	if (b->rank() > 1) {
		y_dim.push_back(b->data_dim[b->rank() - 1]);
	}

	return y_dim;
}

void AbstractMatMul::print(std::ostream& dst) const
{
	INDT_1 << "/* " << op_name << " (AbstractMatMul) */" << std::endl;

	Tensor* a = get_a();
	Tensor* b = get_b();
	Tensor* y = get_output_tensor(0);

	// Number of dimensions to broadcast over
	int broadcast_dims = y->rank();
	if (a->rank() > 1) {
		broadcast_dims--;
	}
	if (b->rank() > 1) {
		broadcast_dims--;
	}

	for (int i = 0; i < broadcast_dims; i++) {
		std::string lv = "i" + std::to_string(i);
		INDT_1 << "for (unsigned " << lv << "=0; " << lv << "<" << y->data_dim[i] << "; " << lv << "++)" << std::endl;
	}

	std::string a_idx = "A";
	if (a->rank() == 1) {
		a_idx += "[k]";
	}
	else {
		for (int i = 0; i < (int)a->rank() - 2; i++) {
			if (a->data_dim[i] == 1) {
				a_idx += "[0]";
			}
			else {
				a_idx += "[i" + std::to_string(broadcast_dims - ((int)a->rank() - 2) + i) + "]";
			}
		}
		a_idx += "[i][k]";
	}

	std::string b_idx = "B";
	if (b->rank() == 1) {
		b_idx += "[k]";
	}
	else {
		for (int i = 0; i < (int)b->rank() - 2; i++) {
			if (b->data_dim[i] == 1) {
				b_idx += "[0]";
			}
			else {
				b_idx += "[i" + std::to_string(broadcast_dims - ((int)b->rank() - 2) + i) + "]";
			}
		}
		b_idx += "[k][j]";
	}

	std::string y_idx;
	if (y->is_scalar()) {
		y_idx = "*Y";
	}
	else {
		y_idx = "Y";

		for (int i = 0; i < broadcast_dims; i++) {
			y_idx += "[i" + std::to_string(i) + "]";
		}

		if (a->rank() > 1) {
			y_idx += "[i]";
		}

		if (b->rank() > 1) {
			y_idx += "[j]";
		}
	}

	int i_dim = (a->rank() > 1) ? a->data_dim[a->rank() - 2] : 1;
	int j_dim = (b->rank() > 1) ? b->data_dim[b->rank() - 1] : 1;
	int k_dim = a->data_dim[a->rank() - 1];

	if (interchange) {
		// drop the last index, which is always there
		std::string y_row = y_idx.substr(0, y_idx.rfind("["));
		print_interchanged(dst, a_idx, b_idx, y_row, i_dim, j_dim, k_dim);
		return;
	}

	INDT_1 << "{" << std::endl;

	INDT_2 << "for (unsigned i = 0; i < " << i_dim << "; i++)" << std::endl;
	INDT_2 << "for (unsigned j = 0; j < " << j_dim << "; j++)" << std::endl;
	INDT_2 << "{" << std::endl;

	print_initialize(dst, y_idx);

	INDT_3 << "for (unsigned k = 0; k < " << k_dim << "; k++)" << std::endl;
	INDT_3 << "{" << std::endl;
	print_multiply_accumulate(dst, y_idx, a_idx, b_idx);
	INDT_3 << "}" << std::endl;

	print_finalize(dst, y_idx);

	INDT_2 << "}" << std::endl;
	INDT_1 << "}" << std::endl;
}

bool AbstractMatMul::use_float_kernel() const
{
	return interchange && op_name == "MatMul" && get_a()->rank() > 1 && get_a()->data_type == onnx::TensorProto_DataType_FLOAT;
}

void AbstractMatMul::add_kernel_requirements(KernelRequirements& req) const
{
	if (use_float_kernel()) {
		req.matmul = true;
		req.require_scratch(matmul_scratch_per_lane, matmul_scratch_fixed);
	}
	req.restrict_pointers |= interchange;
}

/* Step through the columns of B in the innermost loop. In contrast to the textbook order, this is
 * sequential in memory, and is not a reduction, which C compilers can vectorize only with
 * -ffast-math. The order of additions to each output remains the same. */
void AbstractMatMul::print_interchanged(std::ostream& dst, const std::string& a_idx, const std::string& b_idx, const std::string& y_row, int i_dim, int j_dim, int k_dim) const
{
	INDT_1 << "{" << std::endl;
	if (use_float_kernel()) {
		std::string a = a_idx.substr(0, a_idx.rfind("[i]"));
		std::string b = b_idx.substr(0, b_idx.rfind("[k]"));
		std::string y = y_row.substr(0, y_row.rfind("[i]"));
		print_scratch_pointer(dst, matmul_scratch_per_lane, matmul_scratch_fixed);
		INDT_2 << "o2c_matmul((const float*)" << a << ", " << k_dim << ", 1, (const float*)" << b << ", (float*)" << y << ", "
		       << i_dim << ", " << k_dim << ", " << j_dim << ", o2c_scratch);" << std::endl;
		INDT_1 << "}" << std::endl;
		return;
	}

	const bool separate = separate_accumulator();
	if (separate) // Not in the stack, which can be small. Unless user asks for no globals.
		INDT_2 << (options.no_globals ? "" : "static ") << accumulator_type() << " row_buffer[" << j_dim << "];" << std::endl;
	INDT_2 << "for (unsigned i = 0; i < " << i_dim << "; i++)" << std::endl;
	INDT_2 << "{" << std::endl;
	INDT_3 << accumulator_type() << "* O2C_RESTRICT row = " << (separate ? "row_buffer" : y_row) << ";" << std::endl;
	INDT_3 << "for (unsigned j = 0; j < " << j_dim << "; j++)" << std::endl;
	INDT_4 << "row[j] = 0;" << std::endl;
	INDT_3 << "for (unsigned k = 0; k < " << k_dim << "; k++)" << std::endl;
	INDT_3 << "{" << std::endl;
	INDT_4 << "const " << accumulator_type() << " a = " << a_operand(a_idx) << ";" << std::endl;
	INDT_4 << "const " << get_b()->data_type_str() << "* O2C_RESTRICT b = " << b_idx.substr(0, b_idx.rfind("[j]")) << ";" << std::endl;
	INDT_4 << "for (unsigned j = 0; j < " << j_dim << "; j++)" << std::endl;
	INDT_4 << "\trow[j] += a * " << b_operand("b[j]") << ";" << std::endl;
	INDT_3 << "}" << std::endl;
	if (separate) {
		INDT_3 << "for (unsigned j = 0; j < " << j_dim << "; j++)" << std::endl;
		INDT_3 << "{" << std::endl;
		INDT_4 << "const int32_t x = row[j];" << std::endl;
		print_finalize(dst, y_row + "[j]");
		INDT_3 << "}" << std::endl;
	}
	INDT_2 << "}" << std::endl;
	INDT_1 << "}" << std::endl;
}

} // namespace toC
