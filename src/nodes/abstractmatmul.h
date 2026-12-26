/* This file is part of onnx2c.
 *
 * AbstractMatMul
 */

#pragma once

#include "node.h"

namespace toC {

class AbstractMatMul : public Node {
	public:
	using Node::Node;

	// Set by the Graph::select_matmul_kernels() pass
	bool interchange = false;

	virtual void print(std::ostream& dst) const override;
	virtual void add_kernel_requirements(KernelRequirements& req) const override;

	virtual void print_initialize(std::ostream& dst, const std::string& y_idx) const
	{
		INDT_3 << y_idx << " = 0;" << std::endl;
	}

	virtual void print_finalize(std::ostream& dst, const std::string& y_idx) const
	{
	}

	virtual void print_multiply_accumulate(std::ostream& dst,
	                                       const std::string& y_idx,
	                                       const std::string& a_idx,
	                                       const std::string& b_idx) const = 0;

	/* Variants of the above for print_interchanged().
	 * Type of the accumulators, and are they separate from the output tensor. */
	virtual std::string accumulator_type() const { return get_output_tensor(0)->data_type_str(); }
	virtual bool separate_accumulator() const { return false; }
	/* The operands of the multiplication */
	virtual std::string a_operand(const std::string& a) const { return a; }
	virtual std::string b_operand(const std::string& b) const { return b; }

	virtual Tensor* get_a() const { return get_input_tensor(0); }
	virtual Tensor* get_b() const { return get_input_tensor(1); }

	std::vector<int> resolve_shape() const;

	private:
	bool use_float_kernel() const;
	void print_interchanged(std::ostream& dst, const std::string& a_idx, const std::string& b_idx, const std::string& y_row, int i_dim, int j_dim, int k_dim) const;
};

} // namespace toC
