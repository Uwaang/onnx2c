/* This file is part of onnx2c.
 *
 * Shared C support code used by the optimized Conv and MatMul kernels.
 * The support code is printed once into the generated file, and only the
 * parts that the network needs.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <iostream>

namespace toC {

/* Number of output channels (or rows) computed at once. The constant weights are
 * stored in panels of this many channels. It is a property of the generated data, so unlike
 * the vector length it can not be selected when compiling the generated C. */
constexpr int kernel_rows = 4;

/* Upper limit for the number of weights per output channel handled in one go. This
 * bounds the size of the packing buffer. Must be even for the integer kernel. */
constexpr int kernel_max_depth = 256;

/* Work memory of o2c_matmul() */
constexpr size_t matmul_scratch_per_lane = sizeof(float) * kernel_max_depth;
constexpr size_t matmul_scratch_fixed = sizeof(float) * kernel_max_depth * kernel_rows;

struct KernelRequirements {
	bool conv_float = false;
	bool conv_quantized = false;
	bool conv_winograd2 = false;
	bool conv_winograd4 = false;
	bool matmul = false;
	bool restrict_pointers = false;

	/* Work memory: bytes for each spatial output position computed in parallel, and bytes
	 * independent of that. The number of parallel positions is known only
	 * by the C compiler. */
	size_t scratch_per_lane = 0;
	size_t scratch_fixed = 0;

	bool any_kernel(void) const { return conv_float || conv_quantized || conv_winograd2 || conv_winograd4 || matmul; }
	void require_scratch(size_t per_lane, size_t fixed)
	{
		scratch_per_lane = std::max(scratch_per_lane, per_lane);
		scratch_fixed = std::max(scratch_fixed, fixed);
	}
};

void print_kernel_support_code(std::ostream& dst, const KernelRequirements& req);

/* Print a declaration of `char* scratch` at the start of a node's function. */
void print_scratch_pointer(std::ostream& dst, size_t per_lane, size_t fixed);

} // namespace toC
