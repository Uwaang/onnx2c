/* This file is part of onnx2c.
 *
 * TopK node.
 */
namespace toC {

class TopK : public Node {
	public:
	TopK()
	{
		op_name = "TopK";
		axis = -1;
		largest = 1;
		sorted = 1;
		k_value = 0;
	}

	int64_t axis;
	int64_t largest;
	int64_t sorted;
	int64_t k_value;

	virtual void parseAttributes(onnx::NodeProto& node) override
	{
		for (const auto& a : node.attribute()) {
			LOG(TRACE) << "Parsing attribute " << a.name() << std::endl;
			if (a.name() == "axis")
				axis = parse_attribute_int(a);
			else if (a.name() == "largest")
				largest = parse_attribute_int(a);
			else if (a.name() == "sorted")
				sorted = parse_attribute_int(a);
			else
				ERROR("Unknown attribute for TopK: " + a.name());
		}
	}

	virtual void resolve(void) override
	{
		const Tensor* input = get_input_tensor(0);
		const Tensor* k_tensor = get_input_tensor(1);
		name_input(0, "input");
		name_input(1, "K");

		if (!k_tensor->isConst)
			ERROR("TopK currently requires constant K");
		k_value = k_tensor->get_data_element(0);

		int64_t real_axis = axis < 0 ? input->rank() + axis : axis;
		if (real_axis < 0 || real_axis >= (int64_t)input->rank())
			ERROR("TopK axis out of range");

		Tensor* values = new Tensor;
		values->data_type = input->data_type;
		values->data_dim = input->data_dim;
		values->data_dim[real_axis] = k_value;
		register_output(values, "Values");

		Tensor* indices = new Tensor;
		indices->data_type = onnx::TensorProto_DataType_INT64;
		indices->data_dim = input->data_dim;
		indices->data_dim[real_axis] = k_value;
		register_output(indices, "Indices");
	}

	virtual void print(std::ostream& dst) const override
	{
		const Tensor* input = get_input_tensor(0);
		int64_t real_axis = axis < 0 ? input->rank() + axis : axis;

		int64_t outer = 1;
		for (int i = 0; i < real_axis; i++)
			outer *= input->data_dim[i];
		int64_t axis_len = input->data_dim[real_axis];
		int64_t inner = 1;
		for (unsigned i = real_axis + 1; i < input->rank(); i++)
			inner *= input->data_dim[i];

		std::string type = input->data_type_str();
		std::pair<std::string, std::string> bounds = input->get_type_bounds();
		std::string init_value = largest ? bounds.first : bounds.second;

		INDT_1 << "/* TopK */" << std::endl;
		INDT_1 << type << " *input_ptr = (" << type << "*)input;" << std::endl;
		INDT_1 << type << " *values_ptr = (" << type << "*)Values;" << std::endl;
		INDT_1 << "int64_t *indices_ptr = (int64_t*)Indices;" << std::endl;
		INDT_1 << "for (int64_t outer_i = 0; outer_i < " << outer << "; ++outer_i) {" << std::endl;
		INDT_2 << "for (int64_t inner_i = 0; inner_i < " << inner << "; ++inner_i) {" << std::endl;
		INDT_3 << type << " best_values[" << k_value << "];" << std::endl;
		INDT_3 << "int64_t best_indices[" << k_value << "];" << std::endl;
		INDT_3 << "for (int64_t k_i = 0; k_i < " << k_value << "; ++k_i) {" << std::endl;
		INDT_4 << "best_values[k_i] = " << init_value << ";" << std::endl;
		INDT_4 << "best_indices[k_i] = 0;" << std::endl;
		INDT_3 << "}" << std::endl;
		INDT_3 << "for (int64_t axis_i = 0; axis_i < " << axis_len << "; ++axis_i) {" << std::endl;
		INDT_4 << "int64_t input_offset = (outer_i * " << axis_len << " + axis_i) * " << inner << " + inner_i;" << std::endl;
		INDT_4 << type << " candidate = input_ptr[input_offset];" << std::endl;
		INDT_4 << "for (int64_t k_i = 0; k_i < " << k_value << "; ++k_i) {" << std::endl;
		if (largest) {
			INDT_5 << "if (candidate > best_values[k_i]) {" << std::endl;
		}
		else {
			INDT_5 << "if (candidate < best_values[k_i]) {" << std::endl;
		}
		INDT(6) << "for (int64_t shift_i = " << k_value << " - 1; shift_i > k_i; --shift_i) {" << std::endl;
		INDT(7) << "best_values[shift_i] = best_values[shift_i - 1];" << std::endl;
		INDT(7) << "best_indices[shift_i] = best_indices[shift_i - 1];" << std::endl;
		INDT(6) << "}" << std::endl;
		INDT(6) << "best_values[k_i] = candidate;" << std::endl;
		INDT(6) << "best_indices[k_i] = axis_i;" << std::endl;
		INDT(6) << "break;" << std::endl;
		INDT_5 << "}" << std::endl;
		INDT_4 << "}" << std::endl;
		INDT_3 << "}" << std::endl;
		INDT_3 << "for (int64_t k_i = 0; k_i < " << k_value << "; ++k_i) {" << std::endl;
		INDT_4 << "int64_t output_offset = (outer_i * " << k_value << " + k_i) * " << inner << " + inner_i;" << std::endl;
		INDT_4 << "values_ptr[output_offset] = best_values[k_i];" << std::endl;
		INDT_4 << "indices_ptr[output_offset] = best_indices[k_i];" << std::endl;
		INDT_3 << "}" << std::endl;
		INDT_2 << "}" << std::endl;
		INDT_1 << "}" << std::endl;
	}
};
} // namespace toC
