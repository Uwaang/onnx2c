/* This file is part of onnx2c.
 *
 * Tile node.
 */
namespace toC {

class Tile : public Node {
	public:
	Tile()
	{
		op_name = "Tile";
	}

	std::vector<int64_t> repetitions;

	virtual void resolve(void) override
	{
		const Tensor* input = get_input_tensor(0);
		const Tensor* reps = get_input_tensor(1);
		name_input(0, "input");
		name_input(1, "repetitions");

		if (!reps->isConst)
			ERROR("Tile currently requires constant repetitions");

		repetitions.clear();
		for (int i = 0; i < reps->data_num_elem(); i++)
			repetitions.push_back(reps->get_data_element(i));

		unsigned output_rank = std::max((unsigned)repetitions.size(), input->rank());
		unsigned input_pad = output_rank - input->rank();
		while (repetitions.size() < output_rank)
			repetitions.insert(repetitions.begin(), 1);

		Tensor* t = new Tensor;
		t->data_type = input->data_type;
		for (unsigned i = 0; i < output_rank; i++) {
			int input_dim = i < input_pad ? 1 : input->data_dim[i - input_pad];
			t->data_dim.push_back(input_dim * repetitions[i]);
		}
		register_output(t, "output");
	}

	virtual void print(std::ostream& dst) const override
	{
		const Tensor* input = get_input_tensor(0);
		const Tensor* output = get_output_tensor(0);
		unsigned input_pad = output->rank() - input->rank();

		INDT_1 << "/* Tile */" << std::endl;

		std::string out_idx = "output";
		for (unsigned i = 0; i < output->rank(); i++) {
			std::string lv = "o" + std::to_string(i);
			INDT_1 << "for (unsigned " << lv << "=0; ";
			dst << lv << "<" << output->data_dim[i] << "; ";
			dst << lv << "++)" << std::endl;
			out_idx += "[" + lv + "]";
		}

		std::string in_idx = "input";
		for (unsigned i = 0; i < output->rank(); i++) {
			if (i < input_pad)
				continue;
			unsigned input_i = i - input_pad;
			std::string lv = "o" + std::to_string(i);
			if (input->data_dim[input_i] == 1)
				in_idx += "[0]";
			else
				in_idx += "[" + lv + " % " + std::to_string(input->data_dim[input_i]) + "]";
		}

		INDT_1 << out_idx << " = " << in_idx << ";" << std::endl;
	}
};
} // namespace toC
