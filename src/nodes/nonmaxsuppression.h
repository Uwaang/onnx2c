/* This file is part of onnx2c.
 *
 * NonMaxSuppression node.
 * Partial implementation geared towards static-shape end-to-end graphs.
 */
namespace toC {

class NonMaxSuppression : public Node {
	public:
	NonMaxSuppression()
	{
		op_name = "NonMaxSuppression";
		center_point_box = 0;
		max_output_boxes_per_class = 100;
	}

	int64_t center_point_box;
	int64_t max_output_boxes_per_class;

	virtual void parseAttributes(onnx::NodeProto& node) override
	{
		for (const auto& a : node.attribute()) {
			LOG(TRACE) << "Parsing attribute " << a.name() << std::endl;
			if (a.name() == "center_point_box")
				center_point_box = parse_attribute_int(a);
			else
				ERROR("Unknown attribute for NonMaxSuppression: " + a.name());
		}
	}

	virtual void resolve(void) override
	{
		const Tensor* boxes = get_input_tensor(0);
		const Tensor* scores = get_input_tensor(1);
		name_input(0, "boxes");
		name_input(1, "scores");

		if (boxes->rank() != 3 || scores->rank() != 3)
			ERROR("NonMaxSuppression expects rank-3 boxes and scores tensors");
		if (boxes->data_dim[0] != scores->data_dim[0])
			ERROR("NonMaxSuppression boxes and scores batch dimensions must match");
		if (boxes->data_dim[2] != 4)
			ERROR("NonMaxSuppression boxes tensor last dimension must be 4");
		if (center_point_box != 0)
			ERROR("NonMaxSuppression currently supports only center_point_box=0");
		if (boxes->data_type != onnx::TensorProto_DataType_FLOAT)
			ERROR("NonMaxSuppression currently supports float boxes");
		if (scores->data_type != onnx::TensorProto_DataType_FLOAT)
			ERROR("NonMaxSuppression currently supports float scores");

		if (get_number_of_inputs() >= 3) {
			const Tensor* max_output = get_input_tensor(2);
			name_input(2, "max_output_boxes_per_class");
			if (!max_output->isConst)
				ERROR("NonMaxSuppression requires constant max_output_boxes_per_class");
			max_output_boxes_per_class = max_output->get_data_element(0);
		}
		if (get_number_of_inputs() >= 4)
			name_input(3, "iou_threshold");
		if (get_number_of_inputs() >= 5)
			name_input(4, "score_threshold");

		Tensor* t = new Tensor;
		t->data_type = onnx::TensorProto_DataType_INT64;
		t->data_dim.push_back(boxes->data_dim[0] * max_output_boxes_per_class);
		t->data_dim.push_back(3);
		register_output(t, "selected_indices");
	}

	virtual void print(std::ostream& dst) const override
	{
		const Tensor* boxes = get_input_tensor(0);
		const Tensor* scores = get_input_tensor(1);
		const Tensor* output = get_output_tensor(0);

		const int batch = boxes->data_dim[0];
		const int num_boxes = boxes->data_dim[1];
		const int num_classes = scores->data_dim[1];
		const int keep = output->data_dim[0] / batch;

		INDT_1 << "/* NonMaxSuppression" << std::endl;
		INDT_1 << " * Partial static-shape implementation for end-to-end detection graphs." << std::endl;
		INDT_1 << " * Keeps up to " << keep << " selections per batch item." << std::endl;
		INDT_1 << " */" << std::endl;
		INDT_1 << "float iou_threshold_value = 0.0f;" << std::endl;
		INDT_1 << "float score_threshold_value = 0.0f;" << std::endl;
		if (get_number_of_inputs() >= 4) {
			INDT_1 << "iou_threshold_value = "
			       << (get_input_tensor(3)->rank() == 0 ? "*iou_threshold" : "iou_threshold[0]")
			       << ";" << std::endl;
		}
		if (get_number_of_inputs() >= 5) {
			INDT_1 << "score_threshold_value = "
			       << (get_input_tensor(4)->rank() == 0 ? "*score_threshold" : "score_threshold[0]")
			       << ";" << std::endl;
		}
		INDT_1 << "int64_t selected_tmp[" << output->data_dim[0] << "][3];" << std::endl;
		INDT_1 << "uint8_t suppressed[" << num_classes << "][" << num_boxes << "];" << std::endl;
		INDT_1 << "for (unsigned oi = 0; oi < " << output->data_dim[0] << "; ++oi) {" << std::endl;
		INDT_2 << "selected_tmp[oi][0] = 0;" << std::endl;
		INDT_2 << "selected_tmp[oi][1] = 0;" << std::endl;
		INDT_2 << "selected_tmp[oi][2] = 0;" << std::endl;
		INDT_1 << "}" << std::endl;
		INDT_1 << "for (unsigned bi = 0; bi < " << batch << "; ++bi) {" << std::endl;
		INDT_2 << "for (unsigned ci = 0; ci < " << num_classes << "; ++ci)" << std::endl;
		INDT_3 << "for (unsigned bj = 0; bj < " << num_boxes << "; ++bj)" << std::endl;
		INDT_4 << "suppressed[ci][bj] = 0;" << std::endl;
		INDT_2 << "for (unsigned out_i = 0; out_i < " << keep << "; ++out_i) {" << std::endl;
		INDT_3 << "float best_score = score_threshold_value;" << std::endl;
		INDT_3 << "int64_t best_class = -1;" << std::endl;
		INDT_3 << "int64_t best_box = -1;" << std::endl;
		INDT_3 << "for (unsigned ci = 0; ci < " << num_classes << "; ++ci) {" << std::endl;
		INDT_4 << "for (unsigned bj = 0; bj < " << num_boxes << "; ++bj) {" << std::endl;
		INDT_5 << "if (suppressed[ci][bj]) continue;" << std::endl;
		INDT_5 << "float score_value = scores[bi][ci][bj];" << std::endl;
		INDT_5 << "if (score_value > best_score) {" << std::endl;
		INDT(6) << "best_score = score_value;" << std::endl;
		INDT(6) << "best_class = ci;" << std::endl;
		INDT(6) << "best_box = bj;" << std::endl;
		INDT_5 << "}" << std::endl;
		INDT_4 << "}" << std::endl;
		INDT_3 << "}" << std::endl;
		INDT_3 << "if (best_class < 0 || best_box < 0) break;" << std::endl;
		INDT_3 << "selected_tmp[bi * " << keep << " + out_i][0] = bi;" << std::endl;
		INDT_3 << "selected_tmp[bi * " << keep << " + out_i][1] = best_class;" << std::endl;
		INDT_3 << "selected_tmp[bi * " << keep << " + out_i][2] = best_box;" << std::endl;
		INDT_3 << "float best_x1 = boxes[bi][best_box][0];" << std::endl;
		INDT_3 << "float best_y1 = boxes[bi][best_box][1];" << std::endl;
		INDT_3 << "float best_x2 = boxes[bi][best_box][2];" << std::endl;
		INDT_3 << "float best_y2 = boxes[bi][best_box][3];" << std::endl;
		INDT_3 << "float best_area = (best_x2 - best_x1) * (best_y2 - best_y1);" << std::endl;
		INDT_3 << "for (unsigned bj = 0; bj < " << num_boxes << "; ++bj) {" << std::endl;
		INDT_4 << "if (suppressed[best_class][bj]) continue;" << std::endl;
		INDT_4 << "float x1 = boxes[bi][bj][0];" << std::endl;
		INDT_4 << "float y1 = boxes[bi][bj][1];" << std::endl;
		INDT_4 << "float x2 = boxes[bi][bj][2];" << std::endl;
		INDT_4 << "float y2 = boxes[bi][bj][3];" << std::endl;
		INDT_4 << "float xx1 = x1 > best_x1 ? x1 : best_x1;" << std::endl;
		INDT_4 << "float yy1 = y1 > best_y1 ? y1 : best_y1;" << std::endl;
		INDT_4 << "float xx2 = x2 < best_x2 ? x2 : best_x2;" << std::endl;
		INDT_4 << "float yy2 = y2 < best_y2 ? y2 : best_y2;" << std::endl;
		INDT_4 << "float inter_w = xx2 > xx1 ? xx2 - xx1 : 0.0f;" << std::endl;
		INDT_4 << "float inter_h = yy2 > yy1 ? yy2 - yy1 : 0.0f;" << std::endl;
		INDT_4 << "float inter = inter_w * inter_h;" << std::endl;
		INDT_4 << "float area = (x2 - x1) * (y2 - y1);" << std::endl;
		INDT_4 << "float denom = best_area + area - inter;" << std::endl;
		INDT_4 << "float iou = denom > 0.0f ? inter / denom : 0.0f;" << std::endl;
		INDT_4 << "if (iou > iou_threshold_value) suppressed[best_class][bj] = 1;" << std::endl;
		INDT_3 << "}" << std::endl;
		INDT_2 << "}" << std::endl;
		INDT_1 << "}" << std::endl;
		INDT_1 << "for (unsigned oi = 0; oi < " << output->data_dim[0] << "; ++oi)" << std::endl;
		INDT_2 << "for (unsigned oj = 0; oj < 3; ++oj)" << std::endl;
		INDT_3 << "selected_indices[oi][oj] = selected_tmp[oi][oj];" << std::endl;
	}
};
} // namespace toC
