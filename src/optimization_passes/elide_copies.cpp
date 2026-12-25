/* This file is part of onnx2c.
 * Remove internal copies when shape, type, and element order are unchanged.
 */
#include "graph.h"
#include <algorithm>

using namespace toC;

void Graph::elide_copies(void)
{
    for (size_t i = 0; i < nodes.size();) {
        Node* n = nodes[i];
        const bool copy = n->op_name == "Identity" ||
            n->op_name == "Reshape" || n->op_name == "Flatten";
        if (!copy || n->get_number_of_inputs() < 1 || n->get_number_of_outputs() != 1) {
            ++i;
            continue;
        }
        Tensor* input = n->get_input_tensor(0);
        Tensor* output = n->get_output_tensor(0);
        // Preserve the graph's externally visible buffers, recursive state,
        // and C array parameter shapes. Never change data layout or type.
        if (!input || !output || input == output || output->isIO ||
            input->isRecursive || output->isRecursive ||
            input->data_type != output->data_type || input->data_dim != output->data_dim) {
            ++i;
            continue;
        }
        // replace_input rewires exactly one occurrence. The consumer list
        // contains an entry per input edge (including repeated operands).
        for (Node* consumer : output->consumers) {
            if (!consumer->replace_input(output, input))
                ERROR("Inconsistent consumer list while eliding " << n->onnx_name);
            input->consumers.push_back(consumer);
        }
        for (unsigned j = 0; j < n->get_number_of_inputs(); ++j) {
            Tensor* t = n->get_input_tensor(j);
            if (t)
                std::erase(t->consumers, n);
        }
        std::erase(tensors, output);
        nodes.erase(nodes.begin() + i);
        delete n;
        delete output;
    }
}
