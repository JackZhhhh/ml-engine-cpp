#include "../generated/onnx.pb.h"
#include <iostream>
#include <fstream>
#include <unordered_map>

// ============================================================
//  inspect_onnx.cpp — Day 3 Task 2
//
//  Loads an .onnx file and prints every node (operation) and
//  every initializer (weight tensor) it finds.
//
//  This is a READ-ONLY inspection tool — it doesn't run the
//  model yet, just proves you can parse the file format.
// ============================================================

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_model.onnx>\n";
        return 1;
    }

    std::string model_path = argv[1];

    // --- Step 1: read the raw file bytes ---
    std::ifstream file(model_path, std::ios::binary);
    if (!file) {
        std::cerr << "Could not open file: " << model_path << "\n";
        return 1;
    }

    // --- Step 2: parse those bytes into a ModelProto object ---
    // ModelProto is a C++ class that protoc auto-generated for us.
    // It mirrors the structure described in onnx.proto.
    onnx::ModelProto model;
    if (!model.ParseFromIstream(&file)) {
        std::cerr << "Failed to parse ONNX model (corrupted file or wrong format?)\n";
        return 1;
    }

    std::cout << "=== Model loaded successfully ===\n";
    std::cout << "IR version: " << model.ir_version() << "\n";
    std::cout << "Producer:   " << model.producer_name() << "\n\n";

    // --- Step 3: the actual computation graph lives inside model.graph() ---
    const onnx::GraphProto& graph = model.graph();

    std::cout << "=== Nodes (operations) — " << graph.node_size() << " total ===\n";
    for (int i = 0; i < graph.node_size(); i++) {
        const onnx::NodeProto& node = graph.node(i);

        std::cout << "[" << i << "] op_type: " << node.op_type();
        std::cout << " | inputs: [";
        for (int j = 0; j < node.input_size(); j++) {
            std::cout << node.input(j);
            if (j + 1 < node.input_size()) std::cout << ", ";
        }
        std::cout << "] | outputs: [";
        for (int j = 0; j < node.output_size(); j++) {
            std::cout << node.output(j);
            if (j + 1 < node.output_size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }

    // --- Step 4: weights live separately, in graph.initializer() ---
    // Each initializer is a named tensor — e.g. "fc1.weight" -> [32, 784] floats
    std::cout << "\n=== Initializers (weight tensors) — " << graph.initializer_size() << " total ===\n";
    for (int i = 0; i < graph.initializer_size(); i++) {
        const onnx::TensorProto& tensor = graph.initializer(i);

        std::cout << "[" << i << "] name: " << tensor.name();
        std::cout << " | shape: [";
        for (int j = 0; j < tensor.dims_size(); j++) {
            std::cout << tensor.dims(j);
            if (j + 1 < tensor.dims_size()) std::cout << ", ";
        }
        std::cout << "] | data_type: " << tensor.data_type();

        // data_type 1 = FLOAT, the most common. Just printing the number
        // for now; we'll handle conversion in the next task.
        std::cout << " (1=FLOAT)\n";
    }

    std::cout << "\nParse successful. Engine can read real ONNX files.\n";
    return 0;
}