#include "../generated/onnx.pb.h"
#include "../include/weight_loader.h"
#include <iostream>
#include <fstream>

// ============================================================
//  test_weight_loader.cpp — Day 3 Task 3 verification
//
//  Loads the model, builds the weight map, and prints actual
//  values (not just shapes) so you can verify against Python.
// ============================================================

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_model.onnx>\n";
        return 1;
    }

    // Read the entire file into a string first, then parse from that.
    // More reliable than ParseFromIstream for larger embedded byte fields.
    std::ifstream file(argv[1], std::ios::binary);
    std::string file_contents((std::istreambuf_iterator<char>(file)),
                                std::istreambuf_iterator<char>());

    onnx::ModelProto model;
    if (!model.ParseFromString(file_contents)) {
        std::cerr << "Failed to parse model\n";
        return 1;
    }

    const onnx::GraphProto& graph = model.graph();

    std::cout << "Building weight map...\n\n";
    auto weights = build_weight_map(graph);

    std::cout << "Loaded " << weights.size() << " weight tensors:\n\n";

    // Print each tensor's shape and first few values
    for (auto& [name, tensor] : weights) {
        tensor.print(name);
    }

    return 0;
}