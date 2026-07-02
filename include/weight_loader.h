#pragma once
#include "../generated/onnx.pb.h"
#include "tensor.h"
#include <unordered_map>
#include <string>
#include <cstring>
#include <stdexcept>

// ============================================================
//  weight_loader.h — Day 3 Task 3
//
//  Converts ONNX TensorProto objects (raw bytes from the file)
//  into our own Tensor struct (float array + shape) that the
//  rest of the engine already knows how to use.
// ============================================================

// Convert a single ONNX TensorProto into our Tensor struct
inline Tensor tensor_from_proto(const onnx::TensorProto& proto) {
    // --- Step 1: build the shape vector ---
    // proto.dims() gives sizes like [32, 784] -- same idea as our Tensor::shape
    std::vector<int> shape;
    for (int i = 0; i < proto.dims_size(); i++) {
        shape.push_back((int)proto.dims(i));
    }

    int total_elements = 1;
    for (int d : shape) total_elements *= d;

    std::vector<float> values;
    values.resize(total_elements);

    // --- Step 2: pull out the actual numbers ---
    // ONNX can store float data in two different ways depending on
    // how the exporter chose to write the file. We handle both.

    if (proto.raw_data().size() > 0) {
        // Most common case (what PyTorch's exporter uses):
        // raw_data() is a string of raw bytes that need to be
        // reinterpreted as an array of floats.
        const std::string& raw = proto.raw_data();

        if (raw.size() != total_elements * sizeof(float)) {
            throw std::runtime_error(
                "raw_data size mismatch for tensor: " + proto.name()
            );
        }

        // memcpy copies the raw bytes directly into our float vector.
        // This works because both raw_data and our vector<float> use
        // the same 4-byte little-endian float layout.
        std::memcpy(values.data(), raw.data(), raw.size());

    } else if (proto.float_data_size() > 0) {
        // Less common case: floats stored directly as a repeated field
        for (int i = 0; i < proto.float_data_size(); i++) {
            values[i] = proto.float_data(i);
        }

    } else {
        std::cerr << "DEBUG: raw_data size = " << proto.raw_data().size()
                   << ", float_data size = " << proto.float_data_size()
                   << ", expected total_elements = " << total_elements << "\n";
        throw std::runtime_error(
            "Tensor has no float data (raw_data or float_data): " + proto.name()
        );
    }

    return Tensor(values, shape);
}


// Build a name -> Tensor map from every initializer in the graph.
// This is what the rest of your engine will use to look up weights
// by name when executing each operation (Day 3 Task 4).
inline std::unordered_map<std::string, Tensor> build_weight_map(const onnx::GraphProto& graph) {
    std::unordered_map<std::string, Tensor> weights;

    for (int i = 0; i < graph.initializer_size(); i++) {
        const onnx::TensorProto& proto = graph.initializer(i);
        Tensor t = tensor_from_proto(proto);
        weights[proto.name()] = t;
    }

    return weights;
}