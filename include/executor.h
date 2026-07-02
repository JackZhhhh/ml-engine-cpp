#pragma once
#include "../generated/onnx.pb.h"
#include "tensor.h"
#include "matmul.h"
#include "activations.h"
#include "weight_loader.h"
#include <unordered_map>
#include <string>
#include <iostream>
#include <stdexcept>
#include <chrono> 

// ============================================================
//  executor.h — Day 3 Task 4
//
//  Walks through the ONNX graph node by node, dispatching each
//  op to the right math function, and threading intermediate
//  values through a "notebook" map.
//
// Day 5 - Updated to include chrono and replaces node loop
// ============================================================

// Gemm = General Matrix Multiply. ONNX's Gemm computes:
//   output = alpha * (A @ B) + beta * C
// PyTorch's nn.Linear always exports with alpha=1, beta=1, and
// B already transposed (transB=1), so in practice it simplifies to:
//   output = input @ weight^T + bias
// which is EXACTLY your Linear::forward() from Day 2.
inline Tensor op_gemm(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    // weight comes in as (out_features x in_features), same convention
    // as your hardcoded Day 2 weights, so we transpose then matmul.
    int rows = weight.rows();
    int cols = weight.cols();
    Tensor weight_t({cols, rows});
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            weight_t(j, i) = weight(i, j);

    Tensor out = matmul_tiled(input, weight_t); //changed from matmul_native to matmul_titled to improve effeiciency than to matmul_neon for even faster processing CORRECTION: tiled was actually faster
    return add_bias(out, bias);
}


// Runs the full graph and returns the final output tensor.
// graph_input is your model's input data (e.g. a flattened image).
inline Tensor run_graph(
    const onnx::GraphProto& graph,
    const std::unordered_map<std::string, Tensor>& weights,
    const Tensor& graph_input,
    bool verbose = false
) {
    // The "notebook" — tracks every named tensor value as we go.
    // Starts with just the graph's input.
    std::unordered_map<std::string, Tensor> values;

    // Figure out the input tensor's name from the graph definition
    // (ONNX models declare their expected input names explicitly)
    std::string input_name = graph.input(0).name();
    values[input_name] = graph_input;

    // Per-op timing
    std::unordered_map<std::string, double> op_times;

    // Walk through every node IN ORDER (ONNX guarantees topological order)
    for (int i = 0; i < graph.node_size(); i++) {
        const onnx::NodeProto& node = graph.node(i);

        auto op_start = std::chrono::high_resolution_clock::now();

        // Helper lambda: look up a tensor by name, checking both
        // the notebook (intermediate values) and the weight map
        auto lookup = [&](const std::string& name) -> const Tensor& {
            if (values.count(name)) return values.at(name);
            if (weights.count(name)) return weights.at(name);
            throw std::runtime_error("Unknown tensor name: " + name);
        };

        if (node.op_type() == "Gemm") {
            const Tensor& a = lookup(node.input(0));
            const Tensor& w = lookup(node.input(1));
            const Tensor& b = lookup(node.input(2));
            Tensor result = op_gemm(a, w, b);
            values[node.output(0)] = result;
        } else if (node.op_type() == "Relu") {
            const Tensor& a = lookup(node.input(0));
            Tensor result = relu(a);
            values[node.output(0)] = result;
        } else {
            throw std::runtime_error("Unsupported op_type: " + node.op_type());
        }

        auto op_end = std::chrono::high_resolution_clock::now();
        double op_ms = std::chrono::duration<double, std::milli>(op_end - op_start).count();
        op_times[node.op_type()] += op_ms;
    }

    // Print per-op breakdown
    if (verbose) {
        std::cout << "\nPer-op time breakdown:\n";
        double total = 0;
        for (auto& [op, ms] : op_times) {
            std::cout << "  " << op << ": " << ms << " ms\n";
            total += ms;
        }
        std::cout << "  TOTAL: " << total << " ms\n";
    }

    std::string output_name = graph.output(0).name();
    return values.at(output_name);
}