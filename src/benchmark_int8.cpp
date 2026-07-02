#include "../include/tensor.h"
#include "../include/matmul.h"
#include "../include/quantize.h"
#include "../include/activations.h"
#include "../include/weight_loader.h"
#include "../generated/onnx.pb.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <cmath>

// ============================================================
//  benchmark_int8.cpp — Day 7
//
//  Compares float32 vs INT8 inference:
//  speed, model size equivalent, and accuracy.
// ============================================================

double time_fn(std::function<void()> fn, int runs = 200) {
    fn(); // warmup
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < runs; i++) fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }

    // Load model
    std::ifstream file(argv[1], std::ios::binary);
    std::string contents((std::istreambuf_iterator<char>(file)),
                          std::istreambuf_iterator<char>());
    onnx::ModelProto model;
    model.ParseFromString(contents);
    auto weights = build_weight_map(model.graph());

    // Get the two weight matrices
    Tensor& W1 = weights["fc1.weight"];  // [32, 784]
    Tensor& W2 = weights["fc2.weight"];  // [10, 32]
    Tensor& b1 = weights["fc1.bias"];
    Tensor& b2 = weights["fc2.bias"];

    // Fake input (same as before)
    std::vector<float> pixels(784, 0.5f);
    Tensor input(pixels, {1, 784});

    // --- Transpose weights (same as op_gemm does) ---
    auto transpose = [](const Tensor& t) {
        Tensor out({t.cols(), t.rows()});
        for (int i = 0; i < t.rows(); i++)
            for (int j = 0; j < t.cols(); j++)
                out(j, i) = t(i, j);
        return out;
    };

    Tensor W1t = transpose(W1);  // [784, 32]
    Tensor W2t = transpose(W2);  // [32, 10]

    // --- Float32 inference ---
    auto float_inference = [&]() {
        Tensor h1 = matmul_tiled(input, W1t);
        h1 = add_bias(h1, b1);
        h1 = relu(h1);
        Tensor h2 = matmul_tiled(h1, W2t);
        h2 = add_bias(h2, b2);
        return softmax(h2);
    };

    Tensor float_output = float_inference();

    // --- INT8 inference ---
    // Quantize weights once upfront (in practice you'd save these to disk)
    QuantizedTensor qW1t = quantize(W1t);
    QuantizedTensor qW2t = quantize(W2t);
    QuantizedTensor qInput = quantize(input);

    auto int8_inference = [&]() {
        Tensor h1 = matmul_int8(qInput, qW1t);
        h1 = add_bias(h1, b1);
        h1 = relu(h1);
        QuantizedTensor qh1 = quantize(h1);
        Tensor h2 = matmul_int8(qh1, qW2t);
        h2 = add_bias(h2, b2);
        return softmax(h2);
    };

    Tensor int8_output = int8_inference();

    // --- Benchmark ---
    double float_ms = time_fn([&]{ float_inference(); });
    double int8_ms  = time_fn([&]{ int8_inference(); });

    // --- Accuracy check ---
    float max_diff = 0.0f;
    for (int i = 0; i < float_output.num_elements(); i++)
        max_diff = std::max(max_diff, std::abs(float_output[i] - int8_output[i]));

    int float_pred = 0, int8_pred = 0;
    for (int i = 1; i < float_output.cols(); i++) {
        if (float_output(0,i) > float_output(0,float_pred)) float_pred = i;
        if (int8_output(0,i)  > int8_output(0,int8_pred))   int8_pred  = i;
    }

    // --- Model size comparison ---
    int num_weights = 0;
    for (auto& [name, t] : weights) num_weights += t.num_elements();
    float float_kb = (num_weights * 4.0f) / 1024.0f;
    float int8_kb  = (num_weights * 1.0f) / 1024.0f;

    // --- Print results ---
    std::cout << "=== INT8 Quantization Results ===\n\n";

    std::cout << "Float32 output: ";
    float_output.print();
    std::cout << "INT8 output:    ";
    int8_output.print();

    std::cout << "\nAccuracy:\n";
    std::cout << "  Float32 prediction: " << float_pred << "\n";
    std::cout << "  INT8 prediction:    " << int8_pred << "\n";
    std::cout << "  Max probability diff: " << max_diff << "\n";
    std::cout << "  Predictions match: " << (float_pred == int8_pred ? "YES" : "NO") << "\n";

    std::cout << "\nModel size:\n";
    std::cout << "  Float32: " << float_kb << " KB\n";
    std::cout << "  INT8:    " << int8_kb  << " KB\n";
    std::cout << "  Size reduction: " << (float_kb / int8_kb) << "x smaller\n";

    std::cout << "\nSpeed:\n";
    std::cout << "  Float32: " << float_ms << " ms\n";
    std::cout << "  INT8:    " << int8_ms  << " ms\n";
    std::cout << "  Speedup: " << (float_ms / int8_ms) << "x\n";

    std::cout << "\n=== Final Benchmark Table ===\n";
    std::cout << "| Version      | Avg (ms) | Speedup | Model Size |\n";
    std::cout << "|--------------|----------|---------|------------|\n";
    std::cout << "| Naive        | 9.72     | 1.0x    | " << float_kb << " KB   |\n";
    std::cout << "| Tiled (128)  | 0.98     | 9.9x    | " << float_kb << " KB   |\n";
    std::cout << "| Tiled + NEON | 1.18     | 8.2x    | " << float_kb << " KB   |\n";
    std::cout << "| INT8         | " << int8_ms << " | " << (float_ms/int8_ms) << "x    | " << int8_kb << " KB    |\n";

    return 0;
}