#pragma once
#include "tensor.h"
#include "matmul.h"
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>

// ============================================================
//  quantize.h — Day 7
//
//  INT8 quantization: compress float32 weights to int8,
//  do integer matrix multiply, dequantize output back to float.
// ============================================================

struct QuantizedTensor {
    std::vector<int8_t> data;  // quantized values
    std::vector<int>    shape;
    float               scale; // multiply by this to get back to float

    int num_elements() const {
        int n = 1;
        for (int d : shape) n *= d;
        return n;
    }

    int rows() const { return shape[shape.size()-2]; }
    int cols() const { return shape[shape.size()-1]; }
};


// Quantize a float32 Tensor to INT8
// scale = max(|w|) / 127  so the largest value maps to ±127
inline QuantizedTensor quantize(const Tensor& t) {
    QuantizedTensor qt;
    qt.shape = t.shape;
    qt.data.resize(t.num_elements());

    // Find max absolute value
    float max_val = 0.0f;
    for (float v : t.data)
        max_val = std::max(max_val, std::abs(v));

    // Avoid divide by zero for zero tensors
    qt.scale = (max_val > 0.0f) ? (max_val / 127.0f) : 1.0f;

    // Quantize each value
    for (int i = 0; i < t.num_elements(); i++) {
        float scaled = t.data[i] / qt.scale;
        // clamp to [-127, 127] then round to nearest int
        scaled = std::max(-127.0f, std::min(127.0f, scaled));
        qt.data[i] = static_cast<int8_t>(std::round(scaled));
    }

    return qt;
}


// Dequantize back to float32 (for verification)
inline Tensor dequantize(const QuantizedTensor& qt) {
    Tensor t(qt.shape);
    for (int i = 0; i < qt.num_elements(); i++)
        t.data[i] = qt.data[i] * qt.scale;
    return t;
}


// INT8 matrix multiply
// A and B are quantized. Output is dequantized float32.
// Accumulates into int32 to avoid overflow (int8 * int8 can exceed int8 range)
inline Tensor matmul_int8(const QuantizedTensor& A, const QuantizedTensor& B) {
    if (A.cols() != B.rows())
        throw std::runtime_error("matmul_int8 shape mismatch");

    int M = A.rows();
    int K = A.cols();
    int N = B.cols();

    // Accumulate in int32 — critical to avoid overflow
    // int8 * int8 = up to 127*127 = 16129, and we sum K of these
    // K=784 → max sum = 784 * 16129 = 12,645,136 — fits in int32 (max ~2 billion)
    std::vector<int32_t> acc(M * N, 0);

    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            int8_t a_ik = A.data[i * K + k];
            for (int j = 0; j < N; j++)
                acc[i * N + j] += (int32_t)a_ik * (int32_t)B.data[k * N + j];
        }

    // Dequantize: multiply by both scale factors to get float output
    float combined_scale = A.scale * B.scale;
    Tensor C({M, N});
    for (int i = 0; i < M * N; i++)
        C.data[i] = acc[i] * combined_scale;

    return C;
}