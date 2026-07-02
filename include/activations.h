#pragma once
#include "tensor.h"
#include <cmath>
#include <algorithm>

// ============================================================
//  activations.h — the non-linear steps between matmuls
//
//  Without these, stacking 100 linear layers is the same as
//  one linear layer — they all collapse. These break that.
// ============================================================


// ReLU: max(0, x)  — most common activation in modern nets
// Anything negative becomes 0, positives pass through unchanged.
inline Tensor relu(const Tensor& input) {
    Tensor out = input;
    for (float& v : out.data)
        v = std::max(0.0f, v);
    return out;
}


// Sigmoid: 1 / (1 + e^-x)  — squashes any value into (0, 1)
// Used in older nets and for binary classification outputs.
inline Tensor sigmoid(const Tensor& input) {
    Tensor out = input;
    for (float& v : out.data)
        v = 1.0f / (1.0f + std::exp(-v));
    return out;
}


// Softmax: turns a vector of scores into probabilities (sum to 1)
// Applied to the final layer output: e.g. [2.1, 0.5, -1.0] → [0.78, 0.17, 0.05]
// Operates on the last dimension of the tensor.
// Note: we subtract max(x) for numerical stability — prevents exp() overflow.
inline Tensor softmax(const Tensor& input) {
    if (input.ndim() != 2)
        throw std::runtime_error("softmax expects 2D tensor (batch x classes)");

    Tensor out = input;
    int M = input.rows();
    int N = input.cols();

    for (int i = 0; i < M; i++) {
        // Find max in this row (for numerical stability)
        float max_val = out(i, 0);
        for (int j = 1; j < N; j++)
            max_val = std::max(max_val, out(i, j));

        // Compute exp(x - max) and sum
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            out(i, j) = std::exp(out(i, j) - max_val);
            sum += out(i, j);
        }

        // Normalize so row sums to 1
        for (int j = 0; j < N; j++)
            out(i, j) /= sum;
    }
    return out;
}
