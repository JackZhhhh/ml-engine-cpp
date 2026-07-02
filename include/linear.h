#pragma once
#include "tensor.h"
#include "matmul.h"
#include "activations.h"

struct Linear {
    Tensor W; // weight matrix, shape (out_features x in_features)
    Tensor b; // bias vector, shape (out_features)

    // Constructor: just store the weights and bias
    Linear(Tensor weights, Tensor bias)
        : W(weights), b(bias) {}

    // Forward pass: output = input × W^T + b
    Tensor forward(const Tensor& input) {
        // Transpose W so shapes line up for matmul
        Tensor Wt = transpose(W);
        Tensor out = matmul_naive(input, Wt);
        return add_bias(out, b);
    }

    // Transpose a 2D tensor (flip rows and cols)
    Tensor transpose(const Tensor& t) {
        int rows = t.rows();
        int cols = t.cols();
        Tensor out({cols, rows}); // flipped shape
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                out(j, i) = t(i, j); // swap indices
        return out;
    }
};