#pragma once
#include <vector>
#include <string>
#include <stdexcept>
#include <numeric>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <cassert>

// Tensor: a flat array of floats with a shape
// e.g. shape {3, 224, 224} = 3 channels, 224x224 image
// stored in row-major order (last dimension changes fastest)
struct Tensor {
    std::vector<float> data;  // flat storage
    std::vector<int>   shape; // e.g. {batch, rows, cols}

    // --- constructors ---

    Tensor() {}

    // Create a zero-filled tensor with a given shape
    explicit Tensor(std::vector<int> shape_)
        : shape(shape_)
    {
        int total = num_elements();
        data.assign(total, 0.0f);
    }

    // Create from existing data + shape (copies data)
    Tensor(std::vector<float> data_, std::vector<int> shape_)
        : data(data_), shape(shape_)
    {
        assert((int)data.size() == num_elements() && "data size must match shape product");
    }

    // --- shape helpers ---

    // Total number of elements (product of all dims)
    int num_elements() const {
        if (shape.empty()) return 0;
        int n = 1;
        for (int d : shape) n *= d;
        return n;
    }

    // Number of dimensions (1D vector, 2D matrix, etc.)
    int ndim() const { return (int)shape.size(); }

    // Shorthand for common 2D shapes
    int rows() const { assert(ndim() >= 2); return shape[ndim()-2]; }
    int cols() const { assert(ndim() >= 1); return shape[ndim()-1]; }

    // --- element access ---

    // 1D index into flat data
    float& operator[](int i) { return data[i]; }
    const float& operator[](int i) const { return data[i]; }

    // 2D access: tensor(row, col)
    float& operator()(int row, int col) {
        return data[row * cols() + col];
    }
    const float& operator()(int row, int col) const {
        return data[row * cols() + col];
    }

    // 1D access (for flat vectors)
    float& operator()(int i) { return data[i]; }
    const float& operator()(int i) const { return data[i]; }

    // --- manipulation ---

    // Return a new tensor with a different shape (same data, same total elements)
    Tensor reshape(std::vector<int> new_shape) const {
        Tensor out = *this;
        out.shape = new_shape;
        assert(out.num_elements() == num_elements() && "reshape must preserve total elements");
        return out;
    }

    // Fill all elements with a value
    void fill(float val) {
        std::fill(data.begin(), data.end(), val);
    }

    // --- debug ---

    // Print shape info and first few values
    void print(const std::string& name = "", int max_vals = 8) const {
        if (!name.empty()) std::cout << name << " | ";
        std::cout << "shape: [";
        for (int i = 0; i < (int)shape.size(); i++) {
            std::cout << shape[i];
            if (i + 1 < (int)shape.size()) std::cout << ", ";
        }
        std::cout << "] | values: [";
        int show = std::min(max_vals, (int)data.size());
        for (int i = 0; i < show; i++) {
            std::cout << std::fixed << std::setprecision(4) << data[i];
            if (i + 1 < show) std::cout << ", ";
        }
        if ((int)data.size() > show) std::cout << ", ...";
        std::cout << "]\n";
    }
};
