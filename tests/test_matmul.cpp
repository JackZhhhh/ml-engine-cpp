#include "../include/tensor.h"
#include "../include/matmul.h"
#include "../include/activations.h"
#include <iostream>
#include <cmath>
#include <cassert>

// ============================================================
//  test_matmul.cpp — unit tests with hand-verifiable answers
//
//  Each test uses small matrices you can verify with a calculator.
//  Run after every change to make sure you haven't broken anything.
// ============================================================

bool approx_equal(float a, float b, float tol = 1e-5f) {
    return std::abs(a - b) < tol;
}

bool tensors_equal(const Tensor& A, const Tensor& B, float tol = 1e-5f) {
    if (A.shape != B.shape) return false;
    for (int i = 0; i < A.num_elements(); i++)
        if (!approx_equal(A[i], B[i], tol)) return false;
    return true;
}

void test_matmul_2x2() {
    // [ 1  2 ] * [ 5  6 ] = [ 19  22 ]
    // [ 3  4 ]   [ 7  8 ]   [ 43  50 ]
    // Work it out by hand to check!
    Tensor A({1.f, 2.f, 3.f, 4.f}, {2, 2});
    Tensor B({5.f, 6.f, 7.f, 8.f}, {2, 2});
    Tensor C = matmul_naive(A, B);

    assert(approx_equal(C(0,0), 19.f));
    assert(approx_equal(C(0,1), 22.f));
    assert(approx_equal(C(1,0), 43.f));
    assert(approx_equal(C(1,1), 50.f));
    std::cout << "[PASS] test_matmul_2x2\n";
}

void test_matmul_non_square() {
    // (1x3) * (3x2) = (1x2)
    // [ 1  2  3 ] * [ 1  4 ] = [ 1*1+2*2+3*3  1*4+2*5+3*6 ]
    //               [ 2  5 ]   = [ 14           32          ]
    //               [ 3  6 ]
    Tensor A({1.f, 2.f, 3.f}, {1, 3});
    Tensor B({1.f, 4.f, 2.f, 5.f, 3.f, 6.f}, {3, 2});
    Tensor C = matmul_naive(A, B);

    assert(C.rows() == 1 && C.cols() == 2);
    assert(approx_equal(C(0,0), 14.f));
    assert(approx_equal(C(0,1), 32.f));
    std::cout << "[PASS] test_matmul_non_square\n";
}

void test_add_bias() {
    Tensor input({1.f, 2.f, 3.f, 4.f}, {2, 2});
    Tensor bias({10.f, 20.f}, {2});
    Tensor out = add_bias(input, bias);

    // Every row should have bias added
    assert(approx_equal(out(0,0), 11.f));
    assert(approx_equal(out(0,1), 22.f));
    assert(approx_equal(out(1,0), 13.f));
    assert(approx_equal(out(1,1), 24.f));
    std::cout << "[PASS] test_add_bias\n";
}

void test_relu() {
    Tensor input({-2.f, -0.5f, 0.f, 0.5f, 2.f}, {1, 5});
    Tensor out = relu(input);

    assert(approx_equal(out[0], 0.f));
    assert(approx_equal(out[1], 0.f));
    assert(approx_equal(out[2], 0.f));
    assert(approx_equal(out[3], 0.5f));
    assert(approx_equal(out[4], 2.f));
    std::cout << "[PASS] test_relu\n";
}

void test_softmax_sums_to_one() {
    Tensor input({2.1f, 0.5f, -1.0f}, {1, 3});
    Tensor out = softmax(input);

    float sum = 0.f;
    for (float v : out.data) sum += v;
    assert(approx_equal(sum, 1.0f, 1e-5f));

    // All values should be positive
    for (float v : out.data) assert(v > 0.f);
    std::cout << "[PASS] test_softmax_sums_to_one\n";
}

void test_softmax_known_values() {
    // softmax([0, 1]) = [e^0/(e^0+e^1), e^1/(e^0+e^1)]
    //                 = [1/3.718, 2.718/3.718]
    //                 ≈ [0.2689, 0.7311]
    Tensor input({0.f, 1.f}, {1, 2});
    Tensor out = softmax(input);

    assert(approx_equal(out[0], 0.26894f, 1e-4f));
    assert(approx_equal(out[1], 0.73106f, 1e-4f));
    std::cout << "[PASS] test_softmax_known_values\n";
}

void test_shape_mismatch_throws() {
    Tensor A({1.f, 2.f}, {1, 2});
    Tensor B({1.f, 2.f}, {1, 2}); // wrong: need B to be (2 x N)
    bool threw = false;
    try { matmul_naive(A, B); }
    catch (...) { threw = true; }
    assert(threw);
    std::cout << "[PASS] test_shape_mismatch_throws\n";
}

int main() {
    std::cout << "Running unit tests...\n\n";
    test_matmul_2x2();
    test_matmul_non_square();
    test_add_bias();
    test_relu();
    test_softmax_sums_to_one();
    test_softmax_known_values();
    test_shape_mismatch_throws();
    std::cout << "\nAll tests passed.\n";
    return 0;
}
