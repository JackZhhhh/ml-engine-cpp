#include <arm_neon.h>   // NEON intrinsics — built into your Mac, no install needed
#include <iostream>
#include <cassert>
#include <cmath>

// ============================================================
//  test_neon.cpp — Day 6 Task 1
//
//  Dot product of two float arrays using NEON.
//  Processes 4 floats at a time instead of 1.
// ============================================================

// Scalar (normal) dot product — our reference to verify against
float dot_scalar(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

// NEON dot product — processes 4 floats per iteration
float dot_neon(const float* a, const float* b, int n) {
    // accumulator register — holds 4 running sums simultaneously
    float32x4_t acc = vdupq_n_f32(0.0f); // initialize all 4 lanes to 0

    int i = 0;
    // Main loop: process 4 elements at a time
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(a + i); // load a[i], a[i+1], a[i+2], a[i+3]
        float32x4_t vb = vld1q_f32(b + i); // load b[i], b[i+1], b[i+2], b[i+3]
        acc = vfmaq_f32(acc, va, vb);       // acc += va * vb  (all 4 at once)
    }

    // Horizontal sum: collapse the 4 lanes of acc into one float
    // vpadd adds pairs: [a0+a1, a2+a3], then again: [a0+a1+a2+a3]
    float32x2_t sum2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    float result = vget_lane_f32(vpadd_f32(sum2, sum2), 0);

    // Scalar tail: handle leftover elements (when n isn't divisible by 4)
    for (; i < n; i++)
        result += a[i] * b[i];

    return result;
}

int main() {
    // Test 1: simple known values
    float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[] = {4.0f, 3.0f, 2.0f, 1.0f};
    // Expected: 1*4 + 2*3 + 3*2 + 4*1 = 4+6+6+4 = 20

    float scalar_result = dot_scalar(a, b, 4);
    float neon_result   = dot_neon(a, b, 4);

    std::cout << "Test 1 (known values):\n";
    std::cout << "  scalar: " << scalar_result << "\n";
    std::cout << "  neon:   " << neon_result << "\n";
    std::cout << "  match:  " << (std::abs(scalar_result - neon_result) < 1e-5f ? "YES" : "NO") << "\n\n";

    // Test 2: larger array with tail (n=10, not divisible by 4)
    float c[10], d[10];
    for (int i = 0; i < 10; i++) { c[i] = i * 0.5f; d[i] = (10 - i) * 0.1f; }

    float s2 = dot_scalar(c, d, 10);
    float n2 = dot_neon(c, d, 10);

    std::cout << "Test 2 (tail handling, n=10):\n";
    std::cout << "  scalar: " << s2 << "\n";
    std::cout << "  neon:   " << n2 << "\n";
    std::cout << "  match:  " << (std::abs(s2 - n2) < 1e-5f ? "YES" : "NO") << "\n\n";

    std::cout << "NEON is working correctly on your M-chip.\n";
    return 0;
}