#include "../include/tensor.h"
#include "../include/matmul.h"
#include <arm_neon.h>
#include <iostream>
#include <chrono>

// ============================================================
//  benchmark_all.cpp — Day 6 Task 4
//
//  Runs naive vs tiled vs NEON on the same matrix and prints
//  the benchmark table for your README.
// ============================================================

double benchmark_fn(std::function<Tensor()> fn, int runs = 200) {
    fn(); // warmup
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < runs; i++) fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;
}

int main() {
    int M = 256, K = 256, N = 256;

    Tensor A({M, K}), B({K, N});
    for (int i = 0; i < A.num_elements(); i++) A[i] = (i % 7) * 0.1f - 0.3f;
    for (int i = 0; i < B.num_elements(); i++) B[i] = (i % 5) * 0.1f - 0.2f;

    double naive_ms = benchmark_fn([&]{ return matmul_naive(A, B); });
    double tiled_ms = benchmark_fn([&]{ return matmul_tiled(A, B); });
    double neon_ms  = benchmark_fn([&]{ return matmul_neon(A, B); });

    // Verify all three give the same answer
    Tensor C_naive = matmul_naive(A, B);
    Tensor C_tiled = matmul_tiled(A, B);
    Tensor C_neon  = matmul_neon(A, B);

    bool tiled_ok = true, neon_ok = true;
    for (int i = 0; i < C_naive.num_elements(); i++) {
        if (std::abs(C_naive[i] - C_tiled[i]) > 1e-3f) { tiled_ok = false; break; }
        if (std::abs(C_naive[i] - C_neon[i])  > 1e-3f) { neon_ok  = false; break; }
    }

    std::cout << "Matrix size: " << M << "x" << K << " * " << K << "x" << N << "\n\n";
    std::cout << "Correctness check:\n";
    std::cout << "  Tiled matches naive: " << (tiled_ok ? "YES" : "NO") << "\n";
    std::cout << "  NEON  matches naive: " << (neon_ok  ? "YES" : "NO") << "\n\n";

    std::cout << "| Version        | Avg (ms)  | Speedup vs Naive |\n";
    std::cout << "|----------------|-----------|------------------|\n";
    std::cout << "| Naive          | " << naive_ms << " | 1.00x            |\n";
    std::cout << "| Tiled (128)    | " << tiled_ms << " | " << naive_ms/tiled_ms << "x            |\n";
    std::cout << "| Tiled + NEON   | " << neon_ms  << " | " << naive_ms/neon_ms  << "x            |\n";

    return 0;
}