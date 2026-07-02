#include "../include/tensor.h"
#include "../include/matmul.h"
#include <iostream>
#include <chrono>
#include <vector>

// ============================================================
//  benchmark_tilesize.cpp — Day 5 Task 3
//
//  Tests multiple tile sizes on a realistically-sized matrix
//  and prints a table of results.
// ============================================================

// Tiled matmul with a runtime tile size parameter
// (normally it's a compile-time constant, but we need it
//  variable here so we can test multiple sizes in one run)
Tensor matmul_tiled_param(const Tensor& A, const Tensor& B, int TILE_SIZE) {
    int M = A.rows(), K = A.cols(), N = B.cols();
    Tensor C({M, N});

    for (int i0 = 0; i0 < M; i0 += TILE_SIZE)
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE)
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                int i_end = std::min(i0 + TILE_SIZE, M);
                int j_end = std::min(j0 + TILE_SIZE, N);
                int k_end = std::min(k0 + TILE_SIZE, K);
                for (int i = i0; i < i_end; i++)
                    for (int k = k0; k < k_end; k++) {
                        float a_ik = A(i, k);
                        for (int j = j0; j < j_end; j++)
                            C(i, j) += a_ik * B(k, j);
                    }
            }
    return C;
}

double benchmark(const Tensor& A, const Tensor& B, int tile_size, int runs = 200) {
    // Warmup
    matmul_tiled_param(A, B, tile_size);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < runs; i++)
        matmul_tiled_param(A, B, tile_size);
    auto t1 = std::chrono::high_resolution_clock::now();

    return std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;
}

int main() {
    // Use a bigger matrix to make timing differences more visible
    // 256x256 is closer to real-world model sizes
    int M = 256, K = 256, N = 256;

    // Fill with random-ish values
    Tensor A({M, K}), B({K, N});
    for (int i = 0; i < A.num_elements(); i++) A[i] = (i % 7) * 0.1f - 0.3f;
    for (int i = 0; i < B.num_elements(); i++) B[i] = (i % 5) * 0.1f - 0.2f;

    // Naive baseline
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 200; i++) matmul_naive(A, B);
    auto t1 = std::chrono::high_resolution_clock::now();
    double naive_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 200.0;

    std::cout << "Matrix size: " << M << "x" << K << " * " << K << "x" << N << "\n\n";
    std::cout << "| Tile Size | Avg (ms) | Speedup vs Naive |\n";
    std::cout << "|-----------|----------|------------------|\n";
    std::cout << "| naive     | " << naive_ms << "    | 1.00x            |\n";

    std::vector<int> tile_sizes = {8, 16, 32, 64, 128};
    for (int ts : tile_sizes) {
        double ms = benchmark(A, B, ts);
        double speedup = naive_ms / ms;
        std::cout << "| " << ts << "         | " << ms
                  << "    | " << speedup << "x            |\n";
    }

    return 0;
}