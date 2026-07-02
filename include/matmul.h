#pragma once
#include "tensor.h"
#include <stdexcept>

// ============================================================
//  matmul.h — matrix multiplication, three versions
//
//  VERSION 1: naive        — 3 nested loops, dead simple
//  VERSION 2: tiled        — cache-friendly (you build day 5)
//  VERSION 3: simd         — AVX2 intrinsics  (you build day 6)
//
//  All three produce the same output. Versions 2 and 3
//  are marked TODO — you'll fill them in later.
// ============================================================


// --- VERSION 1: Naive matrix multiply ---
// C = A * B
// A is (M x K), B is (K x N), C is (M x N)
// Three nested loops — correct, slow, your baseline.
inline Tensor matmul_naive(const Tensor& A, const Tensor& B) {
    // Validate shapes
    if (A.ndim() != 2 || B.ndim() != 2)
        throw std::runtime_error("matmul expects 2D tensors");
    if (A.cols() != B.rows())
        throw std::runtime_error("matmul shape mismatch: A.cols must equal B.rows");

    int M = A.rows();
    int K = A.cols(); // == B.rows()
    int N = B.cols();

    Tensor C({M, N}); // zero-initialized output

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }
            C(i, j) = sum;
        }
    }
    return C;
}


// --- VERSION 2: Tiled matrix multiply (TODO — Day 5) ---
// Same result as naive but restructures loops so a TILE_SIZE x TILE_SIZE
// block of data stays in L1 cache. Typical speedup: 3-5x.
inline Tensor matmul_tiled(const Tensor& A, const Tensor& B) {
    if (A.ndim() != 2 || B.ndim() != 2)
        throw std::runtime_error("matmul expects 2D tensors");
    if (A.cols() != B.rows())
        throw std::runtime_error("matmul shape mismatch");

    int M = A.rows();
    int K = A.cols();
    int N = B.cols();

    Tensor C({M, N}); // zero initialized

    // TILE_SIZE controls how big each cache-friendly block is.
    // 32 means we process 32x32 chunks at a time.  UPDATE: into 128 since it is the most effecient
    // Each chunk = 32*32*4 bytes = 4KB, fits easily in L1 cache.
    const int TILE_SIZE = 128;

    // Outer loops: step through A by tile rows, B by tile cols
    for (int i0 = 0; i0 < M; i0 += TILE_SIZE) {
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE) {
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {

                // Inner loops: work within one tile
                // min() handles edges where the matrix size
                // isn't a perfect multiple of TILE_SIZE
                int i_end = std::min(i0 + TILE_SIZE, M);
                int j_end = std::min(j0 + TILE_SIZE, N);
                int k_end = std::min(k0 + TILE_SIZE, K);

                for (int i = i0; i < i_end; i++) {
                    for (int k = k0; k < k_end; k++) {
                        float a_ik = A(i, k); // load once, reuse across j
                        for (int j = j0; j < j_end; j++) {
                            C(i, j) += a_ik * B(k, j);
                        }
                    }
                }

            }
        }
    }
    return C;
}


// --- VERSION 3: SIMD matrix multiply (TODO — Day 6) ---
// Uses AVX2 intrinsics to process 8 floats per instruction.
// Typical speedup over tiled: additional 4-8x.
inline Tensor matmul_simd(const Tensor& A, const Tensor& B) {
    // TODO (Day 6): implement AVX2 matmul
    // Key intrinsics: _mm256_loadu_ps, _mm256_fmadd_ps, _mm256_storeu_ps
    // Remember to handle the tail (K % 8 remaining elements) with scalar code.
    (void)A; (void)B;
    throw std::runtime_error("matmul_simd not yet implemented — see Day 6");
}

// --- VERSION 4: NEON for efffciency Day 6 ---
#include <arm_neon.h>

inline Tensor matmul_neon(const Tensor& A, const Tensor& B) {
    if (A.ndim() != 2 || B.ndim() != 2)
        throw std::runtime_error("matmul expects 2D tensors");
    if (A.cols() != B.rows())
        throw std::runtime_error("matmul shape mismatch");

    int M = A.rows();
    int K = A.cols();
    int N = B.cols();

    Tensor C({M, N}); // zero initialized

    const int TILE_SIZE = 128;

    // Tiled outer loops — same as before
    for (int i0 = 0; i0 < M; i0 += TILE_SIZE) {
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE) {
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {

                int i_end = std::min(i0 + TILE_SIZE, M);
                int j_end = std::min(j0 + TILE_SIZE, N);
                int k_end = std::min(k0 + TILE_SIZE, K);

                for (int i = i0; i < i_end; i++) {
                    for (int k = k0; k < k_end; k++) {
                        float a_ik = A(i, k); // load once, reuse across j

                        // Broadcast a_ik into all 4 lanes of a NEON register
                        // e.g. if a_ik = 3.0, va = [3.0, 3.0, 3.0, 3.0]
                        float32x4_t va = vdupq_n_f32(a_ik);

                        // Get raw pointers for fast NEON loads/stores
                        const float* b_row = &B.data[k * N + j0];
                        float* c_row = &C.data[i * N + j0];

                        int j = 0;
                        int j_len = j_end - j0;

                        // NEON loop: process 4 columns of C at once
                        for (; j + 4 <= j_len; j += 4) {
                            float32x4_t vb = vld1q_f32(b_row + j); // load B[k][j..j+3]
                            float32x4_t vc = vld1q_f32(c_row + j); // load C[i][j..j+3]
                            vc = vfmaq_f32(vc, va, vb);            // C += a_ik * B
                            vst1q_f32(c_row + j, vc);              // store back
                        }

                        // Scalar tail: handle remaining columns (j_len % 4)
                        for (; j < j_len; j++) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
    return C;
}

// --- Bias add ---
// Adds a 1D bias vector to every row of a 2D tensor
// out[i][j] = in[i][j] + bias[j]
inline Tensor add_bias(const Tensor& input, const Tensor& bias) {
    if (input.ndim() != 2 || bias.ndim() != 1)
        throw std::runtime_error("add_bias expects 2D input and 1D bias");
    if (input.cols() != bias.num_elements())
        throw std::runtime_error("add_bias: input cols must match bias size");

    Tensor out = input; // copy
    int M = input.rows();
    int N = input.cols();
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            out(i, j) += bias[j];
    return out;
}
