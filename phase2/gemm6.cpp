
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>
#include <arm_neon.h>

using namespace std;

int main() {

    vector<size_t> sizes = {
        512, 1024, 2048
    };

    const int REPEATS = 7;

    for (size_t N : sizes) {

        vector<float> A(N * N);
        vector<float> B(N * N);
        vector<float> C(N * N, 0.0f);

        mt19937 gen(42);
        uniform_real_distribution<float> dist(0.0f, 1.0f);

        // Initialize A and B once.
        for (size_t i = 0; i < N * N; i++) {
            A[i] = dist(gen);
            B[i] = dist(gen);
        }

        vector<double> timings;

        float final_checksum = 0.0f;

        for (int repeat = 0; repeat < REPEATS; repeat++) {

            // IMPORTANT:
            // ikj uses +=, so C must start from zero every run.
            fill(C.begin(), C.end(), 0.0f);

            auto start = chrono::steady_clock::now();

            // i -> k -> j GEMM
            for (size_t i = 0; i < N; i++) {

                for (size_t k = 0; k < N; k++) {

                    float a = A[i * N + k];

                    size_t j = 0;

                    // for (size_t j = 0; j < N; j++) {

                    //     C[i * N + j] +=
                    //         a * B[k * N + j];
                    // }

                    float32x4_t a_vec = vdupq_n_f32(a);

                    for (; j + 16 <= N; j += 16) {

                        float32x4_t b0 = vld1q_f32(&B[k*N + j]);
                        float32x4_t b1 = vld1q_f32(&B[k*N + j + 4]);
                        float32x4_t b2 = vld1q_f32(&B[k*N + j + 8]);
                        float32x4_t b3 = vld1q_f32(&B[k*N + j + 12]);

                        float32x4_t c0 = vld1q_f32(&C[i*N + j]);
                        float32x4_t c1 = vld1q_f32(&C[i*N + j + 4]);
                        float32x4_t c2 = vld1q_f32(&C[i*N + j + 8]);
                        float32x4_t c3 = vld1q_f32(&C[i*N + j + 12]);

                        c0 = vfmaq_f32(c0, b0, a_vec);
                        c1 = vfmaq_f32(c1, b1, a_vec);
                        c2 = vfmaq_f32(c2, b2, a_vec);
                        c3 = vfmaq_f32(c3, b3, a_vec);

                        vst1q_f32(&C[i*N + j],      c0);
                        vst1q_f32(&C[i*N + j + 4],  c1);
                        vst1q_f32(&C[i*N + j + 8],  c2);
                        vst1q_f32(&C[i*N + j + 12], c3);
                    }

                    for (; j + 4 <= N; j += 4) {

                        float32x4_t b_vec =
                            vld1q_f32(&B[k * N + j]);

                        float32x4_t c_vec =
                            vld1q_f32(&C[i * N + j]);

                        c_vec =
                            vfmaq_f32(c_vec, b_vec, a_vec);

                        vst1q_f32(
                            &C[i * N + j],
                            c_vec
                        );
                    }

                    for (; j < N; j++) {
                        C[i * N + j] +=
                            a * B[k * N + j];
                    }
                }
            }

            auto end = chrono::steady_clock::now();

            double seconds =
                chrono::duration<double>(end - start).count();

            timings.push_back(seconds);

            // Consume C so optimizer cannot eliminate GEMM.
            float checksum = 0.0f;

            for (float value : C) {
                checksum += value;
            }

            final_checksum = checksum;
        }

        // Sort timings:
        // [slow, fast, ...] -> ascending order
        sort(timings.begin(), timings.end());

        // With 7 values:
        //
        // index: 0 1 2 3 4 5 6
        //              ^
        //            median
        double median_seconds =
            timings[timings.size() / 2];

        double flops =
            2.0 * static_cast<double>(N) * N * N;

        double gflops =
            flops / median_seconds / 1e9;

        printf(
            "N = %zu | median = %.9f s | %.2f GFLOP/s | checksum = %.3f\n",
            N,
            median_seconds,
            gflops,
            final_checksum
        );
    }
}


/**
SIMD + unrolling: Processing one 128-bit NEON vector handled 4 FP32 values but 
reached only ~11 GFLOP/s. Unrolling 4× exposed four independent SIMD operations
(16 FP32 values per iteration), increasing instruction-level parallelism and 
raising performance to ~27.4 GFLOP/s. This nearly matched Clang's auto-vectorized width=4, 
interleave=4 result (~28.3 GFLOP/s).


/gemm6
N = 512 | median = 0.011698167 s | 22.95 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.078342666 s | 27.41 GFLOP/s | checksum = 268528384.000
N = 2048 | median = 0.632385083 s | 27.17 GFLOP/s | checksum = 2147759360.000
➜  phase2 git:(main) ✗ 

*/