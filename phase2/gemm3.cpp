// General Matrix Multiplication
// Tiled i -> k -> j

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

using namespace std;

int main() {

    vector<size_t> sizes = {
        64, 128, 256, 512, 1024
    };

    vector<size_t> block_sizes = {
        8, 16, 32, 64, 128
    };

    const int REPEATS = 7;

    for (size_t BLOCK : block_sizes) {

        printf("\n========== BLOCK = %zu ==========\n", BLOCK);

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

                // Because tiled ikj uses +=
                fill(C.begin(), C.end(), 0.0f);

                auto start = chrono::steady_clock::now();

                for (size_t ii = 0; ii < N; ii += BLOCK) {

                    size_t i_end =
                        min(ii + BLOCK, N);

                    for (size_t kk = 0; kk < N; kk += BLOCK) {

                        size_t k_end =
                            min(kk + BLOCK, N);

                        for (size_t jj = 0; jj < N; jj += BLOCK) {

                            size_t j_end =
                                min(jj + BLOCK, N);

                            for (size_t i = ii; i < i_end; i++) {

                                for (size_t k = kk; k < k_end; k++) {

                                    float a =
                                        A[i * N + k];

                                    for (size_t j = jj;
                                         j < j_end;
                                         j++) {

                                        C[i * N + j] +=
                                            a * B[k * N + j];
                                    }
                                }
                            }
                        }
                    }
                }

                auto end =
                    chrono::steady_clock::now();

                double seconds =
                    chrono::duration<double>(
                        end - start
                    ).count();

                timings.push_back(seconds);

                // Consume C so compiler cannot remove GEMM.
                float checksum = 0.0f;

                for (float value : C) {
                    checksum += value;
                }

                final_checksum = checksum;
            }

            sort(timings.begin(), timings.end());

            double median_seconds =
                timings[timings.size() / 2];

            double flops =
                2.0 *
                static_cast<double>(N) *
                N *
                N;

            double gflops =
                flops /
                median_seconds /
                1e9;

            printf(
                "N = %4zu | median = %.9f s | %6.2f GFLOP/s | checksum = %.3f\n",
                N,
                median_seconds,
                gflops,
                final_checksum
            );
        }
    }
}