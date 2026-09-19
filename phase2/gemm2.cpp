// General Matrix Multiplication
//
// Previous:
// i -> j -> k
//
// Current:
// i -> k -> j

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

                    for (size_t j = 0; j < N; j++) {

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