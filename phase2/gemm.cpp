// General Matrix Multiplication
// i -> j -> k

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

        for (size_t i = 0; i < N * N; i++) {
            A[i] = dist(gen);
            B[i] = dist(gen);
        }

        vector<double> timings;
        float final_checksum = 0.0f;

        for (int repeat = 0; repeat < REPEATS; repeat++) {

            auto start = chrono::steady_clock::now();

            for (size_t i = 0; i < N; i++) {

                for (size_t j = 0; j < N; j++) {

                    float sum = 0.0f;

                    for (size_t k = 0; k < N; k++) {
                        sum +=
                            A[i * N + k] *
                            B[k * N + j];
                    }

                    C[i * N + j] = sum;
                }
            }

            auto end = chrono::steady_clock::now();

            double seconds =
                chrono::duration<double>(end - start).count();

            timings.push_back(seconds);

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