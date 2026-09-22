// for 2 threads

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>
#include <thread>

using namespace std;

void gemm_range(
    const float* A,
    const float* B,
    float* C,
    int N,
    int start_i,
    int end_i
) {

    for (size_t i = start_i; i < end_i; i++) {

        for (size_t k = 0; k < N; k++) {

            float a = A[i * N + k];

            for (size_t j = 0; j < N; j++) {

                C[i * N + j] +=
                    a * B[k * N + j];
            }
        }
    }

}


void gemm_mt(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int mid = N / 2;

    std::thread t1(
        gemm_range,
        A,
        B,
        C,
        N,
        0,
        mid
    );

    std::thread t2(
        gemm_range,
        A,
        B,
        C,
        N,
        mid,
        N
    );

    t1.join();
    t2.join();
}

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
            // for (size_t i = 0; i < N; i++) {

            //     for (size_t k = 0; k < N; k++) {

            //         float a = A[i * N + k];

            //         for (size_t j = 0; j < N; j++) {

            //             C[i * N + j] +=
            //                 a * B[k * N + j];
            //         }
            //     }
            // }

            // gemm_range(
            //     A.data(),
            //     B.data(),
            //     C.data(),
            //     N,
            //     0,
            //     N
            // );

            // add threading

            gemm_mt(A.data(), B.data(), C.data(), N);

            // int mid = N/2;

            // std::thread t1(gemm_range(A.data(), B.data(), C.data(), N, 0, mid));

            // std::thread t2(gemm_range(A.data(), B.data(), C.data(), N, mid, N));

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
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm7.cpp -o gemm7
./gemm7
N = 64 | median = 0.000076583 s | 6.85 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000328541 s | 12.77 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.001726833 s | 19.43 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.007164209 s | 37.47 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.041412417 s | 51.86 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ 
 */