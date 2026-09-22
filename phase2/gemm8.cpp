// for n threads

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
    int N,
    int num_threads
) {

    // Avoid creating more threads than rows.
    num_threads = std::min(num_threads, N);

    int base_rows = N / num_threads;
    int remainder = N % num_threads;

    vector<thread> threads;

    // for(int i=0; i<N; i += t_size) {

    //Instead of looping over rows loop over threads becase N = 1024
    // num_threads = 6 t_size = 1024 / 6 = 170 Your ranges become: T0: [0,    170)
    // T1: [170,  340)
    // T2: [340,  510)
    // T3: [510,  680)
    // T4: [680,  850)
    // T5: [850, 1020)
    // T6: [1020,1190)  ← problem You wanted 6 threads.

    // You accidentally created 7. end_i = 1190 but out end is N = 1024

    for (int t = 0; t < num_threads; t++) {
        // std::thread t(
        //     gemm_range,
        //     A,
        //     B,
        //     C,
        //     N,
        //     i,
        //     i+t_size
        // );

        // threads.push_back(std::move(t));

        int start_i = t * base_rows + std::min(t, remainder);
        int end_i = start_i + base_rows + (t < remainder ? 1 : 0);

        threads.emplace_back(
            gemm_range,
            A,
            B,
            C,
            N,
            start_i,
            end_i
        );
    }

    for (thread& t : threads) {
        t.join();
    }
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

            gemm_mt(A.data(), B.data(), C.data(), N, 16);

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
phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm8.cpp -o gemm8
./gemm8 --- 1 thread
N = 64 | median = 0.000108209 s | 4.85 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000537667 s | 7.80 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.002856625 s | 11.75 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.010642709 s | 25.22 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.076156958 s | 28.20 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm8.cpp -o gemm8
./gemm8 --- 2 thread
N = 64 | median = 0.000068583 s | 7.64 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000263708 s | 15.91 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.001900334 s | 17.66 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.006752417 s | 39.75 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.042225125 s | 50.86 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm8.cpp -o gemm8
./gemm8 --- 4 thread
N = 64 | median = 0.000097750 s | 5.36 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000197167 s | 21.27 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.001376667 s | 24.37 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.004258250 s | 63.04 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.024763208 s | 86.72 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm8.cpp -o gemm8
./gemm8. --- 8 thread
N = 64 | median = 0.000109458 s | 4.79 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000146375 s | 28.65 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.000665250 s | 50.44 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.002719209 s | 98.72 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.017971708 s | 119.49 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm8.cpp -o gemm8
./gemm8. --- 8 thread
N = 64 | median = 0.000365000 s | 1.44 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000376250 s | 11.15 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.000870000 s | 38.57 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.002954792 s | 90.85 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.018740750 s | 114.59 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ 
*/