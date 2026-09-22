// =============================================================================
// GEMM v0 — naive i -> j -> k.  The baseline to be embarrassed by.
//
// WHY THIS EXISTS
//   Phase 2 is not about matrix multiplication. It is about installing one
//   habit before CUDA arrives:
//
//       predict -> measure -> find the limiting resource -> change one thing
//       -> measure again -> explain the difference
//
//   This file is step one of that loop: an honest, slow starting number that
//   every later version is measured against. Optimising without a trustworthy
//   baseline is just guessing with extra steps.
//
// WHAT IT MEASURES
//   C = A * B for square float matrices, timed at N = 64 .. 1024, reported as
//   GFLOP/s (2N^3 / seconds) rather than seconds, so sizes are comparable.
//
// WHY THE LOOP ORDER IS THE POINT
//   The inner loop walks k, so it reads:
//
//       A[i*N + k]   consecutive k  -> contiguous, one cache line serves 32
//       B[k*N + j]   consecutive k  -> jumps N floats, a new line every step
//
//   B is therefore read down a column in row-major memory. On this machine a
//   cache line is 128 bytes, so ~97% of every line fetched for B is thrown
//   away. Identical arithmetic to every other ordering; far worse memory cost.
//
//   Clang also refuses to vectorise this loop: B is strided, and the inner
//   loop carries a reduction dependency on `sum`.
//
// HOW THE BENCHMARK EARNS TRUST
//   - every size runs in ONE binary, so N is a runtime value and clang cannot
//     specialise each size differently (an earlier version recompiled per N
//     and was comparing five different programs)
//   - 7 repeats, median reported
//   - allocation and initialisation sit outside the timed region
//   - the checksum consumes C so the optimiser cannot delete the work
//
// RESULT ON THIS MACHINE (M2, single core)
//   N=1024 -> 1.83 GFLOP/s, roughly 1.6% of the ~112 GFLOP/s a P-core can do.
//   See gemm2.cpp for what fixing only the loop order is worth.
// =============================================================================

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


/**
 phase2 git:(main) clang++ -O3 -std=c++20 gemm.cpp -o gemm 
./gemm 
N = 64 | median = 0.000463583 s | 1.13 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.003773708 s | 1.11 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.015106000 s | 2.22 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.136586333 s | 1.97 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 1.197425584 s | 1.79 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ 

 */


/*
 gemm.cpp — V0: naive i → j → k

Core structure:

for (i)
    for (j) {
        float sum = 0;

        for (k)
            sum += A[i*N+k] * B[k*N+j];

        C[i*N+j] = sum;
    }

Memory behavior:

A[i*N+k] → contiguous
B[k*N+j] → strided by N floats

At N=1024, B jumps:

1024 floats × 4 bytes = 4096 bytes

every inner-loop iteration.

Median results
N	Time	GFLOP/s
64	0.000319750 s	1.64
128	0.002535125 s	1.65
256	0.014929125 s	2.25
512	0.135544167 s	1.98
1024	1.175084375 s	1.83

Compiler result for the important k loop:

vectorization is not beneficial

So:

poor B locality
+
reduction dependency on sum
+
no SIMD vectorization
V0 conclusion

Baseline at N=1024:

~1.83 GFLOP/s
 */