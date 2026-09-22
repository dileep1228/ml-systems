// =============================================================================
// GEMM v1 — reordered i -> k -> j.  Same arithmetic, 15.4x faster.
//
// WHY THIS EXISTS
//   To demonstrate, with numbers, that runtime is not decided by operation
//   count. This file performs exactly the same 2N^3 floating-point operations
//   as gemm.cpp, is the same O(N^3), and computes the same result — and is
//   about fifteen times faster at N = 1024.
//
//   The only change is which array the innermost loop walks.
//
// WHAT CHANGED
//   Hoisting A[i*N + k] into a scalar and looping over j means the inner loop
//   reads and writes contiguously:
//
//       B[k*N + j]   consecutive j -> contiguous
//       C[i*N + j]   consecutive j -> contiguous
//       a            loop-invariant, lives in a register
//
//   Two consequences. Cache lines are now fully used instead of ~3% used. And
//   because each j is an independent output element, there is no reduction
//   dependency, so clang vectorises the loop (width 4, interleave 4).
//
//   Cost: C is now accumulated into with +=, so it MUST be zeroed before every
//   timed run. Forgetting that produces results that grow with each repeat.
//
// RESULT ON THIS MACHINE (M2, single core)
//   N=1024 -> 28.23 GFLOP/s, about 25% of peak.  ijk was 1.83.
//
// WHAT LIMITS IT NOW — the reason blocking is next
//   This ordering still reads the WHOLE of B once for every row of C:
//
//       B                  = 4.2 MB
//       read N=1024 times  = 4.29 GB of traffic
//       at 62 GB/s         = 69 ms
//       measured             76 ms
//
//   So ~91% of the runtime is explained by B traffic alone. This is no longer
//   a cache-line-utilisation problem; it is a data-reuse problem, and tiling
//   is what fixes it. Predicted blocked runtime: 20-40 ms (55-105 GFLOP/s).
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


/**
➜  phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm2.cpp -o gemm2
./gemm2
N = 64 | median = 0.000046500 s | 11.28 GFLOP/s | checksum = 65537.461
N = 128 | median = 0.000390125 s | 10.75 GFLOP/s | checksum = 521090.938
N = 256 | median = 0.002958792 s | 11.34 GFLOP/s | checksum = 4205879.500
N = 512 | median = 0.010672875 s | 25.15 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.077269708 s | 27.79 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) 

gemm2.cpp — V1: reordered i → k → j

Core:

for (i)
    for (k) {

        float a = A[i*N+k];

        for (j)
            C[i*N+j] += a * B[k*N+j];
    }

Now the inner loop has:

A → one scalar reused
B → contiguous
C → contiguous
Median results
N	Time	GFLOP/s
64	0.000059250 s	8.85
128	0.000498250 s	8.42
256	0.002917375 s	11.50
512	0.010696291 s	25.10
1024	0.076069042 s	28.23

Compiler said:

vectorized loop
vectorization width: 4
interleaved count: 4

So the new memory pattern also made SIMD profitable.

Speedup over gemm.cpp

At N=1024:

gemm.cpp   = 1.83 GFLOP/s
gemm2.cpp  = 28.23 GFLOP/s

About:

15.4× faster

without changing:

O(N³)
~2N³ FLOPs

This has been the biggest optimization so far.

 */