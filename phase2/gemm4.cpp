#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

using namespace std;

int main() {

    vector<size_t> sizes = {
        // 64, 128, 256, 512, 1024
        2048
    };

    vector<size_t> block_sizes = {
         128, 256, 512, 1024, 2048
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

                    size_t i_end = min(ii + BLOCK, N);

                    for (size_t jj = 0; jj < N; jj += BLOCK) {

                        size_t j_end = min(jj + BLOCK, N);

                        for (size_t kk = 0; kk < N; kk += BLOCK) {

                            size_t k_end = min(kk + BLOCK, N);

                            for (size_t i = ii; i < i_end; i++) {

                                for (size_t k = kk; k < k_end; k++) {

                                    float a = A[i * N + k];

                                    for (size_t j = jj; j < j_end; j++) {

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



/**
gemm4.cpp — V3: tiled ii → jj → kk

We changed only the tile traversal order.

Previous:

ii → kk → jj

New:

ii → jj → kk

The hypothesis was:

keep one C tile active while processing its different kk contributions.

Structure:

ii
  jj
    kk
      i
        k
          j
N=2048
BLOCK	GFLOP/s
128	19.13
256	20.39
512	21.12
1024	23.00
2048	26.75

Compare against gemm3:

BLOCK	ii→kk→jj	ii→jj→kk
128	19.15	19.13
256	20.20	20.39
512	21.77	21.12
1024	23.19	23.00
2048	27.02	26.75

Essentially no meaningful improvement.

Compiler check for the blocked inner loop:

vectorized loop
vectorization width: 4
interleaved count: 4

So the tiled slowdown was not because we lost SIMD.

Both gemm2 and gemm4 have:

SIMD width 4
interleave 4
Entire GEMM ladder so far
gemm.cpp
naive i-j-k
N=1024
~1.83 GFLOP/s
        │
        │ loop reorder
        ▼
gemm2.cpp
i-k-j
N=1024
~28.23 GFLOP/s
~15.4× speedup
        │
        │ simple square tiling
        ▼
gemm3.cpp
ii-kk-jj
smaller blocks slower
BLOCK=N returns ~untiled performance
        │
        │ change tile traversal
        ▼
gemm4.cpp
ii-jj-kk
almost same result as gemm3
still SIMD vectorized
Most important lessons

The first major discovery was that loop order matters enormously:

same algorithm
same Big-O
same approximate FLOPs
different memory access
→ 15× performance difference

The second was that source-level memory changes can affect compiler behavior too:

i-j-k
→ compiler rejected SIMD

i-k-j
→ SIMD width 4, interleave 4

The third was that:

tiling is not automatically an optimization.

Our simple square blocking added overhead without improving reuse enough to beat the already-good i-k-j access pattern.

And perhaps the most important performance-engineering lesson:

hypothesis
→ implementation
→ benchmark
→ compiler inspection
→ accept or reject hypothesis

We didn't keep tiling just because optimized GEMMs are known to use tiling. Our measurements showed that our particular implementation of tiling was worse, so we accepted the data.

Current champion

For the code we've written:

gemm2.cpp
i → k → j
~28 GFLOP/s

is still the best implementation.

That is the baseline we should use for the upcoming explicit SIMD/NEON experiment.



 phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm4.cpp -o gemm4 
./gemm4

========== BLOCK = 128 ==========
N = 2048 | median = 0.923889333 s |  18.60 GFLOP/s | checksum = 2147759360.000

========== BLOCK = 256 ==========
N = 2048 | median = 0.844286750 s |  20.35 GFLOP/s | checksum = 2147759360.000

========== BLOCK = 512 ==========
N = 2048 | median = 0.835387208 s |  20.57 GFLOP/s | checksum = 2147759360.000

========== BLOCK = 1024 ==========
N = 2048 | median = 0.776248416 s |  22.13 GFLOP/s | checksum = 2147759360.000

========== BLOCK = 2048 ==========
N = 2048 | median = 0.627126083 s |  27.39 GFLOP/s | checksum = 2147759360.000

 */