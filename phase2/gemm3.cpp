// =============================================================================
// GEMM v2 — cache blocking / tiling.  The prediction was wrong, and that is
// the point of this file.
//
// WHY THIS EXISTS
//   gemm2.cpp (ikj) reached 28.23 GFLOP/s at N=1024, and the diagnosis was
//   that it was bandwidth-bound: ikj reads the whole of B once per row of C,
//   4.29 GB of traffic, which at the measured 62 GB/s accounts for 69 of its
//   76 ms. Tiling should cut that traffic by roughly the block size.
//
// THE PREDICTION, WRITTEN BEFORE THE CODE
//   20-40 ms at N=1024, i.e. 55-105 GFLOP/s.  A 2-4x improvement.
//
// WHAT ACTUALLY HAPPENED
//   BLOCK      8 ->   8.93 GFLOP/s
//   BLOCK     16 ->  11.33
//   BLOCK     32 ->  14.28
//   BLOCK     64 ->  20.05
//   BLOCK    128 ->  23.57
//   untiled ikj ->  28.23     <- still the fastest
//
//   Blocking was slower at every block size, and performance rose
//   monotonically as the block grew — i.e. the closer the tiled version got
//   to NOT tiling, the better it did.
//
// WHY THE PREDICTION WAS WRONG
//   The bandwidth argument used the DRAM figure for data that never goes to
//   DRAM. B is 4 MB and L2 is 16 MB, so after the first pass B simply lives
//   in L2 and every re-read is an L2 hit, not a 62 GB/s DRAM transfer. The
//   agreement between 69 ms predicted and 76 ms measured was a coincidence.
//
//   Lesson: check which level of the hierarchy actually serves the traffic
//   before multiplying by a bandwidth.
//
// WHY TILING ACTIVELY HURT
//   Tiling j shortens the innermost loop, and short vectorised loops do not
//   amortise their prologue and epilogue. At BLOCK=8 the inner loop is two
//   NEON vectors; at BLOCK=128 it is thirty-two; untiled it is 256. The
//   measured GFLOP/s follows that ordering exactly.
//
//   The same effect was already visible in gemm2.cpp, where ikj managed only
//   8.85 GFLOP/s at N=64 and 28.23 at N=1024 — for the same reason.
//
// SO WHAT IS THE REAL LIMIT?  (next hypothesis, untested)
//   Look at the ikj inner loop:  C[i*N+j] += a * B[k*N+j]
//   Per element that is: load B, load C, FMA, store C — three memory
//   operations for one FMA. The FMA units are idle waiting on load/store
//   ports, which is why 28 GFLOP/s out of a ~112 GFLOP/s peak.
//
//   Cache blocking cannot fix that; it changes where data comes from, not
//   how many memory ops per FLOP the loop issues. REGISTER blocking can:
//   accumulate several C values in registers across an unrolled i, so one
//   load of B feeds several FMAs and C never leaves registers inside the
//   inner loop.
//
//   Next prediction to test: a 4x1 or 4x4 register-blocked micro-kernel
//   should beat 28 GFLOP/s substantially, where cache tiling did not.
//
// NOTE ON CORRECTNESS
//   The checksum is still accumulated in float and is identical across block
//   sizes, which is suspicious rather than reassuring — tiling changes the
//   order in which terms reach C, so exact agreement suggests the checksum
//   has lost enough precision to be insensitive. Move it to double and
//   compare with a relative tolerance before trusting it further.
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



/**
phase2 git:(main) ✗ clang++ -O3 -std=c++20 gemm3.cpp -o gemm3
./gemm3

========== BLOCK = 8 ==========
N =   64 | median = 0.000264208 s |   1.98 GFLOP/s | checksum = 65537.461
N =  128 | median = 0.001482791 s |   2.83 GFLOP/s | checksum = 521090.938
N =  256 | median = 0.005545209 s |   6.05 GFLOP/s | checksum = 4205879.500
N =  512 | median = 0.028239959 s |   9.51 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.240433458 s |   8.93 GFLOP/s | checksum = 268528384.000

========== BLOCK = 16 ==========
N =   64 | median = 0.000042375 s |  12.37 GFLOP/s | checksum = 65537.461
N =  128 | median = 0.000318584 s |  13.17 GFLOP/s | checksum = 521090.938
N =  256 | median = 0.002608708 s |  12.86 GFLOP/s | checksum = 4205879.500
N =  512 | median = 0.021111750 s |  12.71 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.189461833 s |  11.33 GFLOP/s | checksum = 268528384.000

========== BLOCK = 32 ==========
N =   64 | median = 0.000035583 s |  14.73 GFLOP/s | checksum = 65537.461
N =  128 | median = 0.000284041 s |  14.77 GFLOP/s | checksum = 521090.938
N =  256 | median = 0.002317292 s |  14.48 GFLOP/s | checksum = 4205879.500
N =  512 | median = 0.018440583 s |  14.56 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.150428583 s |  14.28 GFLOP/s | checksum = 268528384.000

========== BLOCK = 64 ==========
N =   64 | median = 0.000020792 s |  25.22 GFLOP/s | checksum = 65537.461
N =  128 | median = 0.000167959 s |  24.97 GFLOP/s | checksum = 521090.938
N =  256 | median = 0.001354042 s |  24.78 GFLOP/s | checksum = 4205879.500
N =  512 | median = 0.012147875 s |  22.10 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.107091375 s |  20.05 GFLOP/s | checksum = 268528384.000

========== BLOCK = 128 ==========
N =   64 | median = 0.000021584 s |  24.29 GFLOP/s | checksum = 65537.461
N =  128 | median = 0.000119167 s |  35.20 GFLOP/s | checksum = 521090.938
N =  256 | median = 0.001076500 s |  31.17 GFLOP/s | checksum = 4205879.500
N =  512 | median = 0.010142417 s |  26.47 GFLOP/s | checksum = 33619132.000
N = 1024 | median = 0.091097875 s |  23.57 GFLOP/s | checksum = 268528384.000
➜  phase2 git:(main) ✗ 




gemm3.cpp — V2: tiled ii → kk → jj

Structure:

ii
  kk
    jj
      i
        k
          j

with the same inner:

C[i*N+j] += A[i*N+k] * B[k*N+j];

The idea was to see whether square cache blocking improves on the already-fast i-k-j.

N=1024
BLOCK	GFLOP/s
8	8.00
16	12.23
32	14.42
64	19.94
128	23.53
1024	28.22

This produced a very clear pattern:

larger BLOCK → faster

And:

BLOCK = 1024 = N

means essentially one tile, so it collapses back to ordinary i-k-j.

Result:

28.22 GFLOP/s

which matches gemm2:

28.23 GFLOP/s

That was a good control experiment.

N=2048

We also pushed beyond the ~12 MB total working set of N=1024.

For the smaller block run:

BLOCK	GFLOP/s
8	5.03
16	10.49
32	12.90
64	16.05
128	~19.2

Then the larger block experiment:

BLOCK	GFLOP/s
128	19.15
256	20.20
512	21.77
1024	23.19
2048	27.02

Again:

BLOCK=N

won.

gemm3 conclusion

Simple square tiling with:

ii → kk → jj

did not beat untiled i-k-j.

Smaller blocks actually hurt.

Likely costs included:

extra tile loops
more loop setup
shorter j loops
more branching/bounds handling
insufficient additional cache reusegemm3.cpp — V2: tiled ii → kk → jj

Structure:

ii
  kk
    jj
      i
        k
          j

with the same inner:

C[i*N+j] += A[i*N+k] * B[k*N+j];

The idea was to see whether square cache blocking improves on the already-fast i-k-j.

N=1024
BLOCK	GFLOP/s
8	8.00
16	12.23
32	14.42
64	19.94
128	23.53
1024	28.22

This produced a very clear pattern:

larger BLOCK → faster

And:

BLOCK = 1024 = N

means essentially one tile, so it collapses back to ordinary i-k-j.

Result:

28.22 GFLOP/s

which matches gemm2:

28.23 GFLOP/s

That was a good control experiment.

N=2048

We also pushed beyond the ~12 MB total working set of N=1024.

For the smaller block run:

BLOCK	GFLOP/s
8	5.03
16	10.49
32	12.90
64	16.05
128	~19.2

Then the larger block experiment:

BLOCK	GFLOP/s
128	19.15
256	20.20
512	21.77
1024	23.19
2048	27.02

Again:

BLOCK=N

won.

gemm3 conclusion

Simple square tiling with:

ii → kk → jj

did not beat untiled i-k-j.

Smaller blocks actually hurt.

Likely costs included:

extra tile loops
more loop setup
shorter j loops
more branching/bounds handling
insufficient additional cache reuse
 */