# Phase 2 — GEMM Performance Notes

## Goal

Build and optimize a simple CPU GEMM implementation while learning:

- matrix multiplication
- row-major memory layout
- contiguous vs strided memory access
- benchmark design
- compiler dead-code elimination
- FLOPs and GFLOP/s
- loop reordering
- cache locality
- DRAM
- SIMD/vectorization
- compiler vectorization diagnostics

---

# 1. What is GEMM?

GEMM stands for:

**General Matrix Multiplication**

For square matrices:

\[
C = A \times B
\]

Each output element is:

\[
C[i][j] = \sum_k A[i][k] \times B[k][j]
\]

For example:

```text
A row i      B column j

[a b c]   dot   [x
                  y
                  z]

C[i][j] = a*x + b*y + c*z
```

Example:

```text
A =
1 2 3
4 5 6
7 8 9

B =
1 2 3
4 5 6
7 8 9
```

Then:

```text
C[0][0]
= 1*1 + 2*4 + 3*7
= 30
```

---

# 2. Why use a flat `vector<float>`?

Initial tiny correctness experiments can use:

```cpp
vector<vector<float>>
```

but this does **not** guarantee that the whole matrix is one contiguous allocation.

For performance experiments, use:

```cpp
vector<float> A(N * N);
vector<float> B(N * N);
vector<float> C(N * N, 0.0f);
```

This creates predictable row-major storage.

---

# 3. Converting 2D matrix coordinates to 1D memory

For a row-major `N x N` matrix:

```text
index = row * N + column
```

So:

```cpp
A[i][k]
```

becomes:

```cpp
A[i * N + k]
```

and:

```cpp
B[k][j]
```

becomes:

```cpp
B[k * N + j]
```

and:

```cpp
C[i][j]
```

becomes:

```cpp
C[i * N + j]
```

## Example

For:

```text
N = 4
```

the matrix:

```text
a00 a01 a02 a03
a10 a11 a12 a13
a20 a21 a22 a23
a30 a31 a32 a33
```

is stored as:

```text
index: 0   1   2   3   4   5   6   7   8 ...
       a00 a01 a02 a03 a10 a11 a12 a13 a20 ...
```

To access:

```text
row = 2
column = 3
```

calculate:

```text
2 * 4 + 3 = 11
```

so:

```cpp
A[2 * N + 3]
```

accesses `A[2][3]`.

---

# 4. Why use `float`?

We are studying ML/numerical-computing performance, where floating-point computation is central.

Common ML numerical types include:

```text
FP32
FP16
BF16
FP8
```

Quantized inference may also use:

```text
INT8
INT4
```

For this CPU GEMM experiment we use:

```cpp
float
```

which is typically 32-bit floating point.

Do not use:

```cpp
long long sum
```

for floating-point accumulation.

That would convert floating-point results back to integers during accumulation and lose fractional values.

Correct:

```cpp
float sum = 0.0f;
```

---

# 5. Deterministic matrix initialization

Use pseudo-random values, but use a fixed seed:

```cpp
mt19937 gen(42);
uniform_real_distribution<float> dist(0.0f, 1.0f);

for (size_t i = 0; i < N * N; i++) {
    A[i] = dist(gen);
    B[i] = dist(gen);
}
```

Why fixed seed?

```text
same input values
→ same workload
→ easier correctness checking
→ easier benchmark comparison
```

Do not include random initialization in the timed region.

---

# 6. Naive GEMM: `i-j-k`

The first correct implementation was:

```cpp
for (size_t i = 0; i < N; i++) {

    for (size_t j = 0; j < N; j++) {

        float sum = 0.0f;

        for (size_t k = 0; k < N; k++) {
            sum += A[i * N + k] * B[k * N + j];
        }

        C[i * N + j] = sum;
    }
}
```

This directly computes one output element at a time.

For a fixed `(i, j)`:

```text
C[i][j]
=
A[i][0] * B[0][j]
+
A[i][1] * B[1][j]
+
A[i][2] * B[2][j]
+
...
```

---

# 7. Memory access pattern of `i-j-k`

The inner loop changes `k`.

For `A`:

```cpp
A[i * N + k]
```

the accesses are:

```text
A[i*N + 0]
A[i*N + 1]
A[i*N + 2]
A[i*N + 3]
...
```

These are contiguous.

Good spatial locality.

For `B`:

```cpp
B[k * N + j]
```

the accesses are:

```text
B[0*N + j]
B[1*N + j]
B[2*N + j]
B[3*N + j]
...
```

Each access jumps by:

```text
N * sizeof(float)
```

Since:

```text
sizeof(float) = 4 bytes
```

the stride is:

```text
N = 64    -> 256 bytes
N = 128   -> 512 bytes
N = 256   -> 1024 bytes
N = 512   -> 2048 bytes
N = 1024  -> 4096 bytes
```

At `N = 1024`, every consecutive `B` access jumps by 4 KB.

This is poor spatial locality.

It is closely related to the earlier stride/cache experiment.

---

# 8. Timing GEMM with `std::chrono`

Use:

```cpp
auto start = chrono::steady_clock::now();

// GEMM

auto end = chrono::steady_clock::now();

double seconds =
    chrono::duration<double>(end - start).count();
```

Only time GEMM.

Do not include:

- matrix allocation
- random initialization
- printing
- checksum computation

inside the timed region.

---

# 9. Why the first optimized benchmark reported `0.000000`

At `-O3`, the compiler may remove work whose result is never observed.

If `C` is calculated but never used, the compiler can reason:

```text
C is never observed
→ GEMM has no externally visible effect
→ remove GEMM
```

Then the benchmark effectively measures:

```cpp
start = now();
end = now();
```

which produces an almost-zero runtime.

This is called:

**dead-code elimination**

---

# 10. Preventing dead-code elimination with a checksum

After timing, consume `C`:

```cpp
float checksum = 0.0f;

for (float value : C) {
    checksum += value;
}
```

Then print it:

```cpp
printf("checksum = %.3f\n", checksum);
```

The checksum is outside the timed region.

Now:

```text
checksum depends on C
→ C must exist
→ GEMM must execute
```

---

# 11. FLOPs

FLOP means:

**Floating-Point Operation**

Example:

```cpp
a * b
```

is one floating-point multiplication:

```text
1 FLOP
```

and:

```cpp
sum + x
```

is one floating-point addition:

```text
1 FLOP
```

Our inner expression:

```cpp
sum += A[i * N + k] * B[k * N + j];
```

contains approximately:

```text
1 floating-point multiply
+
1 floating-point add
=
2 FLOPs
```

The index calculations:

```cpp
i * N + k
k * N + j
```

contain integer arithmetic.

They are not counted as FLOPs.

---

# 12. Why GEMM is approximately `2N^3` FLOPs

There are three nested loops:

```text
i -> N
j -> N
k -> N
```

so roughly:

```text
N * N * N = N^3
```

inner iterations.

Each performs approximately 2 FLOPs.

Therefore:

\[
FLOPs \approx 2N^3
\]

Strictly, the exact arithmetic count differs slightly because a dot product has one fewer addition than multiplication, but `2N^3` is the standard approximation used for GEMM performance.

---

# 13. GFLOP/s

GFLOP means:

```text
1 GFLOP = 1,000,000,000 floating-point operations
```

GFLOP/s means:

**billions of floating-point operations per second**

Formula:

```cpp
double flops =
    2.0 * static_cast<double>(N) * N * N;

double gflops =
    flops / seconds / 1e9;
```

Why use GFLOP/s?

Runtime answers:

```text
How long did this particular problem take?
```

GFLOP/s answers:

```text
How much floating-point work is this implementation sustaining per second?
```

This makes different GEMM implementations easier to compare.

---

# 14. Benchmark median instead of one run

Single timings can be distorted by:

- OS scheduling
- background applications
- CPU frequency changes
- cache state
- interrupts

Run each benchmark several times.

Example:

```cpp
const int REPEATS = 7;

vector<double> timings;
```

For each repeat:

```cpp
timings.push_back(seconds);
```

Then:

```cpp
sort(timings.begin(), timings.end());

double median_seconds =
    timings[timings.size() / 2];
```

For 7 values:

```text
index: 0 1 2 3 4 5 6
             ^
           median
```

Median is robust against one unusually slow run.

---

# 15. Correct naive `i-j-k` benchmark structure

```cpp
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
}
```

Because `C[i*N+j]` is assigned with `=`, every output element is overwritten during every repeat.

So `C` does not need to be cleared before each repeat in this version.

---

# 16. Loop reorder: `i-k-j`

We changed:

```text
i -> j -> k
```

to:

```text
i -> k -> j
```

Correct version:

```cpp
for (size_t i = 0; i < N; i++) {

    for (size_t k = 0; k < N; k++) {

        float a = A[i * N + k];

        for (size_t j = 0; j < N; j++) {

            C[i * N + j] +=
                a * B[k * N + j];
        }
    }
}
```

Important:

```cpp
C[i * N + j]
```

is correct.

A previous bug used:

```cpp
C[i * N + k]
```

which was mathematically wrong.

---

# 17. Why `i-k-j` still computes the same GEMM

For a fixed output:

```text
C[i][j]
```

as `k` changes:

```text
k = 0:
C[i][j] += A[i][0] * B[0][j]

k = 1:
C[i][j] += A[i][1] * B[1][j]

k = 2:
C[i][j] += A[i][2] * B[2][j]

...
```

So it still computes:

\[
C[i][j] = \sum_k A[i][k]B[k][j]
\]

The loop ordering changes when the updates happen, not the mathematical result.

---

# 18. Why `C` must be reset in `i-k-j`

The reordered implementation uses:

```cpp
C[i * N + j] += ...
```

So if we run it repeatedly without clearing `C`, the previous run remains.

Example:

```text
Run 1:
C = result

Run 2:
C = old result + result

Run 3:
C = 2 * old result + result
```

Therefore before each timed GEMM:

```cpp
fill(C.begin(), C.end(), 0.0f);
```

Do this before:

```cpp
auto start = ...
```

so clearing `C` is not part of the GEMM timing.

---

# 19. Memory behavior of `i-k-j`

Inside the innermost `j` loop:

```cpp
float a = A[i * N + k];

C[i * N + j] +=
    a * B[k * N + j];
```

As `j` changes:

```text
A[i*N+k]
same value
same value
same value
same value
```

`A` is reused.

For `B`:

```text
B[k*N + 0]
B[k*N + 1]
B[k*N + 2]
B[k*N + 3]
...
```

contiguous.

For `C`:

```text
C[i*N + 0]
C[i*N + 1]
C[i*N + 2]
C[i*N + 3]
...
```

also contiguous.

So:

```text
A: same value reused
B: contiguous
C: contiguous
```

This is much friendlier to the CPU.

---

# 20. Benchmark results

## Original `i-j-k`

Measured with 7-run median:

| N | Median Time | GFLOP/s |
|---:|---:|---:|
| 64 | 0.000319750 s | 1.64 |
| 128 | 0.002535125 s | 1.65 |
| 256 | 0.014929125 s | 2.25 |
| 512 | 0.135544167 s | 1.98 |
| 1024 | 1.175084375 s | 1.83 |

Checksums:

```text
64   -> 65537.461
128  -> 521090.938
256  -> 4205879.500
512  -> 33619132.000
1024 -> 268528384.000
```

---

## Reordered `i-k-j`

Measured with 7-run median:

| N | Median Time | GFLOP/s |
|---:|---:|---:|
| 64 | 0.000059250 s | 8.85 |
| 128 | 0.000498250 s | 8.42 |
| 256 | 0.002917375 s | 11.50 |
| 512 | 0.010696291 s | 25.10 |
| 1024 | 0.076069042 s | 28.23 |

Checksums:

```text
64   -> 65537.461
128  -> 521090.938
256  -> 4205879.500
512  -> 33619132.000
1024 -> 268528384.000
```

---

# 21. Speedup from loop reordering

| N | `i-j-k` GFLOP/s | `i-k-j` GFLOP/s | Approx Speedup |
|---:|---:|---:|---:|
| 64 | 1.64 | 8.85 | 5.4x |
| 128 | 1.65 | 8.42 | 5.1x |
| 256 | 2.25 | 11.50 | 5.1x |
| 512 | 1.98 | 25.10 | 12.7x |
| 1024 | 1.83 | 28.23 | 15.4x |

At `N = 1024`:

```text
i-j-k:
~1.175 s
~1.83 GFLOP/s

i-k-j:
~0.076 s
~28.23 GFLOP/s
```

Approximately:

```text
15.4x faster
```

without changing:

- the mathematical operation
- Big-O complexity
- approximate FLOP count

The main change was memory access order.

---

# 22. Why Big-O did not explain the speedup

Both implementations are:

\[
O(N^3)
\]

Both perform approximately:

\[
2N^3
\]

floating-point operations.

But real hardware performance depends on more than algorithmic complexity.

Important factors include:

```text
memory access pattern
cache locality
cache-line utilization
prefetching
compiler optimizations
SIMD/vectorization
instruction dependencies
register reuse
```

Two `O(N^3)` programs can have dramatically different runtimes.

---

# 23. What is DRAM?

DRAM means:

**Dynamic Random Access Memory**

In practical terms:

```text
DRAM = main system memory / RAM
```

Matrices allocated with:

```cpp
vector<float>
```

are ultimately backed by main memory.

The processor has a memory hierarchy:

```text
CPU registers
    ↓
L1 cache
    ↓
L2 cache
    ↓
deeper memory hierarchy
    ↓
DRAM
```

General idea:

```text
Registers  -> tiny, fastest
L1 cache   -> small, very fast
L2 cache   -> larger, slower
DRAM       -> much larger, much slower
```

The CPU tries to avoid going all the way to DRAM repeatedly.

Good locality helps keep useful data closer to the CPU.

---

# 24. Memory-bound behavior

If the CPU arithmetic units are ready to compute but data has not arrived yet, they may sit idle.

A workload limited mostly by data movement is called:

**memory-bound**

Conceptually:

```text
fast arithmetic hardware
        +
slow/inefficient data delivery
        =
CPU waits for data
```

This is why contiguous access, cache reuse, and tiling matter.

---

# 25. What is SIMD?

SIMD means:

**Single Instruction, Multiple Data**

Scalar computation conceptually does:

```text
1 + 5
2 + 6
3 + 7
4 + 8
```

one element at a time.

SIMD can conceptually operate on:

```text
[1 2 3 4]
+
[5 6 7 8]
=
[6 8 10 12]
```

multiple values at once.

SIMD uses CPU vector registers and vector arithmetic instructions.

---

# 26. Why the reordered loop is SIMD-friendly

The inner loop is:

```cpp
for (size_t j = 0; j < N; j++) {
    C[i * N + j] +=
        a * B[k * N + j];
}
```

Conceptually:

```text
C0 += a * B0
C1 += a * B1
C2 += a * B2
C3 += a * B3
```

These operations are:

- independent
- contiguous in `B`
- contiguous in `C`

The compiler can conceptually transform this into:

```text
Bvec = [B0 B1 B2 B3]
Cvec = [C0 C1 C2 C3]
Avec = [ a  a  a  a ]

Cvec = Cvec + Avec * Bvec
```

This is SIMD/vectorized computation.

---

# 27. Compiler vectorization diagnostics

Compile with:

```bash
clang++ -O3 -std=c++20 \
  -Rpass=loop-vectorize \
  -Rpass-missed=loop-vectorize \
  -Rpass-analysis=loop-vectorize \
  gemm.cpp -o gemm
```

---

# 28. Compiler result for `i-j-k`

Clang reported for the inner `k` loop:

```text
remark: the cost-model indicates that vectorization is not beneficial
```

So the naive `i-j-k` inner loop was **not vectorized**.

Two major reasons:

## Strided `B`

As `k` changes:

```text
B[j]
B[N+j]
B[2N+j]
B[3N+j]
...
```

The values are far apart in memory.

## Reduction dependency

The loop contains:

```cpp
sum += ...
```

Conceptually:

```text
sum1 = sum0 + x0
sum2 = sum1 + x1
sum3 = sum2 + x2
sum4 = sum3 + x3
```

Each update depends on the previous value.

This is a loop-carried reduction dependency.

Compilers can vectorize some reductions, but the combination of dependency and poor `B` access made Clang's cost model reject vectorization.

---

# 29. Compiler result for `i-k-j`

Clang reported:

```text
vectorized loop
(vectorization width: 4, interleaved count: 4)
```

for the inner `j` loop.

This confirms that loop reordering did more than improve cache behavior.

It also made SIMD vectorization profitable.

---

# 30. What does vectorization width 4 mean?

We use:

```cpp
float
```

A float is:

```text
32 bits
```

A 128-bit vector can hold:

```text
128 / 32 = 4 floats
```

So a SIMD instruction can conceptually process:

```text
[B0 B1 B2 B3]
```

together instead of one float at a time.

---

# 31. What does interleaved count 4 mean?

Clang also reported:

```text
interleaved count: 4
```

Conceptually the compiler may keep multiple vector operations in flight:

```text
vector 1 -> elements 0-3
vector 2 -> elements 4-7
vector 3 -> elements 8-11
vector 4 -> elements 12-15
```

So:

```text
SIMD width = 4
```

means one vector operation covers 4 floats.

While:

```text
interleave count = 4
```

means the compiler schedules several independent vector operations together.

Do not interpret it as one instruction handling 16 floats.

It is multiple vector instructions arranged to expose more instruction-level parallelism.

---

# 32. SIMD and the memory hierarchy together

A useful mental model:

```text
DRAM
 ↓
cache hierarchy
 ↓
CPU registers / vector registers
 ↓
SIMD arithmetic
```

SIMD cannot reach peak performance if data cannot be supplied efficiently.

So optimization has two major questions:

```text
1. Can data reach the processor efficiently?
   -> memory hierarchy / cache / DRAM / locality

2. Once data arrives, can we process many values efficiently?
   -> SIMD / arithmetic / vectorization
```

The earlier stride experiment mainly explored question 1.

The loop-reordered GEMM demonstrated both question 1 and question 2.

---

# 33. Why the `i-k-j` speedup is so large

The naive version had:

```text
strided B access
poor cache-line utilization
harder hardware prefetching
reduction dependency
compiler rejected SIMD
```

The reordered version had:

```text
contiguous B access
contiguous C access
A value reused
good spatial locality
better prefetchability
independent output elements
SIMD vectorization width 4
interleaving factor 4
```

Therefore the approximately 15x speedup at `N=1024` is not explained by one factor alone.

It comes from the interaction of:

```text
better memory access
+
better cache behavior
+
better compiler optimization
+
SIMD/vectorization
```

---

# 34. Benchmarking lessons learned

A performance benchmark should:

1. Use optimized compilation:

```bash
clang++ -O3 -std=c++20 ...
```

2. Keep input initialization outside the timed region.

3. Keep printing outside the timed region.

4. Make the result observable so the compiler cannot delete the computation.

5. Repeat measurements.

6. Prefer the median over one run.

7. Compare implementations using the same harness.

8. Verify correctness using checksums or reference outputs.

9. Inspect compiler diagnostics rather than guessing what optimization happened.

10. Change one important variable at a time when investigating performance.

---

# 35. Important bugs encountered

## Bug 1 — using 2D indexing on a flat vector

Wrong:

```cpp
A[i][k]
```

Correct:

```cpp
A[i * N + k]
```

---

## Bug 2 — loop bounds using `A.size()`

For a flat `N x N` matrix:

```text
A.size() = N * N
```

but rows and columns each have size:

```text
N
```

So GEMM loops must use:

```cpp
i < N
j < N
k < N
```

---

## Bug 3 — floating-point multiplication accumulated into `long long`

Wrong:

```cpp
long long sum = 0;
```

Correct:

```cpp
float sum = 0.0f;
```

---

## Bug 4 — printing too many rows

For flat matrix `C`:

```text
C.size() = N * N
```

but number of rows is only:

```text
N
```

Correct printing:

```cpp
for (size_t i = 0; i < N; i++) {
    for (size_t j = 0; j < N; j++) {
        printf("%.2f ", C[i * N + j]);
    }
    printf("\n");
}
```

---

## Bug 5 — compiler deleted unused GEMM

If `C` was never consumed, `-O3` could remove GEMM.

Fix:

```cpp
checksum += C[i];
```

outside the timed section.

---

## Bug 6 — incorrect `i-k-j` output index

Wrong:

```cpp
C[i * N + k] += ...
```

Correct:

```cpp
C[i * N + j] += ...
```

---

## Bug 7 — forgetting to clear `C` between `i-k-j` repeats

Because the reordered implementation uses:

```cpp
+=
```

reset:

```cpp
fill(C.begin(), C.end(), 0.0f);
```

before every timed repetition.

---

# 36. Current optimized `i-k-j` structure

```cpp
for (int repeat = 0; repeat < REPEATS; repeat++) {

    fill(C.begin(), C.end(), 0.0f);

    auto start = chrono::steady_clock::now();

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

    float checksum = 0.0f;

    for (float value : C) {
        checksum += value;
    }
}
```

---

# 37. Main takeaway

The major lesson from this GEMM stage:

> Performance is not determined only by the number of arithmetic operations.

The naive and reordered implementations both perform approximately:

\[
2N^3
\]

floating-point operations and are both:

\[
O(N^3)
\]

Yet the reordered version reached roughly:

```text
1.83 GFLOP/s -> 28.23 GFLOP/s
```

at `N=1024`.

That happened because the new access pattern maps much better to the actual hardware:

```text
source code
    ↓
compiler
    ↓
vectorization / machine instructions
    ↓
registers + SIMD
    ↓
cache hierarchy
    ↓
DRAM
```

Performance engineering means reasoning across this entire path.

---

# 38. Next Step — Blocking / Tiling

The next optimization is blocking/tiling.

Question:

> Even with contiguous accesses, can we keep small blocks of A, B, and C in cache and reuse them many times before they are evicted?

This introduces:

- cache reuse
- working-set sizing
- tiles/blocks
- multi-level loop nests
- choosing tile sizes experimentally
- interaction between cache locality and SIMD

This is the next stage after loop reordering.
