# Phase 2 — Stride, Cache, Locality & Memory Hierarchy Notes

> Goal: learn CPU performance by **measuring first**, forming a hypothesis, changing one variable, and measuring again.

These notes capture the full stride/cache experiment from Phase 2, including the important measurements, conclusions, benchmarking mistakes we discovered, and the questions asked along the way.

---

# 1. What we were trying to discover

The original experiment was designed to discover—not merely memorize:

- cache lines
- spatial locality
- working-set size
- cache hierarchy effects
- why contiguous access matters
- the difference between latency and throughput
- how compiler optimization affects measurements
- how to design a trustworthy microbenchmark

The central performance-engineering loop was:

```text
Observation
    ↓
Hypothesis
    ↓
Prediction
    ↓
Experiment
    ↓
Measurement
    ↓
Update mental model
```

---

# 2. What is stride?

Stride is the distance between consecutive array accesses.

```cpp
for (size_t i = 0; i < N; i += stride) {
    sum += a[i];
}
```

Examples:

```text
stride = 1  → a[0], a[1], a[2], a[3], ...
stride = 2  → a[0], a[2], a[4], a[6], ...
stride = 4  → a[0], a[4], a[8], a[12], ...
stride = 16 → a[0], a[16], a[32], a[48], ...
```

For a normal 4-byte `int`:

```text
stride 1    = 4 bytes
stride 2    = 8 bytes
stride 4    = 16 bytes
stride 8    = 32 bytes
stride 16   = 64 bytes
stride 32   = 128 bytes
stride 4096 = 16384 bytes = 16 KB
```

---

# 3. First stride benchmark

The original benchmark used:

```cpp
const size_t N = 1 << 26;
std::vector<int> a(N, 1);
```

Since:

```text
N = 2^26 = 67,108,864 integers
sizeof(int) = 4 bytes
```

the array size is:

```text
67,108,864 × 4
= 268,435,456 bytes
= 256 MiB
```

The main loop was:

```cpp
for (size_t i = 0; i < N; i += stride) {
    sum += a[i];
}
```

We measured:

```text
ns/access = total_time_ns / number_of_accesses
```

rather than total time because each stride executes a different number of loop iterations.

---

# 4. Why `(N + stride - 1) / stride`?

The code used:

```cpp
size_t accesses = (N + stride - 1) / stride;
```

instead of:

```cpp
N / stride
```

because integer division rounds down.

Example:

```text
N = 10
stride = 4
```

Actual accesses:

```text
0
4
8
```

So there are 3 accesses.

But:

```text
10 / 4 = 2
```

with integer division.

The expression:

```cpp
(N + stride - 1) / stride
```

performs ceiling division for positive integers.

```text
(10 + 4 - 1) / 4
= 13 / 4
= 3
```

General pattern:

```cpp
(a + b - 1) / b
```

computes approximately:

```text
ceil(a / b)
```

without floating point.

---

# 5. Why must the result be consumed?

If the benchmark computes:

```cpp
long long sum = 0;

for (...) {
    sum += a[i];
}
```

but `sum` is never used, an optimizing compiler may decide the loop has no observable effect and remove some or all of it.

Then we may accidentally benchmark **nothing**.

So the result must remain observable, for example:

```cpp
printf("%lld\n", sum);
```

or another method that prevents dead-code elimination.

General lesson:

> Always verify that the benchmark is measuring the operation you think it is measuring.

---

# 6. Initial timing results

One early run looked roughly like:

```text
stride     1 → 0.39 ns/access
stride     2 → 0.13
stride     4 → 0.29
stride     8 → 0.57
stride    16 → 1.05
stride    32 → 2.89
stride    64 → 3.13
stride   128 → 3.80
stride   256 → 4.27
stride   512 → 4.20
stride  1024 → 4.04
stride  2048 → 4.41
stride  4096 → 4.81
```

The major structural observation was the jump around:

```text
stride 16 = 64 bytes
stride 32 = 128 bytes
```

---

# 7. Spatial locality

A CPU does not normally fetch only the exact 4-byte integer requested.

Memory moves through the cache hierarchy in larger chunks called **cache lines**.

Conceptually:

```text
Program asks for:

a[0]

CPU/cache receives a larger region:

[a[0] a[1] a[2] a[3] ... nearby values ...]
```

Therefore:

```text
a[0], a[1], a[2], a[3], ...
```

has strong **spatial locality**.

Nearby elements can reuse data that was already fetched.

Large strides use less of each fetched cache line.

---

# 8. Inferring the cache-line-sized effect

From the experiment:

```text
stride 16 = 64 bytes
stride 32 = 128 bytes
```

and the major timing increase occurred between them.

A 128-byte region holds:

```text
128 / 4 = 32 ints
```

Conceptually:

```text
cache line 0: a[0]  ... a[31]
cache line 1: a[32] ... a[63]
cache line 2: a[64] ... a[95]
```

With `stride = 16`:

```text
a[0]   → line 0
a[16]  → line 0

a[32]  → line 1
a[48]  → line 1
```

So we obtain roughly **two useful accesses per 128-byte region**.

With `stride = 32`:

```text
a[0]   → line 0
a[32]  → line 1
a[64]  → line 2
a[96]  → line 3
```

Now every access moves to a new cache-line-sized region.

That is why the transition between stride 16 and 32 was important.

---

# 9. Why performance mostly flattens after stride 32

After stride 32, the program is already getting roughly one useful `int` from each fetched cache-line-sized region.

For example:

```text
fetch 128 bytes
use 4 bytes
leave the rest unused
```

At stride 64:

```text
fetch a cache line
use one int
skip further
fetch another cache line
```

At stride 128:

```text
fetch a cache line
use one int
skip even further
fetch another cache line
```

From the point of view of cache-line utilization, both are already close to:

```text
1 useful int / fetched cache line
```

So increasing the stride further cannot destroy much more spatial locality.

This is why the curve stops doubling after stride 32.

---

# 10. Cache misses vs what the benchmark proves

A large stride does **not** automatically prove that every access misses every cache level.

The CPU can still use:

- hardware prefetching
- multiple outstanding memory requests
- cache hierarchy effects
- TLB caching
- memory-level parallelism

So the correct conclusion was:

> Large stride destroys cache-line reuse.

Not:

> Every large-stride access definitely misses L1 and L2.

That stronger claim requires performance counters or another experiment.

---

# 11. Reverse-order experiment

The stride order was reversed.

One run produced:

```text
stride 4096 → 2876.35 ns/access
stride 2048 → 5.86
...
stride 2    → 0.18
stride 1    → 0.08
```

The first measurement was wildly slower than everything afterward.

This showed that **benchmark position itself was influencing the result**.

The first workload was paying cold/startup effects that later tests did not.

This is why one-shot microbenchmarks are dangerous.

---

# 12. Warm-up

We added:

```cpp
long long warmup = 0;

for (size_t i = 0; i < N; i++) {
    warmup += a[i];
}
```

and made the result observable.

Important clarification:

> Warm-up touches the whole 256 MiB array, but it does **not** mean all 256 MiB remains in cache.

The caches are much smaller than 256 MiB.

As the warm-up loop progresses:

```text
early cache lines are loaded
        ↓
new lines arrive
        ↓
older lines are evicted
        ↓
the scan eventually reaches the end
```

Warm-up helps reduce effects such as:

- first-touch memory behavior
- cold page state
- cold TLB/page translations
- startup/transient effects

It does not turn 256 MiB into a cache-resident workload.

---

# 13. Repeated measurements and median

Instead of measuring each stride once, we ran each one multiple times.

A single result can be distorted by:

- scheduler interruptions
- background work
- CPU frequency changes
- other OS activity
- different core placement
- random transient effects

We stored measurements:

```cpp
vector<double> measurements;
```

then sorted them and used the median.

For 10 values:

```cpp
median = (measurements[4] + measurements[5]) / 2.0;
```

Example:

```text
4.01
4.02
4.05
4.06
4.08
4.09
4.11
4.12
4.14
31.70  ← outlier
```

The median is robust against that large outlier.

---

# 14. Better stabilized stride results

After warm-up and repeated measurements:

```text
stride     1 → 0.07 ns/access
stride     2 → 0.46
stride     4 → 0.46
stride     8 → 0.52
stride    16 → 1.03
stride    32 → 2.72
stride    64 → 3.15
stride   128 → 3.58
stride   256 → 3.79
stride   512 → 3.88
stride  1024 → 3.60
stride  2048 → 3.73
stride  4096 → 3.53
```

The structural transition around 16 → 32 survived the improved methodology.

But stride 1 still looked suspiciously fast.

---

# 15. Compiler vectorization experiment

We compiled using:

```bash
clang++ -O3 -std=c++20 \
  -Rpass=loop-vectorize \
  -Rpass-missed=loop-vectorize \
  -Rpass-analysis=loop-vectorize \
  stride.cpp -o stride
```

Clang reported:

```text
vectorized loop
vectorization width: 4
interleaved count: 4
```

Then vectorization was disabled:

```bash
clang++ -O3 \
  -fno-vectorize \
  -fno-slp-vectorize \
  -std=c++20 \
  stride.cpp -o stride_no_vec
```

Results:

```text
                 vectorized     no vectorization

stride 1            0.07              0.45
stride 2            0.46              0.45
stride 4            0.46              0.46
stride 8            0.52              0.52
stride 16           1.03              1.06
stride 32           2.72              2.74
```

This strongly supported the hypothesis that the extremely fast stride-1 path came from compiler SIMD/vectorization.

---

# 16. What vectorization width 4 means

Very roughly:

```text
vectorization width = 4
```

means a vector instruction can operate on four integer lanes at once.

Instead of conceptually:

```text
a0
a1
a2
a3
```

being processed separately, the compiler can use vector operations on:

```text
[a0 a1 a2 a3]
```

The reported interleaving also indicates the compiler can keep several independent vector operations active to improve throughput.

This introduced an important principle:

> Source code is not the final program.

The path is:

```text
C++ source
    ↓
compiler optimization
    ↓
machine instructions
    ↓
actual hardware behavior
```

Later, the GPU analogue becomes:

```text
CUDA / Triton
    ↓
compiler
    ↓
PTX
    ↓
SASS
    ↓
GPU
```

---

# 17. Latency vs throughput

The sequential/vectorized benchmark reached values such as:

```text
~0.07 ns per useful element
```

This does **not** mean RAM latency is 0.07 ns.

The CPU can overlap work using:

- SIMD
- pipelines
- out-of-order execution
- hardware prefetching
- multiple memory requests in flight

Definitions:

## Latency

How long one dependent operation takes.

## Throughput

How much work completes per unit time once many operations overlap.

A processor can have high individual memory latency but very high sequential-memory throughput.

This distinction will become fundamental on GPUs.

---

# 18. Page size

We checked:

```bash
getconf PAGESIZE
```

and got:

```text
16384
```

So the system page size is:

```text
16 KB
```

This is a separate granularity from a cache line.

Conceptually:

```text
cache-line-sized region ≈ 128 B
virtual memory page      = 16 KB
```

---

# 19. Why stride 4096 is special

For 4-byte integers:

```text
4096 × 4 bytes
= 16384 bytes
= 16 KB
= exactly one page
```

Therefore:

```cpp
for (size_t i = 0; i < N; i += 4096)
```

accesses approximately:

```text
one int from page 0
one int from page 1
one int from page 2
one int from page 3
...
```

So:

```text
stride 32
→ cache-line locality behavior

stride 4096
→ page/TLB behavior becomes more relevant
```

The extreme cold first result for stride 4096 was likely dominated by first-touch/page-translation/startup effects rather than ordinary cache-line behavior.

---

# 20. TLB concept

Programs normally use virtual addresses.

The CPU needs to translate:

```text
virtual address
      ↓
physical address
```

The TLB (Translation Lookaside Buffer) caches recent page translations.

Conceptually:

```text
CPU needs virtual page X
       ↓
translation already in TLB?
       ↓
yes → proceed quickly

no
 ↓
additional page-table work
```

Page-strided workloads can stress translation locality because they touch many different pages.

We did **not** attempt a deep TLB benchmark; we only identified it as a factor.

---

# 21. Working-set-size experiment

The next goal was to discover:

- working-set size
- cache hierarchy boundaries

We varied array sizes such as:

```text
8 KB
32 KB
64 KB
128 KB
256 KB
512 KB
1 MB
2 MB
4 MB
8 MB
16 MB
32 MB
64 MB
128 MB
256 MB
```

Initially, we combined this with stride measurements.

This taught another benchmarking lesson:

> Do not change too many dimensions in one experiment.

At small working sets, large strides produced only 1–10 accesses, making timer overhead dominate.

Example:

```text
8 KB working set

stride 256  → 8 accesses
stride 512  → 4 accesses
stride 1024 → 2 accesses
stride 2048 → 1 access
```

The resulting apparent doubling was largely measurement overhead—not cache hierarchy.

---

# 22. Why sequential/regular access was not enough to discover cache capacities

Sequential access such as:

```text
0 → 1 → 2 → 3 → 4
```

or regular-stride access such as:

```text
0 → 32 → 64 → 96
```

is predictable.

Modern CPUs can exploit this using hardware prefetching.

So the experiment was measuring a combination of:

```text
cache behavior
+ prefetching
+ SIMD
+ multiple loads in flight
+ memory-level parallelism
```

rather than exposing pure cache latency.

That motivated a different access pattern.

---

# 23. Pointer chasing

To make memory accesses dependent, we built a random chain:

```cpp
index = next[index];
```

Example:

```text
7 → 2 → 91 → 17 → 800 → ...
```

The key is dependency.

The next address is not known until the current load completes:

```text
load next[index]
       ↓
must finish
       ↓
now next index becomes known
       ↓
perform next load
```

This makes it much harder for the CPU to:

- prefetch the next location
- vectorize many accesses
- overlap many independent loads

Therefore pointer chasing exposes cache/memory **latency** more directly.

---

# 24. Building the random cycle

We created:

```cpp
vector<size_t> order(N);
vector<size_t> next(N);
```

Initial order:

```text
0 1 2 3 4 5 ...
```

Then shuffled:

```cpp
shuffle(order.begin(), order.end(), gen);
```

Example shuffled order:

```text
7, 2, 9, 1, 5, 0
```

Then built:

```text
next[7] = 2
next[2] = 9
next[9] = 1
next[1] = 5
next[5] = 0
next[0] = 7
```

This forms one random cycle through the working set.

---

# 25. Deterministic random seed

Initially:

```cpp
random_device rd;
mt19937 gen(rd());
```

created a different random order every program execution.

For reproducibility, we switched conceptually to:

```cpp
mt19937 gen(42);
```

The exact number 42 is not special.

The important property is:

```text
same seed
→ same pseudo-random sequence
→ more controlled comparison between runs
```

General benchmarking rule:

> Change one variable at a time.

---

# 26. Pointer-chasing results

Representative result:

```text
8 KB      → ~2 ns/access
32 KB     → ~2 ns
64 KB     → ~2 ns
128 KB    → low single-digit ns
256 KB    → clear increase
...
8 MB      → ~6–8 ns
16 MB     → ~9–12 ns
32 MB     → ~45–60 ns
64 MB+    → much larger latency
```

The exact values varied somewhat between executions, but the structural boundaries became visible.

---

# 27. Working-set-size lesson

The working set is the actively used data for an operation.

If the working set fits inside a fast cache:

```text
small active data
     ↓
cache contains most of it
     ↓
low latency
```

If it becomes larger:

```text
working set exceeds cache capacity
     ↓
more misses
     ↓
next slower memory level
     ↓
higher latency
```

So performance depends not only on **how** data is accessed, but also on **how much active data exists**.

---

# 28. Cache hierarchy experiment

Repeated pointer-chasing runs showed a stable pattern approximately like:

```text
small working set
→ very low latency

around hundreds of KB
→ first large transition

up through many MB
→ middle latency regime

around 16–32 MB
→ very large transition

larger sizes
→ tens of ns / access
```

This is exactly the qualitative behavior expected from a hierarchy:

```text
small + fast
    ↓
larger + slower
    ↓
much larger + much slower
```

Simplified mental model:

```text
CPU
 ↓
L1
 ↓ miss
L2
 ↓ miss
deeper memory / DRAM
```

---

# 29. Heterogeneous-core effect

Different runs showed different low-level latency and, in some cases, a different apparent small-cache boundary.

That suggested that macOS scheduling and Apple Silicon's different core types may have influenced some measurements.

Important lesson:

> CPU benchmarking can change when the OS places the workload on a different core class or when the thread migrates.

For very rigorous CPU benchmarking, core placement/affinity and CPU frequency become important.

We deliberately stopped before turning this into a full CPU microarchitecture course.

---

# 30. Why a 32 KB working set can make many strides look similar

A 32 KB working set is small.

After warm-up, much or all of the active data can remain in a fast cache.

Therefore:

```text
stride 1
stride 16
stride 32
stride 64
```

may all access data that is already cache-resident.

Changing stride still changes which cache line is accessed, but the data does not need to come from deep memory each time.

This is **not** because every stride crosses a page.

Only:

```text
stride 4096 × 4 bytes = 16 KB
```

corresponds exactly to one page on this machine.

---

# 31. Why contiguous access matters

Contiguous access combines several favorable effects:

```text
good spatial locality
+
cache-line reuse
+
hardware prefetching
+
SIMD/vectorization
+
multiple loads in flight
```

So sequential traversal can have extremely high throughput even if individual random-memory accesses have much larger latency.

This is why:

```text
sequential 256 MB scan
```

and:

```text
random dependent 256 MB pointer chase
```

can have radically different per-element timings on the same machine.

---

# 32. Summary of discoveries

## Cache lines

We experimentally observed a strong transition around 128-byte spacing.

## Spatial locality

Small strides reuse fetched data.

Large strides waste most of each fetched cache line.

## Contiguous access

Sequential access enables locality, prefetching, SIMD, and high throughput.

## Page size

Measured directly:

```text
16 KB
```

## TLB / translation

Page-strided access makes translation locality more relevant.

## Working-set size

Performance changes as the active data stops fitting in fast caches.

## Cache hierarchy

Pointer chasing revealed distinct latency regions corresponding to progressively deeper memory levels.

## Vectorization

Compiler optimization can change performance dramatically even when source code looks identical.

## Latency vs throughput

Sequential throughput can be extremely high while dependent random-access latency remains tens of nanoseconds.

## Benchmark methodology

Warm-up, repetition, median, deterministic inputs, and changing one variable at a time are essential.

---

# 33. Questions I Asked — and the Answers

This section keeps the reasoning path in chronological form.

---

## Q1. What is stride, where should I run the experiment, and how should I run it?

**Answer**

Stride is the number of array elements skipped between consecutive accesses.

```text
stride 1 → 0, 1, 2, 3...
stride 2 → 0, 2, 4, 6...
stride 4 → 0, 4, 8, 12...
```

The experiment should run **directly on the M2 Mac**, not on Colab or a GPU, because Phase 2 is about CPU performance.

Compile with Apple Clang:

```bash
clang++ -O3 -std=c++20 stride.cpp -o stride
```

Run:

```bash
./stride
```

---

## Q2. Why do we use `(N + stride - 1) / stride` instead of `N / stride`?

**Answer**

Because integer division rounds down.

If:

```text
N = 10
stride = 4
```

the loop visits:

```text
0, 4, 8
```

which is 3 accesses.

But:

```text
10 / 4 = 2
```

with integer arithmetic.

So:

```cpp
(N + stride - 1) / stride
```

implements ceiling division.

---

## Q3. I noticed stride 2 was low, stride 4 was also low, stride 8 increased, and after 256 everything was similar. Why?

**Answer**

The key effect was not stride 2 specifically.

The important structural change was around:

```text
stride 16 = 64 B
stride 32 = 128 B
```

Small strides reuse several useful elements from each fetched cache line.

Once the stride becomes approximately one cache line or larger, each access effectively gets only one useful `int` from each fetched line.

After that, making the stride even larger cannot waste much more cache-line data, so the timing curve begins to flatten.

---

## Q4. Why did reversing the stride order make stride 4096 take ~2876 ns/access?

**Answer**

Because the first workload was paying cold/startup effects.

The reverse-order run revealed that benchmark position affected the result.

`stride = 4096` is also special because:

```text
4096 ints × 4 bytes = 16 KB
```

which is exactly one page on this Mac.

So the first cold measurement combined:

- startup state
- cold page/TLB translation state
- one-page-per-access behavior

After warm-up and repeated measurement, stride 4096 returned to a few ns/access.

---

## Q5. The warm-up scans 256 MB. Does that mean all 256 MB is now in cache?

**Answer**

No.

The vector is indeed approximately:

```text
256 MiB
```

but the CPU caches are much smaller.

Warm-up touches all pages and makes the system less cold, but as the scan progresses, older cache lines are evicted.

At the end, only a small portion of the total 256 MiB can still be cache-resident.

---

## Q6. Why do we repeat measurements and take the median?

**Answer**

A single microbenchmark can be disturbed by:

- OS scheduling
- interrupts
- background applications
- CPU frequency changes
- different core placement

Repeating the test and using the median reduces the effect of random outliers.

---

## Q7. Why did stride 1 become much slower when vectorization was disabled?

**Answer**

Clang had vectorized the loop.

Compiler diagnostics showed:

```text
vectorization width: 4
interleaved count: 4
```

With vectorization:

```text
stride 1 ≈ 0.07 ns/access
```

Without vectorization:

```text
stride 1 ≈ 0.45 ns/access
```

while most larger strides barely changed.

That strongly showed that the contiguous stride-1 loop was receiving a SIMD fast path.

---

## Q8. After stride 16 and 32 there is no big change. Is it because all the others miss multiple buffers?

**Answer**

Not exactly.

The strongest conclusion is:

> At stride 32, spatial cache-line reuse is already mostly gone.

With ~128-byte cache-line-sized regions and 4-byte ints:

```text
stride 32 = 128 bytes
```

so each access moves approximately one whole cache line away.

Larger strides still use approximately one useful integer per fetched cache line.

The benchmark alone does **not** prove that every later access misses every cache level.

Hardware prefetching and other effects can still help.

---

## Q9. We wanted to discover cache lines, locality, working-set size, hierarchy effects, and contiguous access. Did we discover all of them?

**Answer**

At that point:

```text
cache-line behavior        ✅
spatial locality           ✅
contiguous access          ✅
compiler vectorization     ✅ bonus
page behavior              ✅ bonus
working-set size           ⏳ not yet
cache hierarchy            ⏳ not yet
```

That is why the experiment was extended to vary working-set size and then to pointer chasing.

---

## Q10. Is the cache line 16 or 32?

**Answer**

The useful interpretation was:

```text
32 ints × 4 bytes/int = 128 bytes
```

So the observed cache-line-sized region was approximately:

```text
128 bytes = 32 ints
```

Not 16 ints.

---

## Q11. Why is the big jump between stride 16 and stride 32? Aren't both inside the same cache line?

**Answer**

Stride is the **distance between accesses**, not a position inside the line.

With a ~128-byte line:

```text
line 0 → a[0]...a[31]
line 1 → a[32]...a[63]
```

Stride 16:

```text
a[0]  → line 0
a[16] → line 0
a[32] → line 1
a[48] → line 1
```

Two useful accesses per line.

Stride 32:

```text
a[0]  → line 0
a[32] → line 1
a[64] → line 2
```

One useful access per line.

That is why the cliff appears between 16 and 32.

---

## Q12. What should we do next?

**Answer**

The next missing concept was **working-set size and cache hierarchy**.

The first attempt varied working-set size using regular access.

That exposed another problem: predictable access patterns let hardware prefetching hide much of the cache latency.

So pointer chasing was introduced.

---

## Q13. If I write `vector<int> sizes = {1, 2, 4}`, does that represent 1 KB, 2 KB, 4 KB?

**Answer**

No.

Those are literally the integer values:

```text
1
2
4
```

If interpreted as bytes, they mean 1, 2, and 4 bytes.

To represent KB:

```cpp
vector<size_t> sizes = {
    8 * 1024,
    32 * 1024,
    ...
};
```

Then:

```cpp
size_t N = bytes / sizeof(int);
```

computes the number of elements required for that many bytes.

---

## Q14. How do I print a `size_t` using `printf`?

**Answer**

Use:

```cpp
%zu
```

Example:

```cpp
printf("bytes: %zu\n", bytes);
```

---

## Q15. Why did the working-set/stride experiment give huge values for large strides on tiny arrays?

**Answer**

Because large strides resulted in only a few accesses.

Example for an 8 KB array:

```text
stride 256  → 8 accesses
stride 512  → 4 accesses
stride 1024 → 2 accesses
stride 2048 → 1 access
```

Fixed timer overhead became a large fraction of the measured time.

So those rows could not be interpreted as cache hierarchy.

This taught:

> Avoid benchmarks with too little work inside the timed region.

---

## Q16. How should we randomize the inputs?

**Answer**

Not by independently choosing a random index every iteration.

Instead, create a shuffled permutation and turn it into one dependent cycle:

```text
7 → 2 → 91 → 17 → ...
```

Then benchmark:

```cpp
index = next[index];
```

The next address cannot be known until the current load finishes.

This defeats much of:

- regular hardware prefetching
- SIMD over many accesses
- overlapping independent memory requests

and exposes latency more directly.

---

## Q17. Why use pointer chasing instead of `a[random_indices[i]]`?

**Answer**

With:

```cpp
a[random_indices[i]]
```

the CPU may still inspect future entries of `random_indices` and overlap several independent memory loads.

With:

```cpp
index = next[index];
```

each load depends on the previous load result.

That serial dependency is exactly what makes the test useful for latency.

---

## Q18. What did the pointer-chasing results show?

**Answer**

They exposed different latency regimes.

Broadly:

```text
small working set
→ ~1–2 ns/access

larger cache-resident working set
→ several ns/access

around 16–32 MB
→ very large jump

large working sets
→ tens of ns/access
```

This made the cache hierarchy visible far more clearly than regular sequential access.

---

## Q19. Why did different runs show slightly different small-cache boundaries?

**Answer**

Possible causes included:

- heterogeneous Apple Silicon core types
- macOS scheduling
- thread migration
- CPU frequency changes
- normal system noise

The large 16–32 MB transition was much more stable between runs, so it carried stronger evidence.

---

## Q20. Why use `mt19937 gen(42)`?

**Answer**

A fixed seed makes the pseudo-random sequence reproducible.

That reduces one source of variation between runs.

The specific number `42` is arbitrary.

The principle is:

```text
same input
same compiler
same benchmark
change one variable
```

---

## Q21. Why is stride 4096 special?

**Answer**

Because:

```text
4096 × 4 bytes
= 16384 bytes
= 16 KB
```

and the machine's page size is:

```text
16 KB
```

So each access jumps by exactly one page.

This makes page/TLB translation effects more relevant.

---

## Q22. “At 32 KB every stride should cost about the same.” Is that because every access goes to a new page or skips one page?

**Answer**

No.

The reason is that a 32 KB working set is small enough that its data can stay in fast cache after warm-up.

Different strides may touch different cache lines, but those lines can still already be cache-resident.

Only:

```text
stride 4096
```

corresponds to exactly one 16 KB page jump for 4-byte integers.

The similar cost at 32 KB is a **cache-residency** effect, not a page-size effect.

---

# 34. Final mental model from the exercise

When optimizing memory-intensive code, ask:

```text
1. What is my working-set size?

2. How are addresses laid out?

3. Is access contiguous, strided, or random?

4. How much of each fetched cache line do I actually use?

5. Can the hardware prefetch future data?

6. Are accesses independent enough to overlap?

7. Is the compiler vectorizing the loop?

8. Am I measuring latency or throughput?

9. Does the working set fit in a fast cache?

10. Is the benchmark itself trustworthy?
```

---

# 35. Why this matters for GEMM

Matrix multiplication performs approximately:

```text
2N^3 FLOPs
```

for a square `N × N` multiplication.

But two implementations with the same arithmetic can have radically different performance because of:

- loop ordering
- contiguous vs strided access
- cache-line reuse
- working-set behavior
- blocking/tiling
- vectorization
- threading

So the next exercise is not mainly about learning the matrix-multiplication formula.

It is about applying everything learned here:

> **Where is the data, how is it accessed, and how many times can it be reused before it leaves the fast part of the memory hierarchy?**

That is the performance-engineering habit Phase 2 is trying to build.
