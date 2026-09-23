# ml-systems

Working through a performance-engineering track: CPU first, then CUDA.
The goal is not a fast matmul — it is one habit:

> predict → measure → find the limiting resource → change one thing → measure → explain

## phase2 — CPU performance on an Apple M2

`stride.cpp` is a pointer-chase latency benchmark. A random cycle of indices
is walked so each load depends on the previous one, which defeats the hardware
prefetcher and exposes true load-to-use latency per cache level.

### Measured on this machine

| Quantity | Value |
| --- | --- |
| Cache line | 128 bytes |
| L1 data cache | 128 KB |
| L2 cache | 16 MB |
| L1 latency | 1.2 ns (~4 cycles) |
| L2 latency | ~6 ns (~21 cycles) |
| DRAM latency | 45 ns (~160 cycles) |
| Memory read ceiling, 1 thread | ~62 GB/s |
| Scalar load issue cost | ~0.5 ns |
| Prefetcher speed-up on strided reads | ~16x |

Every figure was derived from timing, not from a spec sheet.

### Things the measurements taught

- **Benchmark the benchmark first.** The initial run showed stride 1 as the
  slowest case. It was not a cache effect — it simply ran first, before the CPU
  clocked up. Reversing the loop order moved the anomaly to whichever stride
  ran first. Hence warm-up, repetitions and a reported median.
- **Strided reads measure throughput, not latency.** A constant stride is
  trivially predictable, so the prefetcher hides most of the cost. The same
  machine reports 2.8 ns per access strided and 45 ns chased — a factor of 16.
- **Heterogeneous cores are visible from userspace.** Two runs of the same
  binary gave different L1 latency *and* a different apparent L1 size,
  consistent with landing on a performance core versus an efficiency core.
- **Short runs measure the clock.** At small array sizes the large strides make
  only a handful of accesses, so the number reported is mostly the cost of
  reading the timer.

### Build

```bash
clang++ -O3 -std=c++20 stride.cpp -o stride && ./stride
```

### GEMM, so far

Square single-precision matrix multiply, 7-run median, same harness throughout.

| N | `ijk` GFLOP/s | `ikj` GFLOP/s | speed-up |
| ---: | ---: | ---: | ---: |
| 64 | 1.64 | 8.85 | 5.4x |
| 128 | 1.65 | 8.42 | 5.1x |
| 256 | 2.25 | 11.50 | 5.1x |
| 512 | 1.98 | 25.10 | 12.7x |
| 1024 | 1.83 | 28.23 | 15.4x |

Same arithmetic, same O(N^3), same FLOP count — 15x from access order alone.
`ikj` makes the inner loop stride-1 over both `B` and `C`, which lets the
compiler vectorise it; clang refuses to vectorise `ijk` because `B` is strided
and the inner loop carries a reduction dependency.

At N=1024 the reordered version is **bandwidth-bound, not compute-bound**:
it reads the whole 4.2 MB of `B` once per row of `C`, which is 4.29 GB of
traffic, and at the measured 62 GB/s that alone accounts for 69 ms of the
76 ms runtime. Blocking is next, and the prediction is 20-40 ms.

---

`phase2_cpp_notes.md` covers the C++ the GEMM work made necessary — move
semantics, RAII and smart pointers, memory layout and padding, alignment,
aliasing and `__restrict`, lambdas, `constexpr`, templates and type traits —
with a section connecting each one back to the matmul it came up in.

`phase2_stride_cache_notes.md` is the full working record: every experiment,
the reasoning at each step, the benchmarking mistakes, and the 22 questions that
came up along the way with their answers.

`tasks.md` is the phase plan. `predictions.md` records a hypothesis and a
predicted result before each change — which is the actual deliverable.
