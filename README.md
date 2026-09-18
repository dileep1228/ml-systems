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

`phase2_stride_cache_notes.md` is the full working record: every experiment,
the reasoning at each step, the benchmarking mistakes, and the 22 questions that
came up along the way with their answers.

`tasks.md` is the phase plan. `predictions.md` records a hypothesis and a
predicted result before each change — which is the actual deliverable.
