# Limitations

What the results in [RESULTS.md](RESULTS.md) do not show, where they may be biased, and what is still untested.
Items marked **open** are things that were not done; items marked **unverified** are explanations that fit the
data but were not confirmed by measurement.

## 1. Scope

- **One machine.** All results come from a single laptop-class AMD Ryzen 5 4500U (6 cores, Zen 2 generation,
  8 GB RAM, Windows, MinGW-w64 GCC 14.2). Cache sizes, core layout, memory bandwidth (about 18 GB/s measured) and
  power behaviour differ on other CPUs. Compare ratios, not absolute GFLOPS, across machines. Intel CPUs with AVX-512
  or other cache hierarchies may rank the kernels differently.
- **`float32` only.** No `float64`, integer or half-precision results.
- **Square matrices only in the final run.** `bench` supports rectangular shapes, but the final dataset does not include
  them.
- **Sizes 1000–4096.** Smaller sizes are dominated by overhead, larger ones were not run, and the sweep never reaches
  the point where `M*N` overflows a 32-bit `int` in the older kernels (about N = 46 340).
- **CPU only.** The CUDA experiments are archived and are not part of this study.
- **Data distribution.** Inputs are `N(0,1)`. Structured data, denormals, very large dynamic range, or sparse
  matrices were not tested.
- **Plain C and intrinsics.** No assembly, no prefetching, no AVX-512, no software pipelining of the packing step.

## 2. Measurement validity

- **No vendor BLAS (open).** There is no comparison with OpenBLAS, MKL or BLIS, so no "percent of BLAS" figure
  exists. `bench` can call OpenBLAS (`-DUSE_BLAS -lopenblas`), but it was not run. The `packed` kernel is a
  reference *design*, not a measured stand-in for a tuned library.
- **Clock and thermal drift.** This is a laptop. In an earlier 3-hour sweep the 6-thread FMA peak fell from 716
  to 565 GFLOPS (about −21 %) by the end. The final run was shortened to avoid this and its peak drifted about 6 %
  (704.5 → 664.3 GFLOPS), but cross-kernel ratios still carry some uncertainty from the order in which kernels ran.
- **Statistics.** Each point is a median of at least 5 samples. The recorded spread is std/median (median 1.1 %, worst
  11 %); there are no formal confidence intervals and no repeated full sessions.
- **Tuning asymmetry.** `treg` and `packed` were tuned on larger parameter grids than the older `hybrid_*` kernels
  (block sizes 16 and 32 only in the final run). The hybrid kernels might gain a little from a finer grid.
- **`packed` at the grid edge.** At 6 threads its best point was the smallest `kc` (192) and `mc` (24) tried. It may be
  a few percent under-tuned, which would make the `treg ÷ packed` ratios look slightly better than they should.
- **Baseline at large N.** `naive` was not run above N = 1024. For N = 2048 the 1-thread `openmp` kernel
  (same loop) is the baseline; for 3072 and 4096 speedups are given against `blocked` only. The `blocked` baseline itself
  falls from 26 to 14 GFLOPS at N = 4096, which inflates ratios against it there.
- **What the timed region contains.** Time includes the `Bᵀ` copy, packing, scratch allocation and output zeroing.
  Reference computation, data generation and matrix allocation are outside. Caches are warm (not flushed), which
  favours kernels with small working sets.
- **GFLOPS definition.** `2·M·N·K` for every kernel, so extra work such as padding in `packed` is not counted.
- **Git hash.** The recorded `meta.csv` has `git_hash = unknown`; the commit must be added before publishing.

## 3. Explanations that fit the data but are unverified

No hardware performance counters (cache misses, FMA utilisation, bandwidth) were collected, so these are
interpretations, not measurements:

- The collapse of `naive`, `simd`, `hybrid_parallel` and `openmp` between N = 1000 and 1024 is attributed to
  cache-set conflicts on strided B accesses (row stride a multiple of 4 KB). The size of the effect and its absence
  in the transposed and packed kernels support this, but it was not measured directly.
- The ~12–21 GFLOPS per-core ceiling of the one-accumulator kernels is attributed to FMA latency with a single
  dependent chain. The gain from the 12-accumulator `treg` is consistent with this.
- **Thread scaling (open).** `treg` and `packed` scale 3.8–4.5× from 1 to 6 threads while the machine's FMA peak
  scales 5.4–5.5×, and the slow scalar kernels scale 4.7–5.6×. Candidate causes: a split L3 across core clusters,
  clock reduction under all-core load, memory bandwidth, or the parallel structure of the kernels (A-block scheduling,
  barriers per `(jc, pc)` step). A vendor BLAS run on the same machine would show whether this is a platform limit.
- The relative cost of the serial transpose (up to 24 % at 6 threads) is measured; that it is the main reason
  `hybrid_transposed` scales worse than `hybrid_parallel` at some sizes is an inference.

## 4. Known code limitations

- `hybrid_parallel` and `hybrid_transposed` require `block` to be a multiple of 8. Other values give wrong results.
- Row-major, contiguous matrices only; no leading-dimension arguments, no transposed-A or alpha/beta support.
- Several older kernels compute `M*N*sizeof(float)` and similar products in `int` before widening, so they are limited
  to roughly N ≤ 46 000 for square matrices; `treg` and `packed` use `size_t` offsets.
- Allocation failures are checked in `treg`, `packed`, `transposed_matmul`, `openmp_transpose` and `blocked_transpose`, but
  not in `hybrid_transposed`, `simd_transpose` and `simd_transpose_blocked`, where `aligned_malloc_32` can return `NULL`.
- In the transposed kernels a `b_transposed` buffer must be freed after use; verify that `transposed_matmul` does so
  before running long loops, because a missing `free` leaks tens of MB per call at N = 4096.
- Kernels were tested with `bench --selftest` (396 combinations) and the final run, not with sanitisers, fuzzing or
  other compilers. Only GCC on x86-64 with AVX2 and FMA is supported.
- `-march=native` ties the binary to the build machine's instruction set.
- Floating-point results differ slightly between kernels because of different summation orders and FMA contraction
  (`-std=gnu11` contracts, `-std=c11` does not). Results are not bit-reproducible across kernels, compilers or thread counts.

## 5. What this study does not claim

- That multiplying by a transposed B is a new method. It is a known technique; the contribution here is measurement and
  the register-tiled kernel.
- That `treg` matches vendor BLAS or the `packed` kernel (it reaches roughly 70–77 % of `packed`).
- That the results hold on other CPUs, operating systems or compilers.
- Anything about energy use or cost.

## 6. Suggested follow-ups

1. Run OpenBLAS on the same machine at N = 2048 and 4096 (single size, a few minutes) to report percent of BLAS and to
   test whether the ~4× scaling is a platform limit.
2. A thread-scaling run (1–6 threads) for `packed` and `treg` at N = 2048 and 4096 to give a proper scaling curve.
3. Collect hardware counters (for example with AMD uProf) for N = 1000 versus 1024 and for the 6-thread runs.
4. Extend the `packed` grid below `kc = 192` and `mc = 24`.
5. Add rectangular shapes and sizes that are not multiples of the tile sizes to the final dataset.
6. Repeat the final session on a second machine and on a second compiler.
7. Fill in the git hash and publish the exact command line and raw CSVs with the paper.