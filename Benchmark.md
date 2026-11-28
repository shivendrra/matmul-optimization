# Benchmark Results

CPU single-precision matrix multiplication (`C = A·B`, row-major, `float32`), measured on one machine.
All numbers below come from **one consolidated session** (`results/final/`), so the kernels were compared
under the same thermal and clock conditions.

> The earlier results in this file (66.69× speedup, "correctness issues" at large sizes) are retired.
> They were measured with a 1 ms clock, with single-shot timings, against a naive baseline that was itself
> cache-thrashing, and with an absolute `1e-4` tolerance that flagged correct kernels as wrong. See
> [Retired results](#retired-results).

## Summary

- Transposing B (`B → Bᵀ`) turns every dot product into two unit-stride reads. By itself it is a **robustness**
  gain, not a speed gain: scalar transposed matmul runs at a flat ~2.6 GFLOPS for every size, while naive
  matmul drops from 2.5 to 0.3 GFLOPS between N=1000 and N=1024.
- Most of the speed comes from what is built on top of the transposed layout: AVX2/FMA (~5×), k-blocking
  (~1.4×), threads (~4–5×), and above all a **register tile** (12 independent accumulators, kernel `treg`).
- `treg` is **30× (N=1000) to 183× (N=1024) faster than naive on one thread**, and **2.8–5.0× faster than
  the compiler's auto-vectorised blocked loop**. On 6 threads it is 4–6× faster than the earlier
  `hybrid_transposed` and reaches **71–77 % of the throughput of a BLIS-style packed kernel** without packing.
- The BLIS-style `packed` kernel is the fastest implementation here (up to 430 GFLOPS) and is the
  reference design (Goto & van de Geijn). It is not a contribution of this project.

## Setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 4500U (6 cores / 6 threads, reported by Windows as `AMD64 Family 23 Model 96`), HP Envy x360, 8 GB RAM |
| Compiler | GCC 14.2.0 (MinGW-w64, Windows) |
| Flags | `-O3 -march=native -fopenmp -std=gnu11` (AVX2 + FMA enabled; FP contraction on) |
| Threads | 1 and 6; `OMP_PROC_BIND=close`, `OMP_PLACES=cores` |
| Timer | `QueryPerformanceCounter`; each sample lasts ≥ 10 ms (kernel repeated inside a sample if needed) |
| Repetitions | 2 warm-up calls, then ≥ 5 timed samples (≥ 0.5 s total); **median** reported. Median run-to-run spread (std/median) is 1.1 %, worst case 11 % |
| Data | `N(0,1)` random matrices, fixed seeds (42 for A, 1337 for B), so every run uses identical inputs |
| Sizes | square N = 1000, 1024, 2048, 3072, 4096 |
| Correctness | every kernel is compared with a double-precision reference; pass if relative Frobenius error `< K·u` (`u = 2⁻²⁴`) and no NaN/Inf. Output buffers are NaN-poisoned before each check |
| Peak | measured with a 12-accumulator AVX2 FMA micro-benchmark, best of 3, before and after the sweep |
| Git commit | _fill in before publishing_ (`git_hash` was `unknown` in the recorded `meta.csv`) |

Measured machine ceilings (start / end of the sweep): FMA peak **127.1 / 123.0 GFLOPS** (1 thread) and
**704.5 / 664.3 GFLOPS** (6 threads); memory triad bandwidth about **18 GB/s**.

Tuned parameters (best of a short grid per kernel): `treg` `kc=1024, mc=36`; `packed` `kc` 192–384,
`mc` 24–36 (depending on size and thread count); `hybrid_parallel` block 16 (32 at N=3072, 6 threads);
`hybrid_transposed` block 16–32. `packed` at 6 threads reached the lower edge of its grid
(`kc=192`, `mc=24`), so it may be slightly under-tuned.

## Results

### Best throughput, 1 thread (GFLOPS, median)

| Kernel | 1000 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|
| naive | 2.5 | 0.3 | – | – | – |
| transposed (scalar) | 2.7 | 2.6 | 2.6 | – | – |
| simd (AVX2, standard layout) | 12.6 | 2.8 | 2.4 | – | – |
| simd_transpose | 14.7 | 11.8 | 9.1 | 9.3 | 9.3 |
| blocked (auto-vectorised ikj) | 26.4 | 17.4 | 18.6 | 20.9 | 14.1 |
| simd_transpose_blocked | 21.5 | 16.5 | 17.3 | 17.9 | 18.4 |
| hybrid_parallel | 23.3 | 6.8 | 6.8 | 6.7 | 6.7 |
| hybrid_transposed | 14.8 | 13.7 | 12.8 | 12.6 | 12.5 |
| **treg** (Bᵀ + 4×3 register tile) | **75.1** | **60.6** | **70.8** | **75.0** | **70.2** |
| packed (BLIS-style) | 87.8 | 84.4 | 95.5 | 99.2 | 100.9 |

### Best throughput, 6 threads (GFLOPS, median)

| Kernel | 1000 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|
| openmp (naive loop) | 11.3 | 1.6 | 0.8 | – | – |
| openmp_transpose | 15.0 | 13.4 | 12.4 | 12.2 | 12.0 |
| hybrid_parallel | 120.3 | 35.0 | 32.4 | 30.9 | 30.0 |
| hybrid_transposed | 72.4 | 55.9 | 52.2 | 55.4 | 53.9 |
| **treg** | **285.0** | **259.7** | **296.2** | **310.9** | **315.2** |
| packed (BLIS-style) | 373.6 | 365.1 | 402.2 | 429.5 | 409.2 |

`–` = not run (very slow kernels are skipped above N = 1024 or 2048).

### Speedup of `treg` over the baselines

| N | `treg` 1 thr vs naive 1 thr | `treg` 6 thr vs naive 1 thr | `treg` 1 thr vs blocked 1 thr | `treg` vs hybrid_transposed (6 thr) | `treg` vs hybrid_parallel (6 thr) | `treg` ÷ packed (6 thr) |
|---|---|---|---|---|---|---|
| 1000 | 30× | 116× | 2.8× | 3.9× | 2.4× | 0.76 |
| 1024 | 183× | 786× | 3.5× | 4.6× | 7.4× | 0.71 |
| 2048 | 211×* | 882×* | 3.8× | 5.7× | 9.1× | 0.74 |
| 3072 | – | – | 3.6× | 5.6× | 10.1× | 0.72 |
| 4096 | – | – | 5.0× | 5.8× | 10.5× | 0.77 |

\* naive was skipped at N ≥ 2048; the baseline is the 1-thread `openmp` kernel (same loop, 0.35 GFLOPS).
The ratio against `blocked` at N=4096 is inflated because `blocked` itself falls from 26 to 14 GFLOPS
at that size.

### Where the speedup comes from (N = 1000 / 1024, 1 thread, GFLOPS)

| Step | N=1000 | N=1024 |
|---|---|---|
| naive | 2.5 | 0.3 |
| + Bᵀ layout (scalar) | 2.7 | 2.6 |
| + AVX2/FMA dot product (`simd_transpose`) | 14.7 | 11.8 |
| + k-blocking (`simd_transpose_blocked`) | 21.5 | 16.5 |
| + 4×3 register tile and parallel blocked transpose (`treg`) | 75.1 | 60.6 |

### Power-of-two sensitivity (N = 1000 vs 1024)

A row stride that is a multiple of 4 KB makes the strided accesses to B land in the same cache sets.

| Kernel | N=1000 | N=1024 | Change |
|---|---|---|---|
| naive, 1 thr | 2.5 | 0.3 | −88 % |
| openmp (naive loop), 6 thr | 11.3 | 1.6 | −86 % |
| simd (standard layout), 1 thr | 12.6 | 2.8 | −78 % |
| hybrid_parallel, 6 thr | 120.3 | 35.0 | −71 % |
| blocked, 1 thr | 26.4 | 17.4 | −34 % |
| transposed (scalar), 1 thr | 2.7 | 2.6 | −4 % |
| hybrid_transposed, 6 thr | 72.4 | 55.9 | −23 % |
| treg, 6 thr | 285.0 | 259.7 | −9 % |
| packed, 6 thr | 373.6 | 365.1 | −2 % |

The transposed layout and, even more, packing remove most of the dependence on the leading dimension.

### Cost of the serial transpose in `hybrid_transposed`

| N | 1 thread | 6 threads |
|---|---|---|
| 1000 | 1.0 % | 4.9 % |
| 1024 | 5.0 % | 20.5 % |
| 2048 | 5.9 % | 24.0 % |
| 3072 | 4.0 % | 17.5 % |
| 4096 | 2.1 % | 9.0 % |

The copy is serial, so its share grows with the thread count (Amdahl). `treg` performs a blocked parallel
transpose instead.

### Fraction of measured FMA peak (peak measured at the start of the sweep)

| N | treg 1 thr | packed 1 thr | treg 6 thr | packed 6 thr |
|---|---|---|---|---|
| 1000 | 59 % | 69 % | 40 % | 53 % |
| 1024 | 48 % | 66 % | 37 % | 52 % |
| 2048 | 56 % | 75 % | 42 % | 57 % |
| 3072 | 59 % | 78 % | 44 % | 61 % |
| 4096 | 55 % | 79 % | 45 % | 58 % |

Both kernels scale about 4× from 1 to 6 threads, while the machine's own FMA peak scales about 5.5×.
The cause is not established (see limitations).

### Correctness

154 / 154 measurements pass. The largest relative Frobenius error is 1.1·10⁻⁶, which is under 1 % of the `K·u`
worst-case bound for every kernel and size.

## Interpretation

- **Why plain Bᵀ is only a little faster than naive at N=1000** – at that size the naive loop is not hit by the
  stride conflict (it only collapses at 1024), and the scalar transposed loop is limited by its single dependent
  add chain (the 6-thread `openmp_transpose` rate of ~12–15 GFLOPS is consistent with this).
- **Why `hybrid_transposed` and `simd_transpose*` stall at roughly 12–21 GFLOPS per core** – they keep one
  accumulator, so each FMA waits on the previous one (this is the likely limit; it was not confirmed with hardware counters). A register tile with 12 independent accumulators hides
  that latency; this is the main difference between `hybrid_transposed` and `treg`.
- **Why packing wins** – the packed kernel copies A and B into contiguous micro-panels sized for L1/L2/L3.
  It does not depend on the stride of the original matrix and reuses each panel many times. `treg` gets within
  about 25 % of it by keeping the Bᵀ rows contiguous and blocking over `k` and Bᵀ rows, but it still reads A in place.
- **Why the standard-layout hybrid beats the transposed hybrid at N=1000 but loses elsewhere** – the measured
  pattern (a 71 % drop from 1000 to 1024 for `hybrid_parallel`, versus 23 % for `hybrid_transposed`) is consistent
  with cache-set conflicts on the strided B tile at power-of-two-like leading dimensions; this was not
  measured with cache counters.

## Limitations

- One machine (a laptop-class Zen 2 CPU), `float32` only, square matrices only in the final run.
- No vendor BLAS (OpenBLAS/MKL) comparison yet, so no "% of BLAS" figure.
- The ~4× scaling on 6 threads is below the machine's measured FMA scaling. Possible causes (untested): two
  separate L3 slices, power/clock limits under all-core load, or the parallel structure of the kernels.
- `packed` was tuned on a coarse grid and sits at the grid edge at 6 threads.
- Wall-clock results come from a laptop and can vary with power plan and temperature; the peak drifted
  about 6 % between the start and end of the sweep.

## Reproduce

```bash
gcc -O3 -march=native -fopenmp -std=gnu11 -o bench bench.c \
    src/naive_matmul.c src/trans_matmul.c \
    src/kernels/blocked.c src/kernels/openmp.c src/kernels/simd.c \
    src/kernels/packed.c src/kernels/treg.c -lm

./bench --selftest
export OMP_PROC_BIND=close
export OMP_PLACES=cores          # on Windows cmd: set each variable on its own line
./bench --sizes 1000,1024,2048,3072,4096 --threads 1,6 --blocks 16,32 \
        --kc 192,256,384 --mc 24,36 --treg-kc 1024 --treg-mc 36 \
        --git <commit> --flags "-O3 -march=native -fopenmp -std=gnu11"
python analyze.py
python paper_tables.py --sizes 1000,1024,2048,3072,4096
python matmul_plots.py results/bench.csv media
```

## Retired results

The previous version of this file reported a 66.69× speedup and accuracy failures at large sizes. Those numbers
were produced by an earlier harness with these problems: a 1 ms timer (many times of `0.000000`), one sample per
measurement, a speedup baseline that changed with the matrix size (naive, then parallel-naive, which was itself
cache-thrashing), and an absolute tolerance of `1e-4` against a float32 reference that is the least accurate
result in the comparison. The "NO" correctness flags were rounding-order differences, not wrong results.
The old logs are kept in `archive/` for history only.

## References

- K. Goto, R. van de Geijn, *Anatomy of High-Performance Matrix Multiplication*, ACM TOMS 34(3), 2008.
- F. Van Zee, R. van de Geijn, *BLIS: A Framework for Rapidly Instantiating BLAS Functionality*, ACM TOMS 41(3), 2015.
- N. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (the `K·u` error bound).
- [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- [OpenMP Specification](https://www.openmp.org/specifications/)