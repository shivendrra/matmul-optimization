# Results

All figures come from the consolidated final run (`results/bench.csv`, `results/meta.csv`): one session, one machine
(AMD Ryzen 5 4500U, 6 cores), `float32`, square matrices, median of repeated samples. How they were produced is in
[METHODOLOGY.md](METHODOLOGY.md); what they do and do not show is in [LIMITATIONS.md](LIMITATIONS.md);
the kernels are described in [KERNELS.md](KERNELS.md).

Machine ceilings measured in the same run (start / end of sweep): FMA peak **127.1 / 123.0 GFLOPS** on 1 thread and
**704.5 / 664.3 GFLOPS** on 6 threads (scaling 5.5× / 5.4×); memory triad about **18 GB/s**.

All 154 measurements pass the correctness check; the largest relative Frobenius error is 1.1·10⁻⁶, which is under 1 %
of the `K·u` bound. Run-to-run spread (std/median) has a median of 1.1 % and a worst case of 11 %.

## 1. Throughput

### 1 thread (GFLOPS, median, best parameters per kernel)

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
| **treg** | **75.1** | **60.6** | **70.8** | **75.0** | **70.2** |
| packed (BLIS-style) | 87.8 | 84.4 | 95.5 | 99.2 | 100.9 |

### 6 threads (GFLOPS, median)

| Kernel | 1000 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|
| openmp (naive loop) | 11.3 | 1.6 | 0.8 | – | – |
| openmp_transpose | 15.0 | 13.4 | 12.4 | 12.2 | 12.0 |
| hybrid_parallel | 120.3 | 35.0 | 32.4 | 30.9 | 30.0 |
| hybrid_transposed | 72.4 | 55.9 | 52.2 | 55.4 | 53.9 |
| **treg** | **285.0** | **259.7** | **296.2** | **310.9** | **315.2** |
| packed (BLIS-style) | 373.6 | 365.1 | 402.2 | 429.5 | 409.2 |

`–` = not run (very slow kernels are skipped above N = 1024 or 2048).

### Fraction of the measured FMA peak (start-of-run peak)

| N | treg 1 thr | packed 1 thr | treg 6 thr | packed 6 thr |
|---|---|---|---|---|
| 1000 | 59 % | 69 % | 40 % | 53 % |
| 1024 | 48 % | 66 % | 37 % | 52 % |
| 2048 | 56 % | 75 % | 42 % | 57 % |
| 3072 | 59 % | 78 % | 44 % | 61 % |
| 4096 | 55 % | 79 % | 45 % | 58 % |

Against the end-of-run peak (123.0 and 664.3 GFLOPS) the percentages are slightly higher.

## 2. Speedup of `treg`

| N | vs naive (both 1 thr) | `treg` 6 thr vs naive 1 thr | vs `blocked` (1 thr) | vs `hybrid_transposed` (6 thr) | vs `hybrid_parallel` (6 thr) | `treg` ÷ `packed` (1 thr) | `treg` ÷ `packed` (6 thr) |
|---|---|---|---|---|---|---|---|
| 1000 | 30× | 116× | 2.8× | 3.9× | 2.4× | 0.86 | 0.76 |
| 1024 | 183× | 786× | 3.5× | 4.6× | 7.4× | 0.72 | 0.71 |
| 2048 | 211×* | 882×* | 3.8× | 5.7× | 9.1× | 0.74 | 0.74 |
| 3072 | – | – | 3.6× | 5.6× | 10.1× | 0.76 | 0.72 |
| 4096 | – | – | 5.0× | 5.8× | 10.5× | 0.70 | 0.77 |

\* naive was skipped at N ≥ 2048; the baseline is the 1-thread `openmp` kernel (0.35 GFLOPS).
The ratio against `blocked` at N = 4096 is inflated because `blocked` itself falls from 26 to 14 GFLOPS at that size.

## 3. Where the speedup comes from (ablation, 1 thread, GFLOPS)

| Step | N = 1000 | N = 1024 |
|---|---|---|
| naive | 2.5 | 0.3 |
| + Bᵀ layout (scalar) | 2.7 | 2.6 |
| + AVX2/FMA dot product (`simd_transpose`) | 14.7 | 11.8 |
| + k-blocking (`simd_transpose_blocked`) | 21.5 | 16.5 |
| + 4×3 register tile and parallel blocked transpose (`treg`) | 75.1 | 60.6 |

Step factors at N = 1000 / 1024: Bᵀ layout 1.1× / 8×; AVX2 5.4× / 4.5×; k-blocking 1.5× / 1.4×; register tile
3.5× / 3.7×. Threads then add 3.8–4.5× (see section 6).

## 4. Sensitivity to the leading dimension (N = 1000 vs 1024)

| Kernel | N = 1000 | N = 1024 | Change |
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

## 5. Cost of the serial transpose in `hybrid_transposed`

| N | 1 thread | 6 threads |
|---|---|---|
| 1000 | 1.0 % | 4.9 % |
| 1024 | 5.0 % | 20.5 % |
| 2048 | 5.9 % | 24.0 % |
| 3072 | 4.0 % | 17.5 % |
| 4096 | 2.1 % | 9.0 % |

Share of the kernel's runtime spent in the serial, unblocked `Bᵀ` copy. `treg` uses a parallel blocked transpose.

## 6. Thread scaling (6-thread ÷ 1-thread throughput)

| Kernel | 1000 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|
| openmp_transpose (scalar) | 5.6 | 5.2 | 4.8 | 4.8 | 4.7 |
| hybrid_parallel | 5.2 | 5.2 | 4.8 | 4.6 | 4.5 |
| hybrid_transposed | 4.9 | 4.1 | 4.1 | 4.4 | 4.3 |
| treg | 3.8 | 4.3 | 4.2 | 4.1 | 4.5 |
| packed | 4.3 | 4.3 | 4.2 | 4.3 | 4.1 |

The machine's own FMA peak scales 5.5× (5.4× at the end of the run). The high-throughput kernels scale
less than the slow ones, which is expected when memory or shared-cache traffic matters more, but the cause was not
isolated (see [LIMITATIONS.md](LIMITATIONS.md)).

## 7. Claims supported by the data

| # | Claim | Evidence | Caveat |
|---|---|---|---|
| 1 | Naive throughput depends strongly on N: 2.5 GFLOPS at 1000 vs 0.3 at 1024 | §4 | single machine; cause consistent with cache-set conflicts, not measured with counters |
| 2 | The Bᵀ layout alone gives flat ~2.6 GFLOPS for N = 1000–2048 | §1, §4 | scalar kernel; not run above 2048 |
| 3 | AVX2 (×4.5–5.4), k-blocking (×1.4–1.5) and a register tile (×3.5–3.7) each add a measurable factor on top of Bᵀ | §3 | order of the steps affects the individual factors |
| 4 | `treg` is 30× (N = 1000) and 183× (N = 1024) faster than naive on one thread; 211× at N = 2048 | §2 | the N = 2048 figure uses the 1-thread `openmp` kernel as baseline, since naive was not run |
| 5 | `treg` beats the compiler's auto-vectorised `blocked` by 2.8–5.0× (1 thread) | §2 | the 5.0× at N = 4096 is partly `blocked` degrading |
| 6 | `treg` is 3.9–5.8× faster than `hybrid_transposed` and 2.4–10.5× faster than `hybrid_parallel` (6 threads) | §2 | `hybrid_*` kernels were tuned on a smaller grid than `treg` |
| 7 | `treg` reaches 71–77 % (6 threads) and 70–86 % (1 thread) of the `packed` kernel's throughput | §2 | `packed` sits at the edge of its tuning grid at 6 threads and may be a few percent under-tuned |
| 8 | The serial `Bᵀ` copy costs up to 24 % of `hybrid_transposed` at 6 threads | §5 | |
| 9 | All kernels match a double-precision reference within the `K·u` bound | 154/154 rows | N(0,1) data only |

Claims **not** supported: that Bᵀ multiplication is a new technique, that `treg` competes with vendor BLAS
(not measured), that results transfer to other CPUs, or any energy or cost statement.

## 8. Figures

Generated into `media/` by `matmul_plots.py` and `analyze.py`:
`1_gflops_vs_size`, `2_ranking_large_sizes`, `3_heatmap_method_size`, `4_thread_scaling`,
`5_threads_absolute_efficiency`, `6_block_threads_heatmap`, `7_block_size_by_n`, `8_pow2_vs_nonpow2`,
`9_accuracy`, `10_timing_variability`, `11_packed_treg_tuning`, `12_single_vs_multi_thread`
(throughput vs size, ranking at large sizes, method × size heatmap, scaling, efficiency, block sweeps,
power-of-two penalty, accuracy, timing noise, tuning surfaces, 1-thread vs multi-thread), and
`fig_ablation.png` from `paper_tables.py`.