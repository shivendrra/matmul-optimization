# Matrix Multiplication Optimization

A CPU study of single-precision matrix multiplication. The project started from an idea I had in school:
transpose the second matrix so both operands are read along rows. Transposed-B multiplication is a known
technique, so this repository does not claim it as new. It **measures** how much it helps, why, and what else
is needed to turn it into a fast kernel, and it compares everything against a BLIS-style packed kernel
(the standard high-performance design) as the reference.

Everything is C (GCC, OpenMP, AVX2/FMA intrinsics), with a Python analysis pipeline.

## Headline results

Measured on an HP Envy x360 (AMD Ryzen 5 4500U, 6 cores, 8 GB RAM), GCC 14.2, Windows, `float32`,
median of repeated runs; full methodology and tables are in [docs/](docs/) (overview in [Benchmark.md](Benchmark.md)).

| N | naive (1 thr) | blocked, auto-vectorised (1 thr) | `treg` 1 thr | `treg` 6 thr | `packed` 6 thr |
|---|---|---|---|---|---|
| 1000 | 2.5 | 26.4 | 75.1 | 285 | 374 |
| 1024 | 0.3 | 17.4 | 60.6 | 260 | 365 |
| 2048 | 0.35* | 18.6 | 70.8 | 296 | 402 |
| 4096 | – | 14.1 | 70.2 | 315 | 409 |

GFLOPS. \* 1-thread `openmp` kernel used because naive was not run at this size.

- Transposing B alone gives a flat ~2.6 GFLOPS at every size, while naive collapses from 2.5 to 0.3 GFLOPS between
  N=1000 and N=1024 (cache-set conflicts). The transposed layout is a **robustness** gain.
- `treg` (transposed B + 4×3 register tile + parallel blocked transpose) is 30× to 183× faster than naive on one thread
  and 2.8–5.0× faster than the compiler's auto-vectorised blocked loop. On 6 threads it is 4–6× faster than the
  earlier `hybrid_transposed` and reaches 71–77 % of the `packed` kernel's throughput.
- All 154 measurements in the final run match a double-precision reference.

![Throughput vs size](media/1_gflops_vs_size.png)
![Thread scaling](media/4_thread_scaling.png)
![Power-of-two sensitivity](media/8_pow2_vs_nonpow2.png)

## Kernels

| Kernel | Idea |
|---|---|
| `naive` | ijk triple loop |
| `blocked` | cache-blocked ikj, relies on compiler auto-vectorisation |
| `simd` | AVX2 broadcast kernel (standard layout) |
| `openmp` | naive loop parallelised over rows |
| `transposed`, `simd_transpose`, `simd_transpose_blocked`, `blocked_transpose`, `openmp_transpose` | copy B to Bᵀ, then dot products over contiguous rows (scalar / AVX2 / blocked / threaded) |
| `hybrid_parallel` | OpenMP over output tiles + AVX2 broadcast + k-blocking (standard layout) |
| `hybrid_transposed` | OpenMP over output tiles + AVX2 dot product on Bᵀ |
| **`treg`** | Bᵀ + 4×3 register tile (12 accumulators), k/Bᵀ-row blocking, parallel blocked transpose |
| `packed` | BLIS/Goto-style: packed A and B micro-panels, 6×16 register tile, 3-level cache blocking (reference design) |

## Project structure

```
Matmul/
├── src/
│   ├── matmul.h                 kernel prototypes
│   ├── naive_matmul.c
│   ├── trans_matmul.c
│   ├── inc/                     RNG and helper headers
│   └── kernels/                 blocked.c openmp.c simd.c packed.c treg.c
├── bench/
│   └── bench.c                      benchmark + correctness driver (also `--selftest`)
├── scripts/
│   ├── analyze.py                   correctness report, best-per-shape tables, meta checks
│   ├── matmul_plots.py              figures
│   └── paper_tables.py              ablation / speedup tables (CSV and LaTeX)
├── results/                     bench.csv, meta.csv, correctness.csv (final run)
├── media/                       generated figures
├── archive/                     earlier tests, logs and experiments (superseded)
├── docs/
│   ├── METHODOLOGY.md           how the numbers were produced
│   ├── RESULTS.md               tables, scaling, ablation, supported claims
│   ├── KERNELS.md               what each kernel does
│   └── LIMITATIONS.md           threats to validity and follow-ups
├── Benchmark.md                 short overview of the results
└── README.md
```

## Build and run

Requirements: x86-64 CPU with AVX2 and FMA, GCC with OpenMP. Tested with MinGW-w64 GCC 14.2 on Windows.

```bash
gcc -O3 -march=native -fopenmp -std=gnu11 -o bench bench.c \
    src/naive_matmul.c src/trans_matmul.c \
    src/kernels/blocked.c src/kernels/openmp.c src/kernels/simd.c \
    src/kernels/packed.c src/kernels/treg.c -lm

./bench --selftest        # all kernels vs a double-precision reference on odd shapes
./bench --sizes 1000,1024,2048 --threads 1,6 --git <commit> \
        --flags "-O3 -march=native -fopenmp -std=gnu11"
python analyze.py
python paper_tables.py --sizes 1000,1024,2048
python matmul_plots.py results/bench.csv media
```

For stable numbers, set `OMP_PROC_BIND=close` and `OMP_PLACES=cores` (on Windows `cmd`, one `set` per line),
plug the machine in and use a high-performance power plan. `bench` writes `results/bench.csv` and
`results/meta.csv` (CPU, compiler, flags, measured FMA peak and memory bandwidth). A full sweep up to
N=4096 takes hours; use `--only <kernel>`, `--threads` and `--sizes` for shorter runs.

Results depend on CPU, cache sizes, power and temperature, so compare ratios, not absolute numbers, across machines.

## Limitations

One CPU, `float32` only, square matrices in the final run, no comparison with OpenBLAS/MKL yet. Thread scaling
from 1 to 6 threads is about 4×, below the machine's measured FMA scaling; the cause has not been isolated.
See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for details.

A research project by Shivendra.