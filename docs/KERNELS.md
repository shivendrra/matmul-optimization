# Kernels

All kernels compute `C[M×N] = A[M×K] · B[K×N]` in `float32`, row-major, and share the signature

```c
void kernel(float* a, float* b, float* out, int* shape_a, int* shape_b);   // shape = {rows, cols}
```

Block-parametrised variants take extra arguments (`block_size`, or `kc, mc`). Every kernel performs
`2·M·N·K` flops; GFLOPS in the results always use that count, and time includes any transpose or packing
the kernel does internally.

Source files: `src/naive_matmul.c`, `src/trans_matmul.c`, `src/kernels/{blocked,openmp,simd,packed,treg}.c`.

## 1. Overview

| Kernel | Layout | Vectorised | Threads | Blocking | Accumulators per output |
|---|---|---|---|---|---|
| `naive` | standard | no (scalar) | 1 | none | 1 |
| `openmp` | standard | no | OpenMP over rows | none | 1 |
| `simd` | standard | AVX2 broadcast | 1 | none | 1 vector |
| `blocked` | standard | compiler auto-vec | 1 | 64³ tiles | many (compiler) |
| `transposed` | Bᵀ | no | 1 | none | 1 |
| `blocked_transpose` | Bᵀ | no | 1 | 64³ tiles | 1 |
| `openmp_transpose` | Bᵀ | no | OpenMP over (i,j) | none | 1 |
| `simd_transpose` | Bᵀ | AVX2 dot product | 1 | none | 1 vector |
| `simd_transpose_blocked` | Bᵀ | AVX2 dot product | 1 | 64³ tiles | 1 vector |
| `hybrid_parallel` | standard | AVX2 broadcast | OpenMP over tiles | `block` on i,j,k | 1 vector |
| `hybrid_transposed` | Bᵀ | AVX2 dot product | OpenMP over tiles | `block` on i,j | 1 vector |
| **`treg`** | Bᵀ | AVX2 dot product, 4×3 tile | OpenMP over A row blocks | `kc`, Bᵀ rows | **12 vectors** |
| `packed` | packed panels | AVX2, 6×16 tile | OpenMP over A row blocks | `kc`, `mc`, `nc` | **12 vectors** |

The two columns that explain most of the measured differences are *layout* (how B is read) and
*accumulators per output* (how well FMA latency is hidden).

## 2. Standard-layout kernels (B read as `B[k*N + j]`)

### `naive`
Triple loop `i → j → k`, scalar `float` sum. The inner loop walks A with stride 1 but B with stride `N`,
so every B access touches a different cache line, and for row strides that are a multiple of 4 KB the
accesses compete for the same cache sets (see [RESULTS.md](RESULTS.md), N=1000 vs 1024).

### `openmp`
The same loop with `#pragma omp parallel for` over rows of the output. Correct and race-free, but still
dominated by the strided B access; it is the `naive` loop run on many threads, and is used as the
single-thread baseline substitute at sizes where `naive` was not run.

### `simd`
For each output row `i` and each group of 8 columns `j`, an AVX2 accumulator holds 8 outputs;
for every `k` it broadcasts `A[i,k]`, loads 8 consecutive B values and does one FMA. Columns beyond
`N & ~7` use a scalar tail. The 8 lanes are 8 *different* outputs, so each output is still summed
sequentially over `k` (same order as `naive`, but with FMA rounding). B is still read with stride `N`
and the loop is unblocked and single-threaded.

### `blocked`
Cache blocking with 64×64×64 tiles, loop order `ii → kk → jj → i → k → j`, with `a[i,k]` held in a scalar and
the inner `j` loop contiguous: `out[i,j] += aik * b[k,j]`. There is no explicit SIMD; GCC vectorises the
inner loop (no reduction, so no `-ffast-math` is needed) and unrolls it into several independent
accumulators. Because `k` blocks ascend, the summation order per output equals `naive`.
Single-threaded. This is the strongest "no-intrinsics" baseline in the study.

### `hybrid_parallel` (`hybrid_parallel_matmul_impl`, `block`)
OpenMP `collapse(2)` over output tiles `(ii, jj)`, so every thread owns disjoint output elements
(no races, no reductions). Inside a tile the `kk` loop is sequential; the micro-kernel is the `simd`
broadcast kernel on a `block × block` B tile with one accumulator vector, and the output tile is loaded and
stored once per `kk` block. Columns beyond `N & ~7` are handled by a serial scalar pass after the parallel
region; `memset` of the output is serial.
**Constraints:** `block` must be a multiple of 8 (otherwise the inner `j += 8` loop overlaps the next tile).
**Behaviour:** one dependent FMA chain per output vector and a strided B tile, which is why it collapses at
leading dimensions that are multiples of 4 KB.

## 3. Transposed-layout kernels (B copied to `Bᵀ[N×K]`, then dot products of contiguous rows)

All of them first build `Bᵀ` so that output `C[i,j]` is the dot product of row `i` of A and row `j` of `Bᵀ`,
both with unit stride. The copy costs O(K·N) extra memory and time.

| Kernel | Transpose | Dot product | Notes |
|---|---|---|---|
| `transposed` | serial, index arithmetic with `/` and `%` | scalar | slow transpose; the buffer must be freed |
| `blocked_transpose` | serial, 64×64 blocked | scalar, 64³ blocked | |
| `openmp_transpose` | parallel, `/` and `%` per element | scalar, `collapse(2)` dynamic | scalar sum cannot be vectorised without `-ffast-math` |
| `simd_transpose` | serial, unblocked | AVX2 FMA, one accumulator, horizontal sum, scalar tail | |
| `simd_transpose_blocked` | serial, unblocked | as above, but per 64-wide `k` block with a horizontal sum each time | extra horizontal sums |
| `hybrid_transposed` | serial, unblocked | AVX2 FMA, one accumulator, over the full `K` | OpenMP over `(ii, jj)` tiles; `block` on i,j only (no `k` blocking) |

Numerics: the dot-product kernels keep 8 partial sums per output and add them at the end, so the summation order
differs from `naive`. The error against a double-precision reference is similar to or smaller than that of the
sequential float sum (see [RESULTS.md](RESULTS.md)).

Common limitation: one dependent FMA chain per output. With FMA latency of several cycles this caps a core
at a small fraction of its throughput, and the unblocked transpose is a serial section. `treg` removes both.

## 4. `treg`: transposed B with a register tile

File: `src/kernels/treg.c`; entry point `treg_matmul_impl(a, b, out, shape_a, shape_b, kc, mc)`.
This is the kernel the study is about. It keeps the transposed-B idea but organises the computation like a
high-performance GEMM, without packing A or B.

1. **Parallel blocked transpose.** `Bᵀ` is built in 32×32 blocks with an OpenMP `collapse(2)` loop, so
   the copy no longer limits scaling.
2. **4×3 register tile.** The micro-kernel computes 4 rows of A against 3 rows of `Bᵀ`, using 12 independent
   AVX2 accumulators. Per 8-wide `k` step it loads 3 `Bᵀ` vectors and 4 A vectors and issues 12 FMAs
   (0.58 loads per FMA). The 12 horizontal sums are done once per tile per `kc` block (three at a time with
   `hadd`), so a large `kc` amortises them.
3. **Blocking.** Loops, outermost first (the output is zero-initialised first and accumulated into):

   ```
   for jc in 0..N step NC            # NC = 192 rows of Bᵀ (compile-time)
     for pc in 0..K step KC          # kc, default 1024
       parallel for ic in 0..M step MC   # mc (rounded to a multiple of 4, shrunk so every thread gets work)
         for i-tile (4 rows of A)
           for j-tile (3 rows of Bᵀ)  tile_4x3(...) -> out += ...
   ```
   A rows and `Bᵀ` rows are read in place (contiguous along `k`), so there is no packing of A or B.
   Edge rows/columns/`k` tails are handled with scalar and single-accumulator code.
4. **Parameters.** `kc` matters (the measured optimum plateaus from 1024 upward); `mc` has almost no effect.
   Tuned values used in the final run: `kc = 1024, mc = 36`.

Memory: one `K×N` float buffer for `Bᵀ`.

## 5. `packed`: BLIS/Goto-style reference kernel

File: `src/kernels/packed.c`; entry `packed_matmul_impl(a, b, out, shape_a, shape_b, kc, mc)`.
This is the standard design from Goto & van de Geijn and BLIS, written here as the upper-reference for the study.
It is **not** a contribution of this project.

```
for jc in 0..N step NC            # NC = 2048 (compile-time default)
  for pc in 0..K step KC          # kc
    pack B[KC × NC] into 16-column micro-panels         (threads share the packing)
    parallel for ic in 0..M step MC                      # mc, multiple of 6
      pack A[MC × KC] into 6-row micro-panels             (each thread packs its own block)
      for jr in 0..NC step 16
        for ir in 0..MC step 6
          6×16 micro-kernel: 12 AVX2 accumulators, C += Apanel · Bpanel
```

- The 16-column B micro-panel (`KC·16` floats) stays in L1 across the `ir` loop, the packed A block in L2,
  the packed B block in L3.
- Partial panels are zero-padded; for partial tiles the micro-kernel writes to a scratch 6×16 tile and only the valid
  part is added to C.
- Memory: one shared `KC×NC` buffer plus one `MC×KC` buffer per thread.
- Tuned values in the final run: `kc` 192–384, `mc` 24–36.

## 6. Parameter constraints and defaults

| Kernel | Parameter | Constraint / default |
|---|---|---|
| `hybrid_parallel`, `hybrid_transposed` | `block` | multiple of 8; tuned 16–32 |
| `treg` | `kc`, `mc`; `TR_NC` | any `kc`; `mc` rounded to a multiple of 4; `TR_NC = 192` (multiple of 3); defaults `kc=1024`, `mc=48` |
| `packed` | `kc`, `mc`; `PK_NC` | any `kc`; `mc` rounded to a multiple of 6; defaults `kc=256`, `mc=96`, `PK_NC=2048` |

`bench --selftest` checks every kernel (and several parameter combinations of the parametrised ones) against a
double-precision reference on 12 awkward shapes, including `1×7·7×1`, `9×17·17×33`, `127×129·129×131`
and `255×256·256×257`, with the thread count set to the maximum available.

## 7. Building blocks used across kernels

- **Row-major, contiguous inputs** are assumed everywhere; no leading-dimension arguments.
- **FMA contraction:** with `-O3 -march=native -std=gnu11` GCC contracts `a*b + c` into FMA also in the scalar
  and auto-vectorised kernels. With `-std=c11` it does not, which changes rounding slightly versus older logs.
- **Alignment:** transposed buffers and packed buffers use 32-byte aligned allocation (`aligned_malloc_32`),
  but all loads are unaligned loads, so alignment is a convenience rather than a requirement.
- **Index types:** loop indices are `int`; large offsets are computed in `size_t`, but dimensions near or above
  46 340 for square matrices can overflow `int` in `M*N` products in the older kernels.

## 8. Reading order for the ablation

`naive` → `transposed` (layout) → `simd_transpose` (AVX2) → `simd_transpose_blocked` (k-blocking) →
`hybrid_transposed` (threads, one accumulator) → `treg` (register tile + parallel transpose) →
`packed` (packing, reference). The standard-layout path is `naive` → `simd` → `blocked` → `hybrid_parallel`.