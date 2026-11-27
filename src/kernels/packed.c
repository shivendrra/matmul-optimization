// src/kernels/packed.c - BLIS/Goto-style single-precision GEMM for AVX2+FMA, OpenMP-parallel.
//
//   C[M x N] = A[M x K] * B[K x N]   (row-major, same convention as the other kernels)
//
// Why this is faster than hybrid_parallel / hybrid_transposed:
//   1. 6x16 register tile: 12 independent ymm accumulators hide FMA latency (your kernels use 1 chain).
//   2. A and B are packed into contiguous micro-panels: no strided B access, so no power-of-two
//      cache-set conflicts, and the microkernel streams both operands with unit stride.
//   3. Cache blocking sized per level: B micro-panel (KC*16 floats) lives in L1, packed A block
//      (MC*KC) in L2, packed B block (KC*NC) in L3.
//
// Tunable at runtime through packed_matmul_impl(..., kc, mc); NC is a compile-time default.
// Build: add src/kernels/packed.c to the gcc line (needs -mavx2 -mfma or -march=native, -fopenmp).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <immintrin.h>
#include "../matmul.h"

#define PK_MR 6
#define PK_NR 16
#ifndef PK_KC
#define PK_KC 256
#endif
#ifndef PK_MC
#define PK_MC 96
#endif
#ifndef PK_NC
#define PK_NC 2048
#endif

static inline int pk_min(int a, int b) { return a < b ? a : b; }
static inline int pk_roundup(int x, int m) { return (x + m - 1) / m * m; }

// ---- microkernel: C[6x16] += Ap[kc x 6] * Bp[kc x 16] ------------------------------------------
#define PK_ROW(r, c0, c1) \
  { __m256 a = _mm256_broadcast_ss(Ap + (r)); c0 = _mm256_fmadd_ps(a, b0, c0); c1 = _mm256_fmadd_ps(a, b1, c1); }
#define PK_STORE(r, c0, c1) \
  { float* cr = C + (size_t)(r) * ldc; \
    _mm256_storeu_ps(cr,     _mm256_add_ps(_mm256_loadu_ps(cr),     c0)); \
    _mm256_storeu_ps(cr + 8, _mm256_add_ps(_mm256_loadu_ps(cr + 8), c1)); }

static inline void ukr_6x16(int kc, const float* Ap, const float* Bp, float* C, int ldc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps(), c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
  for (int p = 0; p < kc; p++) {
    __m256 b0 = _mm256_loadu_ps(Bp), b1 = _mm256_loadu_ps(Bp + 8);
    PK_ROW(0, c00, c01) PK_ROW(1, c10, c11) PK_ROW(2, c20, c21)
    PK_ROW(3, c30, c31) PK_ROW(4, c40, c41) PK_ROW(5, c50, c51)
    Ap += PK_MR; Bp += PK_NR;
  }
  PK_STORE(0, c00, c01) PK_STORE(1, c10, c11) PK_STORE(2, c20, c21)
  PK_STORE(3, c30, c31) PK_STORE(4, c40, c41) PK_STORE(5, c50, c51)
}

// ---- packing -------------------------------------------------------------------------------------
// A block (mc x kc, row-major, leading dim lda) -> panels of 6 rows; within a panel element (p, i) is at p*6+i
static void pack_A(int mc, int kc, const float* A, int lda, float* dst) {
  for (int ir = 0; ir < mc; ir += PK_MR) {
    int mr = pk_min(PK_MR, mc - ir);
    float* d = dst + (size_t)(ir / PK_MR) * kc * PK_MR;
    if (mr < PK_MR) memset(d, 0, (size_t)kc * PK_MR * sizeof(float));
    for (int i = 0; i < mr; i++) {
      const float* s = A + (size_t)(ir + i) * lda;
      for (int p = 0; p < kc; p++) d[p * PK_MR + i] = s[p];
    }
  }
}

// one 16-column panel of B (kc x nr, leading dim ldb) -> contiguous kc x 16, zero padded
static void pack_B_panel(int kc, int nr, const float* B, int ldb, float* dst) {
  for (int p = 0; p < kc; p++) {
    const float* s = B + (size_t)p * ldb;
    float* d = dst + (size_t)p * PK_NR;
    if (nr == PK_NR) { _mm256_storeu_ps(d, _mm256_loadu_ps(s)); _mm256_storeu_ps(d + 8, _mm256_loadu_ps(s + 8)); }
    else { int j = 0; for (; j < nr; j++) d[j] = s[j]; for (; j < PK_NR; j++) d[j] = 0.0f; }
  }
}

// ---- driver --------------------------------------------------------------------------------------
void packed_matmul_impl(float* a, float* b, float* out, int* shape_a, int* shape_b, int kc_, int mc_) {
  int M = shape_a[0], K = shape_a[1], N = shape_b[1];
  size_t MN = (size_t)M * N;
  #pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)MN; i++) out[i] = 0.0f;
  if (M <= 0 || N <= 0 || K <= 0) return;

  int nthr = omp_get_max_threads();
  int KC = pk_min(kc_ > 0 ? kc_ : PK_KC, K);
  int MC = pk_roundup(mc_ > 0 ? mc_ : PK_MC, PK_MR);
  int per = pk_roundup((M + nthr - 1) / nthr, PK_MR);   // give every thread at least one A block when M is small
  if (per < MC) MC = per;
  int NC = pk_min(pk_roundup(PK_NC, PK_NR), pk_roundup(N, PK_NR));

  float* Bpack = aligned_malloc_32((size_t)KC * NC * sizeof(float));
  if (!Bpack) { fprintf(stderr, "packed_matmul: allocation failed\n"); exit(EXIT_FAILURE); }

  #pragma omp parallel
  {
    float* Apack = aligned_malloc_32((size_t)MC * KC * sizeof(float));
    if (!Apack) { fprintf(stderr, "packed_matmul: allocation failed\n"); exit(EXIT_FAILURE); }

    for (int jc = 0; jc < N; jc += NC) {
      int nc = pk_min(NC, N - jc);
      for (int pc = 0; pc < K; pc += KC) {
        int kc = pk_min(KC, K - pc);

        #pragma omp for schedule(static)
        for (int jp = 0; jp < nc; jp += PK_NR)
          pack_B_panel(kc, pk_min(PK_NR, nc - jp), b + (size_t)pc * N + jc + jp, N, Bpack + (size_t)(jp / PK_NR) * kc * PK_NR);
        // implicit barrier: Bpack complete

        #pragma omp for schedule(dynamic, 1)
        for (int ic = 0; ic < M; ic += MC) {
          int mc = pk_min(MC, M - ic);
          pack_A(mc, kc, a + (size_t)ic * K + pc, K, Apack);
          for (int jr = 0; jr < nc; jr += PK_NR) {
            int nr = pk_min(PK_NR, nc - jr);
            const float* Bp = Bpack + (size_t)(jr / PK_NR) * kc * PK_NR;   // stays in L1 across the ir loop
            for (int ir = 0; ir < mc; ir += PK_MR) {
              int mr = pk_min(PK_MR, mc - ir);
              const float* Ap = Apack + (size_t)(ir / PK_MR) * kc * PK_MR;
              float* c = out + (size_t)(ic + ir) * N + jc + jr;
              if (mr == PK_MR && nr == PK_NR) ukr_6x16(kc, Ap, Bp, c, N);
              else {
                float tmp[PK_MR * PK_NR] = {0};
                ukr_6x16(kc, Ap, Bp, tmp, PK_NR);
                for (int i = 0; i < mr; i++) for (int j = 0; j < nr; j++) c[(size_t)i * N + j] += tmp[i * PK_NR + j];
              }
            }
          }
        }
        // implicit barrier: Bpack may be overwritten next iteration
      }
    }
    aligned_free(Apack);
  }
  aligned_free(Bpack);
}

void packed_matmul(float* a, float* b, float* out, int* shape_a, int* shape_b) {
  packed_matmul_impl(a, b, out, shape_a, shape_b, PK_KC, PK_MC);
}