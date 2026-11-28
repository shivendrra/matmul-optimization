// src/kernels/treg.c - "transposed-B, register-tiled" GEMM for AVX2+FMA (OpenMP).
//
// Same core idea as hybrid_transposed (copy B -> B^T once so every dot product reads two unit-stride rows),
// but done the way the packed kernel does its inner loop:
//   * 4x3 register tile: 12 independent accumulators (hybrid_transposed has 1) -> FMA latency is hidden
//   * k-blocking (KC) + B^T row-block (NC) sized for L1/L2; A rows and B^T rows are read in place, no packing
//   * the transpose itself is blocked and parallel (the serial transpose cost 5-24% of hybrid_transposed's time)
//
// Per 8-wide k step: 3 B^T loads + 4 A loads feed 12 FMAs (0.58 loads/FMA). Horizontal sums happen once per
// tile per KC block, so a large KC amortises them.
//
// packed_matmul_impl-style signature: treg_matmul_impl(a, b, out, shape_a, shape_b, kc, mc)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <immintrin.h>
#include "../matmul.h"

#ifndef TR_KC
#define TR_KC 1024
#endif
#ifndef TR_MC
#define TR_MC 48
#endif
#ifndef TR_NC
#define TR_NC 192      // rows of B^T per block; multiple of 3
#endif
#define TR_MR 4
#define TR_NR 3

static inline int tr_min(int a, int b) { return a < b ? a : b; }
static inline int tr_roundup(int x, int m) { return (x + m - 1) / m * m; }

static inline float hsum8(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// horizontal sums of three accumulators at once: 5 shuffles/adds instead of 12 -> r = [sum(c0), sum(c1), sum(c2), sum(c2)]
static inline __m128 hsum3(__m256 c0, __m256 c1, __m256 c2) {
  __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(c0, c1), _mm256_hadd_ps(c2, c2));
  return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
}

static inline float dot_k(const float* x, const float* y, int kc) {   // edge helper (single chain, rarely used)
  __m256 acc = _mm256_setzero_ps(); int k = 0;
  for (; k + 8 <= kc; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(y + k), acc);
  float s = hsum8(acc);
  for (; k < kc; k++) s += x[k] * y[k];
  return s;
}

#define TR_ROW(AR, c0, c1, c2) \
  { __m256 x = _mm256_loadu_ps(AR + k); c0 = _mm256_fmadd_ps(x, y0, c0); c1 = _mm256_fmadd_ps(x, y1, c1); c2 = _mm256_fmadd_ps(x, y2, c2); }

// C[4x3] += A[4 rows, kc] . BT[3 rows, kc]^T
static inline void tile_4x3(const float* A, int lda, const float* BT, int ldb, int kc, float* C, int ldc) {
  const float *a0 = A, *a1 = A + lda, *a2 = A + 2 * (size_t)lda, *a3 = A + 3 * (size_t)lda;
  const float *b0 = BT, *b1 = BT + ldb, *b2 = BT + 2 * (size_t)ldb;
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();
  int k = 0, kc8 = kc & ~7;
  for (; k < kc8; k += 8) {
    __m256 y0 = _mm256_loadu_ps(b0 + k), y1 = _mm256_loadu_ps(b1 + k), y2 = _mm256_loadu_ps(b2 + k);
    TR_ROW(a0, c00, c01, c02) TR_ROW(a1, c10, c11, c12) TR_ROW(a2, c20, c21, c22) TR_ROW(a3, c30, c31, c32)
  }
  float t[16];   // 4 rows x 3 sums; each 4-float store spills one slot into the next row, which is overwritten after
  _mm_storeu_ps(t + 0, hsum3(c00, c01, c02));
  _mm_storeu_ps(t + 3, hsum3(c10, c11, c12));
  _mm_storeu_ps(t + 6, hsum3(c20, c21, c22));
  _mm_storeu_ps(t + 9, hsum3(c30, c31, c32));
  for (; k < kc; k++) {
    const float* ar[4] = {a0, a1, a2, a3}; const float* br[3] = {b0, b1, b2};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) t[i * 3 + j] += ar[i][k] * br[j][k];
  }
  for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) C[(size_t)i * ldc + j] += t[i * 3 + j];
}

void treg_matmul_impl(float* a, float* b, float* out, int* shape_a, int* shape_b, int kc_, int mc_) {
  int M = shape_a[0], K = shape_a[1], N = shape_b[1];
  size_t MN = (size_t)M * N;
  #pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)MN; i++) out[i] = 0.0f;
  if (M <= 0 || N <= 0 || K <= 0) return;

  float* bt = aligned_malloc_32((size_t)K * N * sizeof(float));
  if (!bt) { fprintf(stderr, "treg_matmul: allocation failed\n"); exit(EXIT_FAILURE); }
  const int TB = 32;   // blocked, parallel transpose: bt[j*K + i] = b[i*N + j]
  #pragma omp parallel for collapse(2) schedule(static)
  for (int ii = 0; ii < K; ii += TB)
    for (int jj = 0; jj < N; jj += TB) {
      int ie = tr_min(ii + TB, K), je = tr_min(jj + TB, N);
      for (int i = ii; i < ie; i++) for (int j = jj; j < je; j++) bt[(size_t)j * K + i] = b[(size_t)i * N + j];
    }

  int nthr = omp_get_max_threads();
  int KC = tr_min(kc_ > 0 ? kc_ : TR_KC, K);
  int MC = tr_roundup(mc_ > 0 ? mc_ : TR_MC, TR_MR);
  int per = tr_roundup((M + nthr - 1) / nthr, TR_MR);
  if (per < MC) MC = per;
  int NC = tr_roundup(TR_NC, TR_NR);

  #pragma omp parallel
  {
    for (int jc = 0; jc < N; jc += NC) {
      int nc = tr_min(NC, N - jc);
      for (int pc = 0; pc < K; pc += KC) {
        int kc = tr_min(KC, K - pc);
        #pragma omp for schedule(dynamic, 1)
        for (int ic = 0; ic < M; ic += MC) {
          int mc = tr_min(MC, M - ic);
          int i = 0;
          for (; i + TR_MR <= mc; i += TR_MR) {
            const float* Ap = a + (size_t)(ic + i) * K + pc;
            float* Cp = out + (size_t)(ic + i) * N + jc;
            int j = 0;
            for (; j + TR_NR <= nc; j += TR_NR)
              tile_4x3(Ap, K, bt + (size_t)(jc + j) * K + pc, K, kc, Cp + j, N);
            for (; j < nc; j++)                      // leftover columns
              for (int ii = 0; ii < TR_MR; ii++)
                Cp[(size_t)ii * N + j] += dot_k(Ap + (size_t)ii * K, bt + (size_t)(jc + j) * K + pc, kc);
          }
          for (; i < mc; i++) {                      // leftover rows
            const float* Ap = a + (size_t)(ic + i) * K + pc;
            float* Cp = out + (size_t)(ic + i) * N + jc;
            for (int j = 0; j < nc; j++) Cp[j] += dot_k(Ap, bt + (size_t)(jc + j) * K + pc, kc);
          }
        }
        // implicit barrier
      }
    }
  }
  aligned_free(bt);
}

void treg_matmul(float* a, float* b, float* out, int* shape_a, int* shape_b) {
  treg_matmul_impl(a, b, out, shape_a, shape_b, TR_KC, TR_MC);
}