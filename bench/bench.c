// bench.c - reproducible benchmark + correctness harness for the matmul kernels
//
// Build (run from project root, same layout as your debug.c):
//   gcc -O3 -march=native -fopenmp -std=gnu11 -o bench bench.c src/naive_matmul.c src/trans_matmul.c src/kernels/blocked.c src/kernels/openmp.c src/kernels/simd.c src/kernels/packed.c src/kernels/treg.c -lm
//   (optional OpenBLAS reference: add -DUSE_BLAS -lopenblas)
//
// Examples:
//   bench --selftest
//   set OMP_PROC_BIND=close
//   set OMP_PLACES=cores
//   bench --sizes 256,512,1000,1024,1025,2048 --blocks 16,32,64,128 --threads 1,2,4,6 --rect
//         --git <hash> --flags "-O3 -march=native -fopenmp -std=gnu11"
//
// Outputs: results/meta.csv (system info, measured FMA peak, memory bandwidth)
//          results/bench.csv (one row per method/threads/block/shape)

#include "src/matmul.h"
#include "src/inc/random.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <omp.h>
#include <time.h>
#include <immintrin.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0755)
#endif
// High-resolution monotonic timer. now() on MinGW only ticks every 1 ms, which made every
// sub-10 ms measurement in the first run meaningless (t_median = 0 -> inf GFLOPS).
#ifdef _WIN32
static double now(void) {
  static LARGE_INTEGER f; LARGE_INTEGER c;
  if (!f.QuadPart) QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}
#define TIMER_NAME "QueryPerformanceCounter"
#else
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
#define TIMER_NAME "clock_gettime(CLOCK_MONOTONIC)"
#endif
#ifdef USE_BLAS
#include <cblas.h>
extern void openblas_set_num_threads(int);
#endif

// block-parametrised kernels (defined in your .c files, not declared in matmul.h)
void hybrid_parallel_matmul_impl(float*, float*, float*, int*, int*, int);
void hybrid_transposed_matmul_impl(float*, float*, float*, int*, int*, int);
void packed_matmul_impl(float*, float*, float*, int*, int*, int, int);
void treg_matmul_impl(float*, float*, float*, int*, int*, int, int);

typedef void (*fn5)(float*, float*, float*, int*, int*);
typedef void (*fn6)(float*, float*, float*, int*, int*, int);
typedef void (*fn7)(float*, float*, float*, int*, int*, int, int);   // (kc, mc)

typedef struct {
  const char* name;
  fn5 f5;
  fn6 f6;      // block-parametrised variant (if non-NULL it is used)
  int parallel;  // 1 = honours omp thread count
  int max_dim;   // skip when max(M,K,N) > max_dim (unless --full)
  fn7 f7;        // (kc, mc)-parametrised variant: block column = kc, aux column = mc
} Kernel;

static void naive_wrap(float* a, float* b, float* o, int* sa, int* sb) { naive_matmul(a, b, o, sa, sb, 2, 0, 0); }
#ifdef USE_BLAS
static void blas_wrap(float* a, float* b, float* o, int* sa, int* sb) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, sa[0], sb[1], sa[1], 1.0f, a, sa[1], b, sb[1], 0.0f, o, sb[1]);
}
#endif

static const Kernel KERNELS[] = {
  {"naive",                         naive_wrap,                    NULL, 0, 1024},
  {"openmp",                        openmp_matmul,                 NULL, 1, 2048},
  {"simd",                          simd_matmul,                   NULL, 0, 2048},
  {"blocked",                       blocked_matmul,                NULL, 0, INT_MAX},
  {"hybrid_parallel",               NULL, hybrid_parallel_matmul_impl,   1, INT_MAX},
  {"transposed",                    transposed_matmul,             NULL, 0, 2048},
  {"simd_transpose",                simd_transpose_matmul,         NULL, 0, INT_MAX},
  {"simd_transpose_blocked",        simd_transpose_matmul_blocked, NULL, 0, INT_MAX},
  {"openmp_transpose",              openmp_transpose_matmul,       NULL, 1, INT_MAX},
  {"blocked_transpose",             blocked_transpose_matmul,      NULL, 0, INT_MAX},
  {"hybrid_transposed",             NULL, hybrid_transposed_matmul_impl, 1, INT_MAX},
  {"packed",                        NULL, NULL,                    1, INT_MAX, packed_matmul_impl},
  {"treg",                          NULL, NULL,                    1, INT_MAX, treg_matmul_impl},
#ifdef USE_BLAS
  {"openblas",                      blas_wrap,                     NULL, 1, INT_MAX},
#endif
};
#define NK ((int)(sizeof(KERNELS) / sizeof(KERNELS[0])))
static int uses_block(const Kernel* k) { return k->f6 != NULL || k->f7 != NULL; }

typedef struct {
  int sizes[32]; int nsizes;
  int shapes[32][3]; int nshapes;   // explicit MxKxN
  int rect;
  int blocks[16]; int nblocks;
  int kcs[16]; int nkc; int mcs[16]; int nmc;   // packed kernel sweep
  int tkcs[16]; int ntkc; int tmcs[16]; int ntmc;   // treg-specific sweep (its optimum differs from packed's)
  int threads[16]; int nthreads;
  int warmup, minreps, maxreps; double mintime, maxtime, minsample;
  int full, noref, nopeak, selftest;
  const char* out; const char* meta; const char* git; const char* flags; const char* only;
} Opts;

static int parse_list(const char* s, int* out, int max) {
  int n = 0; char* end;
  while (*s && n < max) { out[n++] = (int)strtol(s, &end, 10); if (end == s) break; s = (*end == ',') ? end + 1 : end; if (!*end) break; }
  return n;
}

// ---------------------------------------------------------------- reference & error metrics
// double-precision reference (ikj order, double accumulators): error is ~1e-16*sqrt(K), negligible vs float.
static void ref_matmul(const float* A, const float* B, double* R, int M, int K, int N) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    double* r = R + (size_t)i * N;
    for (int j = 0; j < N; j++) r[j] = 0.0;
    for (int k = 0; k < K; k++) {
      double a = A[(size_t)i * K + k];
      const float* b = B + (size_t)k * N;
      for (int j = 0; j < N; j++) r[j] += a * (double)b[j];
    }
  }
}

typedef struct { double rel_fro, max_abs, ratio; long nonfinite; int pass; } Err;

// ratio = rel_fro / (K * u), u = unit roundoff; the classical normwise worst-case bound is ~K*u, so ratio < 1 passes.
static Err check_output(const float* C, const double* ref, size_t MN, int K) {
  Err e = {0, 0, 0, 0, 0};
  double s = 0, r = 0;
  for (size_t i = 0; i < MN; i++) {
    float v = C[i];
    if (!isfinite(v)) { e.nonfinite++; continue; }   // NaN poison => unwritten / garbage output is caught
    double d = (double)v - ref[i];
    s += d * d; r += ref[i] * ref[i];
    if (fabs(d) > e.max_abs) e.max_abs = fabs(d);
  }
  e.rel_fro = r > 0 ? sqrt(s / r) : sqrt(s);
  e.ratio = e.rel_fro / ((double)K * FLT_EPSILON * 0.5);
  e.pass = (e.nonfinite == 0 && e.ratio < 1.0);
  return e;
}

// ---------------------------------------------------------------- stats
static int cmp_d(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }

#define MAXREPS 200
#define CALL() do { if (k->f7) k->f7(A, B, C, sa, sb, block, aux); else if (k->f6) k->f6(A, B, C, sa, sb, block); else k->f5(A, B, C, sa, sb); } while (0)

static void set_threads(int t) {
  omp_set_num_threads(t);
#ifdef USE_BLAS
  openblas_set_num_threads(t);
#endif
}

static void run_case(FILE* csv, const Kernel* k, int threads, int block, int aux, int M, int K, int N, float* A, float* B, float* C, const double* ref, const Opts* o) {
  int sa[2] = {M, K}, sb[2] = {K, N};
  size_t MN = (size_t)M * N;
  set_threads(threads);

  // correctness run on NaN-poisoned output (also serves as first warm-up)
  for (size_t i = 0; i < MN; i++) C[i] = NAN;
  CALL();
  Err e = {0, 0, 0, 0, 1};
  if (ref) e = check_output(C, ref, MN, K);

  for (int w = 1; w < o->warmup; w++) CALL();

  // each timed sample runs the kernel `iters` times so that a sample lasts >= minsample (default 10 ms);
  // keeps the relative timer error negligible even for tiny matrices.
  double tc = now(); CALL(); tc = now() - tc;
  int iters = 1;
  if (tc < o->minsample) { iters = (int)(o->minsample / (tc > 1e-7 ? tc : 1e-7)) + 1; if (iters > 2000) iters = 2000; }

  double ts[MAXREPS]; int n = 0; double total = 0;
  int maxreps = o->maxreps < MAXREPS ? o->maxreps : MAXREPS;
  while (n < maxreps && (n < o->minreps || total < o->mintime)) {
    double t0 = now();
    for (int it = 0; it < iters; it++) CALL();
    double el = now() - t0;
    double dt = el / iters;
    ts[n++] = dt; total += el;
    if (n >= 3 && total > o->maxtime) break;   // very slow kernels: stop after 3 reps
  }
  double sorted[MAXREPS]; memcpy(sorted, ts, n * sizeof(double));
  qsort(sorted, n, sizeof(double), cmp_d);
  double mean = 0, var = 0;
  for (int i = 0; i < n; i++) mean += ts[i];
  mean /= n;
  for (int i = 0; i < n; i++) var += (ts[i] - mean) * (ts[i] - mean);
  double sd = n > 1 ? sqrt(var / (n - 1)) : 0.0;
  double med = (n % 2) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
  double p25 = sorted[(int)(0.25 * (n - 1))], p75 = sorted[(int)(0.75 * (n - 1) + 0.5)];
  double flops = 2.0 * M * K * N;

  fprintf(csv, "%s,%d,%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.4f,%.4f,%.3e,%.3e,%.4f,%ld,%d,%d\n",
          k->name, threads, block, M, K, N, n, sorted[0], med, mean, sd, p25, p75,
          flops / med / 1e9, flops / sorted[0] / 1e9, e.rel_fro, e.max_abs, e.ratio, e.nonfinite, e.pass, aux);
  fflush(csv);
  printf("  %-24s thr=%d blk=%-4d aux=%-4d %9.3f ms  %8.2f GFLOPS  err/Ku=%.3f %s\n", k->name, threads, block, aux,
         med * 1e3, flops / med / 1e9, e.ratio, e.pass ? "" : "  <-- FAIL");
}

// ---------------------------------------------------------------- data
static void fill(float* p, size_t n, uint64_t seed) { RNG r; rng_state(&r, seed); rng_randn(&r, p, n); }

// serial unblocked transpose, identical to what hybrid_transposed/simd_transpose do inside their timed region
static void transpose_probe(FILE* csv, const float* B, float* BT, int K, int N, int reps) {
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    double t0 = now();
    for (int i = 0; i < K; i++) for (int j = 0; j < N; j++) BT[(size_t)j * K + i] = B[(size_t)i * N + j];
    double dt = now() - t0; if (dt < best) best = dt;
  }
  fprintf(csv, "_transpose_serial,1,0,0,%d,%d,%d,%.9f,%.9f,%.9f,0,%.9f,%.9f,0,0,0,0,0,0,1,0\n", K, N, reps, best, best, best, best, best);
}

// ---------------------------------------------------------------- machine ceilings
static volatile float g_sink;

static double peak_fma_gflops(int threads) {
  const long iters = 100000000L;
  double t0 = now();
  #pragma omp parallel num_threads(threads)
  {
    __m256 acc[12]; __m256 x = _mm256_set1_ps(1.0000001f), y = _mm256_set1_ps(0.9999999f);
    for (int i = 0; i < 12; i++) acc[i] = _mm256_set1_ps((float)i);
    for (long it = 0; it < iters; it++)
      for (int i = 0; i < 12; i++) acc[i] = _mm256_fmadd_ps(x, y, acc[i]);
    float s = 0, tmp[8];
    for (int i = 0; i < 12; i++) { _mm256_storeu_ps(tmp, acc[i]); s += tmp[0]; }
    #pragma omp critical
    g_sink += s;
  }
  double dt = now() - t0;
  return (double)threads * iters * 12 * 8 * 2 / dt / 1e9;
}

static double triad_gbs(int threads) {
  size_t n = (size_t)32 << 20;
  float *a = aligned_malloc_32(n * 4), *b = aligned_malloc_32(n * 4), *c = aligned_malloc_32(n * 4);
  if (!a || !b || !c) return 0;
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (long i = 0; i < (long)n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }
  double best = 0;
  for (int r = 0; r < 5; r++) {
    double t0 = now();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (long i = 0; i < (long)n; i++) a[i] = b[i] + 3.0f * c[i];
    double dt = now() - t0;
    double gbs = 12.0 * n / dt / 1e9; if (gbs > best) best = gbs;
  }
  g_sink += a[n / 2];
  aligned_free(a); aligned_free(b); aligned_free(c);
  return best;
}

static void cpu_name(char* buf, size_t len) {
  const char* e = getenv("PROCESSOR_IDENTIFIER");
  if (e) { snprintf(buf, len, "%s", e); return; }
  snprintf(buf, len, "unknown");
  FILE* f = fopen("/proc/cpuinfo", "r");
  if (!f) return;
  char line[512];
  while (fgets(line, sizeof line, f)) {
    if (!strncmp(line, "model name", 10)) {
      char* c = strchr(line, ':');
      if (c) { snprintf(buf, len, "%s", c + 2); buf[strcspn(buf, "\r\n")] = 0; for (char* p = buf; *p; p++) if (*p == ',') *p = ';'; }
      break;
    }
  }
  fclose(f);
}

static void write_meta(const Opts* o) {
  FILE* m = fopen(o->meta, "w");
  if (!m) { fprintf(stderr, "cannot write %s\n", o->meta); return; }
  char cpu[256]; cpu_name(cpu, sizeof cpu);
  const char* pb = getenv("OMP_PROC_BIND"); const char* pl = getenv("OMP_PLACES");
  fprintf(m, "key,value\n");
  fprintf(m, "compiled,%s %s\n", __DATE__, __TIME__);
  fprintf(m, "compiler,\"%s\"\n", __VERSION__);
  fprintf(m, "build_flags,\"%s\"\n", o->flags ? o->flags : "unknown");
  fprintf(m, "git_hash,%s\n", o->git ? o->git : "unknown");
  fprintf(m, "cpu,\"%s\"\n", cpu);
  fprintf(m, "omp_max_threads,%d\n", omp_get_max_threads());
  fprintf(m, "omp_num_procs,%d\n", omp_get_num_procs());
  fprintf(m, "omp_proc_bind,\"%s\"\n", pb ? pb : "unset");
  fprintf(m, "omp_places,\"%s\"\n", pl ? pl : "unset");
  // compile-time facts recorded automatically (works even when --flags is forgotten)
  fprintf(m, "build_macros,\"");
#ifdef __AVX2__
  fprintf(m, "AVX2 ");
#endif
#ifdef __FMA__
  fprintf(m, "FMA ");
#endif
#ifdef _OPENMP
  fprintf(m, "OPENMP=%d ", _OPENMP);
#endif
#ifdef __OPTIMIZE__
  fprintf(m, "OPTIMIZE ");
#endif
#ifdef __FAST_MATH__
  fprintf(m, "FAST_MATH ");
#endif
#ifdef __STDC_VERSION__
  fprintf(m, "STDC=%ld ", (long)__STDC_VERSION__);
#endif
  fprintf(m, "\"\n");
  fprintf(m, "seed,42/1337\n");
  fprintf(m, "timer,%s\n", TIMER_NAME);
  if (!o->nopeak) {
    int maxt = omp_get_max_threads();
    printf("Measuring FMA peak and memory bandwidth...\n");
    for (int t = 1; t <= maxt; t++) {
      double p = 0, bw = 0;
      for (int r = 0; r < 3; r++) { double x = peak_fma_gflops(t); if (x > p) p = x; double y = triad_gbs(t); if (y > bw) bw = y; }   // best of 3: clocks ramp/throttle
      fprintf(m, "peak_fma_gflops_t%d,%.2f\n", t, p);
      fprintf(m, "triad_gbs_t%d,%.2f\n", t, bw);
      printf("  threads=%d  FMA peak %.1f GFLOPS   triad %.1f GB/s\n", t, p, bw);
    }
  }
  fclose(m);
}

// ---------------------------------------------------------------- self test (odd shapes)
static int selftest(void) {
  static const int S[][3] = {{1,1,1},{1,7,1},{3,5,7},{1,64,64},{64,64,1},{9,17,33},{2,300,2},{63,65,67},
                             {100,37,53},{127,129,131},{255,256,257},{33,1,40}};
  static const int BL[] = {8, 24, 64};   // hybrid kernels require block % 8 == 0
  int fails = 0, total = 0;
  int thr = omp_get_max_threads();
  for (size_t s = 0; s < sizeof(S) / sizeof(S[0]); s++) {
    int M = S[s][0], K = S[s][1], N = S[s][2];
    float *A = aligned_malloc_32((size_t)M * K * 4), *B = aligned_malloc_32((size_t)K * N * 4), *C = aligned_malloc_32((size_t)M * N * 4);
    double* R = malloc((size_t)M * N * sizeof(double));
    fill(A, (size_t)M * K, 42); fill(B, (size_t)K * N, 1337);
    ref_matmul(A, B, R, M, K, N);
    int sa[2] = {M, K}, sb[2] = {K, N};
    for (int ki = 0; ki < NK; ki++) {
      const Kernel* k = &KERNELS[ki];
      int nb = uses_block(k) ? 3 : 1;
      for (int bi = 0; bi < nb * (k->f7 ? 3 : 1); bi++) {
        static const int AUXL[] = {6, 30, 96};
        int block = uses_block(k) ? BL[bi % 3] : 0;
        int aux = k->f7 ? AUXL[bi / 3] : 0;
        set_threads(thr);
        for (size_t i = 0; i < (size_t)M * N; i++) C[i] = NAN;
        CALL();
        Err e = check_output(C, R, (size_t)M * N, K);
        total++;
        if (!e.pass) { fails++; printf("FAIL %-24s blk=%-3d  %dx%d @ %dx%d  rel_fro=%.2e nonfinite=%ld ratio=%.3f (aux=%d)\n",
                                       k->name, block, M, K, K, N, e.rel_fro, e.nonfinite, e.ratio, aux); }
      }
    }
    aligned_free(A); aligned_free(B); aligned_free(C); free(R);
  }
  printf("selftest: %d/%d passed\n", total - fails, total);
  return fails ? 1 : 0;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  Opts o; memset(&o, 0, sizeof o);
  o.warmup = 2; o.minreps = 5; o.maxreps = 30; o.mintime = 0.5; o.maxtime = 60; o.minsample = 0.01;
  o.out = "results/bench.csv"; o.meta = "results/meta.csv";
  int dflt_sizes[] = {127, 256, 511, 512, 1000, 1024, 1025, 2048, 3072};
  int dflt_blocks[] = {8, 16, 32, 64, 128};
  for (int i = 1; i < argc; i++) {
    const char* a = argv[i]; const char* v = (i + 1 < argc) ? argv[i + 1] : "";
    if (!strcmp(a, "--sizes")) { o.nsizes = parse_list(v, o.sizes, 32); i++; }
    else if (!strcmp(a, "--blocks")) { o.nblocks = parse_list(v, o.blocks, 16); i++; }
    else if (!strcmp(a, "--kc")) { o.nkc = parse_list(v, o.kcs, 16); i++; }
    else if (!strcmp(a, "--treg-kc")) { o.ntkc = parse_list(v, o.tkcs, 16); i++; }
    else if (!strcmp(a, "--treg-mc")) { o.ntmc = parse_list(v, o.tmcs, 16); i++; }
    else if (!strcmp(a, "--mc")) { o.nmc = parse_list(v, o.mcs, 16); i++; }
    else if (!strcmp(a, "--threads")) { o.nthreads = parse_list(v, o.threads, 16); i++; }
    else if (!strcmp(a, "--shape")) { int t[3]; if (parse_list(v, t, 3) == 3 || sscanf(v, "%dx%dx%d", &t[0], &t[1], &t[2]) == 3) { memcpy(o.shapes[o.nshapes++], t, sizeof t); } i++; }
    else if (!strcmp(a, "--warmup")) { o.warmup = atoi(v); i++; }
    else if (!strcmp(a, "--minreps")) { o.minreps = atoi(v); i++; }
    else if (!strcmp(a, "--maxreps")) { o.maxreps = atoi(v); i++; }
    else if (!strcmp(a, "--mintime")) { o.mintime = atof(v); i++; }
    else if (!strcmp(a, "--minsample")) { o.minsample = atof(v); i++; }
    else if (!strcmp(a, "--maxtime")) { o.maxtime = atof(v); i++; }
    else if (!strcmp(a, "--out")) { o.out = v; i++; }
    else if (!strcmp(a, "--meta")) { o.meta = v; i++; }
    else if (!strcmp(a, "--git")) { o.git = v; i++; }
    else if (!strcmp(a, "--flags")) { o.flags = v; i++; }
    else if (!strcmp(a, "--only")) { o.only = v; i++; }
    else if (!strcmp(a, "--rect")) o.rect = 1;
    else if (!strcmp(a, "--full")) o.full = 1;
    else if (!strcmp(a, "--no-ref")) o.noref = 1;
    else if (!strcmp(a, "--no-peak")) o.nopeak = 1;
    else if (!strcmp(a, "--selftest")) o.selftest = 1;
    else { fprintf(stderr, "unknown option %s\n", a); return 2; }
  }
  if (o.selftest) return selftest();
  if (!o.nsizes && !o.nshapes) { memcpy(o.sizes, dflt_sizes, sizeof dflt_sizes); o.nsizes = sizeof(dflt_sizes) / sizeof(int); }
  if (!o.nkc) { int d[] = {128, 256, 512}; memcpy(o.kcs, d, sizeof d); o.nkc = 3; }
  if (!o.nmc) { int d[] = {48, 96, 192}; memcpy(o.mcs, d, sizeof d); o.nmc = 3; }
  if (!o.nblocks) { memcpy(o.blocks, dflt_blocks, sizeof dflt_blocks); o.nblocks = 5; }
  if (!o.nthreads) {
    int mx = omp_get_max_threads(); o.threads[0] = 1; o.nthreads = 1;
    for (int t = 2; t < mx; t *= 2) o.threads[o.nthreads++] = t;
    if (mx > 1) o.threads[o.nthreads++] = mx;
  }
  for (int b = 0; b < o.nblocks; b++) if (o.blocks[b] % 8) { fprintf(stderr, "block %d must be a multiple of 8\n", o.blocks[b]); return 2; }

  MKDIR("results");
  write_meta(&o);
  FILE* csv = fopen(o.out, "w");
  if (!csv) { fprintf(stderr, "cannot open %s\n", o.out); return 1; }
  fprintf(csv, "method,threads,block,M,K,N,reps,t_min,t_median,t_mean,t_std,t_p25,t_p75,gflops_median,gflops_best,rel_fro,max_abs,err_over_Ku,nonfinite,pass,aux\n");

  // build shape list
  int shapes[96][3]; int ns = 0;
  for (int i = 0; i < o.nsizes; i++) {
    int n = o.sizes[i];
    shapes[ns][0] = shapes[ns][1] = shapes[ns][2] = n; ns++;
    if (o.rect) { shapes[ns][0] = n; shapes[ns][1] = n / 2; shapes[ns][2] = n; ns++; }
  }
  for (int i = 0; i < o.nshapes; i++) { memcpy(shapes[ns], o.shapes[i], sizeof shapes[ns]); ns++; }

  for (int s = 0; s < ns; s++) {
    int M = shapes[s][0], K = shapes[s][1], N = shapes[s][2];
    int maxdim = M > K ? (M > N ? M : N) : (K > N ? K : N);
    printf("\n=== %dx%d @ %dx%d ===\n", M, K, K, N);
    float *A = aligned_malloc_32((size_t)M * K * 4), *B = aligned_malloc_32((size_t)K * N * 4), *C = aligned_malloc_32((size_t)M * N * 4);
    float* BT = aligned_malloc_32((size_t)K * N * 4);
    double* R = o.noref ? NULL : malloc((size_t)M * N * sizeof(double));
    if (!A || !B || !C || !BT || (!o.noref && !R)) { fprintf(stderr, "allocation failed\n"); return 1; }
    fill(A, (size_t)M * K, 42); fill(B, (size_t)K * N, 1337);
    if (R) { set_threads(omp_get_max_threads()); ref_matmul(A, B, R, M, K, N); }
    transpose_probe(csv, B, BT, K, N, 5);

    for (int ki = 0; ki < NK; ki++) {
      const Kernel* k = &KERNELS[ki];
      if (o.only && !strstr(k->name, o.only)) continue;
      if (!o.full && maxdim > k->max_dim) continue;
      int nt = k->parallel ? o.nthreads : 1;
      for (int ti = 0; ti < nt; ti++) {
        int thr = k->parallel ? o.threads[ti] : 1;
        int is_treg = k->f7 && !strcmp(k->name, "treg") && o.ntkc && o.ntmc;
        const int* kl = is_treg ? o.tkcs : o.kcs; const int* ml = is_treg ? o.tmcs : o.mcs;
        int nb = k->f7 ? (is_treg ? o.ntkc : o.nkc) : (k->f6 ? o.nblocks : 1);
        int na = k->f7 ? (is_treg ? o.ntmc : o.nmc) : 1;
        for (int bi = 0; bi < nb; bi++) for (int ai = 0; ai < na; ai++) {
          int block = k->f7 ? kl[bi] : (k->f6 ? o.blocks[bi] : 0);
          int aux = k->f7 ? ml[ai] : 0;
          run_case(csv, k, thr, block, aux, M, K, N, A, B, C, R, &o);
        }
      }
    }
    aligned_free(A); aligned_free(B); aligned_free(C); aligned_free(BT); free(R);
  }
  fclose(csv);
  if (!o.nopeak) {   // re-measure ceilings after the sweep (sustained clocks / thermal state); analyze.py uses the max
    FILE* m = fopen(o.meta, "a");
    if (m) {
      int mx = omp_get_max_threads();
      for (int t = 1; t <= mx; t += (mx > 1 ? mx - 1 : 1)) {
        double p = 0; for (int r = 0; r < 3; r++) { double x = peak_fma_gflops(t); if (x > p) p = x; }
        fprintf(m, "peak_fma_gflops_t%d_end,%.2f\n", t, p);
      }
      fclose(m);
    }
  }
  printf("\nDone. Results in %s and %s\n", o.out, o.meta);
  return 0;
}