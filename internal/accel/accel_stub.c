/*
 * Shared native acceleration stub for ks250206/moonScienceCore/internal/accel.
 *
 * Layer 1: Optional dynamic (or static via -DMOONSCI_STATIC_BLAS) OpenBLAS / LAPACK
 *          with zero-transpose dgesv (dgetrf + dgetrs('T')) and zero-transpose dgesdd (via A^T).
 * Layer 2: Built-in zero-dependency BLIS-packed SIMD dgemm (runtime-dispatched
 *          AVX-512F 8x16 / AVX2+FMA 6x8 / portable C99 restrict 4x4 fallback).
 */

#include <limits.h>
#include <math.h>
#include <moonbit.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
   typedef HMODULE moonsci_lib_t;
#  define MOONSCI_DLOPEN(p) LoadLibraryA(p)
#  define MOONSCI_DLSYM(h, s) ((void *)GetProcAddress((h), (s)))
#  define MOONSCI_DLCLOSE(h) FreeLibrary(h)
#else
#  include <dlfcn.h>
#  include <pthread.h>
   typedef void *moonsci_lib_t;
#  define MOONSCI_DLOPEN(p) dlopen((p), RTLD_LAZY | RTLD_LOCAL)
#  define MOONSCI_DLSYM(h, s) dlsym((h), (s))
#  define MOONSCI_DLCLOSE(h) dlclose(h)
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__EMSCRIPTEN__)
#  include <immintrin.h>
#  define MOONSCI_X86_SIMD 1
#else
#  define MOONSCI_X86_SIMD 0
#endif

/* Function pointer typedefs (LP64 32-bit Fortran ints + hidden char lengths) */
typedef void (*fn_cblas_dgemm_t)(
  int, int, int, int, int, int,
  double, const double *, int, const double *, int,
  double, double *, int
);
typedef void (*fn_dgemm_t)(
  const char *, const char *, const int *, const int *, const int *,
  const double *, const double *, const int *, const double *, const int *,
  const double *, double *, const int *, size_t, size_t
);
typedef void (*fn_dgesv_t)(
  const int *, const int *, double *, const int *, int *,
  double *, const int *, int *
);
typedef void (*fn_dgetrf_t)(
  const int *, const int *, double *, const int *, int *, int *
);
typedef void (*fn_dgetrs_t)(
  const char *, const int *, const int *, const double *, const int *,
  const int *, double *, const int *, int *, size_t
);
typedef void (*fn_dpotrf_t)(
  const char *, const int *, double *, const int *, int *, size_t
);
typedef void (*fn_dgeqrf_t)(
  const int *, const int *, double *, const int *, double *,
  double *, const int *, int *
);
typedef void (*fn_dorgqr_t)(
  const int *, const int *, const int *, double *, const int *,
  const double *, double *, const int *, int *
);
typedef void (*fn_dsyevd_t)(
  const char *, const char *, const int *, double *, const int *, double *,
  double *, const int *, int *, const int *, int *, size_t, size_t
);
typedef void (*fn_dsyev_t)(
  const char *, const char *, const int *, double *, const int *, double *,
  double *, const int *, int *, size_t, size_t
);
typedef void (*fn_dgesdd_t)(
  const char *, const int *, const int *, double *, const int *, double *,
  double *, const int *, double *, const int *,
  double *, const int *, int *, int *, size_t
);
typedef void (*fn_dgesvd_t)(
  const char *, const char *, const int *, const int *, double *, const int *, double *,
  double *, const int *, double *, const int *,
  double *, const int *, int *, size_t, size_t
);

typedef struct {
  int initialized;
  int has_blas;
  int has_lapack;
  int simd_level; /* 0 = scalar/restrict, 1 = AVX2+FMA, 2 = AVX-512F */
  moonsci_lib_t handle;
  fn_cblas_dgemm_t cblas_dgemm;
  fn_dgemm_t dgemm;
  fn_dgesv_t dgesv;
  fn_dgetrf_t dgetrf;
  fn_dgetrs_t dgetrs;
  fn_dpotrf_t dpotrf;
  fn_dgeqrf_t dgeqrf;
  fn_dorgqr_t dorgqr;
  fn_dsyevd_t dsyevd;
  fn_dsyev_t dsyev;
  fn_dgesdd_t dgesdd;
  fn_dgesvd_t dgesvd;
} moonsci_accel_state_t;

static moonsci_accel_state_t g_accel = {0};

#ifdef MOONSCI_STATIC_BLAS
extern void cblas_dgemm(
  int, int, int, int, int, int,
  double, const double *, int, const double *, int,
  double, double *, int
);
extern void dgemm_(
  const char *, const char *, const int *, const int *, const int *,
  const double *, const double *, const int *, const double *, const int *,
  const double *, double *, const int *, size_t, size_t
);
extern void dgesv_(
  const int *, const int *, double *, const int *, int *,
  double *, const int *, int *
);
extern void dgetrf_(
  const int *, const int *, double *, const int *, int *, int *
);
extern void dgetrs_(
  const char *, const int *, const int *, const double *, const int *,
  const int *, double *, const int *, int *, size_t
);
extern void dpotrf_(
  const char *, const int *, double *, const int *, int *, size_t
);
extern void dgeqrf_(
  const int *, const int *, double *, const int *, double *,
  double *, const int *, int *
);
extern void dorgqr_(
  const int *, const int *, const int *, double *, const int *,
  const double *, double *, const int *, int *
);
extern void dsyevd_(
  const char *, const char *, const int *, double *, const int *, double *,
  double *, const int *, int *, const int *, int *, size_t, size_t
);
extern void dsyev_(
  const char *, const char *, const int *, double *, const int *, double *,
  double *, const int *, int *, size_t, size_t
);
extern void dgesdd_(
  const char *, const int *, const int *, double *, const int *, double *,
  double *, const int *, double *, const int *,
  double *, const int *, int *, int *, size_t
);
extern void dgesvd_(
  const char *, const char *, const int *, const int *, double *, const int *, double *,
  double *, const int *, double *, const int *,
  double *, const int *, int *, size_t, size_t
);
#endif

static void detect_simd(void) {
#if MOONSCI_X86_SIMD
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f")) {
    g_accel.simd_level = 2;
  } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    g_accel.simd_level = 1;
  } else {
    g_accel.simd_level = 0;
  }
#else
  g_accel.simd_level = 0;
#endif
}

static void *resolve_sym(moonsci_lib_t h, const char *primary, const char *alt) {
  void *p = MOONSCI_DLSYM(h, primary);
  if (!p && alt) p = MOONSCI_DLSYM(h, alt);
  return p;
}

static int bind_from_handle(moonsci_lib_t h) {
  fn_cblas_dgemm_t f_cblas = (fn_cblas_dgemm_t)resolve_sym(h, "cblas_dgemm", "scipy_cblas_dgemm");
  fn_dgemm_t f_dgemm = (fn_dgemm_t)resolve_sym(h, "dgemm_", "scipy_dgemm_");
  if (!f_cblas && !f_dgemm) {
    return 0;
  }
  fn_dgesv_t f_dgesv = (fn_dgesv_t)resolve_sym(h, "dgesv_", "scipy_dgesv_");
  if (f_dgesv != NULL) {
    /* LP64 vs ILP64 ABI safety probe:
     * Pre-fill the upper 32 bits of pipiv[0] and pinfo with sentinel 0x5A5A5A5A.
     * An LP64 (32-bit int) library writes only the low 32 bits, leaving the high half
     * untouched as 0x5A5A5A5A; an ILP64 (64-bit int) library writes 8 bytes (0x00000000
     * in the high half), which immediately fails this check. */
    const uint32_t sentinel_hi = 0x5A5A5A5AU;
    int64_t pn = 1, pnrhs = 1, plda = 1, pldb = 1;
    uint64_t pinfo = ((uint64_t)sentinel_hi << 32) | 0xFFFFFFFFU;
    uint64_t pipiv[2] = { ((uint64_t)sentinel_hi << 32), 0x1234567812345678ULL };
    double pa = 2.0, pb = 1.0;
    f_dgesv((int *)&pn, (int *)&pnrhs, &pa, (int *)&plda,
            (int *)pipiv, &pb, (int *)&pldb, (int *)&pinfo);
    int32_t ipiv0 = (int32_t)(pipiv[0] & 0xFFFFFFFFULL);
    uint32_t ipiv0_hi = (uint32_t)(pipiv[0] >> 32);
    int32_t info32 = (int32_t)(pinfo & 0xFFFFFFFFULL);
    uint32_t info_hi = (uint32_t)(pinfo >> 32);
    if (info32 != 0 || info_hi != sentinel_hi ||
        ipiv0 != 1 || ipiv0_hi != sentinel_hi ||
        pipiv[1] != 0x1234567812345678ULL || fabs(pb - 0.5) > 1e-12) {
      return 0;
    }
  }
  g_accel.handle = h;
  g_accel.cblas_dgemm = f_cblas;
  g_accel.dgemm = f_dgemm;
  g_accel.dgesv = f_dgesv;
  g_accel.dgetrf = (fn_dgetrf_t)resolve_sym(h, "dgetrf_", "scipy_dgetrf_");
  g_accel.dgetrs = (fn_dgetrs_t)resolve_sym(h, "dgetrs_", "scipy_dgetrs_");
  g_accel.dpotrf = (fn_dpotrf_t)resolve_sym(h, "dpotrf_", "scipy_dpotrf_");
  g_accel.dgeqrf = (fn_dgeqrf_t)resolve_sym(h, "dgeqrf_", "scipy_dgeqrf_");
  g_accel.dorgqr = (fn_dorgqr_t)resolve_sym(h, "dorgqr_", "scipy_dorgqr_");
  g_accel.dsyevd = (fn_dsyevd_t)resolve_sym(h, "dsyevd_", "scipy_dsyevd_");
  g_accel.dsyev = (fn_dsyev_t)resolve_sym(h, "dsyev_", "scipy_dsyev_");
  g_accel.dgesdd = (fn_dgesdd_t)resolve_sym(h, "dgesdd_", "scipy_dgesdd_");
  g_accel.dgesvd = (fn_dgesvd_t)resolve_sym(h, "dgesvd_", "scipy_dgesvd_");
  g_accel.has_blas = 1;
  g_accel.has_lapack = (g_accel.dgesv != NULL &&
                        g_accel.dpotrf != NULL &&
                        g_accel.dgeqrf != NULL &&
                        g_accel.dorgqr != NULL &&
                        (g_accel.dsyevd != NULL || g_accel.dsyev != NULL) &&
                        (g_accel.dgesdd != NULL || g_accel.dgesvd != NULL));
  return 1;
}

static int try_load_path(const char *path) {
  if (!path || path[0] == '\0') return 0;
  moonsci_lib_t h = MOONSCI_DLOPEN(path);
  if (!h) return 0;
  if (!bind_from_handle(h)) {
    MOONSCI_DLCLOSE(h);
    return 0;
  }
  return 1;
}

static void init_accel_once_body(void) {
  detect_simd();
  g_accel.initialized = 1;

#ifdef MOONSCI_STATIC_BLAS
  g_accel.cblas_dgemm = cblas_dgemm;
  g_accel.dgemm = dgemm_;
  g_accel.dgesv = dgesv_;
  g_accel.dgetrf = dgetrf_;
  g_accel.dgetrs = dgetrs_;
  g_accel.dpotrf = dpotrf_;
  g_accel.dgeqrf = dgeqrf_;
  g_accel.dorgqr = dorgqr_;
  g_accel.dsyevd = dsyevd_;
  g_accel.dsyev = dsyev_;
  g_accel.dgesdd = dgesdd_;
  g_accel.dgesvd = dgesvd_;
  g_accel.has_blas = 1;
  g_accel.has_lapack = 1;
  return;
#endif

  const char *env_path = getenv("MOONSCI_BLAS_LIB");
  if (env_path && env_path[0] != '\0') {
    if (try_load_path(env_path)) return;
  }

#if defined(__APPLE__)
  static const char *candidates[] = {
    "/System/Library/Frameworks/Accelerate.framework/Accelerate",
    "libopenblas.dylib",
    "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
    "/usr/local/opt/openblas/lib/libopenblas.dylib",
    NULL
  };
#elif defined(_WIN32)
  static const char *candidates[] = {
    "libopenblas.dll",
    "openblas.dll",
    "mkl_rt.dll",
    NULL
  };
#else
  static const char *candidates[] = {
    "libopenblas.so.0",
    "libopenblas.so",
    "libmkl_rt.so",
    "liblapack.so.3",
    "libblas.so.3",
    NULL
  };
#endif

  for (int i = 0; candidates[i] != NULL; i++) {
    if (try_load_path(candidates[i])) return;
  }

  const char *expect = getenv("MOONSCI_EXPECT_BLAS");
  if (expect && expect[0] == '1' && expect[1] == '\0') {
    fprintf(stderr, "[moonScienceCore/blas] FATAL: MOONSCI_EXPECT_BLAS=1 but no OpenBLAS/LAPACK library could be loaded.\n");
    abort();
  }
}

#if defined(_WIN32)
static INIT_ONCE g_accel_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK init_accel_win_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once; (void)param; (void)ctx;
  init_accel_once_body();
  return TRUE;
}
static void ensure_init(void) {
  InitOnceExecuteOnce(&g_accel_once, init_accel_win_cb, NULL, NULL);
}
#else
static pthread_once_t g_accel_once = PTHREAD_ONCE_INIT;
static void ensure_init(void) {
  pthread_once(&g_accel_once, init_accel_once_body);
}
#endif

/* 32x32 cache-blocked transpose: dst(cols x rows) = src(rows x cols)^T */
static void transpose_blocked(
  int rows,
  int cols,
  const double * restrict src,
  double * restrict dst
) {
  const int B = 32;
  for (int i0 = 0; i0 < rows; i0 += B) {
    int i_end = (i0 + B < rows) ? (i0 + B) : rows;
    for (int j0 = 0; j0 < cols; j0 += B) {
      int j_end = (j0 + B < cols) ? (j0 + B) : cols;
      for (int i = i0; i < i_end; i++) {
        const double *srow = src + (size_t)i * (size_t)cols;
        for (int j = j0; j < j_end; j++) {
          dst[(size_t)j * (size_t)rows + (size_t)i] = srow[j];
        }
      }
    }
  }
}

/* ============================================================================
 * Built-in Zero-Dependency BLIS-Packed SIMD GEMM (C = alpha*A*B + beta*C)
 * ============================================================================ */

#define GEMM_KC 128
#define GEMM_MC 64

static void pack_b_panel(
  int kc,
  int nc,
  int ldb,
  const double * restrict b,
  double * restrict bp,
  int nr
) {
  for (int p = 0; p < kc; p++) {
    const double *brow = b + (size_t)p * (size_t)ldb;
    double *dst = bp + (size_t)p * (size_t)nr;
    int j = 0;
    for (; j < nc; j++) dst[j] = brow[j];
    for (; j < nr; j++) dst[j] = 0.0;
  }
}

static void scale_c(int m, int n, double beta, double * restrict c) {
  size_t total = (size_t)m * (size_t)n;
  if (beta == 0.0) {
    memset(c, 0, total * sizeof(double));
  } else if (beta != 1.0) {
    for (size_t i = 0; i < total; i++) c[i] *= beta;
  }
}

#if MOONSCI_X86_SIMD

__attribute__((target("avx512f")))
static inline void microkernel_8x16_avx512(
  int kc,
  double alpha,
  const double * restrict a,
  int lda,
  const double * restrict bp,
  double * restrict c,
  int ldc
) {
  __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
  __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
  __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
  __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
  __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
  __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
  __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
  __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();

  const double *a0 = a;
  const double *a1 = a0 + lda;
  const double *a2 = a1 + lda;
  const double *a3 = a2 + lda;
  const double *a4 = a3 + lda;
  const double *a5 = a4 + lda;
  const double *a6 = a5 + lda;
  const double *a7 = a6 + lda;

#define AVX512_STEP(P_OFF) do { \
    const double *bcur = bp + (size_t)(P_OFF) * 16; \
    __m512d b0 = _mm512_loadu_pd(bcur); \
    __m512d b1 = _mm512_loadu_pd(bcur + 8); \
    __m512d av; \
    av = _mm512_set1_pd(a0[P_OFF]); c00 = _mm512_fmadd_pd(av, b0, c00); c01 = _mm512_fmadd_pd(av, b1, c01); \
    av = _mm512_set1_pd(a1[P_OFF]); c10 = _mm512_fmadd_pd(av, b0, c10); c11 = _mm512_fmadd_pd(av, b1, c11); \
    av = _mm512_set1_pd(a2[P_OFF]); c20 = _mm512_fmadd_pd(av, b0, c20); c21 = _mm512_fmadd_pd(av, b1, c21); \
    av = _mm512_set1_pd(a3[P_OFF]); c30 = _mm512_fmadd_pd(av, b0, c30); c31 = _mm512_fmadd_pd(av, b1, c31); \
    av = _mm512_set1_pd(a4[P_OFF]); c40 = _mm512_fmadd_pd(av, b0, c40); c41 = _mm512_fmadd_pd(av, b1, c41); \
    av = _mm512_set1_pd(a5[P_OFF]); c50 = _mm512_fmadd_pd(av, b0, c50); c51 = _mm512_fmadd_pd(av, b1, c51); \
    av = _mm512_set1_pd(a6[P_OFF]); c60 = _mm512_fmadd_pd(av, b0, c60); c61 = _mm512_fmadd_pd(av, b1, c61); \
    av = _mm512_set1_pd(a7[P_OFF]); c70 = _mm512_fmadd_pd(av, b0, c70); c71 = _mm512_fmadd_pd(av, b1, c71); \
  } while (0)

  int p = 0;
  for (; p + 3 < kc; p += 4) {
    AVX512_STEP(p);
    AVX512_STEP(p + 1);
    AVX512_STEP(p + 2);
    AVX512_STEP(p + 3);
  }
  for (; p < kc; p++) {
    AVX512_STEP(p);
  }
#undef AVX512_STEP

  __m512d va = _mm512_set1_pd(alpha);
  double *r0 = c;
  double *r1 = r0 + ldc;
  double *r2 = r1 + ldc;
  double *r3 = r2 + ldc;
  double *r4 = r3 + ldc;
  double *r5 = r4 + ldc;
  double *r6 = r5 + ldc;
  double *r7 = r6 + ldc;

#define AVX512_STORE(R, C0, C1) do { \
    _mm512_storeu_pd((R),     _mm512_fmadd_pd(va, (C0), _mm512_loadu_pd((R)))); \
    _mm512_storeu_pd((R) + 8, _mm512_fmadd_pd(va, (C1), _mm512_loadu_pd((R) + 8))); \
  } while (0)

  AVX512_STORE(r0, c00, c01);
  AVX512_STORE(r1, c10, c11);
  AVX512_STORE(r2, c20, c21);
  AVX512_STORE(r3, c30, c31);
  AVX512_STORE(r4, c40, c41);
  AVX512_STORE(r5, c50, c51);
  AVX512_STORE(r6, c60, c61);
  AVX512_STORE(r7, c70, c71);
#undef AVX512_STORE
}

__attribute__((target("avx512f")))
static inline void pack_b_panel_avx512(
  int kc,
  int nc,
  int ldb,
  const double * restrict b,
  double * restrict bp
) {
  if (nc == 16) {
    for (int p = 0; p < kc; p++) {
      const double *brow = b + (size_t)p * (size_t)ldb;
      double *dst = bp + (size_t)p * 16;
      _mm512_storeu_pd(dst, _mm512_loadu_pd(brow));
      _mm512_storeu_pd(dst + 8, _mm512_loadu_pd(brow + 8));
    }
  } else {
    for (int p = 0; p < kc; p++) {
      const double *brow = b + (size_t)p * (size_t)ldb;
      double *dst = bp + (size_t)p * 16;
      int j = 0;
      for (; j < nc; j++) dst[j] = brow[j];
      for (; j < 16; j++) dst[j] = 0.0;
    }
  }
}

__attribute__((target("avx512f")))
static void dgemm_avx512(
  int m, int n, int k, double alpha,
  const double * restrict a, const double * restrict b,
  double beta, double * restrict c
) {
  scale_c(m, n, beta, c);
  if (alpha == 0.0 || k == 0) return;
  double bp[GEMM_KC * 16];
  for (int j0 = 0; j0 < n; j0 += 16) {
    int nc = (j0 + 16 <= n) ? 16 : (n - j0);
    for (int k0 = 0; k0 < k; k0 += GEMM_KC) {
      int kc = (k0 + GEMM_KC <= k) ? GEMM_KC : (k - k0);
      pack_b_panel_avx512(kc, nc, n, b + (size_t)k0 * (size_t)n + j0, bp);
      int i = 0;
      if (nc == 16) {
        for (; i + 7 < m; i += 8) {
          microkernel_8x16_avx512(
            kc, alpha,
            a + (size_t)i * (size_t)k + k0, k,
            bp,
            c + (size_t)i * (size_t)n + j0, n
          );
        }
      }
      for (; i < m; i++) {
        const double *arow = a + (size_t)i * (size_t)k + k0;
        double *crow = c + (size_t)i * (size_t)n + j0;
        if (nc == 16) {
          __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
          for (int p = 0; p < kc; p++) {
            __m512d av = _mm512_set1_pd(arow[p]);
            s0 = _mm512_fmadd_pd(av, _mm512_loadu_pd(bp + (size_t)p * 16), s0);
            s1 = _mm512_fmadd_pd(av, _mm512_loadu_pd(bp + (size_t)p * 16 + 8), s1);
          }
          __m512d va = _mm512_set1_pd(alpha);
          _mm512_storeu_pd(crow, _mm512_fmadd_pd(va, s0, _mm512_loadu_pd(crow)));
          _mm512_storeu_pd(crow + 8, _mm512_fmadd_pd(va, s1, _mm512_loadu_pd(crow + 8)));
        } else {
          double acc[16] = {0};
          for (int p = 0; p < kc; p++) {
            double av = arow[p];
            const double *bpr = bp + (size_t)p * 16;
            for (int j = 0; j < nc; j++) acc[j] += av * bpr[j];
          }
          for (int j = 0; j < nc; j++) crow[j] += alpha * acc[j];
        }
      }
    }
  }
  _mm256_zeroupper();
}

__attribute__((target("avx2,fma")))
static inline void microkernel_6x8_avx2(
  int kc,
  double alpha,
  const double * restrict a,
  int lda,
  const double * restrict bp,
  double * restrict c,
  int ldc
) {
  __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
  __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
  __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
  __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
  __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
  __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

  const double *a0 = a;
  const double *a1 = a0 + lda;
  const double *a2 = a1 + lda;
  const double *a3 = a2 + lda;
  const double *a4 = a3 + lda;
  const double *a5 = a4 + lda;

#define AVX2_STEP(P_OFF) do { \
    const double *bcur = bp + (size_t)(P_OFF) * 8; \
    __m256d b0 = _mm256_loadu_pd(bcur); \
    __m256d b1 = _mm256_loadu_pd(bcur + 4); \
    __m256d av; \
    av = _mm256_set1_pd(a0[P_OFF]); c00 = _mm256_fmadd_pd(av, b0, c00); c01 = _mm256_fmadd_pd(av, b1, c01); \
    av = _mm256_set1_pd(a1[P_OFF]); c10 = _mm256_fmadd_pd(av, b0, c10); c11 = _mm256_fmadd_pd(av, b1, c11); \
    av = _mm256_set1_pd(a2[P_OFF]); c20 = _mm256_fmadd_pd(av, b0, c20); c21 = _mm256_fmadd_pd(av, b1, c21); \
    av = _mm256_set1_pd(a3[P_OFF]); c30 = _mm256_fmadd_pd(av, b0, c30); c31 = _mm256_fmadd_pd(av, b1, c31); \
    av = _mm256_set1_pd(a4[P_OFF]); c40 = _mm256_fmadd_pd(av, b0, c40); c41 = _mm256_fmadd_pd(av, b1, c41); \
    av = _mm256_set1_pd(a5[P_OFF]); c50 = _mm256_fmadd_pd(av, b0, c50); c51 = _mm256_fmadd_pd(av, b1, c51); \
  } while (0)

  int p = 0;
  for (; p + 1 < kc; p += 2) {
    AVX2_STEP(p);
    AVX2_STEP(p + 1);
  }
  for (; p < kc; p++) {
    AVX2_STEP(p);
  }
#undef AVX2_STEP

  __m256d va = _mm256_set1_pd(alpha);
  double *r0 = c;
  double *r1 = r0 + ldc;
  double *r2 = r1 + ldc;
  double *r3 = r2 + ldc;
  double *r4 = r3 + ldc;
  double *r5 = r4 + ldc;

#define AVX2_STORE(R, C0, C1) do { \
    _mm256_storeu_pd((R),     _mm256_fmadd_pd(va, (C0), _mm256_loadu_pd((R)))); \
    _mm256_storeu_pd((R) + 4, _mm256_fmadd_pd(va, (C1), _mm256_loadu_pd((R) + 4))); \
  } while (0)

  AVX2_STORE(r0, c00, c01);
  AVX2_STORE(r1, c10, c11);
  AVX2_STORE(r2, c20, c21);
  AVX2_STORE(r3, c30, c31);
  AVX2_STORE(r4, c40, c41);
  AVX2_STORE(r5, c50, c51);
#undef AVX2_STORE
}

__attribute__((target("avx2,fma")))
static inline void pack_b_panel_avx2(
  int kc,
  int nc,
  int ldb,
  const double * restrict b,
  double * restrict bp
) {
  if (nc == 8) {
    for (int p = 0; p < kc; p++) {
      const double *brow = b + (size_t)p * (size_t)ldb;
      double *dst = bp + (size_t)p * 8;
      _mm256_storeu_pd(dst, _mm256_loadu_pd(brow));
      _mm256_storeu_pd(dst + 4, _mm256_loadu_pd(brow + 4));
    }
  } else {
    for (int p = 0; p < kc; p++) {
      const double *brow = b + (size_t)p * (size_t)ldb;
      double *dst = bp + (size_t)p * 8;
      int j = 0;
      for (; j < nc; j++) dst[j] = brow[j];
      for (; j < 8; j++) dst[j] = 0.0;
    }
  }
}

__attribute__((target("avx2,fma")))
static void dgemm_avx2(
  int m, int n, int k, double alpha,
  const double * restrict a, const double * restrict b,
  double beta, double * restrict c
) {
  scale_c(m, n, beta, c);
  if (alpha == 0.0 || k == 0) return;
  double bp[GEMM_KC * 8];
  for (int j0 = 0; j0 < n; j0 += 8) {
    int nc = (j0 + 8 <= n) ? 8 : (n - j0);
    for (int k0 = 0; k0 < k; k0 += GEMM_KC) {
      int kc = (k0 + GEMM_KC <= k) ? GEMM_KC : (k - k0);
      pack_b_panel_avx2(kc, nc, n, b + (size_t)k0 * (size_t)n + j0, bp);
      int i = 0;
      if (nc == 8) {
        for (; i + 5 < m; i += 6) {
          microkernel_6x8_avx2(
            kc, alpha,
            a + (size_t)i * (size_t)k + k0, k,
            bp,
            c + (size_t)i * (size_t)n + j0, n
          );
        }
      }
      for (; i < m; i++) {
        const double *arow = a + (size_t)i * (size_t)k + k0;
        double *crow = c + (size_t)i * (size_t)n + j0;
        double acc[8] = {0};
        for (int p = 0; p < kc; p++) {
          double av = arow[p];
          const double *bpr = bp + (size_t)p * 8;
          for (int j = 0; j < nc; j++) acc[j] += av * bpr[j];
        }
        for (int j = 0; j < nc; j++) crow[j] += alpha * acc[j];
      }
    }
  }
  _mm256_zeroupper();
}

#endif /* MOONSCI_X86_SIMD */

static void dgemm_portable(
  int m, int n, int k, double alpha,
  const double * restrict a, const double * restrict b,
  double beta, double * restrict c
) {
  scale_c(m, n, beta, c);
  if (alpha == 0.0 || k == 0) return;
  double bp[GEMM_KC * 4];
  for (int j0 = 0; j0 < n; j0 += 4) {
    int nc = (j0 + 4 <= n) ? 4 : (n - j0);
    for (int k0 = 0; k0 < k; k0 += GEMM_KC) {
      int kc = (k0 + GEMM_KC <= k) ? GEMM_KC : (k - k0);
      pack_b_panel(kc, nc, n, b + (size_t)k0 * (size_t)n + j0, bp, 4);
      int i = 0;
      if (nc == 4) {
        for (; i + 3 < m; i += 4) {
          const double *a0 = a + (size_t)i * (size_t)k + k0;
          const double *a1 = a0 + k;
          const double *a2 = a1 + k;
          const double *a3 = a2 + k;
          double s00=0,s01=0,s02=0,s03=0;
          double s10=0,s11=0,s12=0,s13=0;
          double s20=0,s21=0,s22=0,s23=0;
          double s30=0,s31=0,s32=0,s33=0;
          for (int p = 0; p < kc; p++) {
            const double *bpr = bp + (size_t)p * 4;
            double b0 = bpr[0], b1 = bpr[1], b2 = bpr[2], b3 = bpr[3];
            double v0 = a0[p], v1 = a1[p], v2 = a2[p], v3 = a3[p];
            s00 += v0*b0; s01 += v0*b1; s02 += v0*b2; s03 += v0*b3;
            s10 += v1*b0; s11 += v1*b1; s12 += v1*b2; s13 += v1*b3;
            s20 += v2*b0; s21 += v2*b1; s22 += v2*b2; s23 += v2*b3;
            s30 += v3*b0; s31 += v3*b1; s32 += v3*b2; s33 += v3*b3;
          }
          double *c0 = c + (size_t)i * (size_t)n + j0;
          double *c1 = c0 + n;
          double *c2 = c1 + n;
          double *c3 = c2 + n;
          c0[0]+=alpha*s00; c0[1]+=alpha*s01; c0[2]+=alpha*s02; c0[3]+=alpha*s03;
          c1[0]+=alpha*s10; c1[1]+=alpha*s11; c1[2]+=alpha*s12; c1[3]+=alpha*s13;
          c2[0]+=alpha*s20; c2[1]+=alpha*s21; c2[2]+=alpha*s22; c2[3]+=alpha*s23;
          c3[0]+=alpha*s30; c3[1]+=alpha*s31; c3[2]+=alpha*s32; c3[3]+=alpha*s33;
        }
      }
      for (; i < m; i++) {
        const double *arow = a + (size_t)i * (size_t)k + k0;
        double *crow = c + (size_t)i * (size_t)n + j0;
        double acc[4] = {0};
        for (int p = 0; p < kc; p++) {
          double av = arow[p];
          const double *bpr = bp + (size_t)p * 4;
          for (int j = 0; j < nc; j++) acc[j] += av * bpr[j];
        }
        for (int j = 0; j < nc; j++) crow[j] += alpha * acc[j];
      }
    }
  }
}

/* ============================================================================
 * Public FFI entrypoints
 * ============================================================================ */

MOONBIT_FFI_EXPORT int32_t moonsci_accel_load(moonbit_bytes_t path_utf8, int32_t len) {
  ensure_init();
  if (!path_utf8 || len <= 0) return 0;
  char *buf = (char *)malloc((size_t)len + 1);
  if (!buf) return 0;
  memcpy(buf, path_utf8, (size_t)len);
  buf[len] = '\0';
  int ok = try_load_path(buf);
  free(buf);
  return ok ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_accel_is_available(void) {
  ensure_init();
  return g_accel.has_blas ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_accel_has_lapack(void) {
  ensure_init();
  return g_accel.has_lapack ? 1 : 0;
}

/* External BLAS only (returns -1 if no external OpenBLAS/LAPACK loaded). */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_blas_dgemm(
  int32_t m, int32_t n, int32_t k,
  double alpha, const double *a, const double *b,
  double beta, double *c
) {
  ensure_init();
  if (!g_accel.has_blas) return -1;
  if (m <= 0 || n <= 0) return 0;
  if (k <= 0) {
    scale_c(m, n, beta, c);
    return 0;
  }
  if (g_accel.cblas_dgemm) {
    g_accel.cblas_dgemm(101, 111, 111, m, n, k, alpha, a, k, b, n, beta, c, n);
    return 0;
  }
  if (g_accel.dgemm) {
    int im = m, in = n, ik = k;
    g_accel.dgemm("N", "N", &in, &im, &ik, &alpha, b, &in, a, &ik, &beta, c, &in, (size_t)1, (size_t)1);
    return 0;
  }
  return -1;
}

/* Fast native GEMM: OpenBLAS if loaded, else runtime-dispatched AVX-512 / AVX2+FMA / C99. */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_dgemm_fast(
  int32_t m, int32_t n, int32_t k,
  double alpha, const double *a, const double *b,
  double beta, double *c
) {
  ensure_init();
  if (m <= 0 || n <= 0) return 0;
  if (k <= 0) {
    scale_c(m, n, beta, c);
    return 0;
  }
  if (g_accel.has_blas) {
    if (g_accel.cblas_dgemm) {
      g_accel.cblas_dgemm(101, 111, 111, m, n, k, alpha, a, k, b, n, beta, c, n);
      return 0;
    }
    if (g_accel.dgemm) {
      int im = m, in = n, ik = k;
      g_accel.dgemm("N", "N", &in, &im, &ik, &alpha, b, &in, a, &ik, &beta, c, &in, (size_t)1, (size_t)1);
      return 0;
    }
  }
#if MOONSCI_X86_SIMD
  if (g_accel.simd_level == 2) {
    dgemm_avx512(m, n, k, alpha, a, b, beta, c);
    return 0;
  }
  if (g_accel.simd_level == 1) {
    dgemm_avx2(m, n, k, alpha, a, b, beta, c);
    return 0;
  }
#endif
  dgemm_portable(m, n, k, alpha, a, b, beta, c);
  return 0;
}

/* Zero-transpose dgesv via dgetrf + dgetrs('T') when available (row-major A == col-major A^T). */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_dgesv(
  int32_t n,
  const double *a_row,
  const double *b_in,
  double *x_out
) {
  ensure_init();
  if (!g_accel.dgesv && !(g_accel.dgetrf && g_accel.dgetrs)) return -1;
  if (n <= 0) return 0;
  size_t nn = (size_t)n * (size_t)n;
  double *a_buf = (double *)malloc(nn * sizeof(double));
  int *ipiv = (int *)malloc((size_t)n * sizeof(int));
  if (!a_buf || !ipiv) {
    free(a_buf);
    free(ipiv);
    return -2;
  }
  memcpy(x_out, b_in, (size_t)n * sizeof(double));
  int in = n, nrhs = 1, info = 0;
  if (g_accel.dgetrf && g_accel.dgetrs) {
    /* Row-major A is col-major A^T: factor A^T then solve (A^T)^T x = b -> zero transpose! */
    memcpy(a_buf, a_row, nn * sizeof(double));
    g_accel.dgetrf(&in, &in, a_buf, &in, ipiv, &info);
    if (info == 0) {
      g_accel.dgetrs("T", &in, &nrhs, a_buf, &in, ipiv, x_out, &in, &info, (size_t)1);
    }
  } else {
    transpose_blocked(n, n, a_row, a_buf);
    g_accel.dgesv(&in, &nrhs, a_buf, &in, ipiv, x_out, &in, &info);
  }
  free(a_buf);
  free(ipiv);
  return (int32_t)info;
}

/* Cholesky A = L * L^T (row-major). Zero transpose via col-major U^T * U. */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_dpotrf(
  int32_t n,
  const double *a_row,
  double *l_row_out
) {
  ensure_init();
  if (!g_accel.dpotrf) return -1;
  if (n <= 0) return 0;
  memcpy(l_row_out, a_row, (size_t)n * (size_t)n * sizeof(double));
  int in = n, info = 0;
  g_accel.dpotrf("U", &in, l_row_out, &in, &info, (size_t)1);
  if (info == 0) {
    for (int i = 0; i < n; i++) {
      double *row = l_row_out + (size_t)i * (size_t)n;
      for (int j = i + 1; j < n; j++) row[j] = 0.0;
    }
  }
  return (int32_t)info;
}

/* Symmetric eigendecomposition A * V = V * diag(w), ascending. */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_dsyevd(
  int32_t n,
  const double *a_row,
  double *w_out,
  double *v_row_out
) {
  ensure_init();
  if (!g_accel.dsyevd && !g_accel.dsyev) return -1;
  if (n <= 0) return 0;
  size_t nn = (size_t)n * (size_t)n;
  double *a_col = (double *)malloc(nn * sizeof(double));
  if (!a_col) return -2;
  memcpy(a_col, a_row, nn * sizeof(double));

  int in = n, info = 0;
  if (g_accel.dsyevd) {
    double wkopt = 0.0;
    int iwkopt = 0, lwork = -1, liwork = -1;
    g_accel.dsyevd("V", "U", &in, a_col, &in, w_out, &wkopt, &lwork, &iwkopt, &liwork, &info, (size_t)1, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) { free(a_col); return -2; }
    lwork = (int)wk_ceil;
    liwork = iwkopt;
    if (lwork < 1) {
      size_t fb = (size_t)1 + (size_t)6 * (size_t)n + (size_t)2 * (size_t)n * (size_t)n;
      if (fb > (size_t)INT_MAX) { free(a_col); return -2; }
      lwork = (int)fb;
    }
    if (liwork < 1) {
      size_t ifb = (size_t)3 + (size_t)5 * (size_t)n;
      if (ifb > (size_t)INT_MAX) { free(a_col); return -2; }
      liwork = (int)ifb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
    if (!work || !iwork) { free(a_col); free(work); free(iwork); return -2; }
    g_accel.dsyevd("V", "U", &in, a_col, &in, w_out, work, &lwork, iwork, &liwork, &info, (size_t)1, (size_t)1);
    free(work);
    free(iwork);
  } else {
    double wkopt = 0.0;
    int lwork = -1;
    g_accel.dsyev("V", "U", &in, a_col, &in, w_out, &wkopt, &lwork, &info, (size_t)1, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) { free(a_col); return -2; }
    lwork = (int)wk_ceil;
    if (lwork < 1) {
      size_t fb = (size_t)3 * (size_t)n;
      if (fb > (size_t)INT_MAX) { free(a_col); return -2; }
      lwork = (int)fb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) { free(a_col); return -2; }
    g_accel.dsyev("V", "U", &in, a_col, &in, w_out, work, &lwork, &info, (size_t)1, (size_t)1);
    free(work);
  }

  if (info == 0) {
    /* Transpose col-major eigenvectors a_col (n x n col-major = rows of V^T) into row-major v_row_out */
    transpose_blocked(n, n, a_col, v_row_out);
  }
  free(a_col);
  return (int32_t)info;
}

/* Zero-transpose Thin SVD A(m x n) = U(m x k) * diag(s) * Vt(k x n) via col-major A^T(n x m)!
 * Col-major A^T = V_col(n x k) * diag(s) * Ut_col(k x m).
 * Notice: col-major V_col(n x k) has exact memory layout of row-major Vt(k x n)!
 *         col-major Ut_col(k x m) has exact memory layout of row-major U(m x k)!
 * Zero transposes and 2 fewer temporary buffers! */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_dgesdd(
  int32_t m,
  int32_t n,
  const double *a_row,
  double *u_row_out,
  double *s_out,
  double *vt_row_out
) {
  ensure_init();
  if (!g_accel.dgesdd && !g_accel.dgesvd) return -1;
  if (m <= 0 || n <= 0) return 0;
  int k = m < n ? m : n;
  size_t mn = (size_t)m * (size_t)n;
  double *at_col = (double *)malloc(mn * sizeof(double));
  if (!at_col) return -2;
  memcpy(at_col, a_row, mn * sizeof(double));

  int in = n, im = m, ik = k, info = 0;
  if (g_accel.dgesdd) {
    double wkopt = 0.0;
    int lwork = -1;
    size_t iwork_len = (size_t)8 * (size_t)k;
    if (iwork_len > (size_t)INT_MAX) { free(at_col); return -2; }
    int *iwork = (int *)malloc(iwork_len * sizeof(int));
    if (!iwork) { free(at_col); return -2; }
    g_accel.dgesdd("S", &in, &im, at_col, &in, s_out, vt_row_out, &in, u_row_out, &ik, &wkopt, &lwork, iwork, &info, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) { free(at_col); free(iwork); return -2; }
    lwork = (int)wk_ceil;
    if (lwork < 1) {
      size_t fb = (size_t)4 * (size_t)k * (size_t)k + (size_t)7 * (size_t)k + (size_t)(m > n ? m : n);
      if (fb > (size_t)INT_MAX) { free(at_col); free(iwork); return -2; }
      lwork = (int)fb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) { free(at_col); free(iwork); return -2; }
    g_accel.dgesdd("S", &in, &im, at_col, &in, s_out, vt_row_out, &in, u_row_out, &ik, work, &lwork, iwork, &info, (size_t)1);
    free(work);
    free(iwork);
  } else {
    double wkopt = 0.0;
    int lwork = -1;
    g_accel.dgesvd("S", "S", &in, &im, at_col, &in, s_out, vt_row_out, &in, u_row_out, &ik, &wkopt, &lwork, &info, (size_t)1, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) { free(at_col); return -2; }
    lwork = (int)wk_ceil;
    if (lwork < 1) {
      size_t fb = (size_t)5 * (size_t)(m > n ? m : n);
      if (fb > (size_t)INT_MAX) { free(at_col); return -2; }
      lwork = (int)fb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) { free(at_col); return -2; }
    g_accel.dgesvd("S", "S", &in, &im, at_col, &in, s_out, vt_row_out, &in, u_row_out, &ik, work, &lwork, &info, (size_t)1, (size_t)1);
    free(work);
  }
  free(at_col);
  return (int32_t)info;
}

/* Reduced QR A(m x n) = Q(m x k) * R(k x n), k = min(m, n). */
MOONBIT_FFI_EXPORT int32_t moonsci_accel_qr(
  int32_t m,
  int32_t n,
  const double *a_row,
  double *q_row_out,
  double *r_row_out
) {
  ensure_init();
  if (!g_accel.dgeqrf || !g_accel.dorgqr) return -1;
  if (m <= 0 || n <= 0) return 0;
  int k = m < n ? m : n;
  double *a_col = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
  double *tau = (double *)malloc((size_t)k * sizeof(double));
  if (!a_col || !tau) { free(a_col); free(tau); return -2; }
  transpose_blocked(m, n, a_row, a_col);

  int im = m, in = n, ik = k, info = 0;
  double wk1 = 0.0, wk2 = 0.0;
  int lwork = -1;
  g_accel.dgeqrf(&im, &in, a_col, &im, tau, &wk1, &lwork, &info);
  g_accel.dorgqr(&im, &ik, &ik, a_col, &im, tau, &wk2, &lwork, &info);
  double wk_max = wk1 > wk2 ? wk1 : wk2;
  double wk_ceil = ceil(wk_max);
  if (wk_ceil > (double)INT_MAX) { free(a_col); free(tau); return -2; }
  lwork = (int)wk_ceil;
  if (lwork < 1) {
    size_t fb = (size_t)(m > n ? m : n) * (size_t)64;
    if (fb > (size_t)INT_MAX) { free(a_col); free(tau); return -2; }
    lwork = (int)fb;
  }
  double *work = (double *)malloc((size_t)lwork * sizeof(double));
  if (!work) { free(a_col); free(tau); return -2; }
  g_accel.dgeqrf(&im, &in, a_col, &im, tau, work, &lwork, &info);
  if (info == 0) {
    memset(r_row_out, 0, (size_t)k * (size_t)n * sizeof(double));
    for (int i = 0; i < k; i++) {
      double *row = r_row_out + (size_t)i * (size_t)n;
      for (int j = i; j < n; j++) {
        row[j] = a_col[(size_t)j * (size_t)m + (size_t)i];
      }
    }
    g_accel.dorgqr(&im, &ik, &ik, a_col, &im, tau, work, &lwork, &info);
    if (info == 0) {
      transpose_blocked(k, m, a_col, q_row_out);
    }
  }
  free(work);
  free(tau);
  free(a_col);
  return (int32_t)info;
}
