/*
 * Optional dynamic (or static via -DMOONSCI_STATIC_BLAS) OpenBLAS / LAPACK
 * native backend for ks250206/moonScienceCore/blas.
 *
 * Zero external headers required at build time. At runtime, probes:
 *   1. Explicit path from @blas.load(path)
 *   2. MOONSCI_BLAS_LIB environment variable
 *   3. System OpenBLAS / MKL / Apple Accelerate / Netlib LAPACK
 *
 * Supports both standard LP64 symbols (cblas_dgemm, dgemm_, dgesv_, dpotrf_,
 * dgeqrf_, dorgqr_, dsyevd_, dsyev_, dgesdd_, dgesvd_) and SciPy's LP64
 * scipy_-prefixed symbols (libscipy_openblas-*.so).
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
   typedef void *moonsci_lib_t;
#  define MOONSCI_DLOPEN(p) dlopen((p), RTLD_LAZY | RTLD_LOCAL)
#  define MOONSCI_DLSYM(h, s) dlsym((h), (s))
#  define MOONSCI_DLCLOSE(h) dlclose(h)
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
  moonsci_lib_t handle;
  fn_cblas_dgemm_t cblas_dgemm;
  fn_dgemm_t dgemm;
  fn_dgesv_t dgesv;
  fn_dpotrf_t dpotrf;
  fn_dgeqrf_t dgeqrf;
  fn_dorgqr_t dorgqr;
  fn_dsyevd_t dsyevd;
  fn_dsyev_t dsyev;
  fn_dgesdd_t dgesdd;
  fn_dgesvd_t dgesvd;
} moonsci_blas_state_t;

static moonsci_blas_state_t g_blas = {0};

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
  /* LP64 vs ILP64 ABI safety probe: reject 64-bit-int LAPACK libraries cleanly.
   * Store every Fortran integer arg in a zero-initialized int64_t so even an ILP64
   * library reading/writing 64 bits through (int*) sees 1 (little-endian) and never
   * corrupts adjacent stack variables, while pipiv[1] & ipiv_hi detect 64-bit writes. */
  if (f_dgesv != NULL) {
    int64_t pn = 1, pnrhs = 1, plda = 1, pldb = 1, pinfo = 0;
    int64_t pipiv[2] = { 0, 0x1234567812345678LL };
    double pa = 2.0, pb = 1.0;
    f_dgesv((int *)&pn, (int *)&pnrhs, &pa, (int *)&plda,
            (int *)pipiv, &pb, (int *)&pldb, (int *)&pinfo);
    int32_t ipiv0 = (int32_t)(pipiv[0] & 0xFFFFFFFFLL);
    int32_t ipiv0_hi = (int32_t)((uint64_t)pipiv[0] >> 32);
    int32_t info32 = (int32_t)(pinfo & 0xFFFFFFFFLL);
    if (info32 != 0 || ipiv0 != 1 || ipiv0_hi != 0 ||
        pipiv[1] != 0x1234567812345678LL || fabs(pb - 0.5) > 1e-12) {
      return 0;
    }
  }
  /* Intentionally avoid dlclose on a previously bound OpenBLAS handle:
     OpenBLAS thread pools can hang or crash if unloaded before process exit. */
  g_blas.handle = h;
  g_blas.cblas_dgemm = f_cblas;
  g_blas.dgemm = f_dgemm;
  g_blas.dgesv = f_dgesv;
  g_blas.dpotrf = (fn_dpotrf_t)resolve_sym(h, "dpotrf_", "scipy_dpotrf_");
  g_blas.dgeqrf = (fn_dgeqrf_t)resolve_sym(h, "dgeqrf_", "scipy_dgeqrf_");
  g_blas.dorgqr = (fn_dorgqr_t)resolve_sym(h, "dorgqr_", "scipy_dorgqr_");
  g_blas.dsyevd = (fn_dsyevd_t)resolve_sym(h, "dsyevd_", "scipy_dsyevd_");
  g_blas.dsyev = (fn_dsyev_t)resolve_sym(h, "dsyev_", "scipy_dsyev_");
  g_blas.dgesdd = (fn_dgesdd_t)resolve_sym(h, "dgesdd_", "scipy_dgesdd_");
  g_blas.dgesvd = (fn_dgesvd_t)resolve_sym(h, "dgesvd_", "scipy_dgesvd_");
  g_blas.has_blas = 1;
  g_blas.has_lapack = (g_blas.dgesv != NULL &&
                       g_blas.dpotrf != NULL &&
                       g_blas.dgeqrf != NULL &&
                       g_blas.dorgqr != NULL &&
                       (g_blas.dsyevd != NULL || g_blas.dsyev != NULL) &&
                       (g_blas.dgesdd != NULL || g_blas.dgesvd != NULL));
  g_blas.initialized = 1;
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

static void ensure_init(void) {
  if (g_blas.initialized) return;
  g_blas.initialized = 1;

#ifdef MOONSCI_STATIC_BLAS
  g_blas.cblas_dgemm = cblas_dgemm;
  g_blas.dgemm = dgemm_;
  g_blas.dgesv = dgesv_;
  g_blas.dpotrf = dpotrf_;
  g_blas.dgeqrf = dgeqrf_;
  g_blas.dorgqr = dorgqr_;
  g_blas.dsyevd = dsyevd_;
  g_blas.dsyev = dsyev_;
  g_blas.dgesdd = dgesdd_;
  g_blas.dgesvd = dgesvd_;
  g_blas.has_blas = 1;
  g_blas.has_lapack = 1;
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

/* Public FFI entrypoints */

MOONBIT_FFI_EXPORT int32_t moonsci_blas_load(moonbit_bytes_t path_utf8, int32_t len) {
  if (!path_utf8 || len <= 0) return 0;
  char *buf = (char *)malloc((size_t)len + 1);
  if (!buf) return 0;
  memcpy(buf, path_utf8, (size_t)len);
  buf[len] = '\0';
  int ok = try_load_path(buf);
  free(buf);
  return ok ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_blas_is_available(void) {
  ensure_init();
  return g_blas.has_blas ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_blas_has_lapack(void) {
  ensure_init();
  return g_blas.has_lapack ? 1 : 0;
}

/* Row-major C = alpha * A(m x k) * B(k x n) + beta * C(m x n). Zero copy. */
MOONBIT_FFI_EXPORT int32_t moonsci_blas_dgemm(
  int32_t m,
  int32_t n,
  int32_t k,
  double alpha,
  const double *a,
  const double *b,
  double beta,
  double *c
) {
  ensure_init();
  if (!g_blas.has_blas) return -1;
  if (m <= 0 || n <= 0) return 0;
  if (k <= 0) {
    size_t total = (size_t)m * (size_t)n;
    if (beta == 0.0) {
      memset(c, 0, total * sizeof(double));
    } else if (beta != 1.0) {
      for (size_t i = 0; i < total; i++) c[i] *= beta;
    }
    return 0;
  }
  if (g_blas.cblas_dgemm) {
    /* CblasRowMajor=101, CblasNoTrans=111 */
    g_blas.cblas_dgemm(101, 111, 111, m, n, k, alpha, a, k, b, n, beta, c, n);
    return 0;
  }
  if (g_blas.dgemm) {
    int im = m, in = n, ik = k;
    g_blas.dgemm("N", "N", &in, &im, &ik, &alpha, b, &in, a, &ik, &beta, c, &in, (size_t)1, (size_t)1);
    return 0;
  }
  return -1;
}

/* Solve A * x = b for n x n row-major A. Returns 0 on success, >0 singular, -1 unavailable. */
MOONBIT_FFI_EXPORT int32_t moonsci_lapack_dgesv(
  int32_t n,
  const double *a_row,
  const double *b_in,
  double *x_out
) {
  ensure_init();
  if (!g_blas.dgesv) return -1;
  if (n <= 0) return 0;
  size_t nn = (size_t)n * (size_t)n;
  double *a_col = (double *)malloc(nn * sizeof(double));
  int *ipiv = (int *)malloc((size_t)n * sizeof(int));
  if (!a_col || !ipiv) {
    free(a_col);
    free(ipiv);
    return -2;
  }
  for (int i = 0; i < n; i++) {
    const double *row = a_row + (size_t)i * (size_t)n;
    for (int j = 0; j < n; j++) {
      a_col[(size_t)j * (size_t)n + (size_t)i] = row[j];
    }
  }
  memcpy(x_out, b_in, (size_t)n * sizeof(double));
  int in = n, nrhs = 1, info = 0;
  g_blas.dgesv(&in, &nrhs, a_col, &in, ipiv, x_out, &in, &info);
  free(a_col);
  free(ipiv);
  return (int32_t)info;
}

/* Cholesky A = L * L^T (row-major). Zero transpose via col-major U^T * U! */
MOONBIT_FFI_EXPORT int32_t moonsci_lapack_dpotrf(
  int32_t n,
  const double *a_row,
  double *l_row_out
) {
  ensure_init();
  if (!g_blas.dpotrf) return -1;
  if (n <= 0) return 0;
  memcpy(l_row_out, a_row, (size_t)n * (size_t)n * sizeof(double));
  int in = n, info = 0;
  g_blas.dpotrf("U", &in, l_row_out, &in, &info, (size_t)1);
  if (info == 0) {
    for (int i = 0; i < n; i++) {
      double *row = l_row_out + (size_t)i * (size_t)n;
      for (int j = i + 1; j < n; j++) {
        row[j] = 0.0;
      }
    }
  }
  return (int32_t)info;
}

/* Symmetric eigendecomposition A * V = V * diag(w), ascending. */
MOONBIT_FFI_EXPORT int32_t moonsci_lapack_dsyevd(
  int32_t n,
  const double *a_row,
  double *w_out,
  double *v_row_out
) {
  ensure_init();
  if (!g_blas.dsyevd && !g_blas.dsyev) return -1;
  if (n <= 0) return 0;
  size_t nn = (size_t)n * (size_t)n;
  double *a_col = (double *)malloc(nn * sizeof(double));
  if (!a_col) return -2;
  /* Symmetric A: row-major == col-major */
  memcpy(a_col, a_row, nn * sizeof(double));

  int in = n, info = 0;
  if (g_blas.dsyevd) {
    double wkopt = 0.0;
    int iwkopt = 0;
    int lwork = -1, liwork = -1;
    g_blas.dsyevd("V", "U", &in, a_col, &in, w_out, &wkopt, &lwork, &iwkopt, &liwork, &info, (size_t)1, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) {
      free(a_col);
      return -2;
    }
    lwork = (int)wk_ceil;
    liwork = iwkopt;
    if (lwork < 1) {
      size_t fb = (size_t)1 + (size_t)6 * (size_t)n + (size_t)2 * (size_t)n * (size_t)n;
      if (fb > (size_t)INT_MAX) {
        free(a_col);
        return -2;
      }
      lwork = (int)fb;
    }
    if (liwork < 1) {
      size_t ifb = (size_t)3 + (size_t)5 * (size_t)n;
      if (ifb > (size_t)INT_MAX) {
        free(a_col);
        return -2;
      }
      liwork = (int)ifb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
    if (!work || !iwork) {
      free(a_col); free(work); free(iwork);
      return -2;
    }
    g_blas.dsyevd("V", "U", &in, a_col, &in, w_out, work, &lwork, iwork, &liwork, &info, (size_t)1, (size_t)1);
    free(work);
    free(iwork);
  } else {
    double wkopt = 0.0;
    int lwork = -1;
    g_blas.dsyev("V", "U", &in, a_col, &in, w_out, &wkopt, &lwork, &info, (size_t)1, (size_t)1);
    lwork = (int)wkopt;
    if (lwork < 1) lwork = 3 * n;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) {
      free(a_col);
      return -2;
    }
    g_blas.dsyev("V", "U", &in, a_col, &in, w_out, work, &lwork, &info, (size_t)1, (size_t)1);
    free(work);
  }

  if (info == 0) {
    /* Transpose col-major eigenvectors a_col into row-major v_row_out (columns = eigenvectors) */
    for (int i = 0; i < n; i++) {
      double *row = v_row_out + (size_t)i * (size_t)n;
      for (int j = 0; j < n; j++) {
        row[j] = a_col[(size_t)j * (size_t)n + (size_t)i];
      }
    }
  }
  free(a_col);
  return (int32_t)info;
}

/* Thin SVD A(m x n) = U(m x k) * diag(s) * Vt(k x n), k = min(m, n). */
MOONBIT_FFI_EXPORT int32_t moonsci_lapack_dgesdd(
  int32_t m,
  int32_t n,
  const double *a_row,
  double *u_row_out,
  double *s_out,
  double *vt_row_out
) {
  ensure_init();
  if (!g_blas.dgesdd && !g_blas.dgesvd) return -1;
  if (m <= 0 || n <= 0) return 0;
  int k = m < n ? m : n;
  double *a_col = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
  double *u_col = (double *)malloc((size_t)m * (size_t)k * sizeof(double));
  double *vt_col = (double *)malloc((size_t)k * (size_t)n * sizeof(double));
  if (!a_col || !u_col || !vt_col) {
    free(a_col); free(u_col); free(vt_col);
    return -2;
  }
  for (int i = 0; i < m; i++) {
    const double *row = a_row + (size_t)i * (size_t)n;
    for (int j = 0; j < n; j++) {
      a_col[(size_t)j * (size_t)m + (size_t)i] = row[j];
    }
  }

  int im = m, in = n, ik = k, info = 0;
  if (g_blas.dgesdd) {
    double wkopt = 0.0;
    int lwork = -1;
    int *iwork = (int *)malloc((size_t)(8 * k) * sizeof(int));
    if (!iwork) {
      free(a_col); free(u_col); free(vt_col);
      return -2;
    }
    g_blas.dgesdd("S", &im, &in, a_col, &im, s_out, u_col, &im, vt_col, &ik, &wkopt, &lwork, iwork, &info, (size_t)1);
    double wk_ceil = ceil(wkopt);
    if (wk_ceil > (double)INT_MAX) {
      free(a_col); free(u_col); free(vt_col); free(iwork);
      return -2;
    }
    lwork = (int)wk_ceil;
    if (lwork < 1) {
      size_t fb = (size_t)4 * (size_t)k * (size_t)k + (size_t)7 * (size_t)k + (size_t)(m > n ? m : n);
      if (fb > (size_t)INT_MAX) {
        free(a_col); free(u_col); free(vt_col); free(iwork);
        return -2;
      }
      lwork = (int)fb;
    }
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) {
      free(a_col); free(u_col); free(vt_col); free(iwork);
      return -2;
    }
    g_blas.dgesdd("S", &im, &in, a_col, &im, s_out, u_col, &im, vt_col, &ik, work, &lwork, iwork, &info, (size_t)1);
    free(work);
    free(iwork);
  } else {
    double wkopt = 0.0;
    int lwork = -1;
    g_blas.dgesvd("S", "S", &im, &in, a_col, &im, s_out, u_col, &im, vt_col, &ik, &wkopt, &lwork, &info, (size_t)1, (size_t)1);
    lwork = (int)wkopt;
    if (lwork < 1) lwork = 5 * (m > n ? m : n);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) {
      free(a_col); free(u_col); free(vt_col);
      return -2;
    }
    g_blas.dgesvd("S", "S", &im, &in, a_col, &im, s_out, u_col, &im, vt_col, &ik, work, &lwork, &info, (size_t)1, (size_t)1);
    free(work);
  }

  if (info == 0) {
    for (int i = 0; i < m; i++) {
      double *row = u_row_out + (size_t)i * (size_t)k;
      for (int j = 0; j < k; j++) {
        row[j] = u_col[(size_t)j * (size_t)m + (size_t)i];
      }
    }
    for (int i = 0; i < k; i++) {
      double *row = vt_row_out + (size_t)i * (size_t)n;
      for (int j = 0; j < n; j++) {
        row[j] = vt_col[(size_t)j * (size_t)k + (size_t)i];
      }
    }
  }
  free(a_col);
  free(u_col);
  free(vt_col);
  return (int32_t)info;
}

/* Reduced QR A(m x n) = Q(m x k) * R(k x n), k = min(m, n). */
MOONBIT_FFI_EXPORT int32_t moonsci_lapack_qr(
  int32_t m,
  int32_t n,
  const double *a_row,
  double *q_row_out,
  double *r_row_out
) {
  ensure_init();
  if (!g_blas.dgeqrf || !g_blas.dorgqr) return -1;
  if (m <= 0 || n <= 0) return 0;
  int k = m < n ? m : n;
  double *a_col = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
  double *tau = (double *)malloc((size_t)k * sizeof(double));
  if (!a_col || !tau) {
    free(a_col); free(tau);
    return -2;
  }
  for (int i = 0; i < m; i++) {
    const double *row = a_row + (size_t)i * (size_t)n;
    for (int j = 0; j < n; j++) {
      a_col[(size_t)j * (size_t)m + (size_t)i] = row[j];
    }
  }
  int im = m, in = n, ik = k, info = 0;
  double wk1 = 0.0, wk2 = 0.0;
  int lwork = -1;
  g_blas.dgeqrf(&im, &in, a_col, &im, tau, &wk1, &lwork, &info);
  g_blas.dorgqr(&im, &ik, &ik, a_col, &im, tau, &wk2, &lwork, &info);
  lwork = (int)(wk1 > wk2 ? wk1 : wk2);
  if (lwork < 1) lwork = (m > n ? m : n) * 64;
  double *work = (double *)malloc((size_t)lwork * sizeof(double));
  if (!work) {
    free(a_col); free(tau);
    return -2;
  }
  g_blas.dgeqrf(&im, &in, a_col, &im, tau, work, &lwork, &info);
  if (info == 0) {
    /* Extract upper-triangular R(k x n) before dorgqr overwrites a_col with Q */
    memset(r_row_out, 0, (size_t)k * (size_t)n * sizeof(double));
    for (int i = 0; i < k; i++) {
      double *row = r_row_out + (size_t)i * (size_t)n;
      for (int j = i; j < n; j++) {
        row[j] = a_col[(size_t)j * (size_t)m + (size_t)i];
      }
    }
    g_blas.dorgqr(&im, &ik, &ik, a_col, &im, tau, work, &lwork, &info);
    if (info == 0) {
      for (int i = 0; i < m; i++) {
        double *row = q_row_out + (size_t)i * (size_t)k;
        for (int j = 0; j < k; j++) {
          row[j] = a_col[(size_t)j * (size_t)m + (size_t)i];
        }
      }
    }
  }
  free(work);
  free(tau);
  free(a_col);
  return (int32_t)info;
}
