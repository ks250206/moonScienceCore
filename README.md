# moonScienceCore

**Pure MoonBit scientific computing foundation (29 packages)** for [`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) and experimental/computational science — integrating the best ideas of **SciPy**, **NumPy**, **nalgebra**, **lmfit**, **pybaselines**, and **Optuna** directly in Pure MoonBit with **zero external runtime dependencies**.

📖 **[Reference Guide & API Documentation (EN / 日本語)](https://ks250206.github.io/moonScienceCore/)**

---

## Complete Package Architecture (29 Packages)

| Layer | Package | Highlights |
| --- | --- | --- |
| **Layer 1** — Mathematical Data Types | `numeric` | `NumericError`, tolerances, Kahan/Neumaier sums, `log_sum_exp`, `linspace`/`logspace`, `trapz`, `gradient_1d`, central-diff gradient & Jacobian |
| | `complex` | `Complex`, Smith overflow-safe division, polar form, overflow/cancellation-free `sqrt`, `exp`/`ln`/`pow`/trig/hyperbolic/inverse trig |
| | `vector` | Stack-friendly `Vec2` & `Vec3` + contiguous `Vector`, overflow-safe $L_2$ norm, compensated dot, in-place AXPY |
| | `matrix` | Zero-heap-alloc `Mat3`, row-major `Matrix { rows, cols, data }`, `ComplexMatrix`, `mat_mul_into`, zero-copy strided `MatrixView` |
| | `geometry` | Unit `Quaternion` (Shepperd, SLERP), Rodrigues rotation, `Transform3D`, spherical & cylindrical coordinates |
| | `units` | SI 7-base `Dimension` & `Quantity`, CODATA 2018/2022 constants, spectroscopy & physics unit conversions |
| **Layer 2** — Numerical Algorithms | `linalg` | Real & complex LU/QR/SVD/`eigh` (`solve_complex`, `inv_complex`, `det_complex`, `qr_complex`, `eigh_complex`, `svd_complex`), Cholesky, generalized `eigh`, Schur, non-symmetric `eig`, `expm`, `sqrtm`, `pinv`, `lstsq`, `null_space`, `cond`, $O(N)$ tridiagonal & pentadiagonal solvers |
| | `blas` | Optional zero-overhead runtime-loaded OpenBLAS/LAPACK/Accelerate backend on `native` with LP64 ABI probe & automatic Pure MoonBit fallback |
| | `sparse` | COO/CSR/CSC, direct `sparse_lu`/`sparse_cholesky`, IC(0)/ILU(0), `cg`/`bicgstab`/`gmres`, and thick-restarted `eigsh` (with shift-invert) & `svds` |
| | `optimize` | LM & TRF (robust losses), BFGS, L-BFGS-B, Nelder–Mead, 1D Brent, NNLS, LP, QP, SQP, Differential Evolution, **CMA-ES**, and **NSGA-II** |
| | `fft` | Arbitrary-length 1D/2D/3D FFT, `rfft`/`irfft`, **`rfft2`/`irfft2`**, **`czt`**, **`dct`/`idct`**, **`dst`/`idst`**, **`hilbert`**, Hann/Hamming/Blackman/Kaiser windows |
| | `signal` | Voigt/Pseudo-Voigt/Doniach–Šunjić, Savitzky–Golay, 7 baselines (`ALS`, `arPLS`, `airPLS`, `SNIP`, `Shirley`, `Tougaard`, `ModPoly`), peak prominence & FWHM, 1D/2D convolution & Gaussian/median filters, Wiener & Richardson–Lucy deconvolution, Butterworth IIR, FIR, Welch PSD, STFT, DWT, CWT |
| | `interpolate` | Piecewise linear, $C^2$ `CubicSpline`, monotone `PchipInterpolator`, **`Akima1DInterpolator`**, penalized **`UnivariateSpline`**, 2D bilinear/bicubic, and N-D **`RegularGridInterpolator`** |
| | `special` | Cody `erf`/`erfc`/`erfcx`/`erfinv`, Faddeeva `wofz` & `voigt_profile`, Lanczos `gamma`/`lgamma`/`digamma`, `gammainc`/`betainc`, full double-precision Bessel ($J_n, Y_n, I_0, I_1, K_0, K_1$), **`spherical_jn`/`spherical_yn`/`spherical_harmonic`**, **`debye`**, **`fermi_dirac`**, **`lambert_w0`/`lambert_wm1`**, Legendre/Chebyshev/Hermite |
| | `integrate` | Composite `simpson`, arbitrary-order `gauss_legendre`, adaptive 15-point Gauss–Kronrod `quad`, 2D `dblquad` |
| | `roots` | `bisect`, `brentq`, `newton`, `secant`, `newton_system`, `broyden`, polynomial algebra/`poly_fit`/`poly_roots` (companion + Aberth–Ehrlich), and **`chebyshev_fit`/`chebyshev_eval`** |
| | `spatial` | Open & periodic (`Uniform`/`Orthogonal`/LLL-reduced triclinic `Lattice`) N-D `KdTree`, 2D/3D Convex Hull, 2D/3D Delaunay, 2D Voronoi |
| | `stats` | Descriptive stats, Normal/Student-$t$/$\chi^2$/$F$/Gamma/Beta/Weibull/LogNormal/Poisson/Binomial, OLS, **Ridge/Lasso/ElasticNet/PLS**, PCA, KDE, **K-Means++/DBSCAN/GMM**, hypothesis tests |
| | `random` | Deterministic Xoshiro256\*\*, Normal/Exponential/Gamma/Beta/Poisson/Bernoulli, Latin Hypercube Sampling, Sobol low-discrepancy sequences |
| | `graph` | Weighted directed/undirected `Graph`, `dijkstra`, `astar`, connected components, Tarjan SCC, Kahn topological sort, Kruskal MST, and exact $O(N^3)$ rectangular **`linear_sum_assignment`** |
| **Layer 3** — Advanced Scientific Computing | `fit` | `lmfit`-style composable model algebra (`+`/`*`), bounds/fixing/sharing/`expr`, `fit_array` (LM/TRF/NelderMead/BFGS), multi-dataset & complex EIS fitting, covariance/correlation, $\chi^2$/AIC/BIC, Student-$t$ CIs, bootstrap, and MCMC |
| | `autodiff` | Forward-mode `Dual`, reverse-mode Wengert `Tape`, `hessian`, **`jvp`/`vjp`**, and distance-2 graph-colored **`sparse_jacobian`** |
| | `uncertainty` | Analytical `UFloat` & correlated error propagation, Monte Carlo, bootstrap, and Saltelli/Jansen Sobol global sensitivity analysis |
| | `bayes` | Exact Cholesky `GaussianProcess` (`fit_auto`), GP BayesOpt, Optuna-style multivariate/mixed/pruned TPE, **`multi_objective_bo`** (2D EHVI & ParEGO), and `metropolis_hastings` |
| | `ode` | `rk4`, adaptive `rk45` (multi-event), `dop853`, adaptive BDF1–5, 5th-order stiff **`radau`** (Radau IIA), 4th-order Lobatto IIIA **`solve_bvp`**, and index-1 **`solve_dae`** |
| | `mesh` | `Grid1D`, `Grid2D`, unstructured `TriMesh2D` & `TetMesh3D` (quality metrics & VTK export) |
| | `pde` | 1D/2D Poisson FDM, Crank–Nicolson heat, FVM & **`solve_nonlinear_diffusion_1d`**, 2D/3D Poisson FEM, 2D spectral **`solve_cahn_hilliard_2d`** & **`solve_allen_cahn_2d`**, and **`solve_elasticity_2d_fem`** |
| **Phase 6** — Tensors & I/O | `tensor` | General-rank `Tensor` (`NDArray`), NumPy-style broadcasting, axis reductions, `reshape`/`transpose`, batched N-D `matmul`, `outer`, `tensordot`, `einsum` |
| | `io` | Zero-dependency NumPy **`.npy` v1.0/v2.0** binary encoder/decoder (bit-exact with `numpy.load`/`numpy.save`) and scientific **CSV/TSV** matrix/table parser & formatter |

## Cross-Target Verification

```bash
moon check --target wasm-gc --deny-warn
moon check --target wasm --deny-warn
moon check --target js --deny-warn
moon check --target native --deny-warn
moon test --target wasm-gc
uv run --with numpy --with scipy --with mpmath python3 scripts/verify_reference.py --target wasm-gc
```

日本語版 README は [README.ja.md](README.ja.md) をご覧ください。
