# moonScienceCore

**Pure MoonBit scientific computing foundation (31 packages)** for [`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) and experimental/computational science — integrating the best ideas of **SciPy**, **NumPy**, **nalgebra**, **lmfit**, **pybaselines**, **scikit-learn**, **PyTorch/JAX autograd**, **python-control**, **Optuna**, and **WebGPU compute** directly in MoonBit with **zero build-time external dependencies**.

📖 **[Reference Guide & API Documentation (EN / 日本語)](https://ks250206.github.io/moonScienceCore/)**

---

## Complete Package Architecture (31 Packages)

| Layer | Package | Highlights |
| --- | --- | --- |
| **Layer 1** — Mathematical Data Types | `numeric` | `NumericError`, tolerances, Kahan/Neumaier sums, `log_sum_exp`, `linspace`/`logspace`, `trapz`, `gradient_1d`, central-diff gradient & Jacobian |
| | `complex` | `Complex`, Smith overflow-safe division, polar form, overflow/cancellation-free `sqrt`, `exp`/`ln`/`pow`/trig/hyperbolic/inverse trig |
| | `vector` | Stack-friendly `Vec2` & `Vec3` + contiguous `Vector`, overflow-safe $L_2$ norm, compensated dot, in-place AXPY |
| | `matrix` | Zero-heap-alloc `Mat3`, row-major `Matrix { rows, cols, data }`, `ComplexMatrix`, `mat_mul_into`, zero-copy strided `MatrixView` |
| | `geometry` | Unit `Quaternion` (Shepperd, SLERP), Rodrigues rotation, `Transform3D`, spherical & cylindrical coordinates |
| | `units` | SI 7-base `Dimension` & `Quantity`, CODATA 2018/2022 constants, spectroscopy & physics unit conversions |
| **Layer 2** — Numerical Algorithms | `linalg` | Real & complex LU/QR/SVD/`eigh`, Cholesky, generalized `eigh`, Schur, **Generalized Schur `qz`**, **Randomized SVD `rsvd`**, non-symmetric `eig`, `expm`, `sqrtm`, `logm`, `polar`/`polar_complex`, `solve_sylvester`, `solve_lyapunov`, `solve_discrete_lyapunov`, `solve_care`/`solve_dare`, `pinv`, `lstsq`, `null_space`, `cond`, $O(N)$ banded solvers, plus zero-allocation **`solve_flat_into`/`invert_flat_into`** |
| | `blas` | Optional zero-overhead runtime-loaded OpenBLAS/LAPACK/Accelerate backend on `native` with LP64 ABI probe & automatic Pure MoonBit fallback |
| | `sparse` | COO/CSR/CSC, direct `sparse_lu` (reusable `SparseLuFactor`) & `sparse_cholesky`, IC(0)/ILU(0), `cg`/`bicgstab`/`gmres`, thick-restarted **`eigsh` (with shift-and-invert `sigma`)** & `svds`, and matrix-free `lobpcg`, `lobpcg_complex`, `davidson_complex` |
| | `optimize` | LM & TRF (robust losses), BFGS, L-BFGS-B, Nelder–Mead, 1D Brent, NNLS, LP, QP, SQP, Differential Evolution, CMA-ES, NSGA-II, plus `SgdOptimizer`, `AdamOptimizer` (Adam/AdamW), `RmspropOptimizer`, `LrSchedule`, `clip_grad_norm` |
| | `fft` | Arbitrary-length 1D/2D/3D FFT, `rfft`/`irfft`, `rfft2`/`irfft2`, `rfft3`/`irfft3`, zero-boxing `fft_split`/`rfft_split`, `czt`, `dct`/`idct`, `dst`/`idst`, `hilbert`, exact $O(N \log N)$ **`kramers_kronig`**, Hann/Hamming/Blackman/Kaiser windows |
| | `signal` | Voigt/Pseudo-Voigt/Doniach–Šunjić, Savitzky–Golay, 7 baselines (`ALS`, `arPLS`, `airPLS`, `SNIP`, `Shirley`, `Tougaard`, `ModPoly`), peaks/FWHM, 1D/2D conv/filters, **2D morphology (`erode2d`/`dilate2d`/`opening2d`/`closing2d`, `otsu_threshold`, `connected_components2d`)**, Wiener/RL deconvolution, SOS IIR (`butterworth_sos`/`SosFilter`/`sosfilt`/`sosfiltfilt`), `LockInAmplifier`/`lock_in_demodulate`, `HampelFilter`, `unwrap_phase_2d`, **`lomb_scargle`**, **1D NUFFT (`nufft1d_type1`/`type2`)**, Welch PSD, STFT, DWT, CWT |
| | `interpolate` | Piecewise linear, $C^2$ `CubicSpline`, monotone `PchipInterpolator`, `Akima1DInterpolator`, penalized `UnivariateSpline`, 2D bilinear/bicubic, and N-D `RegularGridInterpolator` |
| | `special` | Cody `erf`/`erfc`/`erfcx`/`erfinv`, Faddeeva `wofz` & `voigt_profile`, Lanczos `gamma`/`lgamma`/`digamma`, `gammainc`/`betainc`, full double-precision Bessel, `spherical_jn`/`spherical_yn`/`spherical_harmonic`, `real_spherical_harmonic`, `assoc_laguerre_l`, `boys_fn`, `wigner_3j`, `clebsch_gordan`, `gaunt_coeff`, `debye`, `fermi_dirac`, `lambert_w0`/`lambert_wm1` |
| | `integrate` | Composite `simpson`, `gauss_legendre`, `gauss_laguerre`, `gauss_hermite`, `clenshaw_curtis`, `lebedev_grid`/`integrate_sphere_lebedev`, adaptive G7–K15 `quad`, 2D `dblquad` |
| | `roots` | `bisect`, `brentq`, `newton`, `secant`, `newton_system`, `broyden`, `poly_fit`/`poly_roots`, `chebyshev_fit`, plus SCF `AndersonMixer`, `BroydenMixer`, and `kerker_precondition` |
| | `spatial` | Open & periodic (`Uniform`/`Orthogonal`/LLL-reduced triclinic `Lattice`) N-D `KdTree`, 2D/3D Convex Hull, N-D Quickhull **`LowerConvexHullND`/`lower_convex_hull_nd`**, 2D/3D Delaunay, 2D Voronoi, `pdist`/`cdist` (6 metrics), `kernel_matrix` (6 kernels) |
| | `stats` | Descriptive stats, 10+ univariate + multivariate (`mvnormal`/`dirichlet`/`wishart`/`mvstudent_t`) logpdfs, OLS/Ridge/Lasso/ElasticNet/PLS, dual-Gram **`pca`** + `transform`/`transform_row`, NMF, FastICA, Kernel Ridge Regression, Logistic Regression, Scalers (`transform_row`) & K-Fold CV & ML metrics, `OnlineStats`/`EmaTracker`/**`OnlineLinRegress`**, KDE, K-Means++/DBSCAN/GMM, hypothesis tests, **`adjust_pvalues_bh`/`holm`**, **`bootstrap_bca_ci`** |
| | `random` | Deterministic Xoshiro256\*\*, univariate & multivariate (`mvnormal`/`dirichlet`/`wishart`) samplers, Latin Hypercube Sampling, Sobol sequences |
| | `graph` | Weighted directed/undirected `Graph`, `dijkstra`, `astar`, connected components, Tarjan SCC, Kahn topological sort, Kruskal MST, and exact $O(N^3)$ rectangular `linear_sum_assignment` |
| **Layer 3** — Advanced Scientific Computing | `fit` | `lmfit`-style composable model algebra (`+`/`*`), bounds/fixing/sharing/`expr`, `fit_array`, multi-dataset & complex EIS fitting, covariance/correlation, $\chi^2$/AIC/BIC, Student-$t$ CIs, bootstrap, MCMC, and gradient-based `hmc_sample` / `nuts_sample` |
| | `autodiff` | Forward-mode `Dual`, reverse-mode Wengert `Tape`, `hessian`, `jvp`/`vjp`, distance-2 graph-colored `sparse_jacobian`, and N-D reverse-mode `TensorTape` (`tensor_value_and_grad`) |
| | `uncertainty` | Analytical `UFloat` & correlated error propagation, Monte Carlo, bootstrap, and Saltelli/Jansen Sobol global sensitivity analysis |
| | `bayes` | Exact Cholesky `GaussianProcess` (`fit_auto`), **`SparseGaussianProcess`** (inducing points + k-means++), GP BayesOpt, **`constrained_bo`** (EFI), **`suggest_batch_kriging_believer`**, Optuna-style multivariate/mixed/pruned TPE, `multi_objective_bo` (2D EHVI & ParEGO), and `metropolis_hastings` |
| | `control` | Industrial `PidController` (anti-windup, D-on-measurement, bumpless reset), Joseph-form `KalmanFilter`, `rts_smoother`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `StateSpace` (`c2d_zoh`, `c2d_tustin`, `bode_response`, `step_response`, controllability/observability), and `lqr` / `dlqr` / `lqe` |
| | `ode` | `rk4`, adaptive `rk45` (multi-event), `dop853`, adaptive BDF1–5, 5th-order stiff `radau` (Radau IIA), 4th-order Lobatto IIIA `solve_bvp`, and index-1 `solve_dae` |
| | `mesh` | `Grid1D`, `Grid2D`, unstructured `TriMesh2D` & `TetMesh3D` (quality metrics & VTK export) |
| | `pde` | 1D/2D Poisson FDM, Crank–Nicolson heat, FVM & `solve_nonlinear_diffusion_1d`, 2D/3D Poisson FEM, 2D spectral `solve_cahn_hilliard_2d` & `solve_allen_cahn_2d`, and `solve_elasticity_2d_fem` |
| **Layer 4** — Tensors, NN Ops & Scientific I/O | `tensor` | General-rank `Tensor` (`NDArray`), broadcasting, batched `matmul`, `tensordot`, `einsum`, plus activations (`relu`/`gelu`/`silu`/`sigmoid`/`softmax`/`layer_norm`), losses (`mse`/`huber`/`cross_entropy`/`kl`), `conv1d`/`conv2d`, `max_pool2d`/`avg_pool2d`, `gather`/`scatter_add`/`where_select` |
| | `io` | Zero-dependency NumPy `.npy` v1.0/v2.0, **`.npz` ZIP archives**, **HuggingFace `.safetensors`**, scientific CSV/TSV matrix/table parser & formatter, plus **`parse_xy_columns` / `parse_numeric_columns`** |
| | `gpu` | Zero-build-dep WebGPU compute (`wgpu-native`/Dawn dynamic C ABI + command batching + persistent multi-threaded AVX-512/AVX2/Pure CPU fallback + browser ES bridge [`web/moonsci_webgpu_bridge.js`](web/moonsci_webgpu_bridge.js)) with **42 WGSL shaders**: tiled GEMM/NN forward & **backward + `GpuAdamW`**, **2D & 3D lattice PDEs** (Heat/Allen-Cahn/Cahn-Hilliard/Wave/FDTD), **arbitrary-length & real 1D/2D/3D FFT**, **emulated double-float (~14-digit `GpuDoubleFloatBuffer`)**, parallel MD/MCMC/batch LM fitting, Jacobi-preconditioned CSR Krylov & mixed-precision `f64` CG/BiCGSTAB |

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
