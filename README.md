# moonScienceCore

**Pure MoonBit scientific computing foundation (26 packages across Phases 1–6)** for [`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) and experimental/computational science — integrating the best ideas of **SciPy**, **nalgebra**, **lmfit**, **pybaselines**, and **Optuna** directly in Pure MoonBit with **zero external runtime dependencies**.

📖 **[Reference Guide & API Documentation (EN / 日本語)](https://ks250206.github.io/moonScienceCore/)**

---

## Complete Package Architecture (26 Packages, Phases 1–6)

| Layer | Package | Highlights |
| --- | --- | --- |
| **Layer 1** — Mathematical Data Types | `numeric` | `NumericError`, tolerances, Kahan/Neumaier sums, `log_sum_exp`, `linspace`/`logspace`, `trapz`, `gradient_1d`, central-diff gradient & Jacobian |
| | `complex` | `Complex`, Smith overflow-safe division, polar form, cancellation-free `sqrt`, `exp`/`ln`/`pow`/trig/hyperbolic/inverse trig |
| | `vector` | Stack-friendly `Vec2` & `Vec3` + contiguous `Vector`, overflow-safe $L_2$ norm, compensated dot, in-place AXPY |
| | `matrix` | Zero-heap-alloc `Mat3`, row-major `Matrix { rows, cols, data }`, `mat_mul_into`, zero-copy strided `MatrixView` |
| | `geometry` | Unit `Quaternion` (Shepperd, SLERP), Rodrigues rotation, `Transform3D`, spherical & cylindrical coordinates |
| | `units` | SI 7-base `Dimension` & `Quantity`, CODATA 2018/2022 constants, spectroscopy & physics unit conversions |
| **Layer 2** — Numerical Algorithms | `linalg` | LU, Cholesky, QR, SVD, `eigh`, Francis double-shift complex `eig_values`, `pinv`, `lstsq`, `null_space`, `cond`, $O(N)$ tridiagonal & pentadiagonal solvers |
| | `sparse` | COO, CSR, CSC formats + Jacobi-PCG (`cg`), `bicgstab`, and restarted `gmres` |
| | `optimize` | LM & TRF (with `Linear`/`SoftL1`/`Huber`/`Cauchy`/`Arctan` losses), BFGS, L-BFGS-B, Nelder–Mead, 1D Brent, Two-Phase Simplex LP, Active-Set QP, Lagrangian SQP |
| | `fft` | Radix-2 Cooley–Tukey & Bluestein arbitrary-length $O(N\log N)$ 1D/2D/3D FFT, `rfft`/`irfft`, frequency bins, Hann/Hamming/Blackman/Kaiser windows |
| | `signal` | Gaussian/Lorentzian/Voigt/Pseudo-Voigt/Doniach–Šunjić, Savitzky–Golay, 7 baselines (`ALS`, `arPLS`, `airPLS`, `SNIP`, `Shirley`, `Tougaard`, `ModPoly`), peak prominence & FWHM, direct & FFT convolution, Wiener & Richardson–Lucy deconvolution, Butterworth LP/HP/BP IIR, FIR, Periodogram, Welch PSD, STFT, Haar/DB4/multilevel DWT, Ricker/Morlet CWT |
| | `interpolate` | Piecewise linear, $C^2$ `CubicSpline` (`Natural`/`NotAKnot`/`Clamped` + `deriv`/`integrate`), monotone `PchipInterpolator`, 2D `BilinearInterpolator` |
| | `special` | Cody `erf`/`erfc`/`erfcx`/`erfinv`, Weideman $N=36$ Faddeeva `wofz` & exact `voigt_profile`, Lanczos `gamma`/`lgamma`/`digamma`, `gammainc`, `betainc`, Bessel ($J_n, Y_n, I_0, I_1, K_0, K_1$), Legendre/Chebyshev/Hermite, `factorial`/`binomial` |
| | `integrate` | Composite `simpson`, arbitrary-order `gauss_legendre`, adaptive 15-point Gauss–Kronrod `quad`, 2D `dblquad` |
| | `roots` | `bisect`, `brentq`, `newton`, `secant`, damped multivariate `newton_system`, Good `broyden` |
| | `spatial` | Open & periodic (`Uniform`/`Orthogonal`) N-D `KdTree` (`knn`, `radius_search`), 2D Convex Hull, Bowyer–Watson Delaunay, Voronoi diagram |
| | `stats` | Descriptive stats, `cov_matrix`, Normal/Student-$t$/$\chi^2$ distributions, `linregress`, SVD `pca`, 1-sample/Welch $t$-tests & $\chi^2$ test |
| | `random` | Deterministic Xoshiro256\*\*, Normal/Exponential/Gamma/Beta/Poisson/Bernoulli, Latin Hypercube Sampling, Sobol low-discrepancy sequences |
| **Layer 3** — Advanced Scientific Computing | `fit` | `lmfit`-style composable model algebra (`+`/`*`), parameter bounds/fixing/sharing/`expr`, multi-dataset & complex EIS fitting, covariance/correlation, $\chi^2$/AIC/BIC, Student-$t$ CIs, residual bootstrap, and Cholesky Metropolis–Hastings MCMC |
| | `autodiff` | Forward-mode `Dual` (derivatives, gradients, Jacobians, Hessians) and reverse-mode Wengert `Tape` |
| | `uncertainty` | Analytical `UFloat` & correlated error propagation, Monte Carlo, bootstrap, and Saltelli/Jansen Sobol global sensitivity analysis |
| | `bayes` | Exact Cholesky `GaussianProcess` (RBF/Matérn), GP Bayesian Optimization (EI/LCB), Optuna-style `tpe_optimize`, general `metropolis_hastings` |
| | `ode` | `rk4`, adaptive Dormand–Prince `rk45` (with cubic-Hermite event detection), high-order `dop853`, implicit stiff `bdf` |
| | `mesh` | `Grid1D`, `Grid2D`, unstructured `TriMesh2D` (Delaunay generation & uniform 1-to-4 refinement) |
| | `pde` | 1D/2D Poisson FDM, 1D Crank–Nicolson heat/diffusion, 1D conservative FVM heterogeneous diffusion, 2D linear $P_1$ triangular Galerkin FEM |
| **Phase 6** — General Tensors | `tensor` | General-rank `Tensor` (`NDArray`), NumPy-style broadcasting, axis reductions, `reshape`/`transpose`, batched N-D `matmul`, `outer`, `tensordot` |

## Cross-Target Verification

```bash
moon check --target wasm-gc --deny-warn
moon check --target wasm --deny-warn
moon check --target js --deny-warn
moon check --target native --deny-warn
moon test --target wasm-gc
```

日本語版 README は [README.ja.md](README.ja.md) をご覧ください。
