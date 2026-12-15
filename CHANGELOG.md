# Changelog

All notable changes to `ks250206/moonScienceCore` are documented in this file.
The project adheres to [Semantic Versioning](https://semver.org/).

## [0.6.0] - 2026-12-16

First stable **v0.6.0** release spanning **31 packages across 4 layers**, **42 built-in WGSL compute shaders**, **138 automated SciPy/NumPy/mpmath reference cross-checks**, and full **Wasm-GC / Wasm / JS / Native** support with zero build-time external dependencies.

### Added

- **WebGPU Compute Engine & Multi-Threaded Fallback (`gpu`, `internal/webgpu`, `web/`)**
  - **Command batching & pipeline cache**: `GpuContext::begin_batch`, `end_batch`, `with_batch` encode multi-pass GPU graphs (2D/3D FFT, multi-step PDEs, neural backward passes) into a single `WGPUCommandEncoder` submission with deferred-destroy safety and O(1) MoonBit-side pipeline caching (~2× speedup on 2D FFT).
  - **Persistent POSIX `pthread` worker pool**: Zero-external-dependency multi-threaded CPU fallback (`MOONSCI_NUM_THREADS`, default `min(ncpu, 8)`) delivering ~2.4–2.5× speedup on large `f32` GEMM and Lennard-Jones force calculations with tuned single-thread fast paths for small workloads.
  - **3D Lattice PDE Solvers**: `heat3d_steps`, `allen_cahn3d_steps`, and full 3D Yee Maxwell `fdtd3d_steps` (6-field `Ex/Ey/Ez/Hx/Hy/Hz`).
  - **Arbitrary-Length & Real GPU FFTs**: Bluestein chirp-z extension so `fft1d_batch`, `fft2d`, `fft3d` accept any positive length `n >= 1`, plus half-size real transforms `rfft1d_batch`/`irfft1d_batch`, `rfft2d`/`irfft2d`, `rfft3d`/`irfft3d`.
  - **Emulated Double-Precision (`GpuDoubleFloatBuffer`)**: Dekker/Knuth `vec2<f32>` (`hi + lo`) shaders (`df_axpy`, `df_matmul`, `df_heat2d_steps`) achieving ~14 decimal digits of precision on standard WebGPU 1.0 `f32`-only hardware with NIR/LLVM fast-math collapse protection.
  - **Preconditioned & Non-Symmetric GPU Krylov**: Jacobi diagonal preconditioning (`precond?`) and `check_interval?` on `cg_f32` / `bicgstab_f32`, plus `mixed_precision_bicgstab_f64` reaching `1e-12` double-precision residuals.
  - **GPU Neural Backward Kernels & Optimizer**: `transpose2d`, `matmul_backward`, `conv2d_backward`, `layer_norm_backward`, `softmax_cross_entropy_backward`, `adamw_step`, and stateful `GpuAdamW`.
  - **Browser / Deno WebGPU Bridge**: Zero-dependency ES module [`web/moonsci_webgpu_bridge.js`](web/moonsci_webgpu_bridge.js) executing any of the 42 exported WGSL shaders via `navigator.gpu`.
- **Sparse & Dense Linear Algebra (`sparse`, `linalg`)**
  - Shift-and-invert `sparse::eigsh(..., sigma? : Double)` with reusable `SparseLuFactor`, Ritz residual checks, and `|lambda - sigma|` ascending ordering for interior eigenpairs (note: when `sigma` is provided, eigenpairs are sorted by proximity `|lambda - sigma|` rather than algebraic order).
  - Halko–Martinsson–Tropp randomized SVD `linalg::rsvd(a, rank, oversampling?, n_iter?, seed?)`.
  - Moler–Stewart Generalized Real Schur Decomposition `linalg::qz(a, b) -> QzResult` including singular `B` / infinite-eigenvalue deflation.
- **Signal Processing & Image Morphology (`signal`)**
  - Unevenly sampled `lomb_scargle` periodogram matching `scipy.signal.lombscargle`.
  - Greengard–Lee / FINUFFT-style 1D Non-Uniform FFT (`nufft1d_type1`, `nufft1d_type2`) to `< 1e-11` accuracy.
  - Separable $O(HW)$ 2D grayscale morphology (`erode2d`, `dilate2d`, `opening2d`, `closing2d`), `otsu_threshold`, and 4/8-connected component labeling (`connected_components2d`).
- **Bayesian Optimization & Statistical Inference (`bayes`, `stats`)**
  - Scalable $O(NM^2 + M^3)$ inducing-point `SparseGaussianProcess` (`fit`, `fit_kmeans`, `predict_one`, `predict`).
  - `constrained_bo` (Expected Feasible Improvement) and `suggest_batch_kriging_believer` (parallel batch BO).
  - Multiple-testing corrections `adjust_pvalues_bh` (Benjamini–Hochberg FDR) and `adjust_pvalues_holm` (Holm–Bonferroni FWER), plus bias-corrected & accelerated `bootstrap_bca_ci`.
- **Scientific Binary I/O (`io`)**
  - HuggingFace SafeTensors encoder/decoder (`encode_safetensors`, `decode_safetensors`, `SafeTensorEntry`, `SafeTensorDtype` supporting all standard dtypes `F64`/`F32`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U16`/`U8`/`BOOL`).
  - NumPy `.npz` ZIP-store archive encoder/decoder (`encode_npz`, `decode_npz`, `encode_npz_matrices`, `decode_npz_matrices`, `crc32`), bit-exact with `numpy.load`.
- **CI, Benchmarks & Interactive Docs**
  - Live Linux WebGPU Vulkan (`wgpu-native` + Mesa llvmpipe) test job in GitHub Actions CI.
  - Expanded `scripts/verify_reference.py` to 138 live SciPy / NumPy / mpmath cross-checks.
  - Added EN/JA Benchmark Dashboard and Interactive Browser WebGPU Demo pages in the Starlight documentation site.

## [0.5.0] - 2026-12-15

- Added `gpu` package and `internal/webgpu` runtime loader (`wgpu-native` / Dawn C ABI) with 25 WGSL compute shaders covering dense/NN tensor ops, 2D lattice PDEs, batched 1D/2D/3D FFT, parallel MD/MCMC/batch Gaussian LM fitting, CSR SpMV, and mixed-precision `f64` CG, plus AVX-512/AVX2/C99 SIMD CPU fallbacks.

## [0.4.1] - 2026-12-15

- Deep performance tuning across `matrix`, `linalg`, `sparse`, `fft`, `tensor`, `autodiff`, `spatial`, `stats`, and `ode` (tiled matmul, zero-allocation `solve_flat_into`/`invert_flat_into`, `fft_split`, dual-Gram PCA).

## [0.4.0] - 2026-12-15

- Added `blas` package (runtime-loaded OpenBLAS/LAPACK/Accelerate with LP64 ABI probe) and `scripts/build_native_opt.sh` (`-O3 -march=native` / LLVM backend support).

## [0.3.0] - 2026-12-15

- Added `control` package (PID, Kalman/EKF/UKF/RTS, StateSpace, LQR/DLQR/LQE), reverse-mode `TensorTape` autograd, stochastic optimizers (`AdamOptimizer`, `SgdOptimizer`, `RmspropOptimizer`), DFT/quantum algorithms (`davidson_complex`, `lobpcg_complex`, `AndersonMixer`, `BroydenMixer`, `lebedev_grid`, `boys_fn`, `wigner_3j`), classical ML (`nmf`, `fast_ica`, `krr_fit`, `logistic_fit`), `hmc_sample`/`nuts_sample`, `butterworth_sos`/`LockInAmplifier`/`HampelFilter`, and comprehensive EN/JA API docs.

## [0.2.0] - 2026-12-15

- Added `graph`, `tensor`, and `io` (`.npy` v1.0/v2.0 & CSV/TSV), complex linear algebra (`eigh_complex`, `svd_complex`), `poly_roots`, `radau`/`solve_bvp`/`solve_dae`, `solve_elasticity_2d_fem`, `multi_objective_bo`, and automated SciPy/NumPy/mpmath CI cross-verification.

## [0.1.0] - 2026-12-14

- Initial release covering Layers 1–3 (`numeric`, `complex`, `vector`, `matrix`, `geometry`, `units`, `linalg`, `sparse`, `optimize`, `fft`, `signal`, `interpolate`, `special`, `integrate`, `roots`, `spatial`, `stats`, `random`, `fit`, `autodiff`, `uncertainty`, `bayes`, `ode`, `mesh`, `pde`).
