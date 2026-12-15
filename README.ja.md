# moonScienceCore

[`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) の基盤となる **MoonBit 科学技術計算ライブラリ（全 31 パッケージ）** です。

ビルド時外部依存ゼロ（`moonbitlang/core` のみ）で **SciPy・NumPy・nalgebra・lmfit・pybaselines・scikit-learn・PyTorch/JAX 自動微分・python-control・Optuna・WebGPU コンピュート** の核となる機能群を統合し、**Wasm-GC / Wasm / JS / Native** の全ターゲットに対応します。

📖 **[リファレンスガイド & API ドキュメント（Astro Starlight）](https://ks250206.github.io/moonScienceCore/ja/)**

---

## 全 31 パッケージ構成

- **Layer 1（6 パッケージ）**: `numeric`, `complex`, `vector`, `matrix`（`ComplexMatrix` 含む）, `geometry`, `units`
- **Layer 2（14 パッケージ）**: `linalg`（複素線形代数・`logm`・`polar`・Sylvester/Lyapunov/CARE/DARE・ゼロ確保 `solve_flat_into`/`invert_flat_into` 含む）, `blas`, `sparse`（`eigsh`/`svds`・Matrix-free `lobpcg`/`davidson_complex` 含む）, `optimize`（`SgdOptimizer`/`AdamOptimizer`/`RmspropOptimizer`/`LrSchedule`/`cma_es`/`nsga2` 含む）, `fft`（`rfft3`/`fft_split`/`czt`/`dct`/`dst`/`hilbert`・厳密 $O(N \log N)$ `kramers_kronig` 含む）, `signal`（SOS IIR・`LockInAmplifier`・`HampelFilter`・`unwrap_phase_2d` 含む）, `interpolate`（`RegularGridInterpolator`/`Akima1DInterpolator`/`UnivariateSpline` 含む）, `special`（倍精度 Bessel・実/複素球面調和・Boys 関数・Wigner 3j・Clebsch-Gordan・Gaunt 係数・Debye・Fermi-Dirac・Lambert W 含む）, `integrate`（Gauss-Laguerre/Hermite・Clenshaw-Curtis・Lebedev 球面求積含む）, `roots`（多項式・`poly_roots`・Chebyshev・SCF Anderson/Broyden/Kerker ミキシング含む）, `spatial`（3D LLL 格子簡約・N次元 Quickhull `LowerConvexHullND`・`pdist`/`cdist`・`kernel_matrix` 含む）, `stats`（各種単変量/多変量分布・双対 Gram `pca`・NMF・FastICA・KRR・ロジスティック回帰・スケーラ・K-Fold・ML 指標・`OnlineStats`/`OnlineLinRegress` 含む）, `random`（多変量正規/Dirichlet/Wishart 含む）, `graph`（Dijkstra/A*/SCC/MST/`linear_sum_assignment`）
- **Layer 3（8 パッケージ）**: `fit`（HMC / NUTS サンプラー含む）, `autodiff`（`jvp`/`vjp`/`sparse_jacobian`・N 次元 Reverse-mode `TensorTape` 含む）, `uncertainty`, `bayes`（多目的 BO 2D EHVI / ParEGO 含む）, `control`（PID・Kalman/EKF/UKF/RTS スムーザ・状態空間離散化/Bode/Step・LQR/DLQR/LQE）, `ode`（`radau`/`solve_bvp`/`solve_dae` 含む）, `mesh`, `pde`（Cahn-Hilliard / Allen-Cahn / 非線形拡散 / 2D 弾性体 FEM 含む）
- **Layer 4（3 パッケージ）**: `tensor`（NDArray・ブロードキャスト・`einsum`・活性化/損失/`conv1d`/`conv2d`/Pooling/`gather`/`scatter_add`）, `io`（NumPy `.npy` v1.0/v2.0 バイナリ・科学技術 CSV/TSV・`parse_xy_columns`/`parse_numeric_columns`）, `gpu`（WebGPU 動的ロード＋AVX-512/AVX2/Pure CPU フォールバック、25 WGSL シェーダ：タイル化 GEMM/NN・2D 格子 PDE・バッチ 1D/2D/3D FFT・MD/MCMC/一括 LM フィット・CSR SpMV・混合精度 `f64` CG）

各パッケージの詳細 API・数式・コード例は [リファレンスガイド](https://ks250206.github.io/moonScienceCore/ja/) および [README.md](README.md) をご覧ください。
