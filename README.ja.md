# moonScienceCore

[`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) の基盤となる **Pure MoonBit 科学技術計算ライブラリ（全 29 パッケージ）** です。

外部ランタイム依存ゼロ（`moonbitlang/core` のみ）で **SciPy・NumPy・nalgebra・lmfit・pybaselines・Optuna** の核となる機能群を統合し、**Wasm-GC / Wasm / JS / Native** の全ターゲットに対応します。

📖 **[リファレンスガイド & API ドキュメント（Astro Starlight）](https://ks250206.github.io/moonScienceCore/ja/)**

---

## 全 29 パッケージ構成

- **Layer 1（6 パッケージ）**: `numeric`, `complex`, `vector`, `matrix`（`ComplexMatrix` 含む）, `geometry`, `units`
- **Layer 2（14 パッケージ）**: `linalg`（複素線形代数含む）, `blas`, `sparse`（`eigsh`/`svds` 含む）, `optimize`（`cma_es`/`nsga2` 含む）, `fft`（`czt`/`dct`/`dst`/`hilbert`/`rfft2` 含む）, `signal`, `interpolate`（`RegularGridInterpolator`/`Akima1DInterpolator`/`UnivariateSpline` 含む）, `special`（倍精度 Bessel・球面調和関数・Debye・Fermi-Dirac・Lambert W 含む）, `integrate`, `roots`（多項式・`poly_roots`・Chebyshev 含む）, `spatial`（3D LLL 格子簡約含む）, `stats`（各種確率分布・Ridge/Lasso/ElasticNet/PLS・K-Means++/DBSCAN/GMM 含む）, `random`, `graph`（Dijkstra/A*/SCC/MST/`linear_sum_assignment`）
- **Layer 3（7 パッケージ）**: `fit`, `autodiff`（`jvp`/`vjp`/`sparse_jacobian` 含む）, `uncertainty`, `bayes`（多目的 BO 2D EHVI / ParEGO 含む）, `ode`（`radau`/`solve_bvp`/`solve_dae` 含む）, `mesh`, `pde`（Cahn-Hilliard / Allen-Cahn / 非線形拡散 / 2D 弾性体 FEM 含む）
- **Phase 6（2 パッケージ）**: `tensor`（NDArray・ブロードキャスト・バッチ `matmul`・`tensordot`・`einsum`）, `io`（NumPy `.npy` v1.0/v2.0 バイナリ & 科学技術 CSV/TSV）

各パッケージの詳細 API・数式・コード例は [リファレンスガイド](https://ks250206.github.io/moonScienceCore/ja/) および [README.md](README.md) をご覧ください。
