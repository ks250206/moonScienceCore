# moonScienceCore

[`ks250206/moonMatlib`](https://github.com/ks250206/moonMatlib) の基盤となる **Pure MoonBit 科学技術計算ライブラリ（全 Phase 1〜6・26 パッケージ完実装）** です。

外部ランタイム依存ゼロ（`moonbitlang/core` のみ）で **SciPy・nalgebra・lmfit・pybaselines・Optuna** の核となる機能群を統合し、**Wasm-GC / Wasm / JS / Native** の全ターゲットに対応します。

📖 **[リファレンスガイド & API ドキュメント（Astro Starlight）](https://ks250206.github.io/moonScienceCore/ja/)**

---

## 全 26 パッケージ構成（Phase 1〜6 完実装）

- **Layer 1（6 パッケージ）**: `numeric`, `complex`, `vector`, `matrix`, `geometry`, `units`
- **Layer 2（12 パッケージ）**: `linalg`, `sparse`, `optimize`, `fft`, `signal`, `interpolate`, `special`, `integrate`, `roots`, `spatial`, `stats`, `random`
- **Layer 3（7 パッケージ）**: `fit`, `autodiff`, `uncertainty`, `bayes`, `ode`, `mesh`, `pde`
- **Phase 6（1 パッケージ）**: `tensor`（NDArray・ブロードキャスト・バッチ `matmul`・`tensordot`）

各パッケージの詳細 API・数式・コード例は [リファレンスガイド](https://ks250206.github.io/moonScienceCore/ja/) および [README.md](README.md) をご覧ください。
