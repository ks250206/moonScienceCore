import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://ks250206.github.io',
  base: '/moonScienceCore',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'moonScienceCore',
      description:
        'Pure MoonBit scientific computing foundation (v1.0.0, 31 packages): mathematical data types, real/complex linear algebra (QZ/rSVD/Riccati/Lyapunov/logm/polar), sparse solvers (shift-and-invert eigsh/svds/LOBPCG/Davidson), optimization (LM/TRF/BFGS/AdamW/CMA-ES/NSGA-II), 1D/2D/3D FFT/RFFT3/DCT/DST/CZT, signal processing (SOS/Lock-In/Hampel/Lomb-Scargle/NUFFT/2D morphology), ND interpolation, Gauss-Laguerre/Hermite/Lebedev quadrature, SCF Anderson/Broyden mixing, spatial geometry & distance/kernel matrices, ML & stats (NMF/ICA/KRR/Logistic/BH/Holm/BCa), Tensor reverse-mode autodiff, HMC/NUTS & Sparse/Constrained/Batch BayesOpt, ODE/Radau/BVP/DAE, PDE/FEM, graph algorithms, control (PID/Kalman/EKF/UKF/RTS/LQR/DLQR/LQE), N-D tensors, WebGPU compute (42 WGSL shaders, 3D PDEs, double-float, GPU backward/AdamW, batched commands, multi-threaded SIMD fallback), and .npy / .npz / .safetensors / CSV I/O.',
      defaultLocale: 'root',
      locales: {
        root: {
          label: 'English',
          lang: 'en',
        },
        ja: {
          label: '日本語',
          lang: 'ja',
        },
      },
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/ks250206/moonScienceCore',
        },
      ],
      customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          translations: { ja: 'はじめに' },
          items: [
            {
              label: 'Introduction & Quick Start',
              translations: { ja: 'クイックスタート・導入ガイド' },
              slug: 'guides/getting-started',
            },
            {
              label: 'Practical Workflows & Recipes',
              translations: { ja: '実践ワークフロー・レシピ集' },
              slug: 'guides/workflows',
            },
            {
              label: 'Design Principles & Architecture',
              translations: { ja: '設計原則・アーキテクチャ' },
              slug: 'guides/architecture',
            },
            {
              label: 'Performance & Benchmark Dashboard',
              translations: { ja: 'パフォーマンス・ベンチマーク一覧' },
              slug: 'guides/benchmarks',
            },
            {
              label: 'Interactive Browser WebGPU Demo',
              translations: { ja: 'インタラクティブ WebGPU デモ' },
              slug: 'guides/webgpu-demo',
            },
          ],
        },
        {
          label: 'Layer 1 — Mathematical Data Types',
          translations: { ja: 'Layer 1 — 数学的データ型' },
          items: [
            {
              label: 'numeric — Errors, Constants, Stable Sums & Diff',
              translations: { ja: 'numeric — 共通エラー・定数・安定和・数値微分' },
              slug: 'reference/numeric',
            },
            {
              label: 'complex — Overflow-Safe Complex Arithmetic',
              translations: { ja: 'complex — 複素数・極形式・複素初等関数' },
              slug: 'reference/complex',
            },
            {
              label: 'vector — Vec2, Vec3 & Dense Vector',
              translations: { ja: 'vector — Vec2・Vec3・密ベクトル' },
              slug: 'reference/vector',
            },
            {
              label: 'matrix — Mat3, Row-Major Matrix & MatrixView',
              translations: { ja: 'matrix — Mat3・密行列・ゼロコピー View' },
              slug: 'reference/matrix',
            },
            {
              label: 'geometry — Quaternions, Rotations & Transforms',
              translations: { ja: 'geometry — クォータニオン・回転・座標変換' },
              slug: 'reference/geometry',
            },
            {
              label: 'units — SI Dimensions, CODATA & Conversions',
              translations: { ja: 'units — SI 単位・次元解析・CODATA 定数' },
              slug: 'reference/units',
            },
          ],
        },
        {
          label: 'Layer 2 — Numerical Algorithms',
          translations: { ja: 'Layer 2 — 数値計算アルゴリズム' },
          items: [
            {
              label: 'linalg — LU, Cholesky, QR, SVD, Eigen, logm, Polar & Riccati',
              translations: { ja: 'linalg — LU・Cholesky・QR・SVD・固有値・logm・Polar・Riccati' },
              slug: 'reference/linalg',
            },
            {
              label: 'blas — Optional OpenBLAS / LAPACK & LLVM/Native Acceleration',
              translations: { ja: 'blas — オプション OpenBLAS / LAPACK & ネイティブ最適化' },
              slug: 'reference/blas',
            },
            {
              label: 'sparse — COO/CSR/CSC, Krylov, eigsh/svds & LOBPCG/Davidson',
              translations: { ja: 'sparse — 疎行列・Krylov・eigsh/svds・LOBPCG/Davidson' },
              slug: 'reference/sparse',
            },
            {
              label: 'optimize — LM, TRF, BFGS, L-BFGS-B, AdamW, LP/QP/SQP, CMA-ES',
              translations: { ja: 'optimize — LM/TRF・BFGS・SGD/AdamW・LP/QP/SQP・CMA-ES' },
              slug: 'reference/optimize',
            },
            {
              label: 'fft — Arbitrary-Length 1D/2D/3D FFT, RFFT3, DCT, DST & CZT',
              translations: { ja: 'fft — 1D/2D/3D FFT・RFFT3・DCT/DST・CZT・窓関数' },
              slug: 'reference/fft',
            },
            {
              label: 'signal — Smoothing, Baselines, Peaks, SOS, Lock-In & Wavelets',
              translations: { ja: 'signal — 平滑化・ベースライン・ピーク・SOS・ロックイン・ウェーブレット' },
              slug: 'reference/signal',
            },
            {
              label: 'interpolate — Linear, Cubic Spline, PCHIP, Akima & N-D Grid',
              translations: { ja: 'interpolate — 線形・Cubic Spline・PCHIP・Akima・N次元補間' },
              slug: 'reference/interpolate',
            },
            {
              label: 'special — erf, Voigt, Gamma, Bessel, Boys, Ylm & Wigner 3j',
              translations: { ja: 'special — erf・Voigt・Gamma・Bessel・Boys・球面調和・Wigner 3j' },
              slug: 'reference/special',
            },
            {
              label: 'integrate — Quad, Gauss-Laguerre/Hermite, Clenshaw-Curtis & Lebedev',
              translations: { ja: 'integrate — 適応積分・Gauss-Laguerre/Hermite・Lebedev 球面求積' },
              slug: 'reference/integrate',
            },
            {
              label: 'roots — Brentq, Newton, Poly Roots & Anderson/Broyden Mixing',
              translations: { ja: 'roots — 求根・多項式根・Anderson/Broyden/Kerker ミキシング' },
              slug: 'reference/roots',
            },
            {
              label: 'spatial — Periodic KD-Tree, Hull/Delaunay, pdist/cdist & Kernels',
              translations: { ja: 'spatial — 周期 KD-Tree・Delaunay・距離/カーネル行列' },
              slug: 'reference/spatial',
            },
            {
              label: 'stats — Distributions, ML (NMF/ICA/KRR/Logistic), PCA & Tests',
              translations: { ja: 'stats — 確率分布・機械学習（NMF/ICA/KRR/Logistic）・PCA・検定' },
              slug: 'reference/stats',
            },
            {
              label: 'random — Xoshiro256**, Multivariate Normal/Dirichlet/Wishart & Sobol',
              translations: { ja: 'random — シード乱数・多変量正規/Dirichlet/Wishart・LHS・Sobol' },
              slug: 'reference/random',
            },
            {
              label: 'graph — Shortest Paths, SCC, MST & Linear Sum Assignment',
              translations: { ja: 'graph — 最短路・SCC・MST・線形割当（ハンガリアン法）' },
              slug: 'reference/graph',
            },
          ],
        },
        {
          label: 'Layer 3 — Advanced Scientific Computing',
          translations: { ja: 'Layer 3 — 高度な科学技術計算' },
          items: [
            {
              label: 'fit — Unified lmfit-Style Fitting, Bootstrap, MCMC & HMC/NUTS',
              translations: { ja: 'fit — 統一フィッティング（Bootstrap / MCMC / HMC・NUTS）' },
              slug: 'reference/fit',
            },
            {
              label: 'autodiff — Forward Dual, Reverse Tape, Sparse Jacobian & Tensor AD',
              translations: { ja: 'autodiff — Forward / Reverse 自動微分・疎 Jacobian・Tensor AD' },
              slug: 'reference/autodiff',
            },
            {
              label: 'uncertainty — Error Propagation, MC & Sobol Sensitivity',
              translations: { ja: 'uncertainty — 誤差伝播・Monte Carlo・Sobol 感度解析' },
              slug: 'reference/uncertainty',
            },
            {
              label: 'bayes — Gaussian Process, BayesOpt, TPE & Multi-Objective BO',
              translations: { ja: 'bayes — ガウス過程・ベイズ最適化・TPE・多目的 BO' },
              slug: 'reference/bayes',
            },
            {
              label: 'control — PID, Kalman/EKF/UKF/RTS, State-Space & LQR/DLQR/LQE',
              translations: { ja: 'control — PID・Kalman/EKF/UKF/RTS・状態空間・LQR/DLQR/LQE' },
              slug: 'reference/control',
            },
            {
              label: 'ode — RK4, RK45 (+Events), DOP853, Radau, BDF, BVP & DAE',
              translations: { ja: 'ode — RK4・RK45・DOP853・Radau・BDF・BVP・DAE' },
              slug: 'reference/ode',
            },
            {
              label: 'mesh — Structured Grids & Unstructured TriMesh2D / TetMesh3D',
              translations: { ja: 'mesh — 構造格子・2D/3D 非構造メッシュ' },
              slug: 'reference/mesh',
            },
            {
              label: 'pde — FDM, FVM, 2D/3D FEM, Phase-Field & Elasticity',
              translations: { ja: 'pde — FDM・FVM・2D/3D FEM・フェーズフィールド・弾性体' },
              slug: 'reference/pde',
            },
          ],
        },
        {
          label: 'Layer 4 — Tensors, WebGPU Compute & Scientific I/O',
          translations: { ja: 'Layer 4 — 汎用テンソル・WebGPU コンピュート・科学技術 I/O' },
          items: [
            {
              label: 'tensor — NDArray, Broadcasting, Einsum, Activations & Conv1d/2d',
              translations: { ja: 'tensor — NDArray・ブロードキャスト・Einsum・活性化・Conv1d/2d' },
              slug: 'reference/tensor',
            },
            {
              label: 'gpu — WebGPU Compute (42 WGSL Shaders, 3D PDE, Double-Float & Training)',
              translations: { ja: 'gpu — WebGPU コンピュート（42 WGSL・3D PDE・擬似倍精度・学習）' },
              slug: 'reference/gpu',
            },
            {
              label: 'io — Pure MoonBit .npy, .npz, .safetensors & Scientific CSV/TSV',
              translations: { ja: 'io — 純 MoonBit .npy / .npz / .safetensors & 科学技術 CSV/TSV' },
              slug: 'reference/io',
            },
          ],
        },
      ],
    }),
  ],
});
