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
        'Pure MoonBit scientific computing foundation (29 packages): mathematical data types, real/complex linear algebra, sparse solvers & eigsh/svds, optimization (CMA-ES/NSGA-II), FFT/DCT/DST/CZT, signal processing, ND interpolation, quadrature, polynomials & roots, spatial geometry, statistics & clustering, sparse autodiff, multi-objective Bayesian optimization, ODE/Radau/BVP/DAE, PDE/phase-field/elasticity FEM, graph algorithms, N-D tensors, and NumPy .npy / CSV I/O.',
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
              label: 'linalg — LU, Cholesky, QR, SVD, Eigen & Banded',
              translations: { ja: 'linalg — LU・Cholesky・QR・SVD・固有値・帯行列' },
              slug: 'reference/linalg',
            },
            {
              label: 'blas — Optional OpenBLAS / LAPACK & LLVM/Native Acceleration',
              translations: { ja: 'blas — オプション OpenBLAS / LAPACK & ネイティブ最適化' },
              slug: 'reference/blas',
            },
            {
              label: 'sparse — COO/CSR/CSC & CG/BiCGSTAB/GMRES',
              translations: { ja: 'sparse — 疎行列（CSR/CSC/COO）・Krylov ソルバ' },
              slug: 'reference/sparse',
            },
            {
              label: 'optimize — LM, TRF, BFGS, L-BFGS-B, LP, QP & SQP',
              translations: { ja: 'optimize — LM・TRF・BFGS・L-BFGS-B・LP・QP・SQP' },
              slug: 'reference/optimize',
            },
            {
              label: 'fft — Arbitrary-Length 1D/2D/3D FFT & RFFT',
              translations: { ja: 'fft — 任意長 1D/2D/3D FFT・RFFT・窓関数' },
              slug: 'reference/fft',
            },
            {
              label: 'signal — Smoothing, Baselines, Peaks, Filters & Wavelets',
              translations: { ja: 'signal — 平滑化・ベースライン・ピーク・フィルタ・ウェーブレット' },
              slug: 'reference/signal',
            },
            {
              label: 'interpolate — Linear, Cubic Spline, PCHIP & Bilinear',
              translations: { ja: 'interpolate — 線形・Cubic Spline・PCHIP・2D 補間' },
              slug: 'reference/interpolate',
            },
            {
              label: 'special — erf, Faddeeva/Voigt, Gamma, Beta & Bessel',
              translations: { ja: 'special — erf・Faddeeva/Voigt・Gamma・Beta・Bessel' },
              slug: 'reference/special',
            },
            {
              label: 'integrate — Simpson, Gauss-Legendre & Adaptive Quad',
              translations: { ja: 'integrate — Simpson・Gauss-Legendre・適応型 Gauss-Kronrod' },
              slug: 'reference/integrate',
            },
            {
              label: 'roots — Bisect, Brentq, Newton, Broyden',
              translations: { ja: 'roots — 二分法・Brent・Newton・多変数求根' },
              slug: 'reference/roots',
            },
            {
              label: 'spatial — Periodic KD-Tree, Convex Hull, Delaunay & Voronoi',
              translations: { ja: 'spatial — 周期 KD-Tree・凸包・Delaunay・Voronoi' },
              slug: 'reference/spatial',
            },
            {
              label: 'stats — Distributions, Regression, PCA & Tests',
              translations: { ja: 'stats — 確率分布・回帰・PCA・仮説検定' },
              slug: 'reference/stats',
            },
            {
              label: 'random — Xoshiro256**, Distributions, LHS & Sobol',
              translations: { ja: 'random — シード乱数・各種分布・LHS・Sobol 列' },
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
              label: 'fit — Unified lmfit-Style Fitting, Bootstrap & MCMC',
              translations: { ja: 'fit — 統一フィッティング（Bootstrap / MCMC 対応）' },
              slug: 'reference/fit',
            },
            {
              label: 'autodiff — Forward Dual & Reverse Wengert Tape',
              translations: { ja: 'autodiff — Forward / Reverse 自動微分・Hessian' },
              slug: 'reference/autodiff',
            },
            {
              label: 'uncertainty — Error Propagation, MC & Sobol Sensitivity',
              translations: { ja: 'uncertainty — 誤差伝播・Monte Carlo・Sobol 感度解析' },
              slug: 'reference/uncertainty',
            },
            {
              label: 'bayes — Gaussian Process, BayesOpt, TPE & MCMC',
              translations: { ja: 'bayes — ガウス過程・ベイズ最適化・TPE・MCMC' },
              slug: 'reference/bayes',
            },
            {
              label: 'ode — RK4, RK45 (+Events), DOP853 & Stiff BDF',
              translations: { ja: 'ode — RK4・RK45（イベント検出）・DOP853・陰的 BDF' },
              slug: 'reference/ode',
            },
            {
              label: 'mesh — Structured Grids & Unstructured TriMesh2D',
              translations: { ja: 'mesh — 構造格子・非構造三角形メッシュ' },
              slug: 'reference/mesh',
            },
            {
              label: 'pde — FDM, FVM & 2D P1 Triangular FEM',
              translations: { ja: 'pde — FDM・FVM・2D 三角形 P1 FEM ソルバ' },
              slug: 'reference/pde',
            },
          ],
        },
        {
          label: 'Phase 6 — General Tensors & Scientific I/O',
          translations: { ja: 'Phase 6 — 汎用テンソル計算・数値データ I/O' },
          items: [
            {
              label: 'tensor — NDArray, Broadcasting, Matmul & Tensordot',
              translations: { ja: 'tensor — NDArray・ブロードキャスト・テンソル縮約' },
              slug: 'reference/tensor',
            },
            {
              label: 'io — Pure MoonBit NumPy .npy & Scientific CSV/TSV',
              translations: { ja: 'io — 純 MoonBit NumPy .npy & 科学技術 CSV/TSV' },
              slug: 'reference/io',
            },
          ],
        },
      ],
    }),
  ],
});
