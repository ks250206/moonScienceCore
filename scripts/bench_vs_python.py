#!/usr/bin/env python3
"""Cross-language benchmark comparing moonScienceCore (native & wasm-gc --release)
against Python (NumPy / SciPy) across 10 core scientific computing kernels.
"""

from __future__ import annotations

import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import fft as sp_fft
from scipy import integrate, linalg, ndimage, optimize, sparse, spatial, special
from scipy.linalg import solve_banded
from scipy.sparse.linalg import cg as sp_cg


def to_us(val: float, unit: str) -> float:
    if unit == "ns":
        return val / 1000.0
    if unit == "µs" or unit == "us":
        return val
    if unit == "ms":
        return val * 1000.0
    if unit == "s":
        return val * 1_000_000.0
    raise ValueError(f"Unknown unit: {unit}")


def run_moon_bench(repo_root: Path, target: str) -> dict[str, float]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.moon/bin:/usr/bin:/bin:" + env.get("PATH", "")
    if target == "native":
        env["AR"] = "/usr/bin/ar"
        env["CC"] = "/usr/bin/cc"
    cmd = ["moon", "bench", ".", "--target", target, "--release"]
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    out = proc.stdout + "\n" + proc.stderr
    results: dict[str, float] = {}
    cur_name: str | None = None
    name_re = re.compile(r'bench bench_test\.mbt:\d+ \("bench: ([^"]+)"\)')
    time_re = re.compile(r"^\s*([0-9.]+)\s*(ns|µs|us|ms|s)\s*±")
    for line in out.splitlines():
        m = name_re.search(line)
        if m:
            cur_name = m.group(1)
            continue
        if cur_name is not None:
            tm = time_re.search(line)
            if tm:
                results[cur_name] = to_us(float(tm.group(1)), tm.group(2))
                cur_name = None
    return results


def time_fn(fn, min_total_s: float = 0.25, max_runs: int = 5000) -> float:
    # Warmup
    for _ in range(5):
        fn()
    # Calibrate batch size
    t0 = time.perf_counter()
    fn()
    dt = max(1e-7, time.perf_counter() - t0)
    batch = max(1, min(max_runs, int(0.05 / dt)))
    samples = []
    start_all = time.perf_counter()
    while len(samples) < 7 or (time.perf_counter() - start_all < min_total_s and len(samples) < 30):
        t1 = time.perf_counter()
        for _ in range(batch):
            fn()
        t2 = time.perf_counter()
        samples.append((t2 - t1) / batch * 1e6)
    return statistics.median(samples)


def bench_python() -> dict[str, float]:
    res: dict[str, float] = {}

    # 1. mat_mul 128x128
    idx = np.arange(128)
    a128 = ((idx[:, None] * 7 + idx[None, :] * 13) % 29) * 0.1
    b128 = ((idx[:, None] * 11 + idx[None, :] * 5) % 31) * 0.1
    res["1. mat_mul 128x128"] = time_fn(lambda: a128 @ b128)

    # 2. linalg::solve 64x64
    i64 = np.arange(64)
    a64 = np.where(i64[:, None] == i64[None, :], 10.0, 1.0 / (np.abs(i64[:, None] - i64[None, :]) + 1.0))
    rhs64 = (i64 + 1.0) * 0.1
    res["2. linalg::solve 64x64"] = time_fn(lambda: linalg.solve(a64, rhs64))

    # 3. linalg::svd 32x32
    i32 = np.arange(32)
    m32 = 1.0 / (i32[:, None] + i32[None, :] + 1.0) + np.eye(32)
    res["3. linalg::svd 32x32"] = time_fn(lambda: linalg.svd(m32, full_matrices=False))

    # 4. fft 1024-pt complex
    x_fft = (np.arange(1024) % 17).astype(np.float64) - 0.5j
    res["4. fft 1024-pt complex"] = time_fn(lambda: sp_fft.fft(x_fft))

    # 5. special::voigt_profile 1000-pt
    xs_v = np.linspace(-10.0, 10.0, 1000)
    res["5. special::voigt_profile 1000-pt"] = time_fn(lambda: special.voigt_profile(xs_v, 0.5, 0.3))

    # 6. signal::baseline_als 2000-pt (15 iters via SciPy banded pentadiagonal solver)
    n_als = 2000
    t_als = np.arange(n_als) * 0.05
    y_als = 10.0 + 0.05 * t_als + 50.0 / (3.0 * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((t_als - 50.0) / 3.0) ** 2)
    lam = 1.0e5
    p_als = 0.005
    d0_base = np.full(n_als, 6.0 * lam)
    d0_base[0] = d0_base[-1] = 1.0 * lam
    d0_base[1] = d0_base[-2] = 5.0 * lam
    d1_base = np.full(n_als - 1, -4.0 * lam)
    d1_base[0] = d1_base[-1] = -2.0 * lam
    d2_base = np.full(n_als - 2, 1.0 * lam)

    def als_scipy():
        w = np.ones(n_als)
        ab = np.zeros((5, n_als))
        ab[0, 2:] = d2_base
        ab[1, 1:] = d1_base
        ab[3, :-1] = d1_base
        ab[4, :-2] = d2_base
        z = y_als
        for _ in range(15):
            ab[2, :] = d0_base + w
            z = solve_banded((2, 2), ab, w * y_als, overwrite_ab=False, overwrite_b=True, check_finite=False)
            w = np.where(y_als > z, p_als, 1.0 - p_als)
        return z

    res["6. signal::baseline_als 2000-pt"] = time_fn(als_scipy)

    # 7. signal::gaussian_filter2d 128x128
    r128 = np.arange(128)
    img128 = ((r128[:, None] * 13 + r128[None, :] * 7) % 100) * 0.01
    res["7. signal::gaussian_filter2d 128x128"] = time_fn(lambda: ndimage.gaussian_filter(img128, sigma=2.0, mode="reflect"))

    # 8. sparse::mat_vec 10000-DOF Laplacian
    nx = 100
    n_sp = nx * nx
    rows, cols, vals = [], [], []
    for iy in range(nx):
        for ix in range(nx):
            i = iy * nx + ix
            rows.append(i); cols.append(i); vals.append(4.0)
            if ix > 0: rows.append(i); cols.append(i - 1); vals.append(-1.0)
            if ix + 1 < nx: rows.append(i); cols.append(i + 1); vals.append(-1.0)
            if iy > 0: rows.append(i); cols.append(i - nx); vals.append(-1.0)
            if iy + 1 < nx: rows.append(i); cols.append(i + nx); vals.append(-1.0)
    csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n_sp, n_sp))
    x_sp = (np.arange(n_sp) % 13) * 0.1
    res["8. sparse::mat_vec 10000-DOF Laplacian"] = time_fn(lambda: csr.dot(x_sp))

    # 9. ode::rk45 harmonic oscillator [0, 50]
    def osc(_t, y):
        return [y[1], -y[0]]
    res["9. ode::rk45 harmonic oscillator [0, 50]"] = time_fn(
        lambda: integrate.solve_ivp(osc, (0.0, 50.0), [1.0, 0.0], method="RK45", rtol=1e-7, atol=1e-10)
    )

    # 10. fit::fit 2-Gaussian + Linear 200-pt
    xf = np.linspace(0.0, 20.0, 200)
    inv_s2pi = 1.0 / np.sqrt(2.0 * np.pi)
    yf = (
        40.0 * inv_s2pi / 1.1 * np.exp(-0.5 * ((xf - 7.0) / 1.1) ** 2)
        + 25.0 * inv_s2pi / 0.9 * np.exp(-0.5 * ((xf - 12.5) / 0.9) ** 2)
        + 0.15 * xf
        + 1.2
    )
    p0 = np.array([32.0, 6.6, 1.4, 18.0, 12.1, 1.2, 0.0, 1.0])
    lb = np.array([0.0, -np.inf, 0.1, 0.0, -np.inf, 0.1, -np.inf, -np.inf])
    ub = np.full(8, np.inf)

    def resid(p):
        g1 = p[0] * inv_s2pi / p[2] * np.exp(-0.5 * ((xf - p[1]) / p[2]) ** 2)
        g2 = p[3] * inv_s2pi / p[5] * np.exp(-0.5 * ((xf - p[4]) / p[5]) ** 2)
        return g1 + g2 + p[6] * xf + p[7] - yf

    res["10. fit::fit 2-Gaussian + Linear 200-pt"] = time_fn(
        lambda: optimize.least_squares(resid, p0, bounds=(lb, ub), method="trf")
    )

    # 11. linalg::eigh 48x48 symmetric
    i48 = np.arange(48)
    s48 = np.where(
        i48[:, None] == i48[None, :],
        5.0 + i48[:, None] * 0.1,
        1.0 / (np.abs(i48[:, None] - i48[None, :]) + 1.0),
    )
    res["11. linalg::eigh 48x48 symmetric"] = time_fn(lambda: linalg.eigh(s48))

    # 12. fft::rfft 1024-pt real
    x_rfft = ((np.arange(1024) * 7) % 19).astype(np.float64) * 0.1 - 0.5
    res["12. fft::rfft 1024-pt real"] = time_fn(lambda: sp_fft.rfft(x_rfft))

    # 13. signal::median_filter2d 128x128 3x3
    res["13. signal::median_filter2d 128x128 3x3"] = time_fn(
        lambda: ndimage.median_filter(img128, size=3, mode="reflect")
    )

    # 14. spatial::delaunay_2d 200-pt
    rng_py = np.random.default_rng(42)
    pts200 = rng_py.random((200, 2))
    res["14. spatial::delaunay_2d 200-pt"] = time_fn(lambda: spatial.Delaunay(pts200))

    # 15. spatial::kdtree build 5000-pt 3D
    pts5k = rng_py.random((5000, 3))
    res["15. spatial::kdtree build 5000-pt 3D"] = time_fn(lambda: spatial.cKDTree(pts5k))

    # 16. sparse::cg_ic0 2500-DOF Poisson (vs scipy.sparse.linalg.cg)
    nx50 = 50
    n2500 = nx50 * nx50
    r50, c50, v50 = [], [], []
    for iy in range(nx50):
        for ix in range(nx50):
            i = iy * nx50 + ix
            r50.append(i); c50.append(i); v50.append(4.0)
            if ix > 0: r50.append(i); c50.append(i - 1); v50.append(-1.0)
            if ix + 1 < nx50: r50.append(i); c50.append(i + 1); v50.append(-1.0)
            if iy > 0: r50.append(i); c50.append(i - nx50); v50.append(-1.0)
            if iy + 1 < nx50: r50.append(i); c50.append(i + nx50); v50.append(-1.0)
    csr2500 = sparse.csr_matrix((v50, (r50, c50)), shape=(n2500, n2500))
    rhs2500 = np.ones(n2500)
    res["16. sparse::cg_ic0 2500-DOF Poisson"] = time_fn(
        lambda: sp_cg(csr2500, rhs2500, rtol=1e-8, maxiter=500)
    )

    return res


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    print("Running MoonBit native (--release)...")
    mb_native = run_moon_bench(repo_root, "native")
    print("Running MoonBit wasm-gc (--release)...")
    mb_wasm = run_moon_bench(repo_root, "wasm-gc")
    print("Running Python (NumPy / SciPy)...")
    py = bench_python()

    print("\n" + "=" * 102)
    print(f"{'Kernel':42s} | {'Native (µs)':>11s} | {'WasmGC (µs)':>11s} | {'Py/SciPy (µs)':>13s} | {'Native vs Py':>13s}")
    print("-" * 102)
    for k in py:
        tn = mb_native.get(k, float("nan"))
        tw = mb_wasm.get(k, float("nan"))
        tp = py[k]
        ratio = tp / tn if tn > 0 else float("nan")
        label = f"{ratio:6.2f}x faster" if ratio >= 1.0 else f"{1.0/ratio:6.2f}x slower"
        print(f"{k:42s} | {tn:11.2f} | {tw:11.2f} | {tp:13.2f} | {label:>13s}")
    print("=" * 102)


if __name__ == "__main__":
    main()
