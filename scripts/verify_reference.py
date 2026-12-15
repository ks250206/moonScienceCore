#!/usr/bin/env python3
"""Automated SciPy / NumPy / mpmath cross-verification for moonScienceCore.

Runs `moon run examples/refcheck --target wasm-gc`, parses the JSON numerical output,
and compares every result directly against live SciPy, NumPy, and 50-digit mpmath.
Exits with non-zero status if any numerical check exceeds its tolerance.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import fft as sp_fft, integrate, interpolate, linalg, ndimage, optimize, signal, spatial, special, stats

mp.mp.dps = 50


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check_scalar(
        self, name: str, got: float, expected: float, rtol: float = 1e-10, atol: float = 1e-12
    ) -> None:
        err = abs(got - expected)
        tol = atol + rtol * abs(expected)
        if math.isfinite(got) and err <= tol:
            self.passed += 1
            print(f"  [PASS] {name:32s} err={err:.3e} (tol={tol:.1e})")
        else:
            self.failed += 1
            msg = f"  [FAIL] {name:32s} got={got:.15g} expected={expected:.15g} err={err:.3e} > tol={tol:.1e}"
            print(msg)
            self.failures.append(msg)

    def check_array(
        self, name: str, got, expected, rtol: float = 1e-10, atol: float = 1e-12
    ) -> None:
        ga = np.asarray(got, dtype=np.complex128 if np.iscomplexobj(expected) else np.float64)
        ea = np.asarray(expected, dtype=ga.dtype)
        if ga.shape != ea.shape:
            self.failed += 1
            msg = f"  [FAIL] {name:32s} shape {ga.shape} != {ea.shape}"
            print(msg)
            self.failures.append(msg)
            return
        diffs = np.abs(ga - ea)
        tols = atol + rtol * np.abs(ea)
        max_err = float(np.max(diffs)) if diffs.size else 0.0
        ok = bool(np.all(np.isfinite(ga)) and np.all(diffs <= tols))
        if ok:
            self.passed += 1
            print(f"  [PASS] {name:32s} max_err={max_err:.3e} (rtol={rtol:.1e}, atol={atol:.1e})")
        else:
            self.failed += 1
            msg = f"  [FAIL] {name:32s} max_err={max_err:.3e} (rtol={rtol:.1e}, atol={atol:.1e})"
            print(msg)
            self.failures.append(msg)


def run_moon_refcheck(repo_root: Path, target: str) -> dict:
    cmd = ["moon", "run", "examples/refcheck", "--target", target]
    proc = subprocess.run(
        cmd, cwd=repo_root, capture_output=True, text=True, check=True
    )
    stdout = proc.stdout
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < 0:
        raise RuntimeError(f"No JSON object found in moon output:\n{stdout}\n{proc.stderr}")
    return json.loads(stdout[start : end + 1])


def verify_all(data: dict) -> Verifier:
    v = Verifier()

    print("\n=== 1. special (vs mpmath 50-dps & scipy.special) ===")
    sp = data["special"]
    v.check_scalar("erf(1.5)", sp["erf_1p5"], float(mp.erf(mp.mpf("1.5"))), rtol=1e-14)
    v.check_scalar("erfc(2.2)", sp["erfc_2p2"], float(mp.erfc(mp.mpf("2.2"))), rtol=1e-13)
    v.check_scalar("erfcx(5.0)", sp["erfcx_5p0"], float(special.erfcx(5.0)), rtol=1e-13)
    v.check_scalar("erfinv(0.75)", sp["erfinv_0p75"], float(special.erfinv(0.75)), rtol=1e-13)
    v.check_array(
        "wofz(1.2+0.7i)",
        complex(*sp["wofz_1"]),
        complex(special.wofz(1.2 + 0.7j)),
        rtol=1e-12,
    )
    v.check_array(
        "wofz(-0.5+2.3i)",
        complex(*sp["wofz_2"]),
        complex(special.wofz(-0.5 + 2.3j)),
        rtol=1e-12,
    )
    v.check_scalar(
        "voigt_profile(0.8,0.6,0.35)",
        sp["voigt_0p8"],
        float(special.voigt_profile(0.8, 0.6, 0.35)),
        rtol=1e-12,
    )
    v.check_scalar("gamma(4.5)", sp["gamma_4p5"], float(mp.gamma(mp.mpf("4.5"))), rtol=1e-13)
    v.check_scalar("lgamma(12.3)", sp["lgamma_12p3"], float(mp.loggamma(mp.mpf("12.3"))), rtol=1e-13)
    v.check_scalar("digamma(3.7)", sp["digamma_3p7"], float(mp.psi(0, mp.mpf("3.7"))), rtol=1e-13)
    v.check_scalar("beta(2.5, 3.5)", sp["beta_2p5_3p5"], float(mp.beta(mp.mpf("2.5"), mp.mpf("3.5"))), rtol=1e-13)
    v.check_scalar(
        "gammainc(3.5, 4.2)",
        sp["gammainc_3p5_4p2"],
        float(special.gammainc(3.5, 4.2)),
        rtol=1e-12,
    )
    v.check_scalar(
        "gammaincc(3.5, 4.2)",
        sp["gammaincc_3p5_4p2"],
        float(special.gammaincc(3.5, 4.2)),
        rtol=1e-12,
    )
    v.check_scalar(
        "betainc(2.5, 3.5, 0.4)",
        sp["betainc_2p5_3p5_0p4"],
        float(special.betainc(2.5, 3.5, 0.4)),
        rtol=1e-12,
    )
    v.check_scalar("bessel_j0(2.5)", sp["bessel_j0_2p5"], float(mp.besselj(0, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("bessel_j1(2.5)", sp["bessel_j1_2p5"], float(mp.besselj(1, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("bessel_jn(3, 4.5)", sp["bessel_jn_3_4p5"], float(mp.besselj(3, mp.mpf("4.5"))), rtol=1e-10)
    v.check_scalar("bessel_y0(2.5)", sp["bessel_y0_2p5"], float(mp.bessely(0, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("bessel_y1(2.5)", sp["bessel_y1_2p5"], float(mp.bessely(1, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("bessel_yn(2, 3.0)", sp["bessel_yn_2_3p0"], float(mp.bessely(2, mp.mpf("3.0"))), rtol=1e-12)
    v.check_scalar("bessel_i0(1.8)", sp["bessel_i0_1p8"], float(mp.besseli(0, mp.mpf("1.8"))), rtol=1e-12)
    v.check_scalar("bessel_i1(1.8)", sp["bessel_i1_1p8"], float(mp.besseli(1, mp.mpf("1.8"))), rtol=1e-12)
    v.check_scalar("bessel_k0(1.5)", sp["bessel_k0_1p5"], float(mp.besselk(0, mp.mpf("1.5"))), rtol=1e-12)
    v.check_scalar("bessel_k1(1.5)", sp["bessel_k1_1p5"], float(mp.besselk(1, mp.mpf("1.5"))), rtol=1e-12)
    v.check_scalar("bessel_in(3, 2.5)", sp["bessel_in_3_2p5"], float(mp.besseli(3, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("bessel_kn(3, 2.5)", sp["bessel_kn_3_2p5"], float(mp.besselk(3, mp.mpf("2.5"))), rtol=1e-12)
    v.check_scalar("legendre_p(5, 0.4)", sp["legendre_5_0p4"], float(special.eval_legendre(5, 0.4)), rtol=1e-13)
    v.check_scalar("chebyshev_t(6, 0.35)", sp["chebyshev_6_0p35"], float(special.eval_chebyt(6, 0.35)), rtol=1e-13)
    v.check_scalar("hermite_h(5, 1.2)", sp["hermite_5_1p2"], float(special.eval_hermite(5, 1.2)), rtol=1e-13)
    v.check_scalar("spherical_jn(3, 2.5)", sp["spherical_jn_3_2p5"], float(special.spherical_jn(3, 2.5)), rtol=1e-12)
    v.check_scalar("spherical_jn(5, pi)", sp["spherical_jn_5_pi"], float(special.spherical_jn(5, math.pi)), rtol=1e-12)
    v.check_scalar("bessel_k0(300)", sp["bessel_k0_300"], float(mp.besselk(0, mp.mpf("300"))), rtol=1e-11, atol=0.0)
    v.check_scalar("bessel_in(2, 100)", sp["bessel_in_2_100"], float(mp.besseli(2, mp.mpf("100"))), rtol=1e-12)
    v.check_scalar("spherical_yn(2, 1.5)", sp["spherical_yn_2_1p5"], float(special.spherical_yn(2, 1.5)), rtol=1e-12)
    y21_ref = special.sph_harm_y(2, 1, 0.7, 1.2) if hasattr(special, "sph_harm_y") else special.sph_harm(1, 2, 1.2, 0.7)
    v.check_array("spherical_harmonic(2,1)", complex(*sp["sph_harm_2_1"]), complex(y21_ref), rtol=1e-12)
    y200_ref = special.sph_harm_y(200, 150, 1.1, 0.4) if hasattr(special, "sph_harm_y") else special.sph_harm(150, 200, 0.4, 1.1)
    v.check_array("spherical_harmonic(200,150)", complex(*sp["sph_harm_200_150"]), complex(y200_ref), rtol=1e-11, atol=1e-12)
    d3_ref = float((3.0 / (5.0 ** 3)) * mp.quad(lambda t: t ** 3 / mp.expm1(t), [0, 5.0]))
    v.check_scalar("debye(3, 5.0)", sp["debye_3_5p0"], d3_ref, rtol=1e-12)
    fd_ref = float((-mp.polylog(1.5, -mp.exp(10.0))).real)
    v.check_scalar("fermi_dirac(0.5, 10.0)", sp["fermi_dirac_0p5_10p0"], fd_ref, rtol=1e-11)
    v.check_scalar("fermi_dirac(0.5, -700)", sp["fermi_dirac_0p5_m700"], math.exp(-700.0), rtol=1e-12, atol=0.0)
    v.check_scalar("lambert_w0(1.0)", sp["lambert_w0_1p0"], float(special.lambertw(1.0, 0).real), rtol=1e-13)
    v.check_scalar("lambert_w0(1.01)", sp["lambert_w0_1p01"], float(special.lambertw(1.01, 0).real), rtol=1e-13)
    v.check_scalar("lambert_w0(10.0)", sp["lambert_w0_10p0"], float(special.lambertw(10.0, 0).real), rtol=1e-13)
    v.check_scalar("lambert_wm1(-0.2)", sp["lambert_wm1_m0p2"], float(special.lambertw(-0.2, -1).real), rtol=1e-13)

    print("\n=== 2. linalg (vs scipy.linalg & numpy.linalg) ===")
    la = data["linalg"]
    a_lin = np.array([[3.0, -1.0, 2.0], [1.0, 4.0, -2.0], [2.0, 1.0, 5.0]])
    b_lin = np.array([7.0, -3.0, 12.0])
    sym_a = np.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.0], [0.5, 1.0, 6.0]])
    sym_b = np.array([[2.0, 0.3, 0.0], [0.3, 3.0, 0.2], [0.0, 0.2, 2.5]])
    ns_mat = np.array([
        [3.0, -2.0, 0.4, 0.2],
        [2.0, 3.0, -0.3, 0.5],
        [0.0, 0.1, 4.0, 1.0],
        [0.0, 0.0, 0.0, 9.0],
    ])
    v.check_scalar("det(A)", la["det"], float(linalg.det(a_lin)), rtol=1e-12)
    v.check_array("solve(A, b)", la["solve"], linalg.solve(a_lin, b_lin), rtol=1e-12)
    v.check_array("svd(A).s", la["svd_s"], linalg.svdvals(a_lin), rtol=1e-11)
    v.check_array("eigh(S)", la["eigh_vals"], linalg.eigh(sym_a, eigvals_only=True), rtol=1e-11)
    v.check_array("eigh_generalized(S, B)", la["eigh_gen_vals"], linalg.eigh(sym_a, sym_b, eigvals_only=True), rtol=1e-11)
    got_eigs = sorted([complex(z[0], z[1]) for z in la["eig_vals"]], key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    ref_eigs = sorted(linalg.eigvals(ns_mat), key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    v.check_array("eig(M) eigenvalues", got_eigs, ref_eigs, rtol=1e-10, atol=1e-11)
    v.check_scalar("eig(M) max ||Av-lv||", la["eig_max_residual"], 0.0, atol=1e-11)
    v.check_scalar("schur(M) ||ZTZ^T-M||", la["schur_recon_err"], 0.0, atol=1e-11)
    v.check_array("expm(0.25*A)", la["expm"], linalg.expm(0.25 * a_lin), rtol=1e-11, atol=1e-12)
    v.check_array("sqrtm(M)", la["sqrtm"], np.real(linalg.sqrtm(ns_mat)), rtol=1e-10, atol=1e-11)
    h_mat = np.array([
        [2.0 + 0j, 0.5 - 1.2j, -0.3 + 0.4j],
        [0.5 + 1.2j, -1.0 + 0j, 1.1 - 0.5j],
        [-0.3 - 0.4j, 1.1 + 0.5j, 3.0 + 0j],
    ])
    c_rect = np.array([
        [1.0 + 1.0j, 2.0 - 1.0j],
        [0.0 + 2.0j, 1.0 + 3.0j],
        [3.0 - 1.0j, 0.0 + 1.0j],
    ])
    v.check_array("eigh_complex(H)", la["eigh_complex_vals"], linalg.eigh(h_mat, eigvals_only=True), rtol=1e-11)
    v.check_array("svd_complex(C).s", la["svd_complex_s"], linalg.svdvals(c_rect), rtol=1e-11)

    print("\n=== 3. sparse (vs scipy.linalg.solve) ===")
    sp_res = data["sparse"]
    v.check_array("sparse_lu_solve", sp_res["lu_solve"], linalg.solve(a_lin, b_lin), rtol=1e-12)
    v.check_array("sparse_cholesky_solve", sp_res["cholesky_solve"], linalg.solve(sym_a, b_lin), rtol=1e-12)
    v.check_array("gmres_ilu", sp_res["gmres_ilu"], linalg.solve(a_lin, b_lin), rtol=1e-10)

    print("\n=== 4. fft (vs numpy.fft & scipy.signal.windows) ===")
    ft = data["fft"]
    i_arr = np.arange(17, dtype=np.float64)
    sig17 = np.sin(0.4 * i_arr) + 0.5 * np.cos(1.1 * i_arr)
    v.check_array("fft(len=17 prime)", [complex(z[0], z[1]) for z in ft["fft17"]], np.fft.fft(sig17), rtol=1e-11, atol=1e-12)
    v.check_array("rfft(len=17)", [complex(z[0], z[1]) for z in ft["rfft17"]], np.fft.rfft(sig17), rtol=1e-11, atol=1e-12)
    v.check_array("kaiser_window(9, 4.0)", ft["kaiser_9_4"], np.kaiser(9, 4.0), rtol=1e-12, atol=1e-12)
    v.check_array("dct(len=17, type=2)", ft["dct17"], sp_fft.dct(sig17, type=2), rtol=1e-11, atol=1e-12)
    v.check_array("dst(len=17, type=2)", ft["dst17"], sp_fft.dst(sig17, type=2), rtol=1e-11, atol=1e-12)
    v.check_array("hilbert(len=17)", [complex(z[0], z[1]) for z in ft["hilbert17"]], signal.hilbert(sig17), rtol=1e-11, atol=1e-12)

    print("\n=== 5. signal (vs scipy.signal & scipy.ndimage) ===")
    sg = data["signal"]
    t_sg = np.arange(15, dtype=np.float64) * 0.2
    sg_in = t_sg**2 + 0.3 * np.sin(3.0 * t_sg)
    # Full-array Savitzky-Golay including SciPy mode='interp' polynomial edges
    sg_ref = signal.savgol_filter(sg_in, 7, 2)
    v.check_array("savgol_filter full (interp edges)", sg["savgol"], sg_ref, rtol=1e-11, atol=1e-12)
    img2d = np.array([
        [1.0, 2.0, 0.0, 1.0],
        [0.0, 1.0, 3.0, 2.0],
        [2.0, 1.0, 0.0, 4.0],
        [1.0, 0.0, 2.0, 1.0],
    ])
    ker2d = np.array([
        [1.0, -1.0, 0.5],
        [0.5, 2.0, -0.5],
        [-1.0, 0.0, 1.0],
    ])
    v.check_array("convolve2d(mode=Same)", sg["convolve2d_same"], signal.convolve2d(img2d, ker2d, mode="same"), rtol=1e-12)
    v.check_array("gaussian_filter2d(sigma=1)", sg["gaussian_filter2d"], ndimage.gaussian_filter(img2d, sigma=1.0, mode="reflect"), rtol=1e-11, atol=1e-12)
    v.check_array("median_filter2d(3x3)", sg["median_filter2d"], ndimage.median_filter(img2d, size=3, mode="reflect"), rtol=1e-12)

    print("\n=== 6. interpolate (vs scipy.interpolate) ===")
    ip = data["interpolate"]
    xs_i = np.array([0.0, 0.8, 1.7, 2.9, 4.0, 5.2])
    ys_i = np.sin(xs_i) + 0.1 * xs_i**2
    eval_pts = np.array([0.4, 1.25, 2.3, 3.6, 4.7])
    cs_ref = interpolate.CubicSpline(xs_i, ys_i, bc_type="not-a-knot")
    pchip_ref = interpolate.PchipInterpolator(xs_i, ys_i)
    v.check_array("CubicSpline eval", ip["cubic_eval"], cs_ref(eval_pts), rtol=1e-11)
    v.check_scalar("CubicSpline deriv(2.3)", ip["cubic_deriv"], float(cs_ref(2.3, 1)), rtol=1e-11)
    v.check_scalar("CubicSpline integrate", ip["cubic_integrate"], float(cs_ref.integrate(0.4, 4.7)), rtol=1e-11)
    v.check_array("PchipInterpolator eval", ip["pchip_eval"], pchip_ref(eval_pts), rtol=1e-11)
    akima_ref = interpolate.Akima1DInterpolator(xs_i, ys_i)
    v.check_array("Akima1DInterpolator eval", ip["akima_eval"], akima_ref(eval_pts), rtol=1e-11)

    print("\n=== 7. integrate (vs scipy.integrate) ===")
    ig = data["integrate"]
    v.check_scalar("quad exp(-x^2)", ig["quad_gauss"], integrate.quad(lambda x: math.exp(-x * x), 0.0, 2.0)[0], rtol=1e-11)
    v.check_scalar("quad sqrt(x)", ig["quad_sqrt"], integrate.quad(math.sqrt, 0.0, 1.0)[0], rtol=1e-9)
    v.check_scalar("dblquad sin(x+y)", ig["dblquad_sin"], integrate.dblquad(lambda y, x: math.sin(x + y), 0.0, 1.0, 0.0, 1.5)[0], rtol=1e-10)

    print("\n=== 8. stats (vs scipy.stats) ===")
    st = data["stats"]
    sx = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    sy = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2])
    lr_ref = stats.linregress(sx, sy)
    tt_ref = stats.ttest_ind([1.2, 1.5, 1.1, 1.4, 1.3], [2.1, 2.4, 2.0, 2.3, 2.2], equal_var=False)
    v.check_scalar("normal_cdf(1.2)", st["normal_cdf_1p2"], float(stats.norm.cdf(1.2)), rtol=1e-12)
    v.check_scalar("normal_ppf(0.975)", st["normal_ppf_0p975"], float(stats.norm.ppf(0.975)), rtol=1e-12)
    v.check_scalar("student_t_cdf(1.5, 10)", st["student_t_cdf_1p5_10"], float(stats.t.cdf(1.5, 10)), rtol=1e-11)
    v.check_scalar("chi2_cdf(5.0, 4)", st["chi2_cdf_5p0_4"], float(stats.chi2.cdf(5.0, 4)), rtol=1e-11)
    v.check_scalar("f_cdf(2.5, 5, 10)", st["f_cdf_2p5_5_10"], float(stats.f.cdf(2.5, 5, 10)), rtol=1e-11)
    v.check_scalar("pearson_r", st["pearson_r"], float(stats.pearsonr(sx, sy).statistic), rtol=1e-12)
    v.check_scalar("spearman_r", st["spearman_r"], float(stats.spearmanr(sx, sy).statistic), rtol=1e-12)
    v.check_array("linregress", st["linregress"], [lr_ref.slope, lr_ref.intercept, lr_ref.rvalue], rtol=1e-11)
    v.check_array("ttest_ind (Welch)", st["ttest_ind"], [tt_ref.statistic, tt_ref.pvalue], rtol=1e-10)
    v.check_scalar("gamma_cdf(3, 2.5, 1.5)", st["gamma_cdf_3_2p5"], float(stats.gamma.cdf(3.0, 2.5, scale=1.5)), rtol=1e-11)
    v.check_scalar("beta_cdf(0.4, 2, 3)", st["beta_cdf_0p4_2_3"], float(stats.beta.cdf(0.4, 2.0, 3.0)), rtol=1e-11)
    v.check_scalar("weibull_cdf(2, 1.8, 2.5)", st["weibull_cdf_2_1p8"], float(stats.weibull_min.cdf(2.0, 1.8, scale=2.5)), rtol=1e-12)
    v.check_scalar("poisson_cdf(4, 3.2)", st["poisson_cdf_4_3p2"], float(stats.poisson.cdf(4, 3.2)), rtol=1e-11)
    v.check_scalar("binomial_cdf(3, 10, 0.35)", st["binomial_cdf_3_10_0p35"], float(stats.binom.cdf(3, 10, 0.35)), rtol=1e-11)

    print("\n=== 9. optimize (vs scipy.optimize) ===")
    op = data["optimize"]
    v.check_array("bfgs Rosenbrock", op["bfgs_rosen_x"], [1.0, 1.0], atol=1e-6)
    lp_ref = optimize.linprog([-3.0, -2.0], A_ub=[[2.0, 1.0], [1.0, 2.0]], b_ub=[100.0, 80.0])
    v.check_array("linprog x", op["linprog_x"], lp_ref.x, rtol=1e-10)
    v.check_scalar("linprog fun", op["linprog_fun"], float(lp_ref.fun), rtol=1e-10)

    print("\n=== 10. ode (vs scipy.integrate.solve_ivp BDF & exact) ===")
    od = data["ode"]
    def robertson(_t, y):
        return [
            -0.04 * y[0] + 1e4 * y[1] * y[2],
            0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
            3e7 * y[1] ** 2,
        ]
    rob_ref = integrate.solve_ivp(robertson, (0.0, 1.0), [1.0, 0.0, 0.0], method="BDF", rtol=1e-11, atol=1e-14)
    v.check_array("bdf_adaptive(BDF5) Robertson", od["robertson_t1"], rob_ref.y[:, -1], rtol=1e-4, atol=1e-7)
    v.check_array("radau(IIA5) Robertson", od["radau_robertson_t1"], rob_ref.y[:, -1], rtol=1e-4, atol=1e-7)
    v.check_array("dop853 oscillator", od["dop853_osc"], [math.cos(2.5), -math.sin(2.5)], rtol=1e-9, atol=1e-10)

    print("\n=== 11. v0.2 additions (poly_roots, linear_sum_assignment, real numpy.load .npy) ===")
    v02 = data["v02"]
    got_pr = sorted([complex(z[0], z[1]) for z in v02["poly_roots"]], key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    ref_pr = sorted(np.roots([1.0, -3.0, 3.0, -3.0, 2.0]), key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    v.check_array("poly_roots deg 4", got_pr, ref_pr, rtol=1e-12, atol=1e-12)
    cost_m = np.array([[4.0, 1.0, 3.0, 5.0], [2.0, 0.0, 5.0, 1.0], [3.0, 2.0, 2.0, 4.0]])
    ri, ci = optimize.linear_sum_assignment(cost_m)
    v.check_scalar("linear_sum_assignment", v02["lsa_total_cost"], float(cost_m[ri, ci].sum()), rtol=1e-14)
    npy_arr = np.load(io.BytesIO(bytes.fromhex(v02["npy_hex"])))
    expected_arr = np.array([[1.25, -2.5, 3.75], [0.0, 42.125, -1.0e-9]], dtype=np.float64)
    v.check_array("io.encode_npy -> numpy.load", npy_arr, expected_arr, rtol=0.0, atol=0.0)
    cnpy_arr = np.load(io.BytesIO(bytes.fromhex(v02["cnpy_hex"])))
    v.check_array("io.encode_npy_c16 -> numpy.load", cnpy_arr, h_mat, rtol=0.0, atol=0.0)

    print("\n=== 12. v0.3 additions (matrix eqs, rfft3, quad, quantum, SOS, distances, mv-stats, control) ===")
    v03 = data["v03"]
    v.check_array("linalg.logm(SPD)", v03["logm"], np.real(linalg.logm(sym_a)), rtol=1e-11, atol=1e-12)
    pu_ref, pp_ref = linalg.polar(a_lin, side="right")
    v.check_array("linalg.polar U", v03["polar_u"], pu_ref, rtol=1e-11, atol=1e-12)
    v.check_array("linalg.polar P", v03["polar_p"], pp_ref, rtol=1e-11, atol=1e-12)
    sylv_a = np.array([[2.0, 1.0], [0.0, 3.0]])
    sylv_b = np.array([[1.0, 0.5], [-0.5, 2.0]])
    sylv_q = np.array([[1.0, 2.0], [3.0, 4.0]])
    v.check_array("linalg.solve_sylvester", v03["sylvester"], linalg.solve_sylvester(sylv_a, sylv_b, sylv_q), rtol=1e-12)
    lyap_a = np.array([[-2.0, 1.0], [0.0, -3.0]])
    lyap_q = np.array([[2.0, 0.5], [0.5, 3.0]])
    v.check_array("linalg.solve_lyapunov", v03["lyapunov"], linalg.solve_continuous_lyapunov(lyap_a, lyap_q), rtol=1e-12)
    dlyap_a = np.array([[0.5, 0.2], [-0.1, 0.4]])
    # SciPy solves A X A^H - X = -Q (i.e., A X A^T - X + Q = 0)
    v.check_array("linalg.solve_discrete_lyapunov", v03["discrete_lyapunov"], linalg.solve_discrete_lyapunov(dlyap_a, lyap_q), rtol=1e-12)
    care_a = np.array([[0.0, 1.0], [0.0, 0.0]])
    care_b = np.array([[0.0], [1.0]])
    care_q = np.array([[2.0, 0.0], [0.0, 1.0]])
    care_r = np.array([[0.5]])
    v.check_array("linalg.solve_care", v03["care"], linalg.solve_continuous_are(care_a, care_b, care_q, care_r), rtol=1e-11)
    dare_a = np.array([[1.0, 0.1], [0.0, 1.0]])
    dare_b = np.array([[0.005], [0.1]])
    v.check_array("linalg.solve_dare", v03["dare"], linalg.solve_discrete_are(dare_a, dare_b, care_q, care_r), rtol=1e-11)

    vol3 = np.array([[[(i * 12 + j * 4 + k) * 0.25 + math.sin(i + j + k) for k in range(4)] for j in range(3)] for i in range(2)])
    r3_ref = np.fft.rfftn(vol3).reshape(-1)
    v.check_array("fft.rfft3 (2x3x4)", [complex(z[0], z[1]) for z in v03["rfft3"]], r3_ref, rtol=1e-11, atol=1e-12)
    gl_x_ref, gl_w_ref = special.roots_genlaguerre(5, 1.5)
    v.check_array("integrate.gauss_laguerre x", v03["gauss_laguerre_x"], gl_x_ref, rtol=1e-11)
    v.check_array("integrate.gauss_laguerre w", v03["gauss_laguerre_w"], gl_w_ref, rtol=1e-11)
    gh_x_ref, gh_w_ref = special.roots_hermite(5)
    v.check_array("integrate.gauss_hermite x", v03["gauss_hermite_x"], gh_x_ref, rtol=1e-11)
    v.check_array("integrate.gauss_hermite w", v03["gauss_hermite_w"], gh_w_ref, rtol=1e-11)

    # Boys F_m(T) = 0.5 * T^{-(m+1/2)} * gamma(m+1/2) * gammainc(m+1/2, T)
    boys_ref = float(0.5 * (mp.mpf("3.5") ** (-mp.mpf("2.5"))) * mp.gammainc(mp.mpf("2.5"), 0, mp.mpf("3.5")))
    v.check_scalar("special.boys_fn(2, 3.5)", v03["boys_2_3p5"], boys_ref, rtol=1e-12)
    v.check_scalar("special.assoc_laguerre_l(4,1.5,2.2)", v03["assoc_laguerre_4_1p5_2p2"], float(special.eval_genlaguerre(4, 1.5, 2.2)), rtol=1e-12)
    # Exact analytical Wigner 3j(2, 3, 4; 1, -2, 1) = -sqrt(5 / 693) * ... check via exact Racah formula in mpmath
    # (2, 3, 4; 1, -2, 1) = sqrt(1/21) * ... let's compute via mpmath exact Racah formula:
    def exact_w3j(j1, j2, j3, m1, m2, m3):
        t1, t2, t3 = j1 + j2 - j3, j1 - j2 + j3, -j1 + j2 + j3
        tri = mp.factorial(t1) * mp.factorial(t2) * mp.factorial(t3) / mp.factorial(j1 + j2 + j3 + 1)
        pref = mp.sqrt(tri * mp.factorial(j1 + m1) * mp.factorial(j1 - m1) * mp.factorial(j2 + m2) * mp.factorial(j2 - m2) * mp.factorial(j3 + m3) * mp.factorial(j3 - m3))
        kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
        kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
        s = mp.mpf(0)
        for k in range(kmin, kmax + 1):
            denom = mp.factorial(k) * mp.factorial(j1 + j2 - j3 - k) * mp.factorial(j1 - m1 - k) * mp.factorial(j2 + m2 - k) * mp.factorial(j3 - j2 + m1 + k) * mp.factorial(j3 - j1 - m2 + k)
            s += ((-1) ** k) / denom
        return float(((-1) ** (j1 - j2 - m3)) * pref * s)
    v.check_scalar("special.wigner_3j(2,3,4;1,-2,1)", v03["wigner_3j"], exact_w3j(2, 3, 4, 1, -2, 1), rtol=1e-12)
    v.check_scalar("special.wigner_3j(100,100,100;0,0,0)", v03["wigner_3j_100"], exact_w3j(100, 100, 100, 0, 0, 0), rtol=1e-12)

    sos_ref = signal.butter(4, 0.2, btype="low", fs=2.0, output="sos")
    sos_in = np.array([math.sin(0.3 * i) + 0.4 * math.cos(1.7 * i) for i in range(20)])
    v.check_array("signal.butterworth_sos + sosfilt", v03["sosfilt_butter4"], signal.sosfilt(sos_ref, sos_in), rtol=1e-11, atol=1e-12)
    sos3_ref = signal.butter(3, 0.2, btype="low", fs=2.0, output="sos")
    v.check_array("signal.sosfiltfilt (odd order 3)", v03["sosfiltfilt_butter3"], signal.sosfiltfilt(sos3_ref, sos_in), rtol=1e-11, atol=1e-12)

    pts_a = np.array([[0.0, 1.0, 2.0], [1.5, -0.5, 3.0], [-1.0, 2.0, 0.5]])
    pts_b = np.array([[1.0, 1.0, 1.0], [-2.0, 0.5, 2.5]])
    v.check_array("spatial.pdist (Euclidean)", v03["pdist_euc"], spatial.distance.squareform(spatial.distance.pdist(pts_a, metric="euclidean")), rtol=1e-12)
    v.check_array("spatial.cdist (Cosine)", v03["cdist_cos"], spatial.distance.cdist(pts_a, pts_b, metric="cosine"), rtol=1e-12)

    v.check_scalar("stats.mvnormal_logpdf", v03["mvnormal_logpdf"], float(stats.multivariate_normal.logpdf([1.0, -0.5, 0.8], mean=[0.2, 0.1, -0.3], cov=sym_a)), rtol=1e-12)
    v.check_scalar("stats.dirichlet_logpdf", v03["dirichlet_logpdf"], float(stats.dirichlet.logpdf([0.2, 0.5, 0.3], [2.0, 3.5, 1.5])), rtol=1e-12)
    v.check_scalar("stats.wishart_logpdf", v03["wishart_logpdf"], float(stats.wishart.logpdf(sym_a, df=6.0, scale=sym_b)), rtol=1e-11)

    ad_ref, bd_ref, _, _, _ = signal.cont2discrete((np.array([[0.0, 1.0], [-2.0, -3.0]]), np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]]), np.array([[0.0]])), 0.1, method="zoh")
    v.check_array("control.c2d_zoh A", v03["c2d_zoh_a"], ad_ref, rtol=1e-12)
    v.check_array("control.c2d_zoh B", v03["c2d_zoh_b"], bd_ref, rtol=1e-12)

    print("\n=== 13. v1.0 additions (eigsh sigma, rsvd, qz, lomb_scargle, nufft, BH/Holm, .npz, .safetensors) ===")
    v10 = data["v10"]
    # 1D Poisson n=40 eigenvalues are 2 - 2*cos(k*pi/41)
    p40_eigs = np.array([2.0 - 2.0 * math.cos(k * math.pi / 41.0) for k in range(1, 41)])
    p40_closest = sorted(p40_eigs, key=lambda lam: abs(lam - 1.8))[:3]
    v.check_array("sparse.eigsh(sigma=1.8)", v10["eigsh_sigma"], p40_closest, rtol=1e-10, atol=1e-11)

    fi = np.arange(24, dtype=np.float64)[:, None]
    fj = np.arange(16, dtype=np.float64)[None, :]
    rsvd_m = (
        3.0 * np.sin(0.3 * fi) * np.cos(0.4 * fj)
        + 1.5 * np.cos(0.5 * fi) * np.sin(0.2 * fj)
        + 0.4 * np.sin(0.9 * fi + 0.1) * np.cos(0.7 * fj - 0.2)
    )
    v.check_array("linalg.rsvd singular values", v10["rsvd_s"], linalg.svdvals(rsvd_m)[:3], rtol=1e-10, atol=1e-11)

    qz_a = np.array([
        [3.0, -2.0, 0.5, 1.0],
        [2.0, 3.0, -1.0, 0.2],
        [0.1, 0.4, 4.0, -0.5],
        [-0.3, 0.2, 0.8, 2.5],
    ])
    qz_b = np.array([
        [2.0, 0.3, -0.1, 0.2],
        [0.1, 1.8, 0.4, -0.2],
        [-0.2, 0.1, 2.5, 0.3],
        [0.0, -0.3, 0.2, 1.5],
    ])
    got_qz = sorted([complex(z[0], z[1]) for z in v10["qz_eigs"]], key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    ref_qz = sorted(linalg.eigvals(qz_a, qz_b), key=lambda z: (round(z.real, 6), round(z.imag, 6)))
    v.check_array("linalg.qz generalized eigvals", got_qz, ref_qz, rtol=1e-10, atol=1e-11)

    ls_t = np.array([0.0, 0.3, 0.85, 1.2, 1.9, 2.4, 3.1, 3.7, 4.5, 5.2, 6.0, 6.8])
    ls_y = 1.5 * np.sin(2.0 * ls_t + 0.4) + 0.5 * np.cos(0.7 * ls_t)
    ls_w = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    v.check_array(
        "signal.lomb_scargle",
        v10["lomb_scargle"],
        signal.lombscargle(ls_t, ls_y, ls_w, precenter=True, normalize=False),
        rtol=1e-11,
        atol=1e-12,
    )

    nu_x = np.array([-2.5, -1.3, -0.4, 0.2, 0.9, 1.7, 2.8])
    nu_c = np.array([1.0, -0.5, 0.8, 2.1, -1.2, 0.4, 0.9]) + 1j * np.array([0.3, 1.1, -0.6, 0.2, 0.7, -0.9, 0.5])
    ks = np.arange(-4, 4, dtype=np.float64)
    nu1_ref = np.array([np.sum(nu_c * np.exp(-1j * k * nu_x)) for k in ks])
    v.check_array(
        "signal.nufft1d_type1",
        [complex(z[0], z[1]) for z in v10["nufft1"]],
        nu1_ref,
        rtol=1e-10,
        atol=1e-11,
    )

    pvals = np.array([0.001, 0.04, 0.03, 0.2, 0.008, 0.6])
    v.check_array("stats.adjust_pvalues_bh", v10["p_bh"], stats.false_discovery_control(pvals, method="bh"), rtol=1e-13)
    order = np.argsort(pvals)
    m_p = len(pvals)
    holm_sorted = np.minimum(1.0, np.maximum.accumulate((m_p - np.arange(m_p)) * pvals[order]))
    holm_ref = np.empty_like(pvals)
    holm_ref[order] = holm_sorted
    v.check_array("stats.adjust_pvalues_holm", v10["p_holm"], holm_ref, rtol=1e-13)

    # Real numpy.load verification of io.encode_npz
    with np.load(io.BytesIO(bytes.fromhex(v10["npz_hex"]))) as npz:
        v.check_array("io.encode_npz['a'] -> numpy.load", npz["a"], np.array([[1.5, -2.25], [3.0, 4.5]]), rtol=0.0, atol=0.0)
        v.check_array("io.encode_npz['b'] -> numpy.load", npz["b"], np.array([10.0, 20.0, 30.0]), rtol=0.0, atol=0.0)

    # Binary SafeTensors specification check
    st_raw = bytes.fromhex(v10["safetensors_hex"])
    hdr_len = int.from_bytes(st_raw[:8], "little")
    hdr = json.loads(st_raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = st_raw[8 + hdr_len :]
    w_meta = hdr["weights"]
    w_arr = np.frombuffer(payload[w_meta["data_offsets"][0] : w_meta["data_offsets"][1]], dtype="<f8").reshape(w_meta["shape"])
    i_meta = hdr["ids"]
    i_arr = np.frombuffer(payload[i_meta["data_offsets"][0] : i_meta["data_offsets"][1]], dtype="<i4").reshape(i_meta["shape"])
    v.check_array("io.encode_safetensors F64", w_arr, np.array([[1.25, -0.5], [2.75, 4.0]]), rtol=0.0, atol=0.0)
    v.check_array("io.encode_safetensors I32", i_arr, np.array([7, -42, 1024]), rtol=0.0, atol=0.0)
    v.check_scalar("io.safetensors metadata", 1.0 if hdr.get("__metadata__", {}).get("format") == "msc" else 0.0, 1.0, atol=0.0)

    return v


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify moonScienceCore against SciPy/NumPy/mpmath")
    parser.add_argument("--target", default="wasm-gc", help="MoonBit target (default: wasm-gc)")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    data = run_moon_refcheck(repo_root, args.target)
    verifier = verify_all(data)
    print(f"\nSummary: {verifier.passed} passed, {verifier.failed} failed.")
    if verifier.failed > 0:
        print("\nFailures:")
        for f in verifier.failures:
            print(f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
