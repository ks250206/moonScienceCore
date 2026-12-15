///|
/// Reference verification runner emitting JSON numerical outputs across
/// 10 moonScienceCore domains for automated SciPy / NumPy / mpmath comparison.

///|
fn json_array(xs : Array[Double]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i = 0; i < xs.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("\{xs[i]}")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn json_complex_array(zs : Array[@complex.Complex]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i = 0; i < zs.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("[\{zs[i].re}, \{zs[i].im}]")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn json_matrix(m : @matrix.Matrix) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for r = 0; r < m.rows(); r = r + 1 {
    if r > 0 {
      sb.write_string(", ")
    }
    sb.write_string("[")
    for c = 0; c < m.cols(); c = c + 1 {
      if c > 0 {
        sb.write_string(", ")
      }
      sb.write_string("\{m.unsafe_get(r, c)}")
    }
    sb.write_string("]")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn bytes_to_hex(bs : Bytes) -> String {
  let digits = "0123456789abcdef".to_array()
  let sb = StringBuilder()
  for i = 0; i < bs.length(); i = i + 1 {
    let b = bs[i].to_int()
    sb.write_char(digits[(b >> 4) & 0xF])
    sb.write_char(digits[b & 0xF])
  }
  sb.to_string()
}

///|
fn run_refcheck() -> String raise @numeric.NumericError {
  let q = "\""
  let sb = StringBuilder()
  sb.write_string("{\n")

  // 1. special
  let w1 = @special.wofz(@complex.Complex::new(1.2, 0.7))
  let w2 = @special.wofz(@complex.Complex::new(-0.5, 2.3))
  sb.write_string("  \{q}special\{q}: {\n")
  sb.write_string("    \{q}erf_1p5\{q}: \{@special.erf(1.5)},\n")
  sb.write_string("    \{q}erfc_2p2\{q}: \{@special.erfc(2.2)},\n")
  sb.write_string("    \{q}erfcx_5p0\{q}: \{@special.erfcx(5.0)},\n")
  sb.write_string("    \{q}erfinv_0p75\{q}: \{@special.erfinv(0.75)},\n")
  sb.write_string("    \{q}wofz_1\{q}: [\{w1.re}, \{w1.im}],\n")
  sb.write_string("    \{q}wofz_2\{q}: [\{w2.re}, \{w2.im}],\n")
  sb.write_string("    \{q}voigt_0p8\{q}: \{@special.voigt_profile(0.8, 0.6, 0.35)},\n")
  sb.write_string("    \{q}gamma_4p5\{q}: \{@special.gamma(4.5)},\n")
  sb.write_string("    \{q}lgamma_12p3\{q}: \{@special.lgamma(12.3)},\n")
  sb.write_string("    \{q}digamma_3p7\{q}: \{@special.digamma(3.7)},\n")
  sb.write_string("    \{q}beta_2p5_3p5\{q}: \{@special.beta(2.5, 3.5)},\n")
  sb.write_string("    \{q}gammainc_3p5_4p2\{q}: \{@special.gammainc(3.5, 4.2)},\n")
  sb.write_string("    \{q}gammaincc_3p5_4p2\{q}: \{@special.gammaincc(3.5, 4.2)},\n")
  sb.write_string("    \{q}betainc_2p5_3p5_0p4\{q}: \{@special.betainc(2.5, 3.5, 0.4)},\n")
  sb.write_string("    \{q}bessel_j0_2p5\{q}: \{@special.bessel_j0(2.5)},\n")
  sb.write_string("    \{q}bessel_j1_2p5\{q}: \{@special.bessel_j1(2.5)},\n")
  sb.write_string("    \{q}bessel_jn_3_4p5\{q}: \{@special.bessel_jn(3, 4.5)},\n")
  sb.write_string("    \{q}bessel_y0_2p5\{q}: \{@special.bessel_y0(2.5)},\n")
  sb.write_string("    \{q}bessel_y1_2p5\{q}: \{@special.bessel_y1(2.5)},\n")
  sb.write_string("    \{q}bessel_yn_2_3p0\{q}: \{@special.bessel_yn(2, 3.0)},\n")
  sb.write_string("    \{q}bessel_i0_1p8\{q}: \{@special.bessel_i0(1.8)},\n")
  sb.write_string("    \{q}bessel_i1_1p8\{q}: \{@special.bessel_i1(1.8)},\n")
  sb.write_string("    \{q}bessel_k0_1p5\{q}: \{@special.bessel_k0(1.5)},\n")
  sb.write_string("    \{q}bessel_k1_1p5\{q}: \{@special.bessel_k1(1.5)},\n")
  sb.write_string("    \{q}bessel_in_3_2p5\{q}: \{@special.bessel_in(3, 2.5)},\n")
  sb.write_string("    \{q}bessel_kn_3_2p5\{q}: \{@special.bessel_kn(3, 2.5)},\n")
  let y21 = @special.spherical_harmonic(2, 1, 0.7, 1.2)
  let y200 = @special.spherical_harmonic(200, 150, 1.1, 0.4)
  sb.write_string("    \{q}legendre_5_0p4\{q}: \{@special.legendre_p(5, 0.4)},\n")
  sb.write_string("    \{q}chebyshev_6_0p35\{q}: \{@special.chebyshev_t(6, 0.35)},\n")
  sb.write_string("    \{q}hermite_5_1p2\{q}: \{@special.hermite_h(5, 1.2)},\n")
  sb.write_string("    \{q}bessel_k0_300\{q}: \{@special.bessel_k0(300.0)},\n")
  sb.write_string("    \{q}bessel_in_2_100\{q}: \{@special.bessel_in(2, 100.0)},\n")
  sb.write_string("    \{q}spherical_jn_3_2p5\{q}: \{@special.spherical_jn(3, 2.5)},\n")
  sb.write_string("    \{q}spherical_jn_5_pi\{q}: \{@special.spherical_jn(5, @numeric.PI)},\n")
  sb.write_string("    \{q}spherical_yn_2_1p5\{q}: \{@special.spherical_yn(2, 1.5)},\n")
  sb.write_string("    \{q}sph_harm_2_1\{q}: [\{y21.re}, \{y21.im}],\n")
  sb.write_string("    \{q}sph_harm_200_150\{q}: [\{y200.re}, \{y200.im}],\n")
  sb.write_string("    \{q}debye_3_5p0\{q}: \{@special.debye(3, 5.0)},\n")
  sb.write_string("    \{q}fermi_dirac_0p5_10p0\{q}: \{@special.fermi_dirac(0.5, 10.0)},\n")
  sb.write_string("    \{q}fermi_dirac_0p5_m700\{q}: \{@special.fermi_dirac(0.5, -700.0)},\n")
  sb.write_string("    \{q}lambert_w0_1p0\{q}: \{@special.lambert_w0(1.0)},\n")
  sb.write_string("    \{q}lambert_w0_1p01\{q}: \{@special.lambert_w0(1.01)},\n")
  sb.write_string("    \{q}lambert_w0_10p0\{q}: \{@special.lambert_w0(10.0)},\n")
  sb.write_string("    \{q}lambert_wm1_m0p2\{q}: \{@special.lambert_wm1(-0.2)}\n")
  sb.write_string("  },\n")

  // 2. linalg
  let a_lin = @matrix.Matrix::from_rows([
    [3.0, -1.0, 2.0],
    [1.0, 4.0, -2.0],
    [2.0, 1.0, 5.0],
  ])
  let b_lin = [7.0, -3.0, 12.0]
  let x_lin = @linalg.solve(a_lin, b_lin)
  let det_lin = @linalg.det(a_lin)
  let svd_lin = @linalg.svd(a_lin)
  let sym_a = @matrix.Matrix::from_rows([
    [4.0, 1.0, 0.5],
    [1.0, 5.0, 1.0],
    [0.5, 1.0, 6.0],
  ])
  let sym_b = @matrix.Matrix::from_rows([
    [2.0, 0.3, 0.0],
    [0.3, 3.0, 0.2],
    [0.0, 0.2, 2.5],
  ])
  let eigh_res = @linalg.eigh(sym_a)
  let eigh_gen = @linalg.eigh_generalized(sym_a, sym_b)
  let ns_mat = @matrix.Matrix::from_rows([
    [3.0, -2.0, 0.4, 0.2],
    [2.0, 3.0, -0.3, 0.5],
    [0.0, 0.1, 4.0, 1.0],
    [0.0, 0.0, 0.0, 9.0],
  ])
  let eig_res = @linalg.eig(ns_mat)
  let schur_res = @linalg.schur(ns_mat)
  let schur_err = schur_res.z.mat_mul(schur_res.t).mat_mul(schur_res.z.transpose()).sub(ns_mat).frobenius_norm()
  let mut max_eig_res = 0.0
  for k = 0; k < 4; k = k + 1 {
    let lam = eig_res.eigenvalues[k]
    let v = eig_res.eigenvectors[k]
    let mut rsq = 0.0
    for i = 0; i < 4; i = i + 1 {
      let mut av = @complex.Complex::zero()
      for j = 0; j < 4; j = j + 1 {
        av = av + v[j].scale(ns_mat.unsafe_get(i, j))
      }
      rsq += (av - lam * v[i]).norm_sq()
    }
    let rn = rsq.sqrt()
    if rn > max_eig_res { max_eig_res = rn }
  }
  let expm_mat = @linalg.expm(a_lin.scale(0.25))
  let sqrtm_mat = @linalg.sqrtm(ns_mat)
  let c = @complex.Complex::new
  let h_mat = @matrix.ComplexMatrix::from_rows([
    [c(2.0, 0.0), c(0.5, -1.2), c(-0.3, 0.4)],
    [c(0.5, 1.2), c(-1.0, 0.0), c(1.1, -0.5)],
    [c(-0.3, -0.4), c(1.1, 0.5), c(3.0, 0.0)],
  ])
  let ceigh = @linalg.eigh_complex(h_mat)
  let c_rect = @matrix.ComplexMatrix::from_rows([
    [c(1.0, 1.0), c(2.0, -1.0)],
    [c(0.0, 2.0), c(1.0, 3.0)],
    [c(3.0, -1.0), c(0.0, 1.0)],
  ])
  let csvd = @linalg.svd_complex(c_rect)
  sb.write_string("  \{q}linalg\{q}: {\n")
  sb.write_string("    \{q}det\{q}: \{det_lin},\n")
  sb.write_string("    \{q}solve\{q}: \{json_array(x_lin)},\n")
  sb.write_string("    \{q}svd_s\{q}: \{json_array(svd_lin.s)},\n")
  sb.write_string("    \{q}eigh_vals\{q}: \{json_array(eigh_res.eigenvalues)},\n")
  sb.write_string("    \{q}eigh_gen_vals\{q}: \{json_array(eigh_gen.eigenvalues)},\n")
  sb.write_string("    \{q}eig_vals\{q}: \{json_complex_array(eig_res.eigenvalues)},\n")
  sb.write_string("    \{q}eig_max_residual\{q}: \{max_eig_res},\n")
  sb.write_string("    \{q}schur_recon_err\{q}: \{schur_err},\n")
  sb.write_string("    \{q}expm\{q}: \{json_matrix(expm_mat)},\n")
  sb.write_string("    \{q}sqrtm\{q}: \{json_matrix(sqrtm_mat)},\n")
  sb.write_string("    \{q}eigh_complex_vals\{q}: \{json_array(ceigh.values)},\n")
  sb.write_string("    \{q}svd_complex_s\{q}: \{json_array(csvd.s)}\n")
  sb.write_string("  },\n")

  // 3. sparse
  let sp_ns = @sparse.CsrMatrix::from_dense(a_lin)
  let sp_spd = @sparse.CsrMatrix::from_dense(sym_a)
  let sp_lu_x = @sparse.sparse_lu_solve(sp_ns, b_lin)
  let sp_chol_x = @sparse.sparse_cholesky_solve(sp_spd, b_lin)
  let sp_gmres_x = @sparse.gmres_ilu(sp_ns, b_lin, tol=1.0e-12).x
  sb.write_string("  \{q}sparse\{q}: {\n")
  sb.write_string("    \{q}lu_solve\{q}: \{json_array(sp_lu_x)},\n")
  sb.write_string("    \{q}cholesky_solve\{q}: \{json_array(sp_chol_x)},\n")
  sb.write_string("    \{q}gmres_ilu\{q}: \{json_array(sp_gmres_x)}\n")
  sb.write_string("  },\n")

  // 4. fft
  let sig17 = Array::makei(17, fn(i) {
    @math.sin(0.4 * i.to_double()) + 0.5 * @math.cos(1.1 * i.to_double())
  })
  let fft17 = @fft.fft(sig17.map(fn(v) { @complex.Complex::from_real(v) }))
  let rfft17 = @fft.rfft(sig17)
  let kaiser = @fft.kaiser_window(9, 4.0)
  let dct17 = @fft.dct(sig17)
  let dst17 = @fft.dst(sig17)
  let hilb17 = @fft.hilbert(sig17)
  sb.write_string("  \{q}fft\{q}: {\n")
  sb.write_string("    \{q}fft17\{q}: \{json_complex_array(fft17)},\n")
  sb.write_string("    \{q}rfft17\{q}: \{json_complex_array(rfft17)},\n")
  sb.write_string("    \{q}kaiser_9_4\{q}: \{json_array(kaiser)},\n")
  sb.write_string("    \{q}dct17\{q}: \{json_array(dct17)},\n")
  sb.write_string("    \{q}dst17\{q}: \{json_array(dst17)},\n")
  sb.write_string("    \{q}hilbert17\{q}: \{json_complex_array(hilb17)}\n")
  sb.write_string("  },\n")

  // 5. signal
  let sg_in = Array::makei(15, fn(i) {
    let t = i.to_double() * 0.2
    t * t + 0.3 * @math.sin(3.0 * t)
  })
  let sg_out = @signal.savgol_filter(sg_in, 7, 2)
  let img2d = @matrix.Matrix::from_rows([
    [1.0, 2.0, 0.0, 1.0],
    [0.0, 1.0, 3.0, 2.0],
    [2.0, 1.0, 0.0, 4.0],
    [1.0, 0.0, 2.0, 1.0],
  ])
  let ker2d = @matrix.Matrix::from_rows([
    [1.0, -1.0, 0.5],
    [0.5, 2.0, -0.5],
    [-1.0, 0.0, 1.0],
  ])
  let conv2d_same = @signal.convolve2d(img2d, ker2d, mode=@signal.ConvolveMode::Same)
  let gauss2d = @signal.gaussian_filter2d(img2d, 1.0)
  let med2d = @signal.median_filter2d(img2d, 3)
  sb.write_string("  \{q}signal\{q}: {\n")
  sb.write_string("    \{q}savgol\{q}: \{json_array(sg_out)},\n")
  sb.write_string("    \{q}convolve2d_same\{q}: \{json_matrix(conv2d_same)},\n")
  sb.write_string("    \{q}gaussian_filter2d\{q}: \{json_matrix(gauss2d)},\n")
  sb.write_string("    \{q}median_filter2d\{q}: \{json_matrix(med2d)}\n")
  sb.write_string("  },\n")

  // 6. interpolate
  let xs_i = [0.0, 0.8, 1.7, 2.9, 4.0, 5.2]
  let ys_i = xs_i.map(fn(x) { @math.sin(x) + 0.1 * x * x })
  let cs = @interpolate.CubicSpline::new(xs_i, ys_i, bc=@interpolate.SplineBoundary::NotAKnot)
  let pchip = @interpolate.PchipInterpolator::new(xs_i, ys_i)
  let akima = @interpolate.Akima1DInterpolator::new(xs_i, ys_i)
  let eval_pts = [0.4, 1.25, 2.3, 3.6, 4.7]
  sb.write_string("  \{q}interpolate\{q}: {\n")
  sb.write_string("    \{q}cubic_eval\{q}: \{json_array(cs.eval_array(eval_pts))},\n")
  sb.write_string("    \{q}cubic_deriv\{q}: \{cs.deriv(2.3)},\n")
  sb.write_string("    \{q}cubic_integrate\{q}: \{cs.integrate(0.4, 4.7)},\n")
  sb.write_string("    \{q}pchip_eval\{q}: \{json_array(pchip.eval_array(eval_pts))},\n")
  sb.write_string("    \{q}akima_eval\{q}: \{json_array(akima.eval_array(eval_pts))}\n")
  sb.write_string("  },\n")

  // 7. integrate
  let q_smooth = @integrate.quad(fn(x) { @math.exp(-x * x) }, 0.0, 2.0, epsabs=1.0e-12, epsrel=1.0e-12)
  let q_sing = @integrate.quad(fn(x) { x.sqrt() }, 0.0, 1.0, epsabs=1.0e-10, epsrel=1.0e-10)
  let q_dbl = @integrate.dblquad(fn(x, y) { @math.sin(x + y) }, 0.0, 1.0, 0.0, 1.5, n=12)
  sb.write_string("  \{q}integrate\{q}: {\n")
  sb.write_string("    \{q}quad_gauss\{q}: \{q_smooth.value},\n")
  sb.write_string("    \{q}quad_sqrt\{q}: \{q_sing.value},\n")
  sb.write_string("    \{q}dblquad_sin\{q}: \{q_dbl}\n")
  sb.write_string("  },\n")

  // 8. stats
  let sx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let sy = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]
  let lr = @stats.linregress(sx, sy)
  let tt = @stats.ttest_ind([1.2, 1.5, 1.1, 1.4, 1.3], [2.1, 2.4, 2.0, 2.3, 2.2])
  sb.write_string("  \{q}stats\{q}: {\n")
  sb.write_string("    \{q}normal_cdf_1p2\{q}: \{@stats.normal_cdf(1.2)},\n")
  sb.write_string("    \{q}normal_ppf_0p975\{q}: \{@stats.normal_ppf(0.975)},\n")
  sb.write_string("    \{q}student_t_cdf_1p5_10\{q}: \{@stats.student_t_cdf(1.5, 10.0)},\n")
  sb.write_string("    \{q}chi2_cdf_5p0_4\{q}: \{@stats.chi2_cdf(5.0, 4.0)},\n")
  sb.write_string("    \{q}f_cdf_2p5_5_10\{q}: \{@stats.f_cdf(2.5, 5.0, 10.0)},\n")
  sb.write_string("    \{q}pearson_r\{q}: \{@stats.pearson_r(sx, sy)},\n")
  sb.write_string("    \{q}spearman_r\{q}: \{@stats.spearman_r(sx, sy)},\n")
  sb.write_string("    \{q}linregress\{q}: [\{lr.slope}, \{lr.intercept}, \{lr.r_value}],\n")
  sb.write_string("    \{q}ttest_ind\{q}: [\{tt.statistic}, \{tt.p_value}],\n")
  sb.write_string("    \{q}gamma_cdf_3_2p5\{q}: \{@stats.gamma_cdf(3.0, 2.5, scale=1.5)},\n")
  sb.write_string("    \{q}beta_cdf_0p4_2_3\{q}: \{@stats.beta_cdf(0.4, 2.0, 3.0)},\n")
  sb.write_string("    \{q}weibull_cdf_2_1p8\{q}: \{@stats.weibull_cdf(2.0, 1.8, scale=2.5)},\n")
  sb.write_string("    \{q}poisson_cdf_4_3p2\{q}: \{@stats.poisson_cdf(4, 3.2)},\n")
  sb.write_string("    \{q}binomial_cdf_3_10_0p35\{q}: \{@stats.binomial_cdf(3, 10, 0.35)}\n")
  sb.write_string("  },\n")

  // 9. optimize
  let rosen = fn(p : Array[Double]) -> Double {
    let a = 1.0 - p[0]
    let b = p[1] - p[0] * p[0]
    a * a + 100.0 * b * b
  }
  let bfgs_res = @optimize.bfgs(rosen, [-1.2, 1.0], gtol=1.0e-10, max_iter=500)
  let lp_res = @optimize.linprog(
    [-3.0, -2.0],
    @matrix.Matrix::from_rows([[2.0, 1.0], [1.0, 2.0]]),
    [100.0, 80.0],
  )
  sb.write_string("  \{q}optimize\{q}: {\n")
  sb.write_string("    \{q}bfgs_rosen_x\{q}: \{json_array(bfgs_res.x)},\n")
  sb.write_string("    \{q}linprog_x\{q}: \{json_array(lp_res.x)},\n")
  sb.write_string("    \{q}linprog_fun\{q}: \{lp_res.fun}\n")
  sb.write_string("  },\n")

  // 10. ode (stiff Robertson chemical kinetics via BDF5 + harmonic oscillator via DOP853)
  let robertson = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [
      -0.04 * y[0] + 1.0e4 * y[1] * y[2],
      0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
      3.0e7 * y[1] * y[1],
    ]
  }
  let rob_sol = @ode.bdf_adaptive(
    robertson,
    [1.0, 0.0, 0.0],
    0.0,
    1.0,
    rtol=1.0e-7,
    atol=1.0e-11,
    h_init=1.0e-6,
    max_order=5,
  )
  let rob_end = rob_sol.y[rob_sol.y.length() - 1]
  let osc = fn(_t : Double, y : Array[Double]) -> Array[Double] { [y[1], -y[0]] }
  let dop_sol = @ode.dop853(osc, [1.0, 0.0], 0.0, 2.5, rtol=1.0e-11, atol=1.0e-13)
  let dop_end = dop_sol.y[dop_sol.y.length() - 1]
  let radau_sol = @ode.radau(robertson, [1.0, 0.0, 0.0], 0.0, 1.0, rtol=1.0e-7, atol=1.0e-11, h_init=1.0e-6)
  let radau_end = radau_sol.y[radau_sol.y.length() - 1]
  sb.write_string("  \{q}ode\{q}: {\n")
  sb.write_string("    \{q}robertson_t1\{q}: \{json_array(rob_end)},\n")
  sb.write_string("    \{q}radau_robertson_t1\{q}: \{json_array(radau_end)},\n")
  sb.write_string("    \{q}dop853_osc\{q}: \{json_array(dop_end)}\n")
  sb.write_string("  },\n")

  // 11. v0.2 additions: poly_roots, linear_sum_assignment, and NumPy .npy binary compatibility
  let proots = @roots.poly_roots([2.0, -3.0, 3.0, -3.0, 1.0])
  let cost_m = @matrix.Matrix::from_rows([
    [4.0, 1.0, 3.0, 5.0],
    [2.0, 0.0, 5.0, 1.0],
    [3.0, 2.0, 2.0, 4.0],
  ])
  let asgn = @graph.linear_sum_assignment(cost_m)
  let npy_tensor = @tensor.Tensor::new([2, 3], [1.25, -2.5, 3.75, 0.0, 42.125, -1.0e-9])
  let npy_hex = bytes_to_hex(@io.encode_npy_tensor(npy_tensor))
  let cnpy_hex = bytes_to_hex(@io.encode_npy_complex_matrix(h_mat))
  sb.write_string("  \{q}v02\{q}: {\n")
  sb.write_string("    \{q}poly_roots\{q}: \{json_complex_array(proots)},\n")
  sb.write_string("    \{q}lsa_total_cost\{q}: \{asgn.total_cost},\n")
  sb.write_string("    \{q}npy_hex\{q}: \{q}\{npy_hex}\{q},\n")
  sb.write_string("    \{q}cnpy_hex\{q}: \{q}\{cnpy_hex}\{q}\n")
  sb.write_string("  },\n")

  // 12. v0.3 additions: matrix funcs/equations, rfft3, quadrature, quantum, SOS, distances, multivariate logpdf, control
  let logm_res = @linalg.logm(sym_a)
  let (pol_u, pol_p) = @linalg.polar(a_lin)
  let sylv_a = @matrix.Matrix::from_rows([[2.0, 1.0], [0.0, 3.0]])
  let sylv_b = @matrix.Matrix::from_rows([[1.0, 0.5], [-0.5, 2.0]])
  let sylv_q = @matrix.Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]])
  let sylv_x = @linalg.solve_sylvester(sylv_a, sylv_b, sylv_q)
  let lyap_a = @matrix.Matrix::from_rows([[-2.0, 1.0], [0.0, -3.0]])
  let lyap_q = @matrix.Matrix::from_rows([[2.0, 0.5], [0.5, 3.0]])
  let lyap_x = @linalg.solve_lyapunov(lyap_a, lyap_q)
  let dlyap_a = @matrix.Matrix::from_rows([[0.5, 0.2], [-0.1, 0.4]])
  let dlyap_x = @linalg.solve_discrete_lyapunov(dlyap_a, lyap_q)
  let care_a = @matrix.Matrix::from_rows([[0.0, 1.0], [0.0, 0.0]])
  let care_b = @matrix.Matrix::from_rows([[0.0], [1.0]])
  let care_q = @matrix.Matrix::from_rows([[2.0, 0.0], [0.0, 1.0]])
  let care_r = @matrix.Matrix::from_rows([[0.5]])
  let care_p = @linalg.solve_care(care_a, care_b, care_q, care_r)
  let dare_a = @matrix.Matrix::from_rows([[1.0, 0.1], [0.0, 1.0]])
  let dare_b = @matrix.Matrix::from_rows([[0.005], [0.1]])
  let dare_p = @linalg.solve_dare(dare_a, dare_b, care_q, care_r)
  // 3D rfft3 (2 x 3 x 4)
  let vol3 : Array[Array[Array[Double]]] = Array::makei(2, fn(i) {
    Array::makei(3, fn(j) {
      Array::makei(4, fn(k) {
        (i * 12 + j * 4 + k).to_double() * 0.25 + @math.sin((i + j + k).to_double())
      })
    })
  })
  let r3 = @fft.rfft3(vol3)
  let r3_flat : Array[@complex.Complex] = []
  for i = 0; i < r3.length(); i = i + 1 {
    for j = 0; j < r3[i].length(); j = j + 1 {
      for k = 0; k < r3[i][j].length(); k = k + 1 {
        r3_flat.push(r3[i][j][k])
      }
    }
  }
  let (gl_x, gl_w) = @integrate.gauss_laguerre_nodes(5, alpha=1.5)
  let (gh_x, gh_w) = @integrate.gauss_hermite_nodes(5)
  let boys_2_3p5 = @special.boys_fn(2, 3.5)
  let assoc_lag = @special.assoc_laguerre_l(4, 1.5, 2.2)
  let w3j_val = @special.wigner_3j(2.0, 3.0, 4.0, 1.0, -2.0, 1.0)
  let w3j_100 = @special.wigner_3j(100.0, 100.0, 100.0, 0.0, 0.0, 0.0)
  let sos4 = @signal.butterworth_sos(4, 0.2, 2.0)
  let sos_in = Array::makei(20, fn(i) { @math.sin(0.3 * i.to_double()) + 0.4 * @math.cos(1.7 * i.to_double()) })
  let sos_out = @signal.sosfilt(sos4, sos_in)
  let sos3 = @signal.butterworth_sos(3, 0.2, 2.0)
  let sos_ff_out = @signal.sosfiltfilt(sos3, sos_in)
  let pts_a = @matrix.Matrix::from_rows([[0.0, 1.0, 2.0], [1.5, -0.5, 3.0], [-1.0, 2.0, 0.5]])
  let pts_b = @matrix.Matrix::from_rows([[1.0, 1.0, 1.0], [-2.0, 0.5, 2.5]])
  let pd_euc = @spatial.pdist(pts_a)
  let cd_cos = @spatial.cdist(pts_a, pts_b, metric=@spatial.DistanceMetric::Cosine)
  let mvn_lp = @stats.mvnormal_logpdf([1.0, -0.5, 0.8], [0.2, 0.1, -0.3], sym_a)
  let dir_lp = @stats.dirichlet_logpdf([0.2, 0.5, 0.3], [2.0, 3.5, 1.5])
  let wish_lp = @stats.wishart_logpdf(sym_a, 6.0, sym_b)
  let ss_cont = @control.StateSpace::new(
    @matrix.Matrix::from_rows([[0.0, 1.0], [-2.0, -3.0]]),
    @matrix.Matrix::from_rows([[0.0], [1.0]]),
    @matrix.Matrix::from_rows([[1.0, 0.0]]),
    @matrix.Matrix::from_rows([[0.0]]),
  )
  let ss_disc = @control.c2d_zoh(ss_cont, 0.1)
  sb.write_string("  \{q}v03\{q}: {\n")
  sb.write_string("    \{q}logm\{q}: \{json_matrix(logm_res)},\n")
  sb.write_string("    \{q}polar_u\{q}: \{json_matrix(pol_u)},\n")
  sb.write_string("    \{q}polar_p\{q}: \{json_matrix(pol_p)},\n")
  sb.write_string("    \{q}sylvester\{q}: \{json_matrix(sylv_x)},\n")
  sb.write_string("    \{q}lyapunov\{q}: \{json_matrix(lyap_x)},\n")
  sb.write_string("    \{q}discrete_lyapunov\{q}: \{json_matrix(dlyap_x)},\n")
  sb.write_string("    \{q}care\{q}: \{json_matrix(care_p)},\n")
  sb.write_string("    \{q}dare\{q}: \{json_matrix(dare_p)},\n")
  sb.write_string("    \{q}rfft3\{q}: \{json_complex_array(r3_flat)},\n")
  sb.write_string("    \{q}gauss_laguerre_x\{q}: \{json_array(gl_x)},\n")
  sb.write_string("    \{q}gauss_laguerre_w\{q}: \{json_array(gl_w)},\n")
  sb.write_string("    \{q}gauss_hermite_x\{q}: \{json_array(gh_x)},\n")
  sb.write_string("    \{q}gauss_hermite_w\{q}: \{json_array(gh_w)},\n")
  sb.write_string("    \{q}boys_2_3p5\{q}: \{boys_2_3p5},\n")
  sb.write_string("    \{q}assoc_laguerre_4_1p5_2p2\{q}: \{assoc_lag},\n")
  sb.write_string("    \{q}wigner_3j\{q}: \{w3j_val},\n")
  sb.write_string("    \{q}wigner_3j_100\{q}: \{w3j_100},\n")
  sb.write_string("    \{q}sosfilt_butter4\{q}: \{json_array(sos_out)},\n")
  sb.write_string("    \{q}sosfiltfilt_butter3\{q}: \{json_array(sos_ff_out)},\n")
  sb.write_string("    \{q}pdist_euc\{q}: \{json_matrix(pd_euc)},\n")
  sb.write_string("    \{q}cdist_cos\{q}: \{json_matrix(cd_cos)},\n")
  sb.write_string("    \{q}mvnormal_logpdf\{q}: \{mvn_lp},\n")
  sb.write_string("    \{q}dirichlet_logpdf\{q}: \{dir_lp},\n")
  sb.write_string("    \{q}wishart_logpdf\{q}: \{wish_lp},\n")
  sb.write_string("    \{q}c2d_zoh_a\{q}: \{json_matrix(ss_disc.a)},\n")
  sb.write_string("    \{q}c2d_zoh_b\{q}: \{json_matrix(ss_disc.b)}\n")
  sb.write_string("  },\n")

  // 13. v1.0 additions: eigsh(sigma), rsvd, qz, lomb_scargle, nufft, BH/Holm, .npz, .safetensors
  let n_p = 40
  let p_coo = @sparse.CooMatrix::new(n_p, n_p)
  for i = 0; i < n_p; i = i + 1 {
    p_coo.push(i, i, 2.0)
    if i > 0 { p_coo.push(i, i - 1, -1.0) }
    if i + 1 < n_p { p_coo.push(i, i + 1, -1.0) }
  }
  let p_csr = p_coo.to_csr()
  let eig_si = @sparse.eigsh(p_csr, 3, sigma=1.8)

  let rsvd_m = @matrix.Matrix::from_fn(24, 16, fn(i, j) {
    let fi = i.to_double()
    let fj = j.to_double()
    3.0 * @math.sin(0.3 * fi) * @math.cos(0.4 * fj) +
    1.5 * @math.cos(0.5 * fi) * @math.sin(0.2 * fj) +
    0.4 * @math.sin(0.9 * fi + 0.1) * @math.cos(0.7 * fj - 0.2)
  })
  let rsvd_res = @linalg.rsvd(rsvd_m, 3, oversampling=6, n_iter=2, seed=42UL)

  let qz_a = @matrix.Matrix::from_rows([
    [3.0, -2.0, 0.5, 1.0],
    [2.0, 3.0, -1.0, 0.2],
    [0.1, 0.4, 4.0, -0.5],
    [-0.3, 0.2, 0.8, 2.5],
  ])
  let qz_b = @matrix.Matrix::from_rows([
    [2.0, 0.3, -0.1, 0.2],
    [0.1, 1.8, 0.4, -0.2],
    [-0.2, 0.1, 2.5, 0.3],
    [0.0, -0.3, 0.2, 1.5],
  ])
  let qz_res = @linalg.qz(qz_a, qz_b)
  let qz_eigs : Array[@complex.Complex] = Array::makei(4, fn(i) {
    @complex.Complex::new(
      qz_res.alpha_re[i] / qz_res.beta[i],
      qz_res.alpha_im[i] / qz_res.beta[i],
    )
  })

  let ls_t = [0.0, 0.3, 0.85, 1.2, 1.9, 2.4, 3.1, 3.7, 4.5, 5.2, 6.0, 6.8]
  let ls_y = ls_t.map(fn(t) { 1.5 * @math.sin(2.0 * t + 0.4) + 0.5 * @math.cos(0.7 * t) })
  let ls_w = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
  let ls_pow = @signal.lomb_scargle(ls_t, ls_y, ls_w, precenter=true, normalize=false)

  let nu_x = [-2.5, -1.3, -0.4, 0.2, 0.9, 1.7, 2.8]
  let nu_re = [1.0, -0.5, 0.8, 2.1, -1.2, 0.4, 0.9]
  let nu_im = [0.3, 1.1, -0.6, 0.2, 0.7, -0.9, 0.5]
  let (nu1_re, nu1_im) = @signal.nufft1d_type1(nu_x, nu_re, nu_im, 8, sign=-1, eps=1.0e-12)
  let nu1_cplx = Array::makei(8, fn(i) { @complex.Complex::new(nu1_re[i], nu1_im[i]) })

  let pvals = [0.001, 0.04, 0.03, 0.2, 0.008, 0.6]
  let p_bh = @stats.adjust_pvalues_bh(pvals)
  let p_holm = @stats.adjust_pvalues_holm(pvals)

  let npz_t1 = @tensor.Tensor::new([2, 2], [1.5, -2.25, 3.0, 4.5])
  let npz_t2 = @tensor.Tensor::new([3], [10.0, 20.0, 30.0])
  let npz_hex = bytes_to_hex(@io.encode_npz([("a", npz_t1), ("b", npz_t2)]))

  let st_e1 = @io.SafeTensorEntry::from_f64("weights", [2, 2], [1.25, -0.5, 2.75, 4.0])
  let st_e2 = @io.SafeTensorEntry::from_i32("ids", [3], [7, -42, 1024])
  let st_hex = bytes_to_hex(@io.encode_safetensors([st_e1, st_e2], metadata=[("format", "msc")]))

  sb.write_string("  \{q}v10\{q}: {\n")
  sb.write_string("    \{q}eigsh_sigma\{q}: \{json_array(eig_si.values)},\n")
  sb.write_string("    \{q}rsvd_s\{q}: \{json_array(rsvd_res.s)},\n")
  sb.write_string("    \{q}qz_eigs\{q}: \{json_complex_array(qz_eigs)},\n")
  sb.write_string("    \{q}lomb_scargle\{q}: \{json_array(ls_pow)},\n")
  sb.write_string("    \{q}nufft1\{q}: \{json_complex_array(nu1_cplx)},\n")
  sb.write_string("    \{q}p_bh\{q}: \{json_array(p_bh)},\n")
  sb.write_string("    \{q}p_holm\{q}: \{json_array(p_holm)},\n")
  sb.write_string("    \{q}npz_hex\{q}: \{q}\{npz_hex}\{q},\n")
  sb.write_string("    \{q}safetensors_hex\{q}: \{q}\{st_hex}\{q}\n")
  sb.write_string("  }\n")
  sb.write_string("}\n")
  sb.to_string()
}

///|
fn main {
  try {
    println(run_refcheck())
  } catch {
    _ => println("ERROR: refcheck failed")
  }
}
