///|
/// Advanced differential equation solvers:
/// - `radau`: 3-stage, 5th-order L-stable Radau IIA implicit Runge-Kutta with Hairer-Wanner
///   eigenvalue decoupling (1 real + 1 complex n x n LU), Jacobian/LU reuse, and collocation predictor
/// - `solve_bvp`: 4th-order Lobatto IIIA collocation solver with chain-rule Jacobian & frozen-LU reuse
/// - `solve_dae`: Variable-step implicit BDF1/BDF2 solver for index-1 DAEs `F(t, y, y') = 0`
///   with modified Newton (cached LU) and predictor-corrector divided-difference LTE

///|
/// In-place real `n x n` LU factorization with partial pivoting on flat `FixedArray`.
fn real_lu_factor(
  a : FixedArray[Double],
  perm : FixedArray[Int],
  n : Int,
) -> Bool {
  for i = 0; i < n; i = i + 1 {
    perm.unsafe_set(i, i)
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let mut max_abs = a.unsafe_get(k * n + k).abs()
    for i = k + 1; i < n; i = i + 1 {
      let av = a.unsafe_get(i * n + k).abs()
      if av > max_abs {
        max_abs = av
        piv = i
      }
    }
    if !@numeric.is_finite(max_abs) || max_abs <= 1.0e-30 {
      return false
    }
    if piv != k {
      let tp = perm.unsafe_get(k)
      perm.unsafe_set(k, perm.unsafe_get(piv))
      perm.unsafe_set(piv, tp)
      let k_off = k * n
      let p_off = piv * n
      for j = 0; j < n; j = j + 1 {
        let t = a.unsafe_get(k_off + j)
        a.unsafe_set(k_off + j, a.unsafe_get(p_off + j))
        a.unsafe_set(p_off + j, t)
      }
    }
    let k_off = k * n
    let inv_piv = 1.0 / a.unsafe_get(k_off + k)
    for i = k + 1; i < n; i = i + 1 {
      let i_off = i * n
      let mult = a.unsafe_get(i_off + k) * inv_piv
      a.unsafe_set(i_off + k, mult)
      if mult != 0.0 {
        for j = k + 1; j < n; j = j + 1 {
          a.unsafe_set(
            i_off + j,
            a.unsafe_get(i_off + j) - mult * a.unsafe_get(k_off + j),
          )
        }
      }
    }
  }
  true
}

///|
/// Solve real `LU * x = b` into `x` using prefactored flat `a` and `perm`.
fn real_lu_solve_into(
  a : FixedArray[Double],
  perm : FixedArray[Int],
  b : FixedArray[Double],
  x : FixedArray[Double],
  n : Int,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    x.unsafe_set(i, b.unsafe_get(perm.unsafe_get(i)))
  }
  for i = 1; i < n; i = i + 1 {
    let i_off = i * n
    let mut s = x.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      s -= a.unsafe_get(i_off + j) * x.unsafe_get(j)
    }
    x.unsafe_set(i, s)
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let i_off = i * n
    let mut s = x.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      s -= a.unsafe_get(i_off + j) * x.unsafe_get(j)
    }
    x.unsafe_set(i, s / a.unsafe_get(i_off + i))
  }
}

///|
/// In-place split-array complex `n x n` LU factorization with partial pivoting.
fn complex_lu_factor(
  ar : FixedArray[Double],
  ai : FixedArray[Double],
  perm : FixedArray[Int],
  n : Int,
) -> Bool {
  for i = 0; i < n; i = i + 1 {
    perm.unsafe_set(i, i)
  }
  for k = 0; k < n; k = k + 1 {
    let mut piv = k
    let pr0 = ar.unsafe_get(k * n + k)
    let pi0 = ai.unsafe_get(k * n + k)
    let mut max_sq = pr0 * pr0 + pi0 * pi0
    for i = k + 1; i < n; i = i + 1 {
      let r = ar.unsafe_get(i * n + k)
      let im = ai.unsafe_get(i * n + k)
      let sq = r * r + im * im
      if sq > max_sq {
        max_sq = sq
        piv = i
      }
    }
    if max_sq <= 1.0e-60 {
      return false
    }
    if piv != k {
      let tp = perm.unsafe_get(k)
      perm.unsafe_set(k, perm.unsafe_get(piv))
      perm.unsafe_set(piv, tp)
      let k_off = k * n
      let p_off = piv * n
      for j = 0; j < n; j = j + 1 {
        let tr = ar.unsafe_get(k_off + j)
        ar.unsafe_set(k_off + j, ar.unsafe_get(p_off + j))
        ar.unsafe_set(p_off + j, tr)
        let ti = ai.unsafe_get(k_off + j)
        ai.unsafe_set(k_off + j, ai.unsafe_get(p_off + j))
        ai.unsafe_set(p_off + j, ti)
      }
    }
    let k_off = k * n
    let pr = ar.unsafe_get(k_off + k)
    let pi = ai.unsafe_get(k_off + k)
    let inv_sq = 1.0 / (pr * pr + pi * pi)
    let inv_pr = pr * inv_sq
    let inv_pi = -pi * inv_sq
    for i = k + 1; i < n; i = i + 1 {
      let i_off = i * n
      let er = ar.unsafe_get(i_off + k)
      let ei = ai.unsafe_get(i_off + k)
      let mr = er * inv_pr - ei * inv_pi
      let mi = er * inv_pi + ei * inv_pr
      ar.unsafe_set(i_off + k, mr)
      ai.unsafe_set(i_off + k, mi)
      if mr != 0.0 || mi != 0.0 {
        for j = k + 1; j < n; j = j + 1 {
          let ur = ar.unsafe_get(k_off + j)
          let ui = ai.unsafe_get(k_off + j)
          ar.unsafe_set(i_off + j, ar.unsafe_get(i_off + j) - (mr * ur - mi * ui))
          ai.unsafe_set(i_off + j, ai.unsafe_get(i_off + j) - (mr * ui + mi * ur))
        }
      }
    }
  }
  true
}

///|
/// Solve complex `LU * (xr + i*xi) = (br + i*bi)` into `(xr, xi)` using prefactored `(ar, ai, perm)`.
fn complex_lu_solve_into(
  ar : FixedArray[Double],
  ai : FixedArray[Double],
  perm : FixedArray[Int],
  br : FixedArray[Double],
  bi : FixedArray[Double],
  xr : FixedArray[Double],
  xi : FixedArray[Double],
  n : Int,
) -> Unit {
  for i = 0; i < n; i = i + 1 {
    let pi = perm.unsafe_get(i)
    xr.unsafe_set(i, br.unsafe_get(pi))
    xi.unsafe_set(i, bi.unsafe_get(pi))
  }
  for i = 1; i < n; i = i + 1 {
    let i_off = i * n
    let mut sr = xr.unsafe_get(i)
    let mut si = xi.unsafe_get(i)
    for j = 0; j < i; j = j + 1 {
      let lr = ar.unsafe_get(i_off + j)
      let li = ai.unsafe_get(i_off + j)
      let xrj = xr.unsafe_get(j)
      let xij = xi.unsafe_get(j)
      sr -= lr * xrj - li * xij
      si -= lr * xij + li * xrj
    }
    xr.unsafe_set(i, sr)
    xi.unsafe_set(i, si)
  }
  for i = n - 1; i >= 0; i = i - 1 {
    let i_off = i * n
    let mut sr = xr.unsafe_get(i)
    let mut si = xi.unsafe_get(i)
    for j = i + 1; j < n; j = j + 1 {
      let ur = ar.unsafe_get(i_off + j)
      let ui = ai.unsafe_get(i_off + j)
      let xrj = xr.unsafe_get(j)
      let xij = xi.unsafe_get(j)
      sr -= ur * xrj - ui * xij
      si -= ur * xij + ui * xrj
    }
    let dr = ar.unsafe_get(i_off + i)
    let di = ai.unsafe_get(i_off + i)
    let inv_d = 1.0 / (dr * dr + di * di)
    xr.unsafe_set(i, (sr * dr + si * di) * inv_d)
    xi.unsafe_set(i, (si * dr - sr * di) * inv_d)
  }
}

///|
/// 3-stage, 5th-order L-stable Radau IIA implicit Runge-Kutta solver for stiff ODEs `y' = f(t, y)`.
/// Uses Hairer-Wanner eigenvalue decoupling (`A^-1 = T * Lambda * T^-1` -> 1 real + 1 complex `n x n` LU,
/// reusing the real LU for the embedded error estimator), Jacobian & LU reuse across steps,
/// and cubic collocation predictor.
pub fn radau(
  f : (Double, Array[Double]) -> Array[Double],
  y0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-6,
  atol? : Double = 1.0e-9,
  h_init? : Double,
  max_steps? : Int = 5000,
) -> OdeSolution raise @numeric.NumericError {
  let n = y0.length()
  if n == 0 {
    raise @numeric.InvalidDimension("radau: y0 must be non-empty")
  }
  if rtol <= 0.0 || atol <= 0.0 {
    raise @numeric.OutOfRange("radau: rtol and atol must be > 0")
  }
  if t1 == t0 {
    return {
      t: [t0],
      y: [y0.copy()],
      n_fev: 0,
      n_steps: 0,
      event_t: None,
      event_y: None,
      success: true,
    }
  }
  // Exact 3-stage Radau IIA5 abscissae and Hairer-Wanner A^-1 = T * Lambda * T^-1 decoupling
  let sq6 = (6.0 : Double).sqrt()
  let c1 = (4.0 - sq6) / 10.0
  let c2 = (4.0 + sq6) / 10.0
  let c3 = 1.0
  let gamma = 3.6378342527444949
  let alpha = 2.6810828736277523
  let beta = 3.0504301992474119
  // Transformation matrix T (3x3) and its exact inverse T_inv (3x3)
  let t00 = 0.091232394870893074
  let t01 = 0.09132691546898547
  let t02 = 0.094374948338274048
  let t10 = 0.24171793270710704
  let t11 = 0.040418588981885946
  let t12 = -0.3925612606884385
  let t20 = 0.96604818261509295
  let t21 = -0.75447406971340403
  let t22 = -0.50772397622978127
  let ti00 = 4.3255798900631532
  let ti01 = 0.33919925181581012
  let ti02 = 0.54177053993587443
  let ti10 = 3.5034614563964293
  let ti11 = 1.8779074424689326
  let ti12 = -0.8007396501898959
  let ti20 = 3.0241781762253024
  let ti21 = -2.1451609553507578
  let ti22 = 0.25114777739272703
  // Hairer-Wanner L-stable embedded error estimator coefficients (gamma_e = 1/gamma)
  let e1 = -2.7623054547486019
  let e2 = 0.37993559825272932
  let e3 = -0.091629609865225864

  let dir = if t1 >= t0 { 1.0 } else { -1.0 }
  let span = (t1 - t0).abs()
  let mut t = t0
  let y = y0.copy()
  let mut f0 = f(t, y)
  let mut n_fev = 1
  let mut h = match h_init {
    Some(hi) => dir * @cmp.minimum(hi.abs(), span)
    None => {
      let mut y_sc = 0.0
      let mut f_sc = 0.0
      for i = 0; i < n; i = i + 1 {
        let sc = atol + rtol * y.unsafe_get(i).abs()
        y_sc += (y.unsafe_get(i) / sc) * (y.unsafe_get(i) / sc)
        f_sc += (f0.unsafe_get(i) / sc) * (f0.unsafe_get(i) / sc)
      }
      let d0 = (y_sc / n.to_double()).sqrt()
      let d1 = (f_sc / n.to_double()).sqrt()
      let h0 = if d0 < 1.0e-5 || d1 < 1.0e-5 { 1.0e-6 } else { 0.01 * (d0 / d1) }
      dir * @cmp.minimum(span, @cmp.maximum(1.0e-9 * span, h0))
    }
  }

  let ts : Array[Double] = [t]
  let ys : Array[Array[Double]] = [y.copy()]
  let mut n_steps = 0
  let mut success = false
  let inv_n = 1.0 / n.to_double()
  let inv_3n = 1.0 / (3 * n).to_double()

  // Reusable flat FixedArray buffers for decoupled real + complex LU and Newton stages
  let jac = FixedArray::make(n * n, 0.0)
  let z_pert = Array::make(n, 0.0)
  let lu_r = FixedArray::make(n * n, 0.0)
  let perm_r = FixedArray::make(n, 0)
  let lu_cr = FixedArray::make(n * n, 0.0)
  let lu_ci = FixedArray::make(n * n, 0.0)
  let perm_c = FixedArray::make(n, 0)
  // Stage increments Z1, Z2, Z3 and transformed W1, W2, W3
  let z1 = FixedArray::make(n, 0.0)
  let z2 = FixedArray::make(n, 0.0)
  let z3 = FixedArray::make(n, 0.0)
  let prev_z1 = FixedArray::make(n, 0.0)
  let prev_z2 = FixedArray::make(n, 0.0)
  let prev_z3 = FixedArray::make(n, 0.0)
  let mut has_prev_step = false
  let mut h_prev = 0.0
  let w1 = FixedArray::make(n, 0.0)
  let w2 = FixedArray::make(n, 0.0)
  let w3 = FixedArray::make(n, 0.0)
  let rhs1 = FixedArray::make(n, 0.0)
  let rhs2 = FixedArray::make(n, 0.0)
  let rhs3 = FixedArray::make(n, 0.0)
  let dw1 = FixedArray::make(n, 0.0)
  let dw2 = FixedArray::make(n, 0.0)
  let dw3 = FixedArray::make(n, 0.0)
  let y1 = Array::make(n, 0.0)
  let y2 = Array::make(n, 0.0)
  let y3 = Array::make(n, 0.0)
  let err_rhs = FixedArray::make(n, 0.0)
  let err_vec = FixedArray::make(n, 0.0)

  // Initial Jacobian
  forward_jac_into(f, t, y, f0, z_pert, jac, n)
  n_fev += n
  let mut jac_fresh = true
  let mut jac_age = 0
  let mut lu_valid = false
  let mut lu_h = 0.0

  // Collocation Lagrange denominator reciprocals for nodes (0, c1, c2, 1)
  let lc1_den = 1.0 / (c1 * (c1 - c2) * (c1 - 1.0))
  let lc2_den = 1.0 / (c2 * (c2 - c1) * (c2 - 1.0))
  let lc3_den = 1.0 / ((1.0 - c1) * (1.0 - c2))

  let factor_both = fn(h_fac : Double) -> Bool {
    let gh = gamma / h_fac
    let ah = alpha / h_fac
    let bh = beta / h_fac
    for i = 0; i < n; i = i + 1 {
      let row_off = i * n
      for j = 0; j < n; j = j + 1 {
        let jv = -jac.unsafe_get(row_off + j)
        lu_r.unsafe_set(row_off + j, if i == j { gh + jv } else { jv })
        lu_cr.unsafe_set(row_off + j, if i == j { ah + jv } else { jv })
        lu_ci.unsafe_set(row_off + j, if i == j { bh } else { 0.0 })
      }
    }
    real_lu_factor(lu_r, perm_r, n) && complex_lu_factor(lu_cr, lu_ci, perm_c, n)
  }

  while n_steps < max_steps {
    let rem = t1 - t
    if rem.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
      success = true
      break
    }
    if dir * (t + h - t1) > 0.0 {
      h = rem
    }
    if h.abs() < 1.0e-15 * @cmp.maximum(1.0, span) {
      break
    }
    if !jac_fresh && jac_age >= 10 {
      forward_jac_into(f, t, y, f0, z_pert, jac, n)
      n_fev += n
      jac_fresh = true
      jac_age = 0
      lu_valid = false
    }
    let ratio_lu = if lu_valid && lu_h != 0.0 { h / lu_h } else { 0.0 }
    if !lu_valid || ratio_lu < 0.8 || ratio_lu > 1.2 {
      if !factor_both(h) {
        if !jac_fresh {
          forward_jac_into(f, t, y, f0, z_pert, jac, n)
          n_fev += n
          jac_fresh = true
          jac_age = 0
          lu_valid = false
          continue
        }
        h *= 0.5
        lu_valid = false
        continue
      }
      lu_h = h
      lu_valid = true
    }

    // Collocation predictor for stage increments Z1, Z2, Z3 (or linear c_k*h*f0 on first step)
    if has_prev_step && h_prev != 0.0 {
      let r_step = h / h_prev
      let eval_lagrange = fn(tau : Double, dst : FixedArray[Double]) -> Unit {
        let l1 = tau * (tau - c2) * (tau - 1.0) * lc1_den
        let l2 = tau * (tau - c1) * (tau - 1.0) * lc2_den
        let l3 = tau * (tau - c1) * (tau - c2) * lc3_den - 1.0
        for i = 0; i < n; i = i + 1 {
          dst.unsafe_set(
            i,
            l1 * prev_z1.unsafe_get(i) +
            l2 * prev_z2.unsafe_get(i) +
            l3 * prev_z3.unsafe_get(i),
          )
        }
      }
      eval_lagrange(1.0 + c1 * r_step, z1)
      eval_lagrange(1.0 + c2 * r_step, z2)
      eval_lagrange(1.0 + c3 * r_step, z3)
    } else {
      for i = 0; i < n; i = i + 1 {
        let hf = h * f0.unsafe_get(i)
        z1.unsafe_set(i, c1 * hf)
        z2.unsafe_set(i, c2 * hf)
        z3.unsafe_set(i, c3 * hf)
      }
    }
    // Transform Z -> W = T^-1 * Z
    for i = 0; i < n; i = i + 1 {
      let a = z1.unsafe_get(i)
      let b = z2.unsafe_get(i)
      let c = z3.unsafe_get(i)
      w1.unsafe_set(i, ti00 * a + ti01 * b + ti02 * c)
      w2.unsafe_set(i, ti10 * a + ti11 * b + ti12 * c)
      w3.unsafe_set(i, ti20 * a + ti21 * b + ti22 * c)
    }

    let gh = gamma / h
    let ah = alpha / h
    let bh = beta / h
    let mut newton_ok = false
    let mut newton_iters = 0
    let mut prev_norm = 1.0e300
    for it = 0; it < 7; it = it + 1 {
      newton_iters = it + 1
      for i = 0; i < n; i = i + 1 {
        let yi = y.unsafe_get(i)
        y1.unsafe_set(i, yi + z1.unsafe_get(i))
        y2.unsafe_set(i, yi + z2.unsafe_get(i))
        y3.unsafe_set(i, yi + z3.unsafe_get(i))
      }
      let f1 = f(t + c1 * h, y1)
      let f2 = f(t + c2 * h, y2)
      let f3 = f(t + c3 * h, y3)
      n_fev += 3
      // Decoupled RHS: G - h^-1 * Lambda * W, where G = T^-1 * F
      for i = 0; i < n; i = i + 1 {
        let f1i = f1.unsafe_get(i)
        let f2i = f2.unsafe_get(i)
        let f3i = f3.unsafe_get(i)
        let g1 = ti00 * f1i + ti01 * f2i + ti02 * f3i
        let g2 = ti10 * f1i + ti11 * f2i + ti12 * f3i
        let g3 = ti20 * f1i + ti21 * f2i + ti22 * f3i
        let w1i = w1.unsafe_get(i)
        let w2i = w2.unsafe_get(i)
        let w3i = w3.unsafe_get(i)
        rhs1.unsafe_set(i, g1 - gh * w1i)
        rhs2.unsafe_set(i, g2 - (ah * w2i - bh * w3i))
        rhs3.unsafe_set(i, g3 - (bh * w2i + ah * w3i))
      }
      real_lu_solve_into(lu_r, perm_r, rhs1, dw1, n)
      complex_lu_solve_into(lu_cr, lu_ci, perm_c, rhs2, rhs3, dw2, dw3, n)
      let mut step_norm_sq = 0.0
      for i = 0; i < n; i = i + 1 {
        let d1 = dw1.unsafe_get(i)
        let d2 = dw2.unsafe_get(i)
        let d3 = dw3.unsafe_get(i)
        w1.unsafe_set(i, w1.unsafe_get(i) + d1)
        w2.unsafe_set(i, w2.unsafe_get(i) + d2)
        w3.unsafe_set(i, w3.unsafe_get(i) + d3)
        // Transform dW -> dZ = T * dW and update Z
        let dz1 = t00 * d1 + t01 * d2 + t02 * d3
        let dz2 = t10 * d1 + t11 * d2 + t12 * d3
        let dz3 = t20 * d1 + t21 * d2 + t22 * d3
        let nz1 = z1.unsafe_get(i) + dz1
        let nz2 = z2.unsafe_get(i) + dz2
        let nz3 = z3.unsafe_get(i) + dz3
        z1.unsafe_set(i, nz1)
        z2.unsafe_set(i, nz2)
        z3.unsafe_set(i, nz3)
        let yi = y.unsafe_get(i)
        let sc1 = atol + rtol * @cmp.maximum(yi.abs(), (yi + nz1).abs())
        let sc2 = atol + rtol * @cmp.maximum(yi.abs(), (yi + nz2).abs())
        let sc3 = atol + rtol * @cmp.maximum(yi.abs(), (yi + nz3).abs())
        let r1 = dz1 / sc1
        let r2 = dz2 / sc2
        let r3 = dz3 / sc3
        step_norm_sq += r1 * r1 + r2 * r2 + r3 * r3
      }
      let norm = (step_norm_sq * inv_3n).sqrt()
      if !@numeric.is_finite(norm) {
        break
      }
      if norm < 0.01 {
        newton_ok = true
        break
      }
      if it > 0 && norm >= prev_norm {
        break
      }
      prev_norm = norm
    }
    if !newton_ok {
      if !jac_fresh {
        forward_jac_into(f, t, y, f0, z_pert, jac, n)
        n_fev += n
        jac_fresh = true
        jac_age = 0
        lu_valid = false
        continue
      }
      if lu_h != h {
        lu_valid = false
        continue
      }
      h *= 0.5
      lu_valid = false
      continue
    }

    // L-stable embedded error reusing ALREADY-FACTORED real LU `(gamma/h * I - J)`:
    // (gamma/h * I - J) * err = f0 + (gamma/h) * (e1*Z1 + e2*Z2 + e3*Z3)
    for i = 0; i < n; i = i + 1 {
      err_rhs.unsafe_set(
        i,
        f0.unsafe_get(i) +
        gh * (e1 * z1.unsafe_get(i) + e2 * z2.unsafe_get(i) + e3 * z3.unsafe_get(i)),
      )
    }
    real_lu_solve_into(lu_r, perm_r, err_rhs, err_vec, n)
    let mut err_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let yi = y.unsafe_get(i)
      let yn_i = yi + z3.unsafe_get(i)
      let sc = atol + rtol * @cmp.maximum(yi.abs(), yn_i.abs())
      let r = err_vec.unsafe_get(i) / sc
      err_sq += r * r
    }
    let err_norm = (err_sq * inv_n).sqrt()
    if err_norm <= 1.0 || h.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
      t += h
      for i = 0; i < n; i = i + 1 {
        y.unsafe_set(i, y.unsafe_get(i) + z3.unsafe_get(i))
        prev_z1.unsafe_set(i, z1.unsafe_get(i))
        prev_z2.unsafe_set(i, z2.unsafe_get(i))
        prev_z3.unsafe_set(i, z3.unsafe_get(i))
      }
      h_prev = h
      has_prev_step = true
      f0 = f(t, y)
      n_fev += 1
      jac_fresh = false
      jac_age += 1
      if newton_iters >= 5 {
        // Slow convergence -> force Jacobian refresh on next step
        jac_age = 10
      }
      ts.push(t)
      ys.push(y.copy())
      n_steps += 1
      let factor = if err_norm == 0.0 {
        4.0
      } else {
        @numeric.clamp(0.9 * @math.pow(err_norm, -0.25), 0.2, 4.0)
      }
      let h_new = h * factor
      // Hold step size equal to lu_h when ratio is in [1.0, 1.2] to maximize LU reuse
      if lu_valid && h_new / lu_h >= 1.0 && h_new / lu_h <= 1.2 {
        h = lu_h
      } else {
        h = h_new
      }
    } else {
      let factor = @numeric.clamp(0.9 * @math.pow(err_norm, -0.25), 0.1, 0.5)
      h *= factor
    }
  }
  {
    t: ts,
    y: ys,
    n_fev,
    n_steps,
    event_t: None,
    event_y: None,
    success,
  }
}

///|
/// Result of two-point boundary value problem solver `solve_bvp`.
#derive(Debug)
pub struct BvpSolution {
  x : Array[Double]
  y : Array[Array[Double]]
  max_residual : Double
  n_iter : Int
  success : Bool
}

///|
/// Solves a two-point boundary value problem `y'(x) = f(x, y)` on `[x_0, x_{m-1}]`
/// subject to boundary conditions `bc(y(x_0), y(x_{m-1})) = 0` using 4th-order
/// Lobatto IIIA (Simpson-Hermite) collocation with chain-rule sparse Jacobian,
/// simplified-Newton frozen-LU reuse, and adaptive mesh refinement.
pub fn solve_bvp(
  f : (Double, Array[Double]) -> Array[Double],
  bc : (Array[Double], Array[Double]) -> Array[Double],
  x_mesh : Array[Double],
  y_init : Array[Array[Double]],
  tol? : Double = 1.0e-6,
  max_nodes? : Int = 400,
  max_iter? : Int = 30,
) -> BvpSolution raise @numeric.NumericError {
  let mut x = x_mesh.copy()
  let mut m = x.length()
  if m < 2 || y_init.length() != m || y_init[0].is_empty() {
    raise @numeric.InvalidDimension("solve_bvp: invalid initial mesh or y_init")
  }
  let n = y_init[0].length()
  if bc(y_init[0], y_init[m - 1]).length() != n {
    raise @numeric.InvalidDimension("solve_bvp: bc residual length must equal state dimension")
  }
  for k = 0; k + 1 < m; k = k + 1 {
    if x[k + 1] <= x[k] {
      raise @numeric.InvalidInput("solve_bvp: x_mesh must be strictly increasing")
    }
  }
  let mut y = Array::makei(m, fn(k) { y_init[k].copy() })
  let mut total_iter = 0
  let mut final_res = 0.0
  let mut success = false

  // Up to 4 mesh-refinement rounds
  for _round = 0; _round < 4; _round = _round + 1 {
    let total_vars = m * n
    // Evaluate residual AND return cached (y_nodes, f_nodes, y_mids, f_mids) so Jacobian reuses them!
    let eval_state = fn(
      flat : Array[Double],
    ) -> (Array[Double], Array[Array[Double]], Array[Array[Double]], Array[Array[Double]], Array[Array[Double]]) {
      let res = Array::make(total_vars, 0.0)
      let y_nodes : Array[Array[Double]] = Array::makei(m, fn(k) {
        let base = k * n
        Array::makei(n, fn(i) { flat.unsafe_get(base + i) })
      })
      let f_nodes : Array[Array[Double]] = Array::makei(m, fn(k) {
        f(x.unsafe_get(k), y_nodes.unsafe_get(k))
      })
      let y_mids : Array[Array[Double]] = Array(capacity=m - 1)
      let f_mids : Array[Array[Double]] = Array(capacity=m - 1)
      for k = 0; k < m - 1; k = k + 1 {
        let hk = x.unsafe_get(k + 1) - x.unsafe_get(k)
        let xm = 0.5 * (x.unsafe_get(k) + x.unsafe_get(k + 1))
        let yk = y_nodes.unsafe_get(k)
        let yk1 = y_nodes.unsafe_get(k + 1)
        let fk = f_nodes.unsafe_get(k)
        let fk1 = f_nodes.unsafe_get(k + 1)
        let y_mid = Array::make(n, 0.0)
        for i = 0; i < n; i = i + 1 {
          y_mid.unsafe_set(
            i,
            0.5 * (yk.unsafe_get(i) + yk1.unsafe_get(i)) -
            0.125 * hk * (fk1.unsafe_get(i) - fk.unsafe_get(i)),
          )
        }
        let f_mid = f(xm, y_mid)
        y_mids.push(y_mid)
        f_mids.push(f_mid)
        let h6 = hk / 6.0
        let base = k * n
        for i = 0; i < n; i = i + 1 {
          res.unsafe_set(
            base + i,
            yk1.unsafe_get(i) -
            yk.unsafe_get(i) -
            h6 * (fk.unsafe_get(i) + 4.0 * f_mid.unsafe_get(i) + fk1.unsafe_get(i)),
          )
        }
      }
      let bc_val = bc(y_nodes.unsafe_get(0), y_nodes.unsafe_get(m - 1))
      let bc_base = (m - 1) * n
      for i = 0; i < n; i = i + 1 {
        res.unsafe_set(bc_base + i, bc_val.unsafe_get(i))
      }
      (res, y_nodes, f_nodes, y_mids, f_mids)
    }

    let flat = Array::make(total_vars, 0.0)
    for k = 0; k < m; k = k + 1 {
      let yk = y.unsafe_get(k)
      for i = 0; i < n; i = i + 1 {
        flat.unsafe_set(k * n + i, yk.unsafe_get(i))
      }
    }
    let (r0, yn0, fn0, ym0, fm0) = eval_state(flat)
    let mut r = r0
    let mut y_nodes = yn0
    let mut f_nodes = fn0
    let mut y_mids = ym0
    let mut f_mids = fm0
    let mut r_norm = 0.0
    for i = 0; i < total_vars; i = i + 1 {
      let a = r.unsafe_get(i).abs()
      if a > r_norm { r_norm = a }
    }

    // Reusable scratch for chain-rule Jacobian & simplified-Newton frozen-LU reuse
    let z_pert = Array::make(n, 0.0)
    let j_nodes = FixedArray::make(m * n * n, 0.0)
    let j_mid = FixedArray::make(n * n, 0.0)
    let neg_r = Array::make(total_vars, 0.0)
    let cand = Array::make(total_vars, 0.0)
    let mut cached_lu : @sparse.SparseLuFactor? = None
    let mut lu_reuses = 0

    let build_bvp_lu = fn(
      cur_yn : Array[Array[Double]],
      cur_fn : Array[Array[Double]],
      cur_ym : Array[Array[Double]],
      cur_fm : Array[Array[Double]],
      cur_r : Array[Double],
    ) -> @sparse.SparseLuFactor raise @numeric.NumericError {
      let nn = n * n
      // 1. Compute per-node df/dy(x_k, y_k) ONCE for k = 0..m-1
      for k = 0; k < m; k = k + 1 {
        let yk = cur_yn.unsafe_get(k)
        let fk = cur_fn.unsafe_get(k)
        let xk = x.unsafe_get(k)
        for i = 0; i < n; i = i + 1 {
          z_pert.unsafe_set(i, yk.unsafe_get(i))
        }
        let base_j = k * nn
        for col = 0; col < n; col = col + 1 {
          let yc = yk.unsafe_get(col)
          let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, yc.abs())
          z_pert.unsafe_set(col, yc + eps)
          let fp = f(xk, z_pert)
          z_pert.unsafe_set(col, yc)
          let inv_e = 1.0 / eps
          for row = 0; row < n; row = row + 1 {
            j_nodes.unsafe_set(
              base_j + row * n + col,
              (fp.unsafe_get(row) - fk.unsafe_get(row)) * inv_e,
            )
          }
        }
      }
      // 2. Assemble exact chain-rule Lobatto IIIA block-bidiagonal Jacobian into COO -> CSR
      let coo = @sparse.CooMatrix::new(total_vars, total_vars)
      for k = 0; k < m - 1; k = k + 1 {
        let hk = x.unsafe_get(k + 1) - x.unsafe_get(k)
        let xm = 0.5 * (x.unsafe_get(k) + x.unsafe_get(k + 1))
        let ymk = cur_ym.unsafe_get(k)
        let fmk = cur_fm.unsafe_get(k)
        forward_jac_into(f, xm, ymk, fmk, z_pert, j_mid, n)
        let h6 = hk / 6.0
        let h2_12 = hk * hk / 12.0
        let jk_off = k * nn
        let jk1_off = (k + 1) * nn
        let row_base = k * n
        let col0 = k * n
        let col1 = (k + 1) * n
        // dR_k/dy_k   = -I - (hk/6)*(J_k + 2*J_mid)   - (hk^2/12)*(J_mid * J_k)
        // dR_k/dy_k+1 =  I - (hk/6)*(J_k+1 + 2*J_mid) + (hk^2/12)*(J_mid * J_k+1)
        for row = 0; row < n; row = row + 1 {
          let r_off = row * n
          for col = 0; col < n; col = col + 1 {
            let mut prod0 = 0.0
            let mut prod1 = 0.0
            for s = 0; s < n; s = s + 1 {
              let jms = j_mid.unsafe_get(r_off + s)
              prod0 += jms * j_nodes.unsafe_get(jk_off + s * n + col)
              prod1 += jms * j_nodes.unsafe_get(jk1_off + s * n + col)
            }
            let jm_rc = j_mid.unsafe_get(r_off + col)
            let jk_rc = j_nodes.unsafe_get(jk_off + r_off + col)
            let jk1_rc = j_nodes.unsafe_get(jk1_off + r_off + col)
            let mut v0 = -h6 * (jk_rc + 2.0 * jm_rc) - h2_12 * prod0
            let mut v1 = -h6 * (jk1_rc + 2.0 * jm_rc) + h2_12 * prod1
            if row == col {
              v0 -= 1.0
              v1 += 1.0
            }
            if v0 != 0.0 {
              coo.push(row_base + row, col0 + col, v0)
            }
            if v1 != 0.0 {
              coo.push(row_base + row, col1 + col, v1)
            }
          }
        }
      }
      // 3. Boundary condition Jacobian rows (m-1)*n .. m*n-1 wrt node 0 and node m-1
      let y0_n = cur_yn.unsafe_get(0)
      let ym_n = cur_yn.unsafe_get(m - 1)
      let bc_base = (m - 1) * n
      for i = 0; i < n; i = i + 1 {
        z_pert.unsafe_set(i, y0_n.unsafe_get(i))
      }
      for col = 0; col < n; col = col + 1 {
        let yc = y0_n.unsafe_get(col)
        let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, yc.abs())
        z_pert.unsafe_set(col, yc + eps)
        let bcp = bc(z_pert, ym_n)
        z_pert.unsafe_set(col, yc)
        let inv_e = 1.0 / eps
        for row = 0; row < n; row = row + 1 {
          let v = (bcp.unsafe_get(row) - cur_r.unsafe_get(bc_base + row)) * inv_e
          if v != 0.0 {
            coo.push(bc_base + row, col, v)
          }
        }
      }
      for i = 0; i < n; i = i + 1 {
        z_pert.unsafe_set(i, ym_n.unsafe_get(i))
      }
      for col = 0; col < n; col = col + 1 {
        let yc = ym_n.unsafe_get(col)
        let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, yc.abs())
        z_pert.unsafe_set(col, yc + eps)
        let bcp = bc(y0_n, z_pert)
        z_pert.unsafe_set(col, yc)
        let inv_e = 1.0 / eps
        for row = 0; row < n; row = row + 1 {
          let v = (bcp.unsafe_get(row) - cur_r.unsafe_get(bc_base + row)) * inv_e
          if v != 0.0 {
            coo.push(bc_base + row, bc_base + col, v)
          }
        }
      }
      @sparse.sparse_lu(coo.to_csr())
    }

    // Damped Newton with frozen-LU reuse
    for _it = 0; _it < max_iter; _it = _it + 1 {
      if r_norm <= tol * 0.1 {
        break
      }
      total_iter += 1
      let mut used_cached = false
      let fac = match cached_lu {
        Some(f_lu) if lu_reuses < 4 => {
          used_cached = true
          f_lu
        }
        _ => {
          let f_lu = build_bvp_lu(y_nodes, f_nodes, y_mids, f_mids, r)
          cached_lu = Some(f_lu)
          lu_reuses = 0
          f_lu
        }
      }
      for i = 0; i < total_vars; i = i + 1 {
        neg_r.unsafe_set(i, -r.unsafe_get(i))
      }
      let mut delta = fac.solve(neg_r)
      // Backtracking line search (refresh Jacobian if frozen LU step doesn't decrease well)
      let mut alpha = 1.0
      let mut accepted = false
      for _ls = 0; _ls < 10; _ls = _ls + 1 {
        for i = 0; i < total_vars; i = i + 1 {
          cand.unsafe_set(i, flat.unsafe_get(i) + alpha * delta.unsafe_get(i))
        }
        let (rc, yn_c, fn_c, ym_c, fm_c) = eval_state(cand)
        let mut rc_norm = 0.0
        for i = 0; i < total_vars; i = i + 1 {
          let a = rc.unsafe_get(i).abs()
          if a > rc_norm { rc_norm = a }
        }
        if rc_norm < r_norm || alpha < 1.0e-3 {
          if used_cached && (alpha < 1.0 || rc_norm >= 0.5 * r_norm) {
            // Frozen LU slowed down -> recompute fresh LU next iteration
            cached_lu = None
          } else if used_cached {
            lu_reuses += 1
          }
          for i = 0; i < total_vars; i = i + 1 {
            flat.unsafe_set(i, cand.unsafe_get(i))
          }
          r = rc
          y_nodes = yn_c
          f_nodes = fn_c
          y_mids = ym_c
          f_mids = fm_c
          r_norm = rc_norm
          accepted = true
          break
        }
        // If first try with frozen LU failed to decrease, immediately refresh LU once!
        if used_cached && _ls == 0 {
          let fresh_lu = build_bvp_lu(y_nodes, f_nodes, y_mids, f_mids, r)
          cached_lu = Some(fresh_lu)
          lu_reuses = 0
          used_cached = false
          delta = fresh_lu.solve(neg_r)
          alpha = 1.0
          continue
        }
        alpha *= 0.5
      }
      if !accepted {
        break
      }
    }
    // Unpack solution
    for k = 0; k < m; k = k + 1 {
      let yk = y.unsafe_get(k)
      let yn_k = y_nodes.unsafe_get(k)
      for i = 0; i < n; i = i + 1 {
        yk.unsafe_set(i, yn_k.unsafe_get(i))
      }
    }
    // Check 4th-order cubic Hermite collocation residual at quarter points (reusing f_nodes!)
    let mut max_colloc = r_norm
    let refine : Array[Bool] = Array::make(m - 1, false)
    let mut n_refine = 0
    let yq = Array::make(n, 0.0)
    let ypq = Array::make(n, 0.0)
    for k = 0; k < m - 1; k = k + 1 {
      let hk = x.unsafe_get(k + 1) - x.unsafe_get(k)
      let yk = y.unsafe_get(k)
      let yk1 = y.unsafe_get(k + 1)
      let fk = f_nodes.unsafe_get(k)
      let fk1 = f_nodes.unsafe_get(k + 1)
      let xq = x.unsafe_get(k) + 0.25 * hk
      let inv_hk = 1.0 / hk
      for i = 0; i < n; i = i + 1 {
        let a0 = yk.unsafe_get(i)
        let a1 = yk1.unsafe_get(i)
        let d0 = hk * fk.unsafe_get(i)
        let d1 = hk * fk1.unsafe_get(i)
        yq.unsafe_set(
          i,
          (27.0 / 32.0) * a0 + (9.0 / 64.0) * d0 + (5.0 / 32.0) * a1 - (3.0 / 64.0) * d1,
        )
        ypq.unsafe_set(
          i,
          ((-9.0 / 8.0) * a0 + (3.0 / 16.0) * d0 + (9.0 / 8.0) * a1 - (5.0 / 16.0) * d1) *
          inv_hk,
        )
      }
      let fq = f(xq, yq)
      let mut seg_err = 0.0
      for i = 0; i < n; i = i + 1 {
        let e = hk * (ypq.unsafe_get(i) - fq.unsafe_get(i)).abs() /
          @cmp.maximum(1.0, yq.unsafe_get(i).abs())
        if e > seg_err { seg_err = e }
      }
      if seg_err > max_colloc { max_colloc = seg_err }
      if seg_err > tol {
        refine.unsafe_set(k, true)
        n_refine += 1
      }
    }
    final_res = max_colloc
    if max_colloc <= tol {
      success = true
      break
    }
    if n_refine == 0 || m + n_refine > max_nodes {
      break
    }
    // Insert midpoints into intervals exceeding tolerance (reusing y_mids!)
    let new_x : Array[Double] = Array(capacity=m + n_refine)
    let new_y : Array[Array[Double]] = Array(capacity=m + n_refine)
    for k = 0; k < m - 1; k = k + 1 {
      new_x.push(x.unsafe_get(k))
      new_y.push(y.unsafe_get(k).copy())
      if refine.unsafe_get(k) {
        new_x.push(0.5 * (x.unsafe_get(k) + x.unsafe_get(k + 1)))
        new_y.push(y_mids.unsafe_get(k).copy())
      }
    }
    new_x.push(x.unsafe_get(m - 1))
    new_y.push(y.unsafe_get(m - 1).copy())
    x = new_x
    y = new_y
    m = x.length()
  }
  { x, y, max_residual: final_res, n_iter: total_iter, success }
}

///|
/// Result of index-1 Differential-Algebraic Equation (DAE) solver `solve_dae`.
#derive(Debug)
pub struct DaeSolution {
  t : Array[Double]
  y : Array[Array[Double]]
  yp : Array[Array[Double]]
  n_steps : Int
  success : Bool
}

///|
/// Solves an implicit index-1 DAE system `F(t, y, y') = 0` from `t0` to `t1` given consistent
/// initial conditions `(y0, yp0)` satisfying `F(t0, y0, yp0) ≈ 0`, using variable-step BDF1/BDF2
/// with modified Newton (cached LU across iterations & steps) and predictor-corrector
/// divided-difference local truncation error estimation.
pub fn solve_dae(
  residual_fn : (Double, Array[Double], Array[Double]) -> Array[Double],
  y0 : Array[Double],
  yp0 : Array[Double],
  t0 : Double,
  t1 : Double,
  rtol? : Double = 1.0e-6,
  atol? : Double = 1.0e-9,
  h_init? : Double,
  max_steps? : Int = 5000,
) -> DaeSolution raise @numeric.NumericError {
  let n = y0.length()
  if n == 0 || yp0.length() != n {
    raise @numeric.InvalidDimension("solve_dae: y0 and yp0 must have equal non-zero length")
  }
  if t1 == t0 {
    return { t: [t0], y: [y0.copy()], yp: [yp0.copy()], n_steps: 0, success: true }
  }
  let dir = if t1 >= t0 { 1.0 } else { -1.0 }
  let span = (t1 - t0).abs()
  let mut h = match h_init {
    Some(hi) => dir * @cmp.minimum(hi.abs(), span)
    None => dir * @cmp.minimum(span * 0.01, 1.0e-3)
  }
  let mut t = t0
  let mut y = y0.copy()
  let mut yp = yp0.copy()
  let mut y_prev = y0.copy()
  let mut h_prev = 0.0
  let mut has_prev = false

  let ts : Array[Double] = [t]
  let ys : Array[Array[Double]] = [y.copy()]
  let yps : Array[Array[Double]] = [yp.copy()]
  let mut n_steps = 0
  let mut success = false
  let inv_n = 1.0 / n.to_double()

  // Reusable scratch buffers and cached LU across Newton iterations & steps
  let lu_mat = FixedArray::make(n * n, 0.0)
  let lu_perm = FixedArray::make(n, 0)
  let mut lu_valid = false
  let mut lu_alpha = 0.0
  let mut lu_age = 0
  let y_work = Array::make(n, 0.0)
  let yp_work = Array::make(n, 0.0)
  let neg_r = FixedArray::make(n, 0.0)
  let dy = FixedArray::make(n, 0.0)
  let beta_buf = FixedArray::make(n, 0.0)
  let y_pred = Array::make(n, 0.0)

  let build_dae_lu = fn(
    t_next : Double,
    alpha : Double,
    yn : Array[Double],
    ypn : Array[Double],
    r0 : Array[Double],
  ) -> Bool {
    for i = 0; i < n; i = i + 1 {
      y_work.unsafe_set(i, yn.unsafe_get(i))
      yp_work.unsafe_set(i, ypn.unsafe_get(i))
    }
    for col = 0; col < n; col = col + 1 {
      let yc = yn.unsafe_get(col)
      let ypc = ypn.unsafe_get(col)
      let eps = @numeric.SQRT_EPS * @cmp.maximum(1.0, yc.abs())
      y_work.unsafe_set(col, yc + eps)
      yp_work.unsafe_set(col, ypc + alpha * eps)
      let rp = residual_fn(t_next, y_work, yp_work)
      y_work.unsafe_set(col, yc)
      yp_work.unsafe_set(col, ypc)
      let inv_e = 1.0 / eps
      for row = 0; row < n; row = row + 1 {
        lu_mat.unsafe_set(
          row * n + col,
          (rp.unsafe_get(row) - r0.unsafe_get(row)) * inv_e,
        )
      }
    }
    real_lu_factor(lu_mat, lu_perm, n)
  }

  let solve_bdf_step = fn(
    t_next : Double,
    alpha : Double,
    beta : FixedArray[Double],
    y_guess : Array[Double],
  ) -> (Bool, Array[Double], Array[Double]) {
    let yn = y_guess.copy()
    let ypn = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      ypn.unsafe_set(i, alpha * yn.unsafe_get(i) + beta.unsafe_get(i))
    }
    let mut refreshed = false
    let mut prev_step_err = 1.0e300
    let mut converged = false
    for it = 0; it < 10; it = it + 1 {
      let r = residual_fn(t_next, yn, ypn)
      let mut res_max = 0.0
      for i = 0; i < n; i = i + 1 {
        let ri = r.unsafe_get(i)
        neg_r.unsafe_set(i, -ri)
        let e = ri.abs() / (atol + rtol * @cmp.maximum(1.0, yn.unsafe_get(i).abs()))
        if e > res_max { res_max = e }
      }
      if res_max < 1.0e-3 {
        converged = true
        break
      }
      let ratio_a = if lu_valid && lu_alpha != 0.0 { alpha / lu_alpha } else { 0.0 }
      let need_lu = !lu_valid ||
        lu_age >= 8 ||
        ratio_a < 0.7 ||
        ratio_a > 1.3
      if need_lu {
        if !build_dae_lu(t_next, alpha, yn, ypn, r) {
          lu_valid = false
          return (false, yn, ypn)
        }
        lu_valid = true
        lu_alpha = alpha
        lu_age = 0
        refreshed = true
      }
      real_lu_solve_into(lu_mat, lu_perm, neg_r, dy, n)
      let mut step_err = 0.0
      for i = 0; i < n; i = i + 1 {
        let di = dy.unsafe_get(i)
        let nyi = yn.unsafe_get(i) + di
        yn.unsafe_set(i, nyi)
        ypn.unsafe_set(i, alpha * nyi + beta.unsafe_get(i))
        let sc = atol + rtol * @cmp.maximum(1.0, nyi.abs())
        let e = di.abs() / sc
        if e > step_err { step_err = e }
      }
      if !@numeric.is_finite(step_err) {
        lu_valid = false
        return (false, yn, ypn)
      }
      if step_err < 0.05 {
        converged = true
        break
      }
      if it > 0 && step_err > 0.7 * prev_step_err {
        if !refreshed {
          // Stale LU slowed Newton: force fresh Jacobian & LU on next iteration
          lu_valid = false
          refreshed = true
          prev_step_err = 1.0e300
          continue
        } else {
          return (false, yn, ypn)
        }
      }
      prev_step_err = step_err
    }
    if converged {
      lu_age += 1
    }
    (converged, yn, ypn)
  }

  while n_steps < max_steps {
    let rem = t1 - t
    if rem.abs() <= 1.0e-14 * @cmp.maximum(1.0, span) {
      success = true
      break
    }
    if dir * (t + h - t1) > 0.0 {
      h = rem
    }
    if h.abs() < 1.0e-15 * @cmp.maximum(1.0, span) {
      break
    }
    let t_next = t + h
    // Quadratic Hermite predictor when previous step is available, else linear tangent predictor
    let (alpha, c_lte) = if has_prev {
      let r_step = h / h_prev
      let r2 = r_step * r_step
      for i = 0; i < n; i = i + 1 {
        let yi = y.unsafe_get(i)
        let ypi = yp.unsafe_get(i)
        y_pred.unsafe_set(
          i,
          yi + h * ypi + r2 * (y_prev.unsafe_get(i) - yi + h_prev * ypi),
        )
      }
      let a = (1.0 + 2.0 * r_step) / (h * (1.0 + r_step))
      let c1 = -(1.0 + r_step) / h
      let c2 = r2 / (h * (1.0 + r_step))
      for i = 0; i < n; i = i + 1 {
        beta_buf.unsafe_set(i, c1 * y.unsafe_get(i) + c2 * y_prev.unsafe_get(i))
      }
      // Exact variable-step BDF2 LTE ratio to quadratic Hermite predictor error: (1+r)/(2+3r)
      (a, (1.0 + r_step) / (2.0 + 3.0 * r_step))
    } else {
      let inv_h = 1.0 / h
      for i = 0; i < n; i = i + 1 {
        y_pred.unsafe_set(i, y.unsafe_get(i) + h * yp.unsafe_get(i))
        beta_buf.unsafe_set(i, -y.unsafe_get(i) * inv_h)
      }
      (inv_h, 0.5)
    }
    let (ok, yn, ypn) = solve_bdf_step(t_next, alpha, beta_buf, y_pred)
    if !ok {
      h *= 0.5
      lu_valid = false
      continue
    }
    // Predictor-corrector divided-difference LTE estimate (zero extra nonlinear solves!)
    let mut err_sq = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = c_lte * (yn.unsafe_get(i) - y_pred.unsafe_get(i))
      let sc = atol +
        rtol * @cmp.maximum(y.unsafe_get(i).abs(), yn.unsafe_get(i).abs())
      let ratio = diff / sc
      err_sq += ratio * ratio
    }
    let err_norm = (err_sq * inv_n).sqrt()
    if err_norm <= 1.0 || h.abs() <= 1.0e-13 * @cmp.maximum(1.0, span) {
      y_prev = y
      h_prev = h
      has_prev = true
      t = t_next
      y = yn
      yp = ypn
      ts.push(t)
      ys.push(y.copy())
      yps.push(yp.copy())
      n_steps += 1
      let factor = if err_norm == 0.0 {
        2.0
      } else {
        @numeric.clamp(0.9 * @math.pow(err_norm, -1.0 / 3.0), 0.3, 2.0)
      }
      h *= factor
    } else {
      let factor = @numeric.clamp(0.9 * @math.pow(err_norm, -1.0 / 3.0), 0.1, 0.5)
      h *= factor
    }
  }
  { t: ts, y: ys, yp: yps, n_steps, success }
}
