///|
/// Polynomial algebra, least-squares fitting, all complex roots (companion eigenvalues +
/// Aberth-Ehrlich cubic polishing), and Chebyshev polynomial approximation.
/// Convention: coefficients are in ascending power order `[c0, c1, ..., cd]` representing
/// `p(x) = c0 + c1*x + ... + cd*x^d`.

///|
fn trim_poly(coeffs : Array[Double]) -> Array[Double] {
  let mut end = coeffs.length()
  while end > 1 && coeffs[end - 1].abs() == 0.0 {
    end -= 1
  }
  if end == 0 {
    return [0.0]
  }
  Array::makei(end, fn(i) { coeffs[i] })
}

///|
/// Evaluates polynomial `p(x) = sum_{k=0}^d c[k] * x^k` via Horner's method.
pub fn poly_eval(coeffs : Array[Double], x : Double) -> Double {
  let n = coeffs.length()
  if n == 0 {
    return 0.0
  }
  let mut acc = coeffs.unsafe_get(n - 1)
  for k = n - 2; k >= 0; k = k - 1 {
    acc = acc * x + coeffs.unsafe_get(k)
  }
  acc
}

///|
/// Evaluates polynomial `p(z)` at a complex argument `z` via unboxed Horner's method.
pub fn poly_eval_complex(
  coeffs : Array[Double],
  z : @complex.Complex,
) -> @complex.Complex {
  let n = coeffs.length()
  if n == 0 {
    return @complex.Complex::zero()
  }
  let zr = z.re
  let zi = z.im
  let mut ar = coeffs.unsafe_get(n - 1)
  let mut ai = 0.0
  for k = n - 2; k >= 0; k = k - 1 {
    let nr = ar * zr - ai * zi + coeffs.unsafe_get(k)
    let ni = ar * zi + ai * zr
    ar = nr
    ai = ni
  }
  @complex.Complex::new(ar, ai)
}

///|
/// Computes the `order`-th derivative of a polynomial (ascending coefficients).
pub fn poly_deriv(
  coeffs : Array[Double],
  order? : Int = 1,
) -> Array[Double] raise @numeric.NumericError {
  if order < 0 {
    raise @numeric.InvalidInput("poly_deriv: order must be >= 0")
  }
  let mut cur = coeffs.copy()
  for _o = 0; _o < order; _o = _o + 1 {
    let n = cur.length()
    if n <= 1 {
      return [0.0]
    }
    cur = Array::makei(n - 1, fn(i) { cur[i + 1] * (i + 1).to_double() })
  }
  trim_poly(cur)
}

///|
/// Computes the antiderivative of a polynomial with integration constant `c0`.
pub fn poly_integ(coeffs : Array[Double], c0? : Double = 0.0) -> Array[Double] {
  let n = coeffs.length()
  let out = Array::make(n + 1, 0.0)
  out[0] = c0
  for i = 0; i < n; i = i + 1 {
    out[i + 1] = coeffs[i] / (i + 1).to_double()
  }
  trim_poly(out)
}

///|
/// Polynomial addition `p + q`.
pub fn poly_add(p : Array[Double], q : Array[Double]) -> Array[Double] {
  let n = @cmp.maximum(p.length(), q.length())
  let out = Array::make(n, 0.0)
  for i = 0; i < p.length(); i = i + 1 {
    out[i] = out[i] + p[i]
  }
  for i = 0; i < q.length(); i = i + 1 {
    out[i] = out[i] + q[i]
  }
  trim_poly(out)
}

///|
/// Polynomial multiplication `p * q`.
pub fn poly_mul(p : Array[Double], q : Array[Double]) -> Array[Double] {
  if p.is_empty() || q.is_empty() {
    return [0.0]
  }
  let out = Array::make(p.length() + q.length() - 1, 0.0)
  for i = 0; i < p.length(); i = i + 1 {
    let pi = p[i]
    for j = 0; j < q.length(); j = j + 1 {
      out[i + j] = out[i + j] + pi * q[j]
    }
  }
  trim_poly(out)
}

///|
/// Polynomial Euclidean division returning `(quotient, remainder)` satisfying `p = q * divisor + r`.
pub fn poly_div(
  p : Array[Double],
  divisor : Array[Double],
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let d = trim_poly(divisor)
  let deg_d = d.length() - 1
  if deg_d == 0 && d[0].abs() == 0.0 {
    raise @numeric.InvalidInput("poly_div: division by zero polynomial")
  }
  let rem = trim_poly(p)
  let deg_p = rem.length() - 1
  if deg_p < deg_d {
    return ([0.0], rem)
  }
  let q = Array::make(deg_p - deg_d + 1, 0.0)
  let lead_d = d[deg_d]
  for k = deg_p - deg_d; k >= 0; k = k - 1 {
    let coeff = rem[k + deg_d] / lead_d
    q[k] = coeff
    for j = 0; j <= deg_d; j = j + 1 {
      rem[k + j] = rem[k + j] - coeff * d[j]
    }
  }
  (trim_poly(q), trim_poly(rem))
}

///|
/// Least-squares polynomial regression of degree `degree` fitting `(x, y)` using a
/// centered & scaled Vandermonde matrix for numerical stability, returned in ascending order `[c0..cd]`.
pub fn poly_fit(
  x : Array[Double],
  y : Array[Double],
  degree : Int,
) -> Array[Double] raise @numeric.NumericError {
  let n = x.length()
  if n == 0 || n != y.length() {
    raise @numeric.InvalidDimension("poly_fit: x and y must have equal non-zero length")
  }
  if degree < 0 {
    raise @numeric.InvalidInput("poly_fit: degree must be >= 0")
  }
  // Center and scale x to [-1, 1] via u = (x - mid) / scale
  let mut xmin = x[0]
  let mut xmax = x[0]
  for xi in x {
    if xi < xmin { xmin = xi }
    if xi > xmax { xmax = xi }
  }
  let mid = 0.5 * (xmin + xmax)
  let scale = if (xmax - xmin).abs() > 1.0e-15 { 0.5 * (xmax - xmin) } else { 1.0 }
  let m = degree + 1
  let v = @matrix.Matrix::zeros(n, m)
  for i = 0; i < n; i = i + 1 {
    let u = (x[i] - mid) / scale
    let mut pw = 1.0
    for j = 0; j < m; j = j + 1 {
      v.unsafe_set(i, j, pw)
      pw *= u
    }
  }
  let fit_u = @linalg.lstsq(v, y).x
  // Convert p(u) = sum fit_u[k] * ((x - mid) / scale)^k back to monomial basis in x
  let mut poly = [0.0]
  let lin = [-mid / scale, 1.0 / scale]
  let mut basis = [1.0]
  for k = 0; k < m; k = k + 1 {
    let term = Array::makei(basis.length(), fn(i) { basis[i] * fit_u[k] })
    poly = poly_add(poly, term)
    if k + 1 < m {
      basis = poly_mul(basis, lin)
    }
  }
  // Ensure length is degree + 1
  while poly.length() < m {
    poly.push(0.0)
  }
  poly
}

///|
/// Finds all complex roots of a real polynomial `p(x) = sum_{k=0}^d c[k] * x^k`.
/// Uses exact formulas for `d <= 2`, and companion-matrix eigenvalues polished with
/// cubic-convergence Aberth-Ehrlich iterations for `d >= 3`.
pub fn poly_roots(
  coeffs : Array[Double],
) -> Array[@complex.Complex] raise @numeric.NumericError {
  let c = trim_poly(coeffs)
  // Strip leading/trailing zero roots at z = 0
  let mut zero_mult = 0
  while zero_mult < c.length() - 1 && c[zero_mult].abs() == 0.0 {
    zero_mult += 1
  }
  let roots : Array[@complex.Complex] = []
  for _z = 0; _z < zero_mult; _z = _z + 1 {
    roots.push(@complex.Complex::zero())
  }
  let d = c.length() - 1 - zero_mult
  if d <= 0 {
    return roots
  }
  let p = FixedArray::makei(d + 1, fn(i) { c.unsafe_get(i + zero_mult) })
  let lead = p.unsafe_get(d)
  if lead == 0.0 {
    return roots
  }
  let inv_lead = 1.0 / lead
  if @numeric.is_finite(inv_lead) {
    for i = 0; i < d; i = i + 1 {
      p.unsafe_set(i, p.unsafe_get(i) * inv_lead)
    }
  } else {
    for i = 0; i < d; i = i + 1 {
      p.unsafe_set(i, p.unsafe_get(i) / lead)
    }
  }
  p.unsafe_set(d, 1.0)
  if d == 1 {
    roots.push(@complex.Complex::from_real(-p.unsafe_get(0)))
    return roots
  }
  if d == 2 {
    let b = p.unsafe_get(1)
    let c0 = p.unsafe_get(0)
    let disc = b * b - 4.0 * c0
    if disc >= 0.0 {
      let sd = disc.sqrt()
      let r1 = if b >= 0.0 { -0.5 * (b + sd) } else { -0.5 * (b - sd) }
      let r2 = if r1.abs() > 0.0 { c0 / r1 } else { 0.0 }
      roots.push(@complex.Complex::from_real(r1))
      roots.push(@complex.Complex::from_real(r2))
    } else {
      let im = 0.5 * (-disc).sqrt()
      roots.push(@complex.Complex::new(-0.5 * b, im))
      roots.push(@complex.Complex::new(-0.5 * b, -im))
    }
    return roots
  }
  // Compute Bini (1996) upper convex hull (Newton polygon) radii for initial root estimates
  let hull_k : Array[Int] = []
  let hull_y : Array[Double] = []
  for k = 0; k <= d; k = k + 1 {
    let ak = p.unsafe_get(k).abs()
    if ak > 0.0 {
      let yk = @math.ln(ak)
      while hull_k.length() >= 2 {
        let len = hull_k.length()
        let k1 = hull_k[len - 2].to_double()
        let y1 = hull_y[len - 2]
        let k2 = hull_k[len - 1].to_double()
        let y2 = hull_y[len - 1]
        let k3 = k.to_double()
        // Keep upper hull: remove middle point if (k2, y2) lies on or below segment (k1, y1)-(k3, y3)
        if (y2 - y1) * (k3 - k1) <= (yk - y1) * (k2 - k1) {
          let _ = hull_k.pop()
          let _ = hull_y.pop()
        } else {
          break
        }
      }
      hull_k.push(k)
      hull_y.push(yk)
    }
  }
  let zr = FixedArray::make(d, 0.0)
  let zi = FixedArray::make(d, 0.0)
  let mut idx = 0
  let two_pi = 2.0 * @numeric.PI
  for h = 0; h < hull_k.length() - 1; h = h + 1 {
    let k0 = hull_k[h]
    let k1 = hull_k[h + 1]
    let m = k1 - k0
    let radius = @math.exp((hull_y[h] - hull_y[h + 1]) / m.to_double())
    let phase = 0.1234567 + 0.6180339887 * h.to_double()
    let mf = m.to_double()
    for j = 0; j < m; j = j + 1 {
      let ang = two_pi * j.to_double() / mf + phase
      zr.unsafe_set(idx, radius * @math.cos(ang))
      zi.unsafe_set(idx, radius * @math.sin(ang))
      idx += 1
    }
  }
  // Fallback if hull did not fill all d entries
  while idx < d {
    let ang = two_pi * idx.to_double() / d.to_double() + 0.1234567
    zr.unsafe_set(idx, @math.cos(ang))
    zi.unsafe_set(idx, @math.sin(ang))
    idx += 1
  }
  // Polish all roots simultaneously with Aberth-Ehrlich cubic iterations
  // using fused (p(z), p'(z)) Horner evaluation and 1/z reversal for |z| > 1.
  let df = d.to_double()
  let mut converged = false
  let pd = p.unsafe_get(d)
  let p0 = p.unsafe_get(0)
  for _iter = 0; _iter < 200; _iter = _iter + 1 {
    let mut max_step_sq = 0.0
    for i = 0; i < d; i = i + 1 {
      let x = zr.unsafe_get(i)
      let y = zi.unsafe_get(i)
      let r2 = x * x + y * y
      let mut ratio_r = 0.0
      let mut ratio_i = 0.0
      if r2 <= 1.0 {
        let mut pr = pd
        let mut pi = 0.0
        let mut dpr = 0.0
        let mut dpi = 0.0
        for k = d - 1; k >= 0; k = k - 1 {
          let ndpr = dpr * x - dpi * y + pr
          let ndpi = dpr * y + dpi * x + pi
          dpr = ndpr
          dpi = ndpi
          let npr = pr * x - pi * y + p.unsafe_get(k)
          let npi = pr * y + pi * x
          pr = npr
          pi = npi
        }
        let p2 = pr * pr + pi * pi
        if p2 <= 1.0e-30 {
          continue
        }
        let dp2 = dpr * dpr + dpi * dpi
        if dp2 <= 1.0e-60 {
          continue
        }
        let inv_dp2 = 1.0 / dp2
        ratio_r = (pr * dpr + pi * dpi) * inv_dp2
        ratio_i = (pi * dpr - pr * dpi) * inv_dp2
      } else {
        // Reversed polynomial q(w) = sum p[d - k] w^k where w = 1/z
        let inv_r2 = 1.0 / r2
        let wr = x * inv_r2
        let wi = -y * inv_r2
        let mut qr = p0
        let mut qi = 0.0
        let mut dqr = 0.0
        let mut dqi = 0.0
        for k = 1; k <= d; k = k + 1 {
          let ndqr = dqr * wr - dqi * wi + qr
          let ndqi = dqr * wi + dqi * wr + qi
          dqr = ndqr
          dqi = ndqi
          let nqr = qr * wr - qi * wi + p.unsafe_get(k)
          let nqi = qr * wi + qi * wr
          qr = nqr
          qi = nqi
        }
        let q2 = qr * qr + qi * qi
        if q2 <= 1.0e-30 {
          continue
        }
        // p(z)/p'(z) = z * q(w) / (d * q(w) - w * q'(w))
        let wdq_r = wr * dqr - wi * dqi
        let wdq_i = wr * dqi + wi * dqr
        let dr = df * qr - wdq_r
        let di = df * qi - wdq_i
        let d2 = dr * dr + di * di
        if d2 <= 1.0e-60 {
          continue
        }
        // num = z * q(w)
        let nr = x * qr - y * qi
        let ni = x * qi + y * qr
        let inv_d2 = 1.0 / d2
        ratio_r = (nr * dr + ni * di) * inv_d2
        ratio_i = (ni * dr - nr * di) * inv_d2
      }
      let mut sum_r = 0.0
      let mut sum_i = 0.0
      for j = 0; j < d; j = j + 1 {
        if j != i {
          let dx = x - zr.unsafe_get(j)
          let dy = y - zi.unsafe_get(j)
          let d2 = dx * dx + dy * dy
          if d2 > 1.0e-60 {
            let inv_d2 = 1.0 / d2
            sum_r += dx * inv_d2
            sum_i -= dy * inv_d2
          }
        }
      }
      // denom = 1 - ratio * sum
      let denom_r = 1.0 - (ratio_r * sum_r - ratio_i * sum_i)
      let denom_i = -(ratio_r * sum_i + ratio_i * sum_r)
      let denom2 = denom_r * denom_r + denom_i * denom_i
      let (step_r, step_i) = if denom2 > 1.0e-60 {
        let inv_denom2 = 1.0 / denom2
        (
          (ratio_r * denom_r + ratio_i * denom_i) * inv_denom2,
          (ratio_i * denom_r - ratio_r * denom_i) * inv_denom2,
        )
      } else {
        (ratio_r, ratio_i)
      }
      zr.unsafe_set(i, x - step_r)
      zi.unsafe_set(i, y - step_i)
      let scale2 = if r2 > 1.0 { r2 } else { 1.0 }
      let step_rel_sq = (step_r * step_r + step_i * step_i) / scale2
      if step_rel_sq > max_step_sq {
        max_step_sq = step_rel_sq
      }
    }
    if max_step_sq <= 1.0e-28 {
      converged = true
      break
    }
  }
  if !converged {
    // Fallback to companion matrix eigenvalues if Aberth-Ehrlich did not fully converge
    let comp = @matrix.Matrix::zeros(d, d)
    for i = 1; i < d; i = i + 1 {
      comp.unsafe_set(i, i - 1, 1.0)
    }
    for i = 0; i < d; i = i + 1 {
      comp.unsafe_set(i, d - 1, -p.unsafe_get(i))
    }
    let eig = @linalg.eig_values(comp)
    for i = 0; i < d; i = i + 1 {
      zr.unsafe_set(i, eig[i].re)
      zi.unsafe_set(i, eig[i].im)
    }
  }
  for i = 0; i < d; i = i + 1 {
    let re = zr.unsafe_get(i)
    let im = zi.unsafe_get(i)
    let clean_im = if im.abs() < 1.0e-13 * @cmp.maximum(1.0, re.abs()) {
      0.0
    } else {
      im
    }
    roots.push(@complex.Complex::new(re, clean_im))
  }
  roots
}

///|
/// Fits a Chebyshev expansion `sum_{k=0}^{n-1} c[k] T_k(u)` on `[a, b]` (`u = (2x - (a+b))/(b-a)`)
/// by evaluating `f` at the `n` Chebyshev nodes of the first kind.
pub fn chebyshev_fit(
  f : (Double) -> Double,
  n : Int,
  a? : Double = -1.0,
  b? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  if n <= 0 {
    raise @numeric.InvalidInput("chebyshev_fit: n must be > 0")
  }
  if a >= b {
    raise @numeric.InvalidInput("chebyshev_fit: requires a < b")
  }
  let mid = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let nf = n.to_double()
  let fvals = Array::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    let theta = @numeric.PI * (k.to_double() + 0.5) / nf
    fvals[k] = f(mid + half * @math.cos(theta))
  }
  if n == 1 {
    return [fvals[0]]
  }
  if n <= 16 {
    // Angle-addition recurrence avoids FFT setup for small n while calling cos only once per j
    let coeffs = Array::make(n, 0.0)
    let scale = 2.0 / nf
    let mut sum0 = 0.0
    for k = 0; k < n; k = k + 1 {
      sum0 += fvals[k]
    }
    coeffs[0] = 0.5 * scale * sum0
    for j = 1; j < n; j = j + 1 {
      let delta = @numeric.PI * j.to_double() / nf
      let c_step = @math.cos(delta)
      let s_step = @math.sin(delta)
      let mut ck = @math.cos(0.5 * delta)
      let mut sk = @math.sin(0.5 * delta)
      let mut sum = 0.0
      for k = 0; k < n; k = k + 1 {
        sum += fvals[k] * ck
        let next_c = ck * c_step - sk * s_step
        let next_s = sk * c_step + ck * s_step
        ck = next_c
        sk = next_s
      }
      coeffs[j] = scale * sum
    }
    return coeffs
  }
  // O(N log N) DCT-II via @fft.dct:
  // dct[j] = 2 * sum_{k=0}^{n-1} fvals[k] * cos(pi * j * (k + 0.5) / n)
  let spec = @fft.dct(fvals, ortho=false)
  let inv_n = 1.0 / nf
  spec[0] = 0.5 * inv_n * spec[0]
  for j = 1; j < n; j = j + 1 {
    spec[j] = inv_n * spec[j]
  }
  spec
}

///|
/// Evaluates a Chebyshev expansion `sum_{k=0}^{n-1} c[k] T_k(u)` on `[a, b]` via Clenshaw's recurrence.
pub fn chebyshev_eval(
  coeffs : Array[Double],
  x : Double,
  a? : Double = -1.0,
  b? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if a >= b {
    raise @numeric.InvalidInput("chebyshev_eval: requires a < b")
  }
  let n = coeffs.length()
  if n == 0 {
    return 0.0
  }
  if n == 1 {
    return coeffs[0]
  }
  let u = (2.0 * x - (a + b)) / (b - a)
  let two_u = 2.0 * u
  let mut b_k1 = 0.0
  let mut b_k2 = 0.0
  for k = n - 1; k >= 1; k = k - 1 {
    let b_k = two_u * b_k1 - b_k2 + coeffs[k]
    b_k2 = b_k1
    b_k1 = b_k
  }
  u * b_k1 - b_k2 + coeffs[0]
}
