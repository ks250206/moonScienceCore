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
  let mut acc = coeffs[n - 1]
  for k = n - 2; k >= 0; k = k - 1 {
    acc = acc * x + coeffs[k]
  }
  acc
}

///|
/// Evaluates polynomial `p(z)` at a complex argument `z` via Horner's method.
pub fn poly_eval_complex(
  coeffs : Array[Double],
  z : @complex.Complex,
) -> @complex.Complex {
  let n = coeffs.length()
  if n == 0 {
    return @complex.Complex::zero()
  }
  let mut acc = @complex.Complex::from_real(coeffs[n - 1])
  for k = n - 2; k >= 0; k = k - 1 {
    acc = acc * z + @complex.Complex::from_real(coeffs[k])
  }
  acc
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
  let p = Array::makei(d + 1, fn(i) { c[i + zero_mult] })
  let lead = p[d]
  if lead == 0.0 {
    return roots
  }
  for i = 0; i <= d; i = i + 1 {
    p[i] = p[i] / lead
  }
  if d == 1 {
    roots.push(@complex.Complex::from_real(-p[0]))
    return roots
  }
  if d == 2 {
    let b = p[1]
    let c0 = p[0]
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
  // Build d x d Frobenius companion matrix and compute initial roots via @linalg.eig_values
  let comp = @matrix.Matrix::zeros(d, d)
  for i = 1; i < d; i = i + 1 {
    comp.unsafe_set(i, i - 1, 1.0)
  }
  for i = 0; i < d; i = i + 1 {
    comp.unsafe_set(i, d - 1, -p[i])
  }
  let z = @linalg.eig_values(comp)
  // Polish all roots simultaneously with Aberth-Ehrlich iterations
  let dp = poly_deriv(p)
  for _iter = 0; _iter < 40; _iter = _iter + 1 {
    let mut max_step = 0.0
    for i = 0; i < d; i = i + 1 {
      let zi = z[i]
      let pv = poly_eval_complex(p, zi)
      if pv.norm() <= 1.0e-15 {
        continue
      }
      let dpv = poly_eval_complex(dp, zi)
      if dpv.norm() <= 1.0e-30 {
        continue
      }
      let ratio = pv / dpv
      let mut sum_inv = @complex.Complex::zero()
      for j = 0; j < d; j = j + 1 {
        if j != i {
          let diff = zi - z[j]
          if diff.norm() > 1.0e-30 {
            sum_inv = sum_inv + @complex.Complex::one() / diff
          }
        }
      }
      let denom = @complex.Complex::one() - ratio * sum_inv
      let step = if denom.norm() > 1.0e-30 { ratio / denom } else { ratio }
      z[i] = zi - step
      let sa = step.norm() / @cmp.maximum(1.0, zi.norm())
      if sa > max_step {
        max_step = sa
      }
    }
    if max_step <= 1.0e-14 {
      break
    }
  }
  for zi in z {
    let clean_im = if zi.im.abs() < 1.0e-13 * @cmp.maximum(1.0, zi.re.abs()) {
      0.0
    } else {
      zi.im
    }
    roots.push(@complex.Complex::new(zi.re, clean_im))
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
  let coeffs = Array::make(n, 0.0)
  let scale = 2.0 / nf
  for j = 0; j < n; j = j + 1 {
    let fj = j.to_double()
    let mut sum = 0.0
    for k = 0; k < n; k = k + 1 {
      let theta = @numeric.PI * (k.to_double() + 0.5) / nf
      sum += fvals[k] * @math.cos(fj * theta)
    }
    coeffs[j] = if j == 0 { 0.5 * scale * sum } else { scale * sum }
  }
  coeffs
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
