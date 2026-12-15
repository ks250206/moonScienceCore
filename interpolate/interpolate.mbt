///|
/// 1D and 2D scientific interpolation: piecewise linear, Cubic Spline (Natural / Not-a-Knot / Clamped),
/// shape-preserving monotone PCHIP (Fritsch-Carlson), Barycentric Lagrange, and 2D Bilinear grid interpolation.

///|
fn validate_sorted_xs(xs : Array[Double]) -> Unit raise @numeric.NumericError {
  if xs.length() < 2 {
    raise @numeric.InvalidInput("interpolate: requires at least 2 grid points")
  }
  if !@numeric.is_finite(xs[0]) {
    raise @numeric.InvalidInput("interpolate: x grid contains NaN or Inf at index 0")
  }
  for i = 1; i < xs.length(); i = i + 1 {
    if !@numeric.is_finite(xs[i]) || !(xs[i] > xs[i - 1]) {
      raise @numeric.InvalidInput(
        "interpolate: x grid must be finite and strictly increasing at index \{i}",
      )
    }
  }
}

///|
/// Binary search returning interval index `i` such that `xs[i] <= x <= xs[i+1]` (clamped to `[0, n-2]`).
fn find_interval(xs : Array[Double], x : Double) -> Int {
  let n = xs.length()
  if x <= xs[0] {
    return 0
  }
  if x >= xs[n - 1] {
    return n - 2
  }
  let mut lo = 0
  let mut hi = n - 1
  while hi - lo > 1 {
    let mid = (lo + hi) / 2
    if xs[mid] <= x {
      lo = mid
    } else {
      hi = mid
    }
  }
  lo
}

///|
/// Galloping interval search using previous interval index `hint` for O(1) sorted/local queries.
fn find_interval_hint(xs : Array[Double], x : Double, hint : Int) -> Int {
  let n = xs.length()
  let max_i = n - 2
  if x <= xs[0] {
    return 0
  }
  if x >= xs[n - 1] {
    return max_i
  }
  let h = if hint < 0 { 0 } else if hint > max_i { max_i } else { hint }
  if x >= xs[h] {
    if x <= xs[h + 1] {
      return h
    }
    if h + 1 <= max_i && x <= xs[h + 2] {
      return h + 1
    }
    // Exponential gallop upward
    let mut lo = h + 1
    let mut step = 2
    let mut hi = lo + step
    while hi < n - 1 && xs[hi] <= x {
      lo = hi
      step = step * 2
      hi = lo + step
    }
    if hi >= n - 1 {
      hi = n - 1
    }
    while hi - lo > 1 {
      let mid = (lo + hi) / 2
      if xs[mid] <= x {
        lo = mid
      } else {
        hi = mid
      }
    }
    lo
  } else {
    if h - 1 >= 0 && x >= xs[h - 1] {
      return h - 1
    }
    // Exponential gallop downward
    let mut hi = h
    let mut step = 2
    let mut lo = hi - step
    while lo > 0 && xs[lo] > x {
      hi = lo
      step = step * 2
      lo = hi - step
    }
    if lo < 0 {
      lo = 0
    }
    while hi - lo > 1 {
      let mid = (lo + hi) / 2
      if xs[mid] <= x {
        lo = mid
      } else {
        hi = mid
      }
    }
    lo
  }
}

///|
/// Binary search on `FixedArray[Double]` returning `i` with `xs[i] <= x <= xs[i+1]`.
fn find_interval_fixed(xs : FixedArray[Double], x : Double) -> Int {
  let n = xs.length()
  if x <= xs.unsafe_get(0) {
    return 0
  }
  if x >= xs.unsafe_get(n - 1) {
    return n - 2
  }
  let mut lo = 0
  let mut hi = n - 1
  while hi - lo > 1 {
    let mid = (lo + hi) / 2
    if xs.unsafe_get(mid) <= x {
      lo = mid
    } else {
      hi = mid
    }
  }
  lo
}

///|
/// 1D piecewise linear interpolation at a single query point `x` (clamps/extrapolates linearly).
pub fn interp1d_linear(
  xs : Array[Double],
  ys : Array[Double],
  x : Double,
) -> Double raise @numeric.NumericError {
  if xs.length() != ys.length() {
    raise @numeric.InvalidDimension("interp1d_linear: xs and ys length mismatch")
  }
  validate_sorted_xs(xs)
  let i = find_interval(xs, x)
  let t = (x - xs[i]) / (xs[i + 1] - xs[i])
  ys[i] + t * (ys[i + 1] - ys[i])
}

///|
/// Vectorized 1D piecewise linear interpolation on an array of query coordinates.
pub fn interp1d_linear_array(
  xs : Array[Double],
  ys : Array[Double],
  queries : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if xs.length() != ys.length() {
    raise @numeric.InvalidDimension("interp1d_linear_array: xs and ys length mismatch")
  }
  validate_sorted_xs(xs)
  let qlen = queries.length()
  let out = Array::make(qlen, 0.0)
  let mut prev = 0
  for k = 0; k < qlen; k = k + 1 {
    let x = queries.unsafe_get(k)
    let i = find_interval_hint(xs, x, prev)
    prev = i
    let x0 = xs.unsafe_get(i)
    let t = (x - x0) / (xs.unsafe_get(i + 1) - x0)
    let y0 = ys.unsafe_get(i)
    out.unsafe_set(k, y0 + t * (ys.unsafe_get(i + 1) - y0))
  }
  out
}

///|
/// Boundary condition options for `CubicSpline`.
#derive(Eq, Debug)
pub(all) enum SplineBoundary {
  Natural
  NotAKnot
  Clamped(Double, Double)
}

///|
/// Piecewise cubic spline `S_i(x) = a_i + b_i*(x-x_i) + c_i*(x-x_i)^2 + d_i*(x-x_i)^3`.
#derive(Debug)
pub struct CubicSpline {
  xs : Array[Double]
  a : Array[Double]
  b : Array[Double]
  c : Array[Double]
  d : Array[Double]
}

///|
/// Constructs a C^2 cubic spline in O(N) time via tridiagonal solve.
pub fn CubicSpline::new(
  xs : Array[Double],
  ys : Array[Double],
  bc? : SplineBoundary = SplineBoundary::Natural,
) -> CubicSpline raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() {
    raise @numeric.InvalidDimension("CubicSpline::new: xs and ys length mismatch")
  }
  validate_sorted_xs(xs)
  let m = n - 1
  if m == 1 {
    let dx = xs[1] - xs[0]
    let slope = (ys[1] - ys[0]) / dx
    match bc {
      Clamped(d0, dn) => {
        // Exact cubic Hermite polynomial matching y(x0)=y0, y(x1)=y1, y'(x0)=d0, y'(x1)=dn
        let c0 = (3.0 * slope - 2.0 * d0 - dn) / dx
        let d_coeff = (d0 + dn - 2.0 * slope) / (dx * dx)
        return {
          xs: xs.copy(),
          a: [ys[0]],
          b: [d0],
          c: [c0],
          d: [d_coeff],
        }
      }
      _ =>
        return {
          xs: xs.copy(),
          a: [ys[0]],
          b: [slope],
          c: [0.0],
          d: [0.0],
        }
    }
  }
  let h = Array::makei(m, fn(i) { xs[i + 1] - xs[i] })
  let slope = Array::makei(m, fn(i) { (ys[i + 1] - ys[i]) / h[i] })
  // Solve for second derivatives M_i = S''(x_i), i = 0..n-1
  let lower = Array::make(n - 1, 0.0)
  let diag = Array::make(n, 0.0)
  let upper = Array::make(n - 1, 0.0)
  let rhs = Array::make(n, 0.0)
  // Interior equations: h[i-1]*M[i-1] + 2*(h[i-1]+h[i])*M[i] + h[i]*M[i+1] = 6*(slope[i]-slope[i-1])
  for i = 1; i < n - 1; i = i + 1 {
    lower[i - 1] = h[i - 1]
    diag[i] = 2.0 * (h[i - 1] + h[i])
    upper[i] = h[i]
    rhs[i] = 6.0 * (slope[i] - slope[i - 1])
  }
  let m_vec = match bc {
    Natural => {
      diag[0] = 1.0
      upper[0] = 0.0
      rhs[0] = 0.0
      lower[n - 2] = 0.0
      diag[n - 1] = 1.0
      rhs[n - 1] = 0.0
      @linalg.solve_tridiagonal(lower, diag, upper, rhs)
    }
    Clamped(d0, dn) => {
      diag[0] = 2.0 * h[0]
      upper[0] = h[0]
      rhs[0] = 6.0 * (slope[0] - d0)
      lower[n - 2] = h[m - 1]
      diag[n - 1] = 2.0 * h[m - 1]
      rhs[n - 1] = 6.0 * (dn - slope[m - 1])
      @linalg.solve_tridiagonal(lower, diag, upper, rhs)
    }
    NotAKnot =>
      if n == 3 {
        // Unique parabola through 3 points: constant M_0 = M_1 = M_2
        let m_const = 2.0 * (slope[1] - slope[0]) / (h[0] + h[1])
        [m_const, m_const, m_const]
      } else {
        // Eliminate M_0 and M_{n-1} using not-a-knot:
        // (M_1 - M_0)/h_0 = (M_2 - M_1)/h_1 => M_0 = (1 + h_0/h_1)*M_1 - (h_0/h_1)*M_2
        // Substitute into i=1 and i=n-2 to keep an exact (n-2)x(n-2) tridiagonal system!
        let k = n - 2
        let r0 = h[0] / h[1]
        let rn = h[m - 1] / h[m - 2]
        let lo2 = Array::make(@cmp.maximum(0, k - 1), 0.0)
        let di2 = Array::make(k, 0.0)
        let up2 = Array::make(@cmp.maximum(0, k - 1), 0.0)
        let rh2 = Array::make(k, 0.0)
        for j = 0; j < k; j = j + 1 {
          let i = j + 1
          di2[j] = 2.0 * (h[i - 1] + h[i])
          if j > 0 {
            lo2[j - 1] = h[i - 1]
          }
          if j < k - 1 {
            up2[j] = h[i]
          }
          rh2[j] = 6.0 * (slope[i] - slope[i - 1])
        }
        // Apply M_0 elimination at j = 0 (i = 1)
        di2[0] += h[0] * (1.0 + r0)
        up2[0] -= h[0] * r0
        // Apply M_{n-1} elimination at j = k - 1 (i = n - 2)
        di2[k - 1] += h[m - 1] * (1.0 + rn)
        lo2[k - 2] -= h[m - 1] * rn
        let inner = @linalg.solve_tridiagonal(lo2, di2, up2, rh2)
        let full = Array::make(n, 0.0)
        for j = 0; j < k; j = j + 1 {
          full[j + 1] = inner[j]
        }
        full[0] = (1.0 + r0) * full[1] - r0 * full[2]
        full[n - 1] = (1.0 + rn) * full[n - 2] - rn * full[n - 3]
        full
      }
  }
  let a = Array::makei(m, fn(i) { ys[i] })
  let b = Array::makei(m, fn(i) {
    slope[i] - h[i] * (2.0 * m_vec[i] + m_vec[i + 1]) / 6.0
  })
  let c = Array::makei(m, fn(i) { 0.5 * m_vec[i] })
  let d = Array::makei(m, fn(i) { (m_vec[i + 1] - m_vec[i]) / (6.0 * h[i]) })
  { xs: xs.copy(), a, b, c, d }
}

///|
pub fn CubicSpline::eval(self : CubicSpline, x : Double) -> Double {
  let i = find_interval(self.xs, x)
  let dx = x - self.xs[i]
  ((self.d[i] * dx + self.c[i]) * dx + self.b[i]) * dx + self.a[i]
}

///|
pub fn CubicSpline::eval_array(
  self : CubicSpline,
  queries : Array[Double],
) -> Array[Double] {
  let qlen = queries.length()
  let out = Array::make(qlen, 0.0)
  let mut prev = 0
  for k = 0; k < qlen; k = k + 1 {
    let x = queries[k]
    let i = find_interval_hint(self.xs, x, prev)
    prev = i
    let dx = x - self.xs[i]
    out[k] = ((self.d[i] * dx + self.c[i]) * dx + self.b[i]) * dx + self.a[i]
  }
  out
}

///|
/// First derivative `S'(x)`.
pub fn CubicSpline::deriv(self : CubicSpline, x : Double) -> Double {
  let i = find_interval(self.xs, x)
  let dx = x - self.xs[i]
  (3.0 * self.d[i] * dx + 2.0 * self.c[i]) * dx + self.b[i]
}

///|
/// Second derivative `S''(x)`.
pub fn CubicSpline::deriv2(self : CubicSpline, x : Double) -> Double {
  let i = find_interval(self.xs, x)
  let dx = x - self.xs[i]
  6.0 * self.d[i] * dx + 2.0 * self.c[i]
}

///|
/// Exact definite integral of the spline from `x_a` to `x_b`.
pub fn CubicSpline::integrate(
  self : CubicSpline,
  x_a : Double,
  x_b : Double,
) -> Double {
  if x_a == x_b {
    return 0.0
  }
  let sign = if x_b < x_a { -1.0 } else { 1.0 }
  let lo = @cmp.minimum(x_a, x_b)
  let hi = @cmp.maximum(x_a, x_b)
  let i0 = find_interval(self.xs, lo)
  let i1 = find_interval(self.xs, hi)
  let antideriv = fn(i : Int, dx : Double) -> Double {
    (((0.25 * self.d[i] * dx + self.c[i] / 3.0) * dx + 0.5 * self.b[i]) * dx +
      self.a[i]) *
    dx
  }
  let mut acc = 0.0
  for i = i0; i <= i1; i = i + 1 {
    let left = if i == i0 { lo } else { self.xs[i] }
    let right = if i == i1 { hi } else { self.xs[i + 1] }
    acc += antideriv(i, right - self.xs[i]) - antideriv(i, left - self.xs[i])
  }
  sign * acc
}

///|
/// Fritsch-Carlson Piecewise Cubic Hermite Interpolating Polynomial (PCHIP).
/// Strictly preserves monotonicity without ringing/overshoot — ideal for experimental spectra.
#derive(Debug)
pub struct PchipInterpolator {
  xs : Array[Double]
  ys : Array[Double]
  slopes : Array[Double]
  priv c2 : FixedArray[Double]
  priv c3 : FixedArray[Double]
}

///|
fn pchip_endpoint_slope(
  h0 : Double,
  h1 : Double,
  d0 : Double,
  d1 : Double,
) -> Double {
  let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
  if @numeric.sign(s) != @numeric.sign(d0) {
    s = 0.0
  } else if @numeric.sign(d0) != @numeric.sign(d1) && s.abs() > 3.0 * d0.abs() {
    s = 3.0 * d0
  }
  s
}

///|
pub fn PchipInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
) -> PchipInterpolator raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() {
    raise @numeric.InvalidDimension("PchipInterpolator::new: length mismatch")
  }
  validate_sorted_xs(xs)
  let m = n - 1
  let h = Array::makei(m, fn(i) { xs[i + 1] - xs[i] })
  let delta = Array::makei(m, fn(i) { (ys[i + 1] - ys[i]) / h[i] })
  let slopes = Array::make(n, 0.0)
  if n == 2 {
    slopes[0] = delta[0]
    slopes[1] = delta[0]
  } else {
    for k = 1; k < n - 1; k = k + 1 {
      let dm = delta[k - 1]
      let dp = delta[k]
      if dm * dp > 0.0 {
        let w1 = 2.0 * h[k] + h[k - 1]
        let w2 = h[k] + 2.0 * h[k - 1]
        slopes[k] = (w1 + w2) / (w1 / dm + w2 / dp)
      } else {
        slopes[k] = 0.0
      }
    }
    slopes[0] = pchip_endpoint_slope(h[0], h[1], delta[0], delta[1])
    slopes[n - 1] = pchip_endpoint_slope(
      h[m - 1],
      h[m - 2],
      delta[m - 1],
      delta[m - 2],
    )
  }
  let c2 = FixedArray::make(m, 0.0)
  let c3 = FixedArray::make(m, 0.0)
  for i = 0; i < m; i = i + 1 {
    let hi = h[i]
    let di = delta[i]
    let s0 = slopes[i]
    let s1 = slopes[i + 1]
    c2[i] = (3.0 * di - 2.0 * s0 - s1) / hi
    c3[i] = (s0 + s1 - 2.0 * di) / (hi * hi)
  }
  { xs: xs.copy(), ys: ys.copy(), slopes, c2, c3 }
}

///|
pub fn PchipInterpolator::eval(self : PchipInterpolator, x : Double) -> Double {
  let i = find_interval(self.xs, x)
  let dx = x - self.xs[i]
  ((self.c3.unsafe_get(i) * dx + self.c2.unsafe_get(i)) * dx + self.slopes[i]) *
  dx +
  self.ys[i]
}

///|
pub fn PchipInterpolator::eval_array(
  self : PchipInterpolator,
  queries : Array[Double],
) -> Array[Double] {
  let qlen = queries.length()
  let out = Array::make(qlen, 0.0)
  let mut prev = 0
  for k = 0; k < qlen; k = k + 1 {
    let x = queries[k]
    let i = find_interval_hint(self.xs, x, prev)
    prev = i
    let dx = x - self.xs[i]
    out[k] = ((self.c3.unsafe_get(i) * dx + self.c2.unsafe_get(i)) * dx +
      self.slopes[i]) *
      dx +
      self.ys[i]
  }
  out
}

///|
/// 2D Bilinear interpolator on a rectilinear grid `(xs, ys, z[iy][ix])`.
#derive(Debug)
pub struct BilinearInterpolator {
  xs : Array[Double]
  ys : Array[Double]
  z : Array[Array[Double]]
}

///|
pub fn BilinearInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
  z : Array[Array[Double]],
) -> BilinearInterpolator raise @numeric.NumericError {
  validate_sorted_xs(xs)
  validate_sorted_xs(ys)
  if z.length() != ys.length() {
    raise @numeric.InvalidDimension("BilinearInterpolator: z rows must equal ys length")
  }
  for r = 0; r < z.length(); r = r + 1 {
    if z[r].length() != xs.length() {
      raise @numeric.InvalidDimension("BilinearInterpolator: z row \{r} length mismatch")
    }
  }
  { xs: xs.copy(), ys: ys.copy(), z: z.map(fn(row) { row.copy() }) }
}

///|
pub fn BilinearInterpolator::eval(
  self : BilinearInterpolator,
  x : Double,
  y : Double,
) -> Double {
  let ix = find_interval(self.xs, x)
  let iy = find_interval(self.ys, y)
  let tx = (x - self.xs[ix]) / (self.xs[ix + 1] - self.xs[ix])
  let ty = (y - self.ys[iy]) / (self.ys[iy + 1] - self.ys[iy])
  let z00 = self.z[iy][ix]
  let z10 = self.z[iy][ix + 1]
  let z01 = self.z[iy + 1][ix]
  let z11 = self.z[iy + 1][ix + 1]
  let z0 = z00 + tx * (z10 - z00)
  let z1 = z01 + tx * (z11 - z01)
  z0 + ty * (z1 - z0)
}

///|
fn build_clamped_uniform_knots(n_basis : Int, degree : Int) -> FixedArray[Double] {
  let n_knots = n_basis + degree + 1
  let n_int = n_basis - (degree + 1)
  let t = FixedArray::make(n_knots, 0.0)
  for j = 0; j <= degree; j = j + 1 {
    t.unsafe_set(j, 0.0)
    t.unsafe_set(n_basis + j, 1.0)
  }
  let inv_denom = 1.0 / (n_int + 1).to_double()
  for j = 0; j < n_int; j = j + 1 {
    t.unsafe_set(degree + 1 + j, (j + 1).to_double() * inv_denom)
  }
  t
}

///|
/// Locates knot span `k` such that `t[k] <= uu < t[k + 1]` (or `n_basis - 1` when `uu >= 1.0`)
/// and evaluates the `degree + 1` nonzero B-spline basis values into `nb[0..degree]` via
/// Piegl & Tiller Algorithm A2.2 in O(degree^2) time with zero allocations.
fn bspline_eval_nonzero(
  uu : Double,
  t : FixedArray[Double],
  n_basis : Int,
  degree : Int,
  left : FixedArray[Double],
  right : FixedArray[Double],
  nb : FixedArray[Double],
) -> Int {
  let span = if uu >= 1.0 {
    n_basis - 1
  } else {
    let n_int = n_basis - (degree + 1)
    let mut s = if n_int <= 0 {
      degree
    } else {
      let idx = (uu * (n_int + 1).to_double()).to_int()
      let clamped = if idx < 0 { 0 } else if idx > n_int { n_int } else { idx }
      degree + clamped
    }
    while s > degree && uu < t.unsafe_get(s) {
      s -= 1
    }
    while s < n_basis - 1 && uu >= t.unsafe_get(s + 1) {
      s += 1
    }
    s
  }
  nb.unsafe_set(0, 1.0)
  for j = 1; j <= degree; j = j + 1 {
    left.unsafe_set(j, uu - t.unsafe_get(span + 1 - j))
    right.unsafe_set(j, t.unsafe_get(span + j) - uu)
    let mut saved = 0.0
    for r = 0; r < j; r = r + 1 {
      let r1 = right.unsafe_get(r + 1)
      let ljr = left.unsafe_get(j - r)
      let denom = r1 + ljr
      let temp = if denom > 1.0e-15 { nb.unsafe_get(r) / denom } else { 0.0 }
      nb.unsafe_set(r, saved + r1 * temp)
      saved = ljr * temp
    }
    nb.unsafe_set(j, saved)
  }
  span
}

///|
/// Evaluates all `n_basis` clamped uniform-knot B-spline basis functions of polynomial `degree`
/// (default `3`, cubic) at parameter `u in [0, 1]` via Cox-de Boor / Piegl-Tiller Alg A2.2.
/// Requires `n_basis >= degree + 1`. Basis values form a non-negative partition of unity (`sum == 1`).
pub fn bspline_basis_row(
  u : Double,
  n_basis : Int,
  degree? : Int = 3,
) -> Array[Double] raise @numeric.NumericError {
  if degree < 0 {
    raise @numeric.InvalidInput("bspline_basis_row: degree must be >= 0")
  }
  if n_basis < degree + 1 {
    raise @numeric.InvalidInput(
      "bspline_basis_row: requires n_basis >= degree + 1 (got \{n_basis}, degree \{degree})",
    )
  }
  let t = build_clamped_uniform_knots(n_basis, degree)
  let uu = @numeric.clamp(u, 0.0, 1.0)
  let left = FixedArray::make(degree + 1, 0.0)
  let right = FixedArray::make(degree + 1, 0.0)
  let nb = FixedArray::make(degree + 1, 0.0)
  let span = bspline_eval_nonzero(uu, t, n_basis, degree, left, right, nb)
  let out = Array::make(n_basis, 0.0)
  let base = span - degree
  for r = 0; r <= degree; r = r + 1 {
    out[base + r] = nb.unsafe_get(r)
  }
  out
}

///|
/// Builds the `(us.length() x n_basis)` clamped uniform B-spline design matrix for spline fitting
/// (e.g. XAFS AUTOBK background extraction).
pub fn bspline_basis_matrix(
  us : Array[Double],
  n_basis : Int,
  degree? : Int = 3,
) -> @matrix.Matrix raise @numeric.NumericError {
  if degree < 0 {
    raise @numeric.InvalidInput("bspline_basis_row: degree must be >= 0")
  }
  if n_basis < degree + 1 {
    raise @numeric.InvalidInput(
      "bspline_basis_row: requires n_basis >= degree + 1 (got \{n_basis}, degree \{degree})",
    )
  }
  let m = us.length()
  let mat = @matrix.Matrix::zeros(m, n_basis)
  let t = build_clamped_uniform_knots(n_basis, degree)
  let left = FixedArray::make(degree + 1, 0.0)
  let right = FixedArray::make(degree + 1, 0.0)
  let nb = FixedArray::make(degree + 1, 0.0)
  for i = 0; i < m; i = i + 1 {
    let uu = @numeric.clamp(us[i], 0.0, 1.0)
    let span = bspline_eval_nonzero(uu, t, n_basis, degree, left, right, nb)
    let base = span - degree
    for r = 0; r <= degree; r = r + 1 {
      mat.unsafe_set(i, base + r, nb.unsafe_get(r))
    }
  }
  mat
}
