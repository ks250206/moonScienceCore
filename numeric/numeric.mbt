///|
/// Common mathematical constants and numerical error types for moonScienceCore.

///|
/// Machine epsilon for IEEE 754 binary64 (`Double`): 2^-52.
pub const EPSILON : Double = 2.220446049250313e-16

///|
/// Square root of machine epsilon (~1.49e-8), standard step scale for finite differences.
pub const SQRT_EPS : Double = 1.4901161193847656e-8

///|
/// Cube root of machine epsilon (~6.055e-6), optimal step scale for central finite differences.
pub const CBRT_EPS : Double = 6.0554544523933429e-6

///|
/// Default relative tolerance for floating-point comparisons.
pub const DEFAULT_RTOL : Double = 1.0e-9

///|
/// Default absolute tolerance for floating-point comparisons.
pub const DEFAULT_ATOL : Double = 1.0e-12

///|
/// Mathematical constant pi.
pub const PI : Double = 3.14159265358979323846

///|
/// Mathematical constant 2*pi.
pub const TAU : Double = 6.28318530717958647692

///|
/// Mathematical constant sqrt(2).
pub const SQRT_2 : Double = 1.41421356237309504880

///|
/// Mathematical constant sqrt(pi).
pub const SQRT_PI : Double = 1.77245385090551602730

///|
/// Mathematical constant ln(2).
pub const LN_2 : Double = 0.69314718055994530942

///|
/// Mathematical constant ln(10).
pub const LN_10 : Double = 2.30258509299404568402

///|
/// Euler's number e.
pub const E : Double = 2.71828182845904523536

///|
/// Unified numerical error type shared across moonScienceCore packages.
#derive(Eq, Debug)
pub(all) suberror NumericError {
  InvalidDimension(String)
  SingularMatrix(String)
  NotPositiveDefinite(String)
  NonConvergence(String)
  InvalidInput(String)
  NumericalInstability(String)
  BoundsError(String)
  OutOfRange(String)
}

///|
pub impl Show for NumericError with output(self, logger) {
  match self {
    InvalidDimension(m) => logger.write_string("InvalidDimension(\{m})")
    SingularMatrix(m) => logger.write_string("SingularMatrix(\{m})")
    NotPositiveDefinite(m) => logger.write_string("NotPositiveDefinite(\{m})")
    NonConvergence(m) => logger.write_string("NonConvergence(\{m})")
    InvalidInput(m) => logger.write_string("InvalidInput(\{m})")
    NumericalInstability(m) => logger.write_string("NumericalInstability(\{m})")
    BoundsError(m) => logger.write_string("BoundsError(\{m})")
    OutOfRange(m) => logger.write_string("OutOfRange(\{m})")
  }
}

///|
/// Returns true if `x` is neither NaN nor infinite.
pub fn is_finite(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf()
}

///|
/// Returns true if `a` and `b` are equal within `atol + rtol * max(|a|, |b|)`.
pub fn approx_eq(
  a : Double,
  b : Double,
  rtol? : Double = DEFAULT_RTOL,
  atol? : Double = DEFAULT_ATOL,
) -> Bool {
  if a == b {
    return true
  }
  if !is_finite(a) || !is_finite(b) {
    return false
  }
  let diff = (a - b).abs()
  let scale = @cmp.maximum(a.abs(), b.abs())
  diff <= atol + rtol * scale
}

///|
/// Returns true if two arrays have identical length and all corresponding elements are close.
pub fn all_close(
  a : Array[Double],
  b : Array[Double],
  rtol? : Double = DEFAULT_RTOL,
  atol? : Double = DEFAULT_ATOL,
) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if !approx_eq(a[i], b[i], rtol~, atol~) {
      return false
    }
  }
  true
}

///|
/// Clamps `x` to the closed interval `[low, high]`.
pub fn clamp(x : Double, low : Double, high : Double) -> Double {
  if x < low {
    low
  } else if x > high {
    high
  } else {
    x
  }
}

///|
/// Returns -1.0 for negative numbers, 1.0 for positive numbers, and 0.0 for zero.
pub fn sign(x : Double) -> Double {
  if x > 0.0 {
    1.0
  } else if x < 0.0 {
    -1.0
  } else {
    0.0
  }
}

///|
/// Overflow-safe Euclidean hypotenuse sqrt(x^2 + y^2).
pub fn hypot(x : Double, y : Double) -> Double {
  @math.hypot(x, y)
}

///|
/// Kahan compensated summation for reduced floating-point rounding error.
pub fn kahan_sum(xs : Array[Double]) -> Double {
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < xs.length(); i = i + 1 {
    let y = xs[i] - c
    let t = sum + y
    c = t - sum - y
    sum = t
  }
  sum
}

///|
/// Neumaier improved compensated summation (handles terms larger than running sum).
pub fn neumaier_sum(xs : Array[Double]) -> Double {
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < xs.length(); i = i + 1 {
    let x = xs[i]
    let t = sum + x
    if sum.abs() >= x.abs() {
      c += sum - t + x
    } else {
      c += x - t + sum
    }
    sum = t
  }
  sum + c
}

///|
/// Compensated dot product of two equal-length arrays.
pub fn dot_kahan(a : Array[Double], b : Array[Double]) -> Double raise NumericError {
  if a.length() != b.length() {
    raise InvalidDimension(
      "dot_kahan: length mismatch (\{a.length()} vs \{b.length()})",
    )
  }
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    let prod = a[i] * b[i]
    let t = sum + prod
    if sum.abs() >= prod.abs() {
      c += sum - t + prod
    } else {
      c += prod - t + sum
    }
    sum = t
  }
  sum + c
}

///|
/// Numerically stable log(sum(exp(xs[i]))).
pub fn log_sum_exp(xs : Array[Double]) -> Double raise NumericError {
  if xs.is_empty() {
    raise InvalidInput("log_sum_exp: empty array")
  }
  let mut m = xs[0]
  for i = 1; i < xs.length(); i = i + 1 {
    if xs[i] > m {
      m = xs[i]
    }
  }
  if m.is_inf() {
    return m
  }
  let mut sum = 0.0
  for i = 0; i < xs.length(); i = i + 1 {
    sum += @math.exp(xs[i] - m)
  }
  m + @math.ln(sum)
}

///|
/// Generates `n` evenly spaced values from `start` to `stop` (inclusive when `endpoint=true`).
pub fn linspace(
  start : Double,
  stop : Double,
  n : Int,
  endpoint? : Bool = true,
) -> Array[Double] raise NumericError {
  if n < 0 {
    raise InvalidInput("linspace: n must be non-negative")
  }
  if n == 0 {
    return []
  }
  if n == 1 {
    return [start]
  }
  let denom = if endpoint { (n - 1).to_double() } else { n.to_double() }
  let step = (stop - start) / denom
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out[i] = if endpoint && i == n - 1 {
      stop
    } else {
      start + i.to_double() * step
    }
  }
  out
}

///|
/// Generates `n` logarithmically spaced values from `base^start_exp` to `base^stop_exp`.
pub fn logspace(
  start_exp : Double,
  stop_exp : Double,
  n : Int,
  base? : Double = 10.0,
) -> Array[Double] raise NumericError {
  let exps = linspace(start_exp, stop_exp, n)
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out[i] = @math.pow(base, exps[i])
  }
  out
}

///|
/// First-order forward differences: out[i] = xs[i+1] - xs[i].
pub fn diff(xs : Array[Double]) -> Array[Double] {
  let n = xs.length()
  if n <= 1 {
    return []
  }
  let out = Array::make(n - 1, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    out[i] = xs[i + 1] - xs[i]
  }
  out
}

///|
/// Composite trapezoidal integral of y(x).
pub fn trapz(y : Array[Double], x : Array[Double]) -> Double raise NumericError {
  let n = y.length()
  if n != x.length() {
    raise InvalidDimension(
      "trapz: y and x must have equal length (\{n} vs \{x.length()})",
    )
  }
  if n < 2 {
    return 0.0
  }
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < n - 1; i = i + 1 {
    let area = 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])
    let t = sum + area
    if sum.abs() >= area.abs() {
      c += sum - t + area
    } else {
      c += area - t + sum
    }
    sum = t
  }
  sum + c
}

///|
/// Cumulative trapezoidal integral of y(x), starting with 0.0 at index 0.
pub fn cumtrapz(
  y : Array[Double],
  x : Array[Double],
) -> Array[Double] raise NumericError {
  let n = y.length()
  if n != x.length() {
    raise InvalidDimension(
      "cumtrapz: y and x must have equal length (\{n} vs \{x.length()})",
    )
  }
  if n == 0 {
    return []
  }
  let out = Array::make(n, 0.0)
  for i = 1; i < n; i = i + 1 {
    out[i] = out[i - 1] + 0.5 * (y[i - 1] + y[i]) * (x[i] - x[i - 1])
  }
  out
}

///|
/// Second-order numerical derivative dy/dx on an arbitrary (possibly non-uniform) grid.
pub fn gradient_1d(
  y : Array[Double],
  x : Array[Double],
) -> Array[Double] raise NumericError {
  let n = y.length()
  if n != x.length() {
    raise InvalidDimension(
      "gradient_1d: y and x must have equal length (\{n} vs \{x.length()})",
    )
  }
  if n < 2 {
    raise InvalidInput("gradient_1d: at least 2 points required")
  }
  let out = Array::make(n, 0.0)
  if n == 2 {
    let slope = (y[1] - y[0]) / (x[1] - x[0])
    out[0] = slope
    out[1] = slope
    return out
  }
  // Second-order one-sided differences at boundaries
  let hs0 = x[1] - x[0]
  let hs1 = x[2] - x[1]
  out[0] = -(2.0 * hs0 + hs1) / (hs0 * (hs0 + hs1)) * y[0] +
    (hs0 + hs1) / (hs0 * hs1) * y[1] -
    hs0 / (hs1 * (hs0 + hs1)) * y[2]
  for i = 1; i < n - 1; i = i + 1 {
    let hm = x[i] - x[i - 1]
    let hp = x[i + 1] - x[i]
    out[i] = -hp / (hm * (hm + hp)) * y[i - 1] +
      (hp - hm) / (hm * hp) * y[i] +
      hm / (hp * (hm + hp)) * y[i + 1]
  }
  let hn1 = x[n - 1] - x[n - 2]
  let hn2 = x[n - 2] - x[n - 3]
  out[n - 1] = hn1 / (hn2 * (hn1 + hn2)) * y[n - 3] -
    (hn1 + hn2) / (hn1 * hn2) * y[n - 2] +
    (2.0 * hn1 + hn2) / (hn1 * (hn1 + hn2)) * y[n - 1]
  out
}

///|
/// Central finite-difference derivative of scalar function `f` at `x`.
pub fn central_diff(f : (Double) -> Double, x : Double, h? : Double) -> Double {
  let step = match h {
    Some(v) => v
    None => CBRT_EPS * @cmp.maximum(1.0, x.abs())
  }
  (f(x + step) - f(x - step)) / (2.0 * step)
}

///|
/// Central finite-difference gradient of scalar function `f : R^n -> R`.
pub fn numerical_gradient(
  f : (Array[Double]) -> Double,
  x : Array[Double],
  rel_step? : Double = CBRT_EPS,
) -> Array[Double] {
  let n = x.length()
  let grad = Array::make(n, 0.0)
  let xp = x.copy()
  for i = 0; i < n; i = i + 1 {
    let xi = x[i]
    let h = rel_step * @cmp.maximum(1.0, xi.abs())
    xp[i] = xi + h
    let fp = f(xp)
    xp[i] = xi - h
    let fm = f(xp)
    xp[i] = xi
    grad[i] = (fp - fm) / (2.0 * h)
  }
  grad
}

///|
/// Central finite-difference Jacobian of vector function `f : R^n -> R^m`.
/// Returns an `m`-row by `n`-column array of rows.
pub fn numerical_jacobian(
  f : (Array[Double]) -> Array[Double],
  x : Array[Double],
  rel_step? : Double = SQRT_EPS,
) -> Array[Array[Double]] {
  let n = x.length()
  let f0 = f(x)
  let m = f0.length()
  let jac = Array::makei(m, fn(_) { Array::make(n, 0.0) })
  let xp = x.copy()
  for j = 0; j < n; j = j + 1 {
    let xj = x[j]
    let h = rel_step * @cmp.maximum(1.0, xj.abs())
    xp[j] = xj + h
    let fp = f(xp)
    xp[j] = xj - h
    let fm = f(xp)
    xp[j] = xj
    let inv2h = 0.5 / h
    for i = 0; i < m; i = i + 1 {
      jac[i][j] = (fp[i] - fm[i]) * inv2h
    }
  }
  jac
}
