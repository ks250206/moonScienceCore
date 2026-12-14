///|
/// Scientific signal processing (Part 1): peak profiles, smoothing, baseline correction
/// (ALS, arPLS, airPLS, SNIP, Shirley, Tougaard, ModPoly), and peak detection with prominence & FWHM.

///|
/// Normalized Gaussian lineshape with integrated area `amplitude`, center `center`, and std `sigma`.
pub fn gaussian(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
) -> Double {
  let u = (x - center) / sigma
  amplitude / (sigma * @numeric.SQRT_2 * @numeric.SQRT_PI) * @math.exp(-0.5 * u * u)
}

///|
/// Normalized Lorentzian (Cauchy) lineshape with integrated area `amplitude`, center `center`, and HWHM `gamma`.
pub fn lorentzian(
  x : Double,
  amplitude : Double,
  center : Double,
  gamma : Double,
) -> Double {
  let dx = x - center
  amplitude * gamma / (@numeric.PI * (dx * dx + gamma * gamma))
}

///|
/// Exact normalized Voigt lineshape with integrated area `amplitude`, Gaussian std `sigma`,
/// and Lorentzian HWHM `gamma`.
pub fn voigt(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
  gamma : Double,
) -> Double raise @numeric.NumericError {
  amplitude * @special.voigt_profile(x - center, sigma, gamma)
}

///|
/// Pseudo-Voigt lineshape: linear blend `(1 - eta) * Gaussian + eta * Lorentzian` sharing FWHM.
/// `sigma` is the HWHM (so `FWHM = 2 * sigma`) and `fraction` (`eta in [0, 1]`) is the Lorentzian weight.
pub fn pseudo_voigt(
  x : Double,
  amplitude : Double,
  center : Double,
  sigma : Double,
  fraction : Double,
) -> Double {
  let sigma_g = sigma / (2.0 * @numeric.LN_2).sqrt()
  let g = gaussian(x, amplitude, center, sigma_g)
  let l = lorentzian(x, amplitude, center, sigma)
  (1.0 - fraction) * g + fraction * l
}

///|
/// Doniach-Sunjic asymmetric lineshape for metallic XPS core-level peaks.
/// `alpha in [0, 1)` controls high-binding-energy tail asymmetry (`alpha = 0` reduces to Lorentzian).
pub fn doniach_sunjic(
  x : Double,
  amplitude : Double,
  center : Double,
  gamma : Double,
  alpha : Double,
) -> Double {
  let dx = x - center
  let num = @math.cos(
    0.5 * @numeric.PI * alpha + (1.0 - alpha) * @math.atan2(dx, gamma),
  )
  let denom = @math.pow(dx * dx + gamma * gamma, 0.5 * (1.0 - alpha))
  amplitude * num / denom
}

///|
/// Computes Savitzky-Golay FIR filter coefficients for odd `window_length` and polynomial `polyorder`.
pub fn savgol_coeffs(
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
  delta? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  if window_length < 1 || window_length % 2 == 0 {
    raise @numeric.InvalidInput("savgol_coeffs: window_length must be positive and odd")
  }
  if polyorder < 0 || polyorder >= window_length {
    raise @numeric.InvalidInput("savgol_coeffs: requires 0 <= polyorder < window_length")
  }
  if deriv < 0 || deriv > polyorder {
    raise @numeric.InvalidInput("savgol_coeffs: requires 0 <= deriv <= polyorder")
  }
  let half = window_length / 2
  let cols = polyorder + 1
  // Normalize window positions to [-1, 1] so the Vandermonde matrix stays well-conditioned
  // even for large windows and high polynomial orders (e.g., W=101, polyorder=10).
  let pos_scale = if half > 0 { half.to_double() } else { 1.0 }
  let a = @matrix.Matrix::zeros(window_length, cols)
  for i = 0; i < window_length; i = i + 1 {
    let u = (i - half).to_double() / pos_scale
    let mut p = 1.0
    for k = 0; k < cols; k = k + 1 {
      a.unsafe_set(i, k, p)
      p *= u
    }
  }
  // Pseudoinverse row `deriv` gives the filter weights (scaled by deriv! / (pos_scale * delta)^deriv)
  let pinv_a = @linalg.pinv(a)
  let mut fact = 1.0
  for k = 2; k <= deriv; k = k + 1 {
    fact *= k.to_double()
  }
  let scale = fact / @math.pow(pos_scale * delta, deriv.to_double())
  Array::makei(window_length, fn(i) { pinv_a.unsafe_get(deriv, i) * scale })
}

///|
/// Savitzky-Golay smoothing and differentiation filter using SciPy's standard `mode='interp'`
/// polynomial edge handling (exact for polynomials up to `polyorder` at all indices,
/// including odd derivatives at boundaries) and fast O(N*W) convolution in the interior.
pub fn savgol_filter(
  y : Array[Double],
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
  delta? : Double = 1.0,
) -> Array[Double] raise @numeric.NumericError {
  let n = y.length()
  if n == 0 {
    return []
  }
  if window_length > n {
    raise @numeric.InvalidInput("savgol_filter: window_length exceeds signal length")
  }
  let coeffs = savgol_coeffs(window_length, polyorder, deriv~, delta~)
  let half = window_length / 2
  let out = Array::make(n, 0.0)
  // Interior points: fast O(N * W) dot product
  for i = half; i < n - half; i = i + 1 {
    let mut sum = 0.0
    for k = -half; k <= half; k = k + 1 {
      sum += coeffs.unsafe_get(k + half) * y.unsafe_get(i + k)
    }
    out.unsafe_set(i, sum)
  }
  // Edge points: fit degree-`polyorder` polynomial to leftmost / rightmost `window_length` samples
  // and evaluate its `deriv`-th derivative at each edge point (exact `mode='interp'`).
  if half > 0 {
    let cols = polyorder + 1
    let pos_scale = half.to_double()
    let vand = @matrix.Matrix::zeros(window_length, cols)
    for r = 0; r < window_length; r = r + 1 {
      let u = (r - half).to_double() / pos_scale
      let mut p = 1.0
      for c = 0; c < cols; c = c + 1 {
        vand.unsafe_set(r, c, p)
        p *= u
      }
    }
    let pinv_v = @linalg.pinv(vand)
    let inv_delta_pow = 1.0 / @math.pow(pos_scale * delta, deriv.to_double())
    let eval_edge_poly = fn(poly_c : Array[Double], pos : Double) -> Double {
      let u = (pos - pos_scale) / pos_scale
      let mut acc = 0.0
      for k = deriv; k <= polyorder; k = k + 1 {
        let mut falling = 1.0
        for d = 0; d < deriv; d = d + 1 {
          falling *= (k - d).to_double()
        }
        acc += poly_c[k] * falling * @math.pow(u, (k - deriv).to_double())
      }
      acc * inv_delta_pow
    }
    // Left edge [0 .. half - 1]
    let y_left = Array::makei(window_length, fn(r) { y.unsafe_get(r) })
    let c_left = pinv_v.mat_vec(y_left)
    for i = 0; i < half; i = i + 1 {
      out.unsafe_set(i, eval_edge_poly(c_left, i.to_double()))
    }
    // Right edge [n - half .. n - 1]
    let base_r = n - window_length
    let y_right = Array::makei(window_length, fn(r) { y.unsafe_get(base_r + r) })
    let c_right = pinv_v.mat_vec(y_right)
    for i = n - half; i < n; i = i + 1 {
      out.unsafe_set(i, eval_edge_poly(c_right, (i - base_r).to_double()))
    }
  }
  out
}

///|
/// Savitzky-Golay / local polynomial smoothing and differentiation on arbitrary physical
/// coordinates `(x, y)` (supports both uniform and non-uniform grids).
/// Automatically dispatches to the O(N*W) uniform fast path when `x` is uniformly spaced,
/// and falls back to shifted-window local polynomial least-squares on irregular grids.
pub fn savgol_filter_xy(
  x : Array[Double],
  y : Array[Double],
  window_length : Int,
  polyorder : Int,
  deriv? : Int = 0,
) -> Array[Double] raise @numeric.NumericError {
  let n = y.length()
  if x.length() != n {
    raise @numeric.InvalidDimension("savgol_filter_xy: x and y length mismatch")
  }
  if n == 0 {
    return []
  }
  if window_length < 1 || window_length % 2 == 0 || window_length > n {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: window_length must be positive, odd, and <= signal length",
    )
  }
  if polyorder < 0 || polyorder >= window_length {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: requires 0 <= polyorder < window_length",
    )
  }
  if deriv < 0 || deriv > polyorder {
    raise @numeric.InvalidInput(
      "savgol_filter_xy: requires 0 <= deriv <= polyorder",
    )
  }
  if n == 1 {
    return if deriv == 0 { [y[0]] } else { [0.0] }
  }
  // Check if x grid is uniform (ascending or descending)
  let dx0 = x.unsafe_get(1) - x.unsafe_get(0)
  let mut is_uniform = dx0.abs() > 1.0e-15
  if is_uniform {
    let tol = 1.0e-9 * dx0.abs()
    for i = 2; i < n; i = i + 1 {
      if ((x.unsafe_get(i) - x.unsafe_get(i - 1)) - dx0).abs() > tol {
        is_uniform = false
        break
      }
    }
  }
  if is_uniform {
    return savgol_filter(y, window_length, polyorder, deriv~, delta=dx0)
  }
  // Non-uniform physical-coordinate local polynomial fit at each sample
  let half = window_length / 2
  let cols = polyorder + 1
  let out = Array::make(n, 0.0)
  let mut fact = 1.0
  for k = 2; k <= deriv; k = k + 1 {
    fact *= k.to_double()
  }
  let vand = @matrix.Matrix::zeros(window_length, cols)
  let y_win = Array::make(window_length, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut start = i - half
    if start < 0 {
      start = 0
    }
    if start + window_length > n {
      start = n - window_length
    }
    let xi = x.unsafe_get(i)
    // Scale local offset by window span for numerical conditioning
    let span = @cmp.maximum(
      1.0e-12,
      (x.unsafe_get(start + window_length - 1) - x.unsafe_get(start)).abs(),
    )
    let inv_span = 1.0 / span
    for r = 0; r < window_length; r = r + 1 {
      let u = (x.unsafe_get(start + r) - xi) * inv_span
      let mut p = 1.0
      for c = 0; c < cols; c = c + 1 {
        vand.unsafe_set(r, c, p)
        p *= u
      }
      y_win.unsafe_set(r, y.unsafe_get(start + r))
    }
    let coeffs = @linalg.lstsq(vand, y_win).x
    out.unsafe_set(
      i,
      coeffs.unsafe_get(deriv) * fact / @math.pow(span, deriv.to_double()),
    )
  }
  out
}

///|
/// 1D Gaussian smoothing filter with mirror boundary handling.
pub fn gaussian_filter1d(
  y : Array[Double],
  sigma : Double,
  truncate? : Double = 4.0,
) -> Array[Double] raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.InvalidInput("gaussian_filter1d: sigma must be positive")
  }
  let n = y.length()
  if n == 0 {
    return []
  }
  let radius = @cmp.maximum(1, (truncate * sigma + 0.5).to_int())
  let klen = 2 * radius + 1
  let kernel = Array::make(klen, 0.0)
  let inv_2s2 = 0.5 / (sigma * sigma)
  let mut ksum = 0.0
  for k = -radius; k <= radius; k = k + 1 {
    let v = @math.exp(-(k * k).to_double() * inv_2s2)
    kernel[k + radius] = v
    ksum += v
  }
  for i = 0; i < klen; i = i + 1 {
    kernel[i] /= ksum
  }
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    for k = -radius; k <= radius; k = k + 1 {
      let mut idx = i + k
      if idx < 0 {
        idx = -idx
      } else if idx >= n {
        idx = 2 * n - 2 - idx
      }
      idx = @cmp.maximum(0, @cmp.minimum(n - 1, idx))
      s += kernel[k + radius] * y[idx]
    }
    out[i] = s
  }
  out
}

///|
/// 1D Median filter with odd `kernel_size` and nearest-edge padding.
pub fn median_filter1d(
  y : Array[Double],
  kernel_size : Int,
) -> Array[Double] raise @numeric.NumericError {
  if kernel_size < 1 || kernel_size % 2 == 0 {
    raise @numeric.InvalidInput("median_filter1d: kernel_size must be positive and odd")
  }
  let n = y.length()
  if n == 0 {
    return []
  }
  let half = kernel_size / 2
  let buf = Array::make(kernel_size, 0.0)
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for k = -half; k <= half; k = k + 1 {
      let idx = @cmp.maximum(0, @cmp.minimum(n - 1, i + k))
      buf[k + half] = y[idx]
    }
    // Insertion sort tiny window
    for a = 1; a < kernel_size; a = a + 1 {
      let key = buf[a]
      let mut b = a - 1
      while b >= 0 && buf[b] > key {
        buf[b + 1] = buf[b]
        b -= 1
      }
      buf[b + 1] = key
    }
    out[i] = buf[half]
  }
  out
}

///|
/// Diagnostic result of baseline estimation.
#derive(Debug)
pub struct BaselineResult {
  baseline : Array[Double]
  corrected : Array[Double]
  n_iter : Int
  converged : Bool
}

///|
/// Build static pentadiagonal second-difference penalty bands `(d0_base, d1)` once for `n` points.
fn build_whittaker_bands(n : Int, lam : Double) -> (FixedArray[Double], FixedArray[Double]) {
  let d0_base = FixedArray::make(n, 1.0e-12)
  let d1 = FixedArray::make(n - 1, 0.0)
  for i = 0; i < n - 2; i = i + 1 {
    d0_base.unsafe_set(i, d0_base.unsafe_get(i) + lam)
    d0_base.unsafe_set(i + 1, d0_base.unsafe_get(i + 1) + 4.0 * lam)
    d0_base.unsafe_set(i + 2, d0_base.unsafe_get(i + 2) + lam)
    d1.unsafe_set(i, d1.unsafe_get(i) - 2.0 * lam)
    d1.unsafe_set(i + 1, d1.unsafe_get(i + 1) - 2.0 * lam)
  }
  (d0_base, d1)
}

///|
/// Zero-allocation in-place O(N) Whittaker pentadiagonal LDL^T solve:
/// solves `(diag(w) + lam * D2^T * D2) * z_out = w * y` reusing preallocated `FixedArray` buffers.
fn whittaker_solve_into(
  y : Array[Double],
  w : FixedArray[Double],
  d0_base : FixedArray[Double],
  d1 : FixedArray[Double],
  lam : Double,
  dd : FixedArray[Double],
  l1 : FixedArray[Double],
  l2 : FixedArray[Double],
  buf : FixedArray[Double],
  z_out : FixedArray[Double],
) -> Unit raise @numeric.NumericError {
  let n = y.length()
  // Factor symmetric pentadiagonal A = L * D * L^T directly in-place
  for i = 0; i < n; i = i + 1 {
    let mut v = d0_base.unsafe_get(i) + w.unsafe_get(i)
    if i >= 1 {
      let a1 = l1.unsafe_get(i - 1)
      v -= a1 * a1 * dd.unsafe_get(i - 1)
    }
    if i >= 2 {
      let a2 = l2.unsafe_get(i - 2)
      v -= a2 * a2 * dd.unsafe_get(i - 2)
    }
    if v <= 0.0 {
      raise @numeric.NotPositiveDefinite("whittaker_solve: non-positive pivot")
    }
    let inv_v = 1.0 / v
    dd.unsafe_set(i, v)
    if i < n - 1 {
      let mut s1 = d1.unsafe_get(i)
      if i >= 1 {
        s1 -= l2.unsafe_get(i - 1) * l1.unsafe_get(i - 1) * dd.unsafe_get(i - 1)
      }
      l1.unsafe_set(i, s1 * inv_v)
    }
    if i < n - 2 {
      l2.unsafe_set(i, lam * inv_v)
    }
    // Forward substitution fused with factorization: L * buf = w * y
    let mut sb = w.unsafe_get(i) * y.unsafe_get(i)
    if i >= 1 {
      sb -= l1.unsafe_get(i - 1) * buf.unsafe_get(i - 1)
    }
    if i >= 2 {
      sb -= l2.unsafe_get(i - 2) * buf.unsafe_get(i - 2)
    }
    buf.unsafe_set(i, sb)
  }
  // Backward substitution: L^T * z_out = D^-1 * buf
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = buf.unsafe_get(i) / dd.unsafe_get(i)
    if i < n - 1 {
      s -= l1.unsafe_get(i) * z_out.unsafe_get(i + 1)
    }
    if i < n - 2 {
      s -= l2.unsafe_get(i) * z_out.unsafe_get(i + 2)
    }
    z_out.unsafe_set(i, s)
  }
}

///|
/// Asymmetric Least Squares (ALS / AsLS) baseline correction (Eilers & Boelens, 2005).
/// Runs in O(N * n_iter) time with zero per-iteration heap allocations via fused pentadiagonal LDL^T.
pub fn baseline_als(
  y : Array[Double],
  lam? : Double = 1.0e5,
  p? : Double = 0.01,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-5,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_als: requires at least 3 data points")
  }
  if lam <= 0.0 || p <= 0.0 || p >= 1.0 {
    raise @numeric.InvalidInput("baseline_als: requires lam > 0 and 0 < p < 1")
  }
  let d0_base = FixedArray::make(n, 1.0e-12)
  let d1 = FixedArray::make(n - 1, 0.0)
  for i = 0; i < n - 2; i = i + 1 {
    d0_base.unsafe_set(i, d0_base.unsafe_get(i) + lam)
    d0_base.unsafe_set(i + 1, d0_base.unsafe_get(i + 1) + 4.0 * lam)
    d0_base.unsafe_set(i + 2, d0_base.unsafe_get(i + 2) + lam)
    d1.unsafe_set(i, d1.unsafe_get(i) - 2.0 * lam)
    d1.unsafe_set(i + 1, d1.unsafe_get(i + 1) - 2.0 * lam)
  }
  let w = FixedArray::make(n, 1.0)
  let dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let mut z_prev = FixedArray::makei(n, fn(i) { y.unsafe_get(i) })
  let mut z_curr = FixedArray::make(n, 0.0)
  let one_minus_p = 1.0 - p
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, d0_base, d1, lam, dd, l1, l2, buf, z_curr)
    let mut max_diff = 0.0
    let mut scale = 1.0e-12
    for i = 0; i < n; i = i + 1 {
      let zi = z_curr.unsafe_get(i)
      let diff = (zi - z_prev.unsafe_get(i)).abs()
      if diff > max_diff {
        max_diff = diff
      }
      let azi = zi.abs()
      if azi > scale {
        scale = azi
      }
      w.unsafe_set(i, if y.unsafe_get(i) > zi { p } else { one_minus_p })
    }
    let tmp = z_prev
    z_prev = z_curr
    z_curr = tmp
    if max_diff / scale <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) { z_prev.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z_prev.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Asymmetrically Reweighted Penalized Least Squares (arPLS, Baek et al., 2015).
/// Zero per-iteration heap allocations via reusable fused pentadiagonal Whittaker solver.
pub fn baseline_arpls(
  y : Array[Double],
  lam? : Double = 1.0e5,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-4,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_arpls: requires at least 3 data points")
  }
  let (d0_base, d1) = build_whittaker_bands(n, lam)
  let w = FixedArray::make(n, 1.0)
  let dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, d0_base, d1, lam, dd, l1, l2, buf, z)
    // Mean and std of negative residuals d < 0
    let mut count = 0
    let mut sum_neg = 0.0
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      if di < 0.0 {
        sum_neg += di
        count += 1
      }
    }
    let m = if count > 0 { sum_neg / count.to_double() } else { 0.0 }
    let mut var_neg = 0.0
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      if di < 0.0 {
        let diff = di - m
        var_neg += diff * diff
      }
    }
    let s = if count > 1 {
      @cmp.maximum(1.0e-12, (var_neg / count.to_double()).sqrt())
    } else {
      1.0e-12
    }
    let inv_s = 1.0 / s
    let shift = 2.0 * s - m
    let mut w_diff_sq = 0.0
    let mut w_norm_sq = 1.0e-24
    for i = 0; i < n; i = i + 1 {
      let di = y.unsafe_get(i) - z.unsafe_get(i)
      let arg = @numeric.clamp(2.0 * (di - shift) * inv_s, -50.0, 50.0)
      let wi = 1.0 / (1.0 + @math.exp(arg))
      let prev_w = w.unsafe_get(i)
      let wd = wi - prev_w
      w_diff_sq += wd * wd
      w_norm_sq += prev_w * prev_w
      w.unsafe_set(i, wi)
    }
    if (w_diff_sq / w_norm_sq).sqrt() <= tol {
      converged = true
      break
    }
  }
  let baseline = Array::makei(n, fn(i) { z.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Adaptive Iteratively Reweighted Penalized Least Squares (airPLS, Zhang et al., 2010).
/// Zero per-iteration heap allocations via reusable fused pentadiagonal Whittaker solver.
pub fn baseline_airpls(
  y : Array[Double],
  lam? : Double = 1.0e5,
  max_iter? : Int = 50,
  tol? : Double = 1.0e-3,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_airpls: requires at least 3 data points")
  }
  let mut y_l1 = 0.0
  for i = 0; i < n; i = i + 1 {
    y_l1 += y.unsafe_get(i).abs()
  }
  let (d0_base, d1) = build_whittaker_bands(n, lam)
  let w = FixedArray::make(n, 1.0)
  let dd = FixedArray::make(n, 0.0)
  let l1 = FixedArray::make(n - 1, 0.0)
  let l2 = FixedArray::make(@cmp.maximum(1, n - 2), 0.0)
  let buf = FixedArray::make(n, 0.0)
  let z = FixedArray::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    whittaker_solve_into(y, w, d0_base, d1, lam, dd, l1, l2, buf, z)
    let mut neg_sum = 0.0
    for i = 0; i < n; i = i + 1 {
      let d = y.unsafe_get(i) - z.unsafe_get(i)
      if d < 0.0 {
        neg_sum += -d
      }
    }
    if neg_sum <= tol * y_l1 {
      converged = true
      break
    }
    let t_f = iter.to_double()
    let inv_neg = t_f / neg_sum
    for i = 0; i < n; i = i + 1 {
      let d = y.unsafe_get(i) - z.unsafe_get(i)
      if d >= 0.0 {
        w.unsafe_set(i, 0.0)
      } else {
        w.unsafe_set(i, @math.exp(@numeric.clamp((-d) * inv_neg, -50.0, 50.0)))
      }
    }
    let safe_inv = t_f / @cmp.maximum(1.0e-12, neg_sum)
    w.unsafe_set(0, @math.exp(@numeric.clamp((y.unsafe_get(0) - z.unsafe_get(0)).abs() * safe_inv, 0.0, 20.0)))
    w.unsafe_set(n - 1, @math.exp(@numeric.clamp((y.unsafe_get(n - 1) - z.unsafe_get(n - 1)).abs() * safe_inv, 0.0, 20.0)))
  }
  let baseline = Array::makei(n, fn(i) { z.unsafe_get(i) })
  let corrected = Array::makei(n, fn(i) { y.unsafe_get(i) - z.unsafe_get(i) })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// SNIP (Statistics-sensitive Non-linear Iterative Peak-clipping, Ryan et al., 1988).
/// Widely used for XRD, EDS, and gamma-ray spectra; supports optional LLS compression.
pub fn baseline_snip(
  y : Array[Double],
  max_half_window? : Int = 40,
  lls? : Bool = false,
  decreasing? : Bool = true,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    raise @numeric.InvalidInput("baseline_snip: requires at least 3 data points")
  }
  let m = @cmp.minimum(max_half_window, (n - 1) / 2)
  let mut min_y = y[0]
  for v in y {
    if v < min_y {
      min_y = v
    }
  }
  let shift = if lls && min_y < 0.0 { -min_y } else { 0.0 }
  let mut buf = if lls {
    Array::makei(n, fn(i) {
      @math.ln(@math.ln((y[i] + shift + 1.0).sqrt() + 1.0) + 1.0)
    })
  } else {
    y.copy()
  }
  let mut steps = 0
  for step = 0; step < m; step = step + 1 {
    let p = if decreasing { m - step } else { step + 1 }
    let next = buf.copy()
    for i = p; i < n - p; i = i + 1 {
      let avg = 0.5 * (buf[i - p] + buf[i + p])
      if avg < buf[i] {
        next[i] = avg
      }
    }
    buf = next
    steps += 1
  }
  let baseline = if lls {
    Array::makei(n, fn(i) {
      let e1 = @math.exp(buf[i]) - 1.0
      let e2 = @math.exp(e1) - 1.0
      e2 * e2 - 1.0 - shift
    })
  } else {
    buf
  }
  let corrected = Array::makei(n, fn(i) { y[i] - baseline[i] })
  { baseline, corrected, n_iter: steps, converged: true }
}

///|
fn endpoint_averages(y : Array[Double], avg_points : Int) -> (Double, Double) {
  let n = y.length()
  let k = @cmp.maximum(1, @cmp.minimum(avg_points, n / 2))
  let mut s_lo = 0.0
  let mut s_hi = 0.0
  for i = 0; i < k; i = i + 1 {
    s_lo += y.unsafe_get(i)
    s_hi += y.unsafe_get(n - 1 - i)
  }
  (s_lo / k.to_double(), s_hi / k.to_double())
}

///|
/// Iterative Shirley background for XPS spectra (Proctor & Sherwood, 1982).
/// Automatically handles both ascending and descending energy axes, optional endpoint
/// averaging (`endpoint_avg`), and optional Smart Shirley clamping (`smart`).
pub fn baseline_shirley(
  x : Array[Double],
  y : Array[Double],
  max_iter? : Int = 50,
  tol? : Double = 1.0e-6,
  endpoint_avg? : Int = 1,
  smart? : Bool = false,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n < 3 {
    raise @numeric.InvalidInput("baseline_shirley: x and y must have equal length >= 3")
  }
  if max_iter < 1 || tol <= 0.0 {
    raise @numeric.InvalidInput("baseline_shirley: requires max_iter >= 1 and tol > 0")
  }
  // Standard XPS convention: higher binding energy has higher background (inelastic tail).
  let ascending = x[n - 1] >= x[0]
  let y_work = if ascending { y.copy() } else { Array::makei(n, fn(i) { y[n - 1 - i] }) }
  let x_work = if ascending { x.copy() } else { Array::makei(n, fn(i) { x[n - 1 - i] }) }
  let (y_lo, y_hi) = endpoint_averages(y_work, endpoint_avg)
  let mut bg = Array::make(n, y_lo)
  let cum = Array::make(n, 0.0)
  let mut iter = 0
  let mut converged = false
  let mut max_y = 0.0
  for v in y_work {
    let av = v.abs()
    if av > max_y {
      max_y = av
    }
  }
  let x_span = (x_work[n - 1] - x_work[0]).abs()
  let y_step = (y_hi - y_lo).abs()
  let scale = if y_step > 0.0 {
    y_step
  } else if max_y > 0.0 {
    max_y
  } else {
    1.0
  }
  let area_tol = @cmp.maximum(1.0e-15 * scale * @cmp.maximum(x_span, 1.0e-300), 1.0e-300)
  while iter < max_iter {
    iter += 1
    cum[0] = 0.0
    for i = 1; i < n; i = i + 1 {
      let mut f0 = y_work[i - 1] - bg[i - 1]
      let mut f1 = y_work[i] - bg[i]
      if smart {
        if f0 < 0.0 { f0 = 0.0 }
        if f1 < 0.0 { f1 = 0.0 }
      }
      cum[i] = cum[i - 1] + 0.5 * (f0 + f1) * (x_work[i] - x_work[i - 1]).abs()
    }
    let total = cum[n - 1]
    if total.abs() <= area_tol {
      // Degenerate zero-area spectrum: fall back to linear background
      let span = @cmp.maximum(1.0e-300, x_span)
      bg = Array::makei(n, fn(i) {
        y_lo + (y_hi - y_lo) * ((x_work[i] - x_work[0]).abs() / span)
      })
      converged = true
      break
    }
    let bg_new = Array::make(n, 0.0)
    let mut max_diff = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut b_i = y_lo + (y_hi - y_lo) * (cum[i] / total)
      if smart && b_i > y_work[i] {
        b_i = y_work[i]
      }
      bg_new[i] = b_i
      let d = (b_i - bg[i]).abs() / scale
      if d > max_diff {
        max_diff = d
      }
    }
    bg = bg_new
    if max_diff <= tol {
      converged = true
      break
    }
  }
  let baseline = if ascending { bg } else { Array::makei(n, fn(i) { bg[n - 1 - i] }) }
  let corrected = Array::makei(n, fn(i) { y[i] - baseline[i] })
  { baseline, corrected, n_iter: iter, converged }
}

///|
/// Universal Tougaard inelastic background for XPS spectra (Tougaard 1989 / 1997).
/// - 2-parameter universal (`d == 0.0`, metals/oxides): `K(T) = B * T / (C + T^2)^2`
/// - 3-parameter universal (`d > 0.0`, polymers/semiconductors): `K(T) = B * T / ((C - T^2)^2 + D * T^2)`
/// Default universal parameters: `c = 1643.0 eV^2`, `d = 0.0`; if `b` is omitted,
/// `b` is automatically scaled to match the high-binding-energy endpoint.
pub fn baseline_tougaard(
  x : Array[Double],
  y : Array[Double],
  b? : Double,
  c? : Double = 1643.0,
  d? : Double = 0.0,
  endpoint_avg? : Int = 1,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n < 3 {
    raise @numeric.InvalidInput("baseline_tougaard: x and y must have equal length >= 3")
  }
  if c <= 0.0 || d < 0.0 {
    raise @numeric.InvalidInput("baseline_tougaard: requires c > 0 and d >= 0")
  }
  let ascending = x[n - 1] >= x[0]
  let xw = if ascending { x.copy() } else { Array::makei(n, fn(i) { x[n - 1 - i] }) }
  let yw = if ascending { y.copy() } else { Array::makei(n, fn(i) { y[n - 1 - i] }) }
  let (y_lo, y_hi) = endpoint_averages(yw, endpoint_avg)
  let kernel = fn(t : Double) -> Double {
    if t <= 0.0 {
      return 0.0
    }
    let t2 = t * t
    let denom = if d > 0.0 {
      let diff = c - t2
      diff * diff + d * t2
    } else {
      let sum = c + t2
      sum * sum
    }
    if denom > 1.0e-18 { t / denom } else { 0.0 }
  }
  // Compute unscaled convolution integral I(E) = int_{E_min}^E (y(E') - y_lo) * K_1(E - E') dE'
  let raw_bg = Array::make(n, 0.0)
  for i = 1; i < n; i = i + 1 {
    let ei = xw[i]
    let mut acc = 0.0
    for j = 0; j < i; j = j + 1 {
      let t0 = ei - xw[j]
      let t1 = ei - xw[j + 1]
      let k0 = kernel(t0)
      let k1 = kernel(t1)
      let f0 = (yw[j] - y_lo) * k0
      let f1 = (yw[j + 1] - y_lo) * k1
      acc += 0.5 * (f0 + f1) * (xw[j + 1] - xw[j]).abs()
    }
    raw_bg[i] = acc
  }
  let b_eff = match b {
    Some(v) => v
    None =>
      if raw_bg[n - 1].abs() > 1.0e-15 {
        (y_hi - y_lo) / raw_bg[n - 1]
      } else {
        0.0
      }
  }
  let bg = Array::makei(n, fn(i) { y_lo + b_eff * raw_bg[i] })
  let baseline = if ascending { bg } else { Array::makei(n, fn(i) { bg[n - 1 - i] }) }
  let corrected = Array::makei(n, fn(i) { y[i] - baseline[i] })
  { baseline, corrected, n_iter: 1, converged: true }
}

///|
/// Iterative Modified Polynomial (ModPoly) baseline correction (Lieber & Mahadevan-Jansen, 2003).
pub fn baseline_modpoly(
  x : Array[Double],
  y : Array[Double],
  poly_order? : Int = 3,
  max_iter? : Int = 100,
  tol? : Double = 1.0e-4,
) -> BaselineResult raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() || n <= poly_order {
    raise @numeric.InvalidInput("baseline_modpoly: invalid input length")
  }
  // Normalize x to [-1, 1] for conditioning
  let mut xmin = x[0]
  let mut xmax = x[0]
  for v in x {
    if v < xmin { xmin = v }
    if v > xmax { xmax = v }
  }
  let span = @cmp.maximum(1.0e-12, xmax - xmin)
  let xn = Array::makei(n, fn(i) { 2.0 * (x[i] - xmin) / span - 1.0 })
  let cols = poly_order + 1
  let vmat = @matrix.Matrix::zeros(n, cols)
  for i = 0; i < n; i = i + 1 {
    let mut p = 1.0
    for k = 0; k < cols; k = k + 1 {
      vmat.unsafe_set(i, k, p)
      p *= xn[i]
    }
  }
  let y_curr = y.copy()
  let mut bg = y.copy()
  let mut iter = 0
  let mut converged = false
  while iter < max_iter {
    iter += 1
    let coeffs = @linalg.lstsq(vmat, y_curr).x
    let bg_new = vmat.mat_vec(coeffs)
    let mut diff_norm = 0.0
    let mut bg_norm = 1.0e-12
    for i = 0; i < n; i = i + 1 {
      let d = bg_new[i] - bg[i]
      diff_norm += d * d
      bg_norm += bg_new[i] * bg_new[i]
      y_curr[i] = @cmp.minimum(y_curr[i], bg_new[i])
    }
    bg = bg_new
    if (diff_norm / bg_norm).sqrt() <= tol {
      converged = true
      break
    }
  }
  let corrected = Array::makei(n, fn(i) { y[i] - bg[i] })
  { baseline: bg, corrected, n_iter: iter, converged }
}

///|
/// Detected peak metadata including prominence, bases, and interpolated width (FWHM at `rel_height=0.5`).
#derive(Debug)
pub struct PeakInfo {
  index : Int
  height : Double
  prominence : Double
  left_base : Int
  right_base : Int
  width : Double
  width_height : Double
  left_ip : Double
  right_ip : Double
}

///|
/// Detects local maxima in 1D signal `y` with filtering by minimum `height`, `threshold`,
/// `distance`, and `prominence`, computing exact prominences and interpolated widths (`rel_height=0.5` = FWHM).
pub fn find_peaks(
  y : Array[Double],
  height? : Double,
  threshold? : Double,
  distance? : Int,
  prominence? : Double,
  rel_height? : Double = 0.5,
) -> Array[PeakInfo] raise @numeric.NumericError {
  let n = y.length()
  if n < 3 {
    return []
  }
  if rel_height <= 0.0 || rel_height >= 1.0 {
    raise @numeric.InvalidInput("find_peaks: rel_height must be in (0, 1)")
  }
  // Step 1: Find all strict local maxima (handling flat plateaus by taking midpoint)
  let raw_peaks : Array[Int] = []
  let mut i = 1
  while i < n - 1 {
    if y[i] > y[i - 1] {
      let mut ahead = i + 1
      while ahead < n - 1 && y[ahead] == y[i] {
        ahead += 1
      }
      if y[i] > y[ahead] {
        let mid = (i + ahead - 1) / 2
        let ok_h = match height {
          Some(h) => y[mid] >= h
          None => true
        }
        let ok_t = match threshold {
          Some(th) =>
            y[mid] - y[i - 1] >= th && y[mid] - y[ahead] >= th
          None => true
        }
        if ok_h && ok_t {
          raw_peaks.push(mid)
        }
      }
      i = ahead
    } else {
      i += 1
    }
  }
  // Step 2: Distance filtering (greedy by descending peak height, matching scipy.signal.find_peaks)
  let kept_indices : Array[Int] = match distance {
    Some(dist) =>
      if dist <= 1 {
        raw_peaks
      } else {
        let order = Array::makei(raw_peaks.length(), fn(k) { k })
        for a = 1; a < order.length(); a = a + 1 {
          let key = order[a]
          let kv = y[raw_peaks[key]]
          let mut b = a - 1
          while b >= 0 && y[raw_peaks[order[b]]] < kv {
            order[b + 1] = order[b]
            b -= 1
          }
          order[b + 1] = key
        }
        let keep = Array::make(raw_peaks.length(), true)
        for pos in order {
          if !keep[pos] {
            continue
          }
          let pk = raw_peaks[pos]
          for other = 0; other < raw_peaks.length(); other = other + 1 {
            if other != pos && keep[other] && (raw_peaks[other] - pk).abs() < dist {
              keep[other] = false
            }
          }
        }
        let res : Array[Int] = []
        for k = 0; k < raw_peaks.length(); k = k + 1 {
          if keep[k] {
            res.push(raw_peaks[k])
          }
        }
        res
      }
    None => raw_peaks
  }
  // Step 3: Compute prominence, bases, and interpolated width at rel_height
  let out : Array[PeakInfo] = []
  for pk in kept_indices {
    let pk_h = y[pk]
    // Scan left until higher peak or boundary
    let mut left_min = pk_h
    let mut left_base = pk
    let mut l = pk - 1
    while l >= 0 {
      if y[l] < left_min {
        left_min = y[l]
        left_base = l
      }
      if y[l] > pk_h {
        break
      }
      l -= 1
    }
    // Scan right until higher peak or boundary
    let mut right_min = pk_h
    let mut right_base = pk
    let mut r = pk + 1
    while r < n {
      if y[r] < right_min {
        right_min = y[r]
        right_base = r
      }
      if y[r] > pk_h {
        break
      }
      r += 1
    }
    let ref_level = @cmp.maximum(left_min, right_min)
    let prom = pk_h - ref_level
    let ok_p = match prominence {
      Some(p_min) => prom >= p_min
      None => true
    }
    if !ok_p {
      continue
    }
    // Width at evaluation height `pk_h - prom * rel_height`
    let eval_h = pk_h - prom * rel_height
    let mut li = pk
    while li > left_base && y[li] > eval_h {
      li -= 1
    }
    let left_ip = if y[li] < eval_h && li < pk {
      li.to_double() + (eval_h - y[li]) / (y[li + 1] - y[li])
    } else {
      li.to_double()
    }
    let mut ri = pk
    while ri < right_base && y[ri] > eval_h {
      ri += 1
    }
    let right_ip = if y[ri] < eval_h && ri > pk {
      ri.to_double() - (eval_h - y[ri]) / (y[ri - 1] - y[ri])
    } else {
      ri.to_double()
    }
    out.push({
      index: pk,
      height: pk_h,
      prominence: prom,
      left_base,
      right_base,
      width: right_ip - left_ip,
      width_height: eval_h,
      left_ip,
      right_ip,
    })
  }
  out
}
