///|
/// Statistical analysis: descriptive statistics, covariance/correlation, probability distributions
/// (Normal, Student-t, Chi-squared, F), linear/multiple regression, PCA via SVD, and hypothesis tests.

///|
pub fn mean(xs : Array[Double]) -> Double raise @numeric.NumericError {
  if xs.is_empty() {
    raise @numeric.InvalidInput("stats::mean: empty array")
  }
  @numeric.neumaier_sum(xs) / xs.length().to_double()
}

///|
pub fn variance(
  xs : Array[Double],
  ddof~ : Int32 = 1,
) -> Double raise @numeric.NumericError {
  let n = xs.length()
  if n <= ddof {
    raise @numeric.InvalidInput("stats::variance: length must exceed ddof")
  }
  let m = mean(xs)
  let mut sum = 0.0
  let mut c = 0.0
  for x in xs {
    let d = x - m
    let sq = d * d
    let t = sum + sq
    if sum.abs() >= sq.abs() {
      c += sum - t + sq
    } else {
      c += sq - t + sum
    }
    sum = t
  }
  (sum + c) / (n - ddof).to_double()
}

///|
pub fn std_dev(
  xs : Array[Double],
  ddof~ : Int32 = 1,
) -> Double raise @numeric.NumericError {
  variance(xs, ddof~).sqrt()
}

///|
/// In-place `O(N)` expected-time 3-way Hoare Quickselect with median-of-three pivot.
/// Postcondition: `a[k]` holds the `k`-th smallest element, every element in `a[0..k-1]` is `<= a[k]`,
/// and every element in `a[k+1..n-1]` is `>= a[k]`.
fn quickselect_inplace(a : FixedArray[Double], k : Int32) -> Double {
  let mut left = 0
  let mut right = a.length() - 1
  while left < right {
    let mid = left + ((right - left) >> 1)
    let al = a.unsafe_get(left)
    let am = a.unsafe_get(mid)
    let ar = a.unsafe_get(right)
    let pivot = if al <= am {
      if am <= ar {
        am
      } else if al <= ar {
        ar
      } else {
        al
      }
    } else if al <= ar {
      al
    } else if am <= ar {
      ar
    } else {
      am
    }
    let mut lt = left
    let mut i = left
    let mut gt = right
    while i <= gt {
      let v = a.unsafe_get(i)
      if v < pivot {
        a.unsafe_set(i, a.unsafe_get(lt))
        a.unsafe_set(lt, v)
        lt += 1
        i += 1
      } else if v > pivot {
        a.unsafe_set(i, a.unsafe_get(gt))
        a.unsafe_set(gt, v)
        gt -= 1
      } else {
        i += 1
      }
    }
    if k < lt {
      right = lt - 1
    } else if k > gt {
      left = gt + 1
    } else {
      return pivot
    }
  }
  a.unsafe_get(k)
}

///|
/// Linear-interpolated quantile for `q in [0, 1]` using `O(N)` Quickselect.
pub fn quantile(
  xs : Array[Double],
  q : Double,
) -> Double raise @numeric.NumericError {
  let n = xs.length()
  if n == 0 {
    raise @numeric.InvalidInput("stats::quantile: empty array")
  }
  if q < 0.0 || q > 1.0 {
    raise @numeric.OutOfRange("stats::quantile: q must be in [0, 1]")
  }
  if n == 1 {
    return xs.unsafe_get(0)
  }
  if q == 0.0 {
    let mut m = xs.unsafe_get(0)
    for i = 1; i < n; i = i + 1 {
      let v = xs.unsafe_get(i)
      if v < m {
        m = v
      }
    }
    return m
  }
  if q == 1.0 {
    let mut m = xs.unsafe_get(0)
    for i = 1; i < n; i = i + 1 {
      let v = xs.unsafe_get(i)
      if v > m {
        m = v
      }
    }
    return m
  }
  let pos = q * (n - 1).to_double()
  let lo = @math.floor(pos).to_int()
  let hi = @cmp.minimum(n - 1, lo + 1)
  let frac = pos - lo.to_double()
  let buf = FixedArray::makei(n, fn(i) { xs.unsafe_get(i) })
  let val_lo = quickselect_inplace(buf, lo)
  if hi == lo || frac == 0.0 {
    return val_lo
  }
  let mut val_hi = buf.unsafe_get(lo + 1)
  for i = lo + 2; i < n; i = i + 1 {
    let v = buf.unsafe_get(i)
    if v < val_hi {
      val_hi = v
    }
  }
  val_lo + frac * (val_hi - val_lo)
}

///|
pub fn median(xs : Array[Double]) -> Double raise @numeric.NumericError {
  quantile(xs, 0.5)
}

///|
pub fn covariance(
  x : Array[Double],
  y : Array[Double],
  ddof~ : Int32 = 1,
) -> Double raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n <= ddof {
    raise @numeric.InvalidDimension("stats::covariance: invalid lengths")
  }
  let mx = mean(x)
  let my = mean(y)
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    s += (x[i] - mx) * (y[i] - my)
  }
  s / (n - ddof).to_double()
}

///|
/// Pearson product-moment correlation coefficient `r in [-1, 1]`.
pub fn pearson_r(
  x : Array[Double],
  y : Array[Double],
) -> Double raise @numeric.NumericError {
  let sx = std_dev(x)
  let sy = std_dev(y)
  if sx == 0.0 || sy == 0.0 {
    raise @numeric.InvalidInput("stats::pearson_r: zero variance input")
  }
  @numeric.clamp(covariance(x, y) / (sx * sy), -1.0, 1.0)
}

///|
/// Sample covariance matrix of an `n_samples x n_features` data matrix (row-major sequential access).
pub fn cov_matrix(
  data : @matrix.Matrix,
  ddof~ : Int32 = 1,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = data.rows()
  let p = data.cols()
  if n <= ddof || p == 0 {
    raise @numeric.InvalidDimension("stats::cov_matrix: insufficient samples")
  }
  let raw = data.raw_data()
  let means = FixedArray::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    for j = 0; j < p; j = j + 1 {
      means.unsafe_set(j, means.unsafe_get(j) + raw.unsafe_get(row_off + j))
    }
  }
  let inv_n = 1.0 / n.to_double()
  for j = 0; j < p; j = j + 1 {
    means.unsafe_set(j, means.unsafe_get(j) * inv_n)
  }
  let out = @matrix.Matrix::zeros(p, p)
  let out_raw = out.raw_data()
  let diff = FixedArray::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    for j = 0; j < p; j = j + 1 {
      diff.unsafe_set(j, raw.unsafe_get(row_off + j) - means.unsafe_get(j))
    }
    for j = 0; j < p; j = j + 1 {
      let dj = diff.unsafe_get(j)
      let out_row = j * p
      for k = j; k < p; k = k + 1 {
        out_raw.unsafe_set(
          out_row + k,
          out_raw.unsafe_get(out_row + k) + dj * diff.unsafe_get(k),
        )
      }
    }
  }
  let inv_denom = 1.0 / (n - ddof).to_double()
  for j = 0; j < p; j = j + 1 {
    let out_row = j * p
    out_raw.unsafe_set(out_row + j, out_raw.unsafe_get(out_row + j) * inv_denom)
    for k = j + 1; k < p; k = k + 1 {
      let c = out_raw.unsafe_get(out_row + k) * inv_denom
      out_raw.unsafe_set(out_row + k, c)
      out_raw.unsafe_set(k * p + j, c)
    }
  }
  out
}

///|
/// Standard or scaled Normal PDF.
pub fn normal_pdf(
  x : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_pdf: sigma must be > 0")
  }
  let z = (x - mu) / sigma
  @math.exp(-0.5 * z * z) / (sigma * @numeric.SQRT_2 * @numeric.SQRT_PI)
}

///|
/// Normal CDF `P(X <= x)`.
pub fn normal_cdf(
  x : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_cdf: sigma must be > 0")
  }
  0.5 * (1.0 + @special.erf((x - mu) / (sigma * @numeric.SQRT_2)))
}

///|
/// Normal inverse CDF (quantile function) for `p in (0, 1)`.
pub fn normal_ppf(
  p : Double,
  mu~ : Double = 0.0,
  sigma~ : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if p <= 0.0 || p >= 1.0 || sigma <= 0.0 {
    raise @numeric.OutOfRange("normal_ppf: requires p in (0, 1) and sigma > 0")
  }
  mu + sigma * @numeric.SQRT_2 * @special.erfinv(2.0 * p - 1.0)
}

///|
/// Student-t CDF `P(T <= t)` with `dof > 0`.
pub fn student_t_cdf(
  t : Double,
  dof : Double,
) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("student_t_cdf: dof must be > 0")
  }
  let x = dof / (dof + t * t)
  let ib = @special.betainc(0.5 * dof, 0.5, x)
  if t >= 0.0 {
    1.0 - 0.5 * ib
  } else {
    0.5 * ib
  }
}

///|
/// Chi-squared CDF `P(X <= x)` with `dof > 0`.
pub fn chi2_cdf(x : Double, dof : Double) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("chi2_cdf: dof must be > 0")
  }
  if x <= 0.0 {
    return 0.0
  }
  @special.gammainc(0.5 * dof, 0.5 * x)
}

///|
/// Chi-squared survival function `P(X >= x) = 1 - CDF(x)`.
pub fn chi2_sf(x : Double, dof : Double) -> Double raise @numeric.NumericError {
  if dof <= 0.0 {
    raise @numeric.OutOfRange("chi2_sf: dof must be > 0")
  }
  if x <= 0.0 {
    return 1.0
  }
  @special.gammaincc(0.5 * dof, 0.5 * x)
}

///|
/// Result of simple linear regression `y = slope * x + intercept`.
#derive(Debug)
pub struct LinRegressResult {
  slope : Double
  intercept : Double
  r_value : Double
  p_value : Double
  std_err : Double
}

///|
/// Ordinary least-squares simple linear regression with two-sided slope p-value.
pub fn linregress(
  x : Array[Double],
  y : Array[Double],
) -> LinRegressResult raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n < 3 {
    raise @numeric.InvalidDimension("linregress: requires equal lengths >= 3")
  }
  let mx = mean(x)
  let my = mean(y)
  let mut sxx = 0.0
  let mut sxy = 0.0
  let mut syy = 0.0
  for i = 0; i < n; i = i + 1 {
    let dx = x[i] - mx
    let dy = y[i] - my
    sxx += dx * dx
    sxy += dx * dy
    syy += dy * dy
  }
  if sxx <= 1.0e-30 {
    raise @numeric.InvalidInput("linregress: zero variance in x")
  }
  let slope = sxy / sxx
  let intercept = my - slope * mx
  let r = if syy > 1.0e-30 {
    @numeric.clamp(sxy / (sxx * syy).sqrt(), -1.0, 1.0)
  } else {
    0.0
  }
  let dof = (n - 2).to_double()
  let mut ss_res = 0.0
  for i = 0; i < n; i = i + 1 {
    let e = y[i] - (slope * x[i] + intercept)
    ss_res += e * e
  }
  let std_err = (ss_res / (dof * sxx)).sqrt()
  let p_value = if (1.0 - r * r).abs() <= 1.0e-15 {
    0.0
  } else {
    let t_stat = r.abs() * (dof / (1.0 - r * r)).sqrt()
    2.0 * (1.0 - student_t_cdf(t_stat, dof))
  }
  { slope, intercept, r_value: r, p_value, std_err, }
}

///|
/// Result of Principal Component Analysis (PCA).
#derive(Debug)
pub struct PcaResult {
  components : @matrix.Matrix // k x p principal axes (rows)
  explained_variance : Array[Double]
  explained_variance_ratio : Array[Double]
  mean : Array[Double]
  transformed : @matrix.Matrix // n x k scores
}

///|
/// Applies deterministic largest-magnitude sign canonicalization to row `offset`
/// of length `p` inside flat row-major storage `raw`.
fn pca_canonicalize_row_sign(
  raw : FixedArray[Double],
  offset : Int32,
  p : Int32,
) -> Unit {
  let mut max_abs = -1.0
  let mut sign = 1.0
  for j = 0; j < p; j = j + 1 {
    let v = raw.unsafe_get(offset + j)
    let av = v.abs()
    if av > max_abs {
      max_abs = av
      sign = if v < 0.0 { -1.0 } else { 1.0 }
    }
  }
  if sign < 0.0 {
    for j = 0; j < p; j = j + 1 {
      raw.unsafe_set(offset + j, -raw.unsafe_get(offset + j))
    }
  }
}

///|
/// Completes an orthonormal nullspace axis in `R^p` orthogonal to the first
/// `filled` component rows of `comp_raw` via Modified Gram-Schmidt starting
/// from standard basis vectors, writing the canonicalized unit vector into row
/// `filled`.
fn pca_complete_nullspace_row(
  comp_raw : FixedArray[Double],
  filled : Int32,
  p : Int32,
) -> Unit {
  let dst_off = filled * p
  for basis = 0; basis < p; basis = basis + 1 {
    for j = 0; j < p; j = j + 1 {
      comp_raw.unsafe_set(dst_off + j, 0.0)
    }
    comp_raw.unsafe_set(dst_off + basis, 1.0)
    // Two MGS passes ensure machine-precision orthogonality even near rank boundaries.
    for pass = 0; pass < 2; pass = pass + 1 {
      for m = 0; m < filled; m = m + 1 {
        let prev_off = m * p
        let mut dot = 0.0
        for j = 0; j < p; j = j + 1 {
          dot += comp_raw.unsafe_get(dst_off + j) *
            comp_raw.unsafe_get(prev_off + j)
        }
        if dot != 0.0 {
          for j = 0; j < p; j = j + 1 {
            comp_raw.unsafe_set(
              dst_off + j,
              comp_raw.unsafe_get(dst_off + j) -
              dot * comp_raw.unsafe_get(prev_off + j),
            )
          }
        }
      }
      if pass == 0 {
        let mut norm2_check = 0.0
        for j = 0; j < p; j = j + 1 {
          let vj = comp_raw.unsafe_get(dst_off + j)
          norm2_check += vj * vj
        }
        if norm2_check <= 1.0e-12 {
          break
        }
      }
    }
    let mut norm2 = 0.0
    for j = 0; j < p; j = j + 1 {
      let vj = comp_raw.unsafe_get(dst_off + j)
      norm2 += vj * vj
    }
    if norm2 > 1.0e-12 {
      let inv_norm = 1.0 / norm2.sqrt()
      for j = 0; j < p; j = j + 1 {
        comp_raw.unsafe_set(
          dst_off + j,
          comp_raw.unsafe_get(dst_off + j) * inv_norm,
        )
      }
      pca_canonicalize_row_sign(comp_raw, dst_off, p)
      return
    }
  }
  for j = 0; j < p; j = j + 1 {
    comp_raw.unsafe_set(dst_off + j, 0.0)
  }
  comp_raw.unsafe_set(dst_off, 1.0)
}

///|
/// Principal Component Analysis of a mean-centered `n_samples x n_features` matrix.
/// Uses the dual Gram matrix `G = (1/(n-1)) Xc Xc^T` via `@linalg.eigh` when `n < p`
/// (with MGS re-orthogonalization and orthonormal nullspace completion when
/// `n_components > rank`), and upper-triangle flat accumulation of
/// `C = (1/(n-1)) Xc^T Xc` when `n >= p`, with deterministic largest-magnitude
/// sign canonicalization.
pub fn pca(
  data : @matrix.Matrix,
  n_components? : Int32,
) -> PcaResult raise @numeric.NumericError {
  let n = data.rows()
  let p = data.cols()
  if n < 2 || p == 0 {
    raise @numeric.InvalidDimension(
      "pca: requires at least 2 samples and 1 feature",
    )
  }
  let k = match n_components {
    Some(v) =>
      if v < 1 || v > p {
        raise @numeric.OutOfRange("pca: n_components must be in [1, p]")
      } else {
        v
      }
    None => @cmp.minimum(n, p)
  }
  let raw = data.raw_data()
  let total_entries = n * p
  for idx = 0; idx < total_entries; idx = idx + 1 {
    let v = raw.unsafe_get(idx)
    if v.is_nan() || v.is_inf() {
      raise @numeric.InvalidInput("pca: input matrix contains NaN or Inf")
    }
  }
  let col_means = Array::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    for j = 0; j < p; j = j + 1 {
      col_means.unsafe_set(
        j,
        col_means.unsafe_get(j) + raw.unsafe_get(row_off + j),
      )
    }
  }
  let inv_n = 1.0 / n.to_double()
  for j = 0; j < p; j = j + 1 {
    col_means.unsafe_set(j, col_means.unsafe_get(j) * inv_n)
  }
  let c_raw = FixedArray::make(n * p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row_off = i * p
    for j = 0; j < p; j = j + 1 {
      c_raw.unsafe_set(
        row_off + j,
        raw.unsafe_get(row_off + j) - col_means.unsafe_get(j),
      )
    }
  }
  let inv_denom = 1.0 / (n - 1).to_double()
  let comps = @matrix.Matrix::zeros(k, p)
  let comp_raw = comps.raw_data()
  let exp_var = Array::make(k, 0.0)
  let exp_ratio = Array::make(k, 0.0)

  if n < p {
    // Dual Gram matrix fast path: G = (1/(n-1)) Xc Xc^T (n x n) shares all non-zero
    // eigenvalues with C = (1/(n-1)) Xc^T Xc (p x p), with loadings v_k = Xc^T u_k / ||Xc^T u_k||.
    let gram_data = FixedArray::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let ri = i * p
      for j = i; j < n; j = j + 1 {
        let rj = j * p
        let mut s = 0.0
        for m = 0; m < p; m = m + 1 {
          s += c_raw.unsafe_get(ri + m) * c_raw.unsafe_get(rj + m)
        }
        let g_ij = s * inv_denom
        gram_data.unsafe_set(i * n + j, g_ij)
        gram_data.unsafe_set(j * n + i, g_ij)
      }
    }
    let gram = @matrix.Matrix::from_fixed(n, n, gram_data)
    let eig = @linalg.eigh(gram)
    let mut total_var = 0.0
    let mut ev_max = 0.0
    for i = 0; i < n; i = i + 1 {
      let ev = eig.eigenvalues.unsafe_get(i)
      if ev > 0.0 {
        total_var += ev
        if ev > ev_max {
          ev_max = ev
        }
      }
    }
    let norm_tol = if ev_max > 0.0 {
      1.0e-15 * ((n - 1).to_double() * ev_max).sqrt()
    } else {
      0.0
    }
    let true_ev_tol = 1.0e-28 * ev_max
    let vecs = eig.eigenvectors
    for c = 0; c < k; c = c + 1 {
      let comp_off = c * p
      if c < n {
        let col = n - 1 - c
        let raw_ev = eig.eigenvalues.unsafe_get(col)
        let ev = if raw_ev > 0.0 { raw_ev } else { 0.0 }
        if ev_max > 0.0 && ev > 0.0 {
          for i = 0; i < n; i = i + 1 {
            let ui = vecs.unsafe_get(i, col)
            if ui != 0.0 {
              let ri = i * p
              for j = 0; j < p; j = j + 1 {
                comp_raw.unsafe_set(
                  comp_off + j,
                  comp_raw.unsafe_get(comp_off + j) +
                  ui * c_raw.unsafe_get(ri + j),
                )
              }
            }
          }
          // Modified Gram-Schmidt re-orthogonalization against prior components.
          for m = 0; m < c; m = m + 1 {
            let prev_off = m * p
            let mut dot = 0.0
            for j = 0; j < p; j = j + 1 {
              dot += comp_raw.unsafe_get(comp_off + j) *
                comp_raw.unsafe_get(prev_off + j)
            }
            if dot != 0.0 {
              for j = 0; j < p; j = j + 1 {
                comp_raw.unsafe_set(
                  comp_off + j,
                  comp_raw.unsafe_get(comp_off + j) -
                  dot * comp_raw.unsafe_get(prev_off + j),
                )
              }
            }
          }
          let mut norm2 = 0.0
          for j = 0; j < p; j = j + 1 {
            let vj = comp_raw.unsafe_get(comp_off + j)
            norm2 += vj * vj
          }
          let norm = norm2.sqrt()
          if norm > norm_tol {
            let inv_norm = 1.0 / norm
            for j = 0; j < p; j = j + 1 {
              comp_raw.unsafe_set(
                comp_off + j,
                comp_raw.unsafe_get(comp_off + j) * inv_norm,
              )
            }
            // Compute exact sample variance along the reconstructed unit loading
            // directly from X_c to distinguish genuine small-scale components
            // (e.g. 1e-7 features with ev ~ 1e-14) from Gram roundoff nullspace noise.
            let mut proj_sq = 0.0
            for i = 0; i < n; i = i + 1 {
              let ri = i * p
              let mut s = 0.0
              for j = 0; j < p; j = j + 1 {
                s += c_raw.unsafe_get(ri + j) *
                  comp_raw.unsafe_get(comp_off + j)
              }
              proj_sq += s * s
            }
            let true_ev = proj_sq / (n - 1).to_double()
            if true_ev > true_ev_tol {
              pca_canonicalize_row_sign(comp_raw, comp_off, p)
              exp_var.unsafe_set(c, true_ev)
              exp_ratio.unsafe_set(
                c,
                if total_var > 0.0 {
                  true_ev / total_var
                } else {
                  0.0
                },
              )
              continue
            }
          }
        }
      }
      // Nullspace component (zero eigenvalue or beyond rank).
      pca_complete_nullspace_row(comp_raw, c, p)
      exp_var.unsafe_set(c, 0.0)
      exp_ratio.unsafe_set(c, 0.0)
    }
  } else {
    // Primal covariance matrix C = (1/(n-1)) Xc^T Xc (p x p):
    // accumulate upper triangle in row-major rank-1 order, then mirror to lower triangle.
    let cov_data = FixedArray::make(p * p, 0.0)
    for i = 0; i < n; i = i + 1 {
      let row_off = i * p
      for a = 0; a < p; a = a + 1 {
        let ca = c_raw.unsafe_get(row_off + a)
        let c_row = a * p
        for b = a; b < p; b = b + 1 {
          cov_data.unsafe_set(
            c_row + b,
            cov_data.unsafe_get(c_row + b) + ca * c_raw.unsafe_get(row_off + b),
          )
        }
      }
    }
    for a = 0; a < p; a = a + 1 {
      let c_row = a * p
      cov_data.unsafe_set(c_row + a, cov_data.unsafe_get(c_row + a) * inv_denom)
      for b = a + 1; b < p; b = b + 1 {
        let c_ab = cov_data.unsafe_get(c_row + b) * inv_denom
        cov_data.unsafe_set(c_row + b, c_ab)
        cov_data.unsafe_set(b * p + a, c_ab)
      }
    }
    let cov = @matrix.Matrix::from_fixed(p, p, cov_data)
    let eig = @linalg.eigh(cov)
    let mut total_var = 0.0
    for idx = 0; idx < p; idx = idx + 1 {
      let ev = eig.eigenvalues.unsafe_get(idx)
      if ev > 0.0 {
        total_var += ev
      }
    }
    let vecs = eig.eigenvectors
    for c = 0; c < k; c = c + 1 {
      let eig_col = p - 1 - c
      let raw_ev = eig.eigenvalues.unsafe_get(eig_col)
      let ev = if raw_ev > 0.0 { raw_ev } else { 0.0 }
      exp_var.unsafe_set(c, ev)
      exp_ratio.unsafe_set(
        c,
        if total_var > 0.0 {
          ev / total_var
        } else {
          0.0
        },
      )
      let comp_off = c * p
      for j = 0; j < p; j = j + 1 {
        comp_raw.unsafe_set(comp_off + j, vecs.unsafe_get(j, eig_col))
      }
      pca_canonicalize_row_sign(comp_raw, comp_off, p)
    }
  }

  let transformed = @matrix.Matrix::zeros(n, k)
  let t_raw = transformed.raw_data()
  for i = 0; i < n; i = i + 1 {
    let c_off = i * p
    let t_off = i * k
    for c = 0; c < k; c = c + 1 {
      let comp_off = c * p
      let mut s = 0.0
      for j = 0; j < p; j = j + 1 {
        s += c_raw.unsafe_get(c_off + j) * comp_raw.unsafe_get(comp_off + j)
      }
      t_raw.unsafe_set(t_off + c, s)
    }
  }
  {
    components: comps,
    explained_variance: exp_var,
    explained_variance_ratio: exp_ratio,
    mean: col_means,
    transformed,
  }
}

///|
/// Projects a new sample matrix `x` (`n x p`) onto the fitted principal axes
/// after subtracting `self.mean`, returning an `n x k` score matrix.
pub fn PcaResult::transform(
  self : PcaResult,
  x : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.rows()
  let p = x.cols()
  let k = self.components.rows()
  if n == 0 || p != self.mean.length() || p != self.components.cols() {
    raise @numeric.InvalidDimension(
      "PcaResult::transform: feature count mismatch",
    )
  }
  let x_raw = x.raw_data()
  let comp_raw = self.components.raw_data()
  let out = @matrix.Matrix::zeros(n, k)
  let out_raw = out.raw_data()
  let centered_row = FixedArray::make(p, 0.0)
  for i = 0; i < n; i = i + 1 {
    let x_off = i * p
    for j = 0; j < p; j = j + 1 {
      centered_row.unsafe_set(
        j,
        x_raw.unsafe_get(x_off + j) - self.mean.unsafe_get(j),
      )
    }
    let out_off = i * k
    for c = 0; c < k; c = c + 1 {
      let comp_off = c * p
      let mut s = 0.0
      for j = 0; j < p; j = j + 1 {
        s += centered_row.unsafe_get(j) * comp_raw.unsafe_get(comp_off + j)
      }
      out_raw.unsafe_set(out_off + c, s)
    }
  }
  out
}

///|
/// Projects a single feature vector `row` (length `p`) onto the fitted
/// principal axes after subtracting `self.mean`, returning a length-`k` score vector.
pub fn PcaResult::transform_row(
  self : PcaResult,
  row : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  let p = row.length()
  let k = self.components.rows()
  if p != self.mean.length() || p != self.components.cols() {
    raise @numeric.InvalidDimension(
      "PcaResult::transform_row: feature count mismatch",
    )
  }
  let comp_raw = self.components.raw_data()
  let out = Array::make(k, 0.0)
  for c = 0; c < k; c = c + 1 {
    let comp_off = c * p
    let mut s = 0.0
    for j = 0; j < p; j = j + 1 {
      s += (row.unsafe_get(j) - self.mean.unsafe_get(j)) *
        comp_raw.unsafe_get(comp_off + j)
    }
    out.unsafe_set(c, s)
  }
  out
}

///|
/// Result of a statistical hypothesis test.
#derive(Debug)
pub struct TestResult {
  statistic : Double
  p_value : Double
  dof : Double
}

///|
/// One-sample two-sided Student-t test of `H0: mean(x) == popmean`.
pub fn ttest_1samp(
  x : Array[Double],
  popmean : Double,
) -> TestResult raise @numeric.NumericError {
  let n = x.length()
  if n < 2 {
    raise @numeric.InvalidInput("ttest_1samp: requires at least 2 samples")
  }
  let m = mean(x)
  let s = std_dev(x)
  let se = s / n.to_double().sqrt()
  let dof = (n - 1).to_double()
  if se <= 1.0e-30 {
    return { statistic: 0.0, p_value: 1.0, dof, }
  }
  let t = (m - popmean) / se
  let p = 2.0 * (1.0 - student_t_cdf(t.abs(), dof))
  { statistic: t, p_value: p, dof, }
}

///|
/// Welch's two-sample unequal-variance t-test (`H0: mean(x) == mean(y)`).
pub fn ttest_ind(
  x : Array[Double],
  y : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let nx = x.length().to_double()
  let ny = y.length().to_double()
  if x.length() < 2 || y.length() < 2 {
    raise @numeric.InvalidInput(
      "ttest_ind: requires >= 2 samples in each group",
    )
  }
  let vx = variance(x)
  let vy = variance(y)
  let vn1 = vx / nx
  let vn2 = vy / ny
  let se = (vn1 + vn2).sqrt()
  let dof = (vn1 + vn2) *
    (vn1 + vn2) /
    (vn1 * vn1 / (nx - 1.0) + vn2 * vn2 / (ny - 1.0))
  let t = (mean(x) - mean(y)) / se
  let p = 2.0 * (1.0 - student_t_cdf(t.abs(), dof))
  { statistic: t, p_value: p, dof, }
}

///|
/// Pearson chi-squared goodness-of-fit test.
pub fn chi2_test(
  observed : Array[Double],
  expected : Array[Double],
) -> TestResult raise @numeric.NumericError {
  let n = observed.length()
  if n != expected.length() || n < 2 {
    raise @numeric.InvalidDimension("chi2_test: equal lengths >= 2 required")
  }
  let mut stat = 0.0
  for i = 0; i < n; i = i + 1 {
    if expected[i] <= 0.0 {
      raise @numeric.InvalidInput("chi2_test: expected frequencies must be > 0")
    }
    let d = observed[i] - expected[i]
    stat += d * d / expected[i]
  }
  let dof = (n - 1).to_double()
  { statistic: stat, p_value: chi2_sf(stat, dof), dof, }
}
