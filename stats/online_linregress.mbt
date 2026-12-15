///|
/// Zero-allocation single-pass shifted-data Welford online 1D ordinary
/// least-squares linear regression accumulator.
/// Anchoring the first valid observation `(x0, y0)` keeps all centered moments
/// in shifted coordinates `(x - x0, y - y0)`, avoiding catastrophic
/// cancellation on large-offset streams (e.g. `x = 1e9 + 0.01 * i`).
#derive(Debug)
pub struct OnlineLinRegress {
  mut n : Int32
  mut x0 : Double
  mut y0 : Double
  mut shifted_mean_x : Double
  mut shifted_mean_y : Double
  mut m2_x : Double
  mut m2_y : Double
  mut c_xy : Double
  mut has_non_finite : Bool
}

///|
/// Creates an empty `OnlineLinRegress` accumulator.
pub fn OnlineLinRegress::new() -> OnlineLinRegress {
  {
    n: 0,
    x0: 0.0,
    y0: 0.0,
    shifted_mean_x: 0.0,
    shifted_mean_y: 0.0,
    m2_x: 0.0,
    m2_y: 0.0,
    c_xy: 0.0,
    has_non_finite: false,
  }
}

///|
/// Resets all accumulated counts, shift anchors, moments, and error state to
/// zero for zero-allocation reuse.
pub fn OnlineLinRegress::reset(self : OnlineLinRegress) -> Unit {
  self.n = 0
  self.x0 = 0.0
  self.y0 = 0.0
  self.shifted_mean_x = 0.0
  self.shifted_mean_y = 0.0
  self.m2_x = 0.0
  self.m2_y = 0.0
  self.c_xy = 0.0
  self.has_non_finite = false
}

///|
/// Incorporates a single `(x, y)` observation using shifted-data Welford
/// centered moment updates with zero heap allocations.
/// If either `x` or `y` is NaN or infinite, flags the accumulator as having
/// received non-finite input without corrupting accumulated moments.
pub fn OnlineLinRegress::update(
  self : OnlineLinRegress,
  x : Double,
  y : Double,
) -> Unit {
  if !@numeric.is_finite(x) || !@numeric.is_finite(y) {
    self.has_non_finite = true
    return
  }
  if self.n == 0 {
    self.x0 = x
    self.y0 = y
    self.n = 1
    self.shifted_mean_x = 0.0
    self.shifted_mean_y = 0.0
    self.m2_x = 0.0
    self.m2_y = 0.0
    self.c_xy = 0.0
    return
  }
  let sx = x - self.x0
  let sy = y - self.y0
  self.n += 1
  let nf = self.n.to_double()
  let dx = sx - self.shifted_mean_x
  let dy = sy - self.shifted_mean_y
  self.shifted_mean_x += dx / nf
  self.shifted_mean_y += dy / nf
  let dx2 = sx - self.shifted_mean_x
  let dy2 = sy - self.shifted_mean_y
  self.m2_x += dx * dx2
  self.m2_y += dy * dy2
  self.c_xy += dx * dy2
}

///|
/// Returns the number of finite `(x, y)` observations accumulated so far.
pub fn OnlineLinRegress::count(self : OnlineLinRegress) -> Int32 {
  self.n
}

///|
/// Returns the ordinary least-squares slope `c_xy / m2_x`.
pub fn OnlineLinRegress::slope(
  self : OnlineLinRegress,
) -> Double raise @numeric.NumericError {
  if self.has_non_finite {
    raise @numeric.InvalidInput("OnlineLinRegress received non-finite input")
  }
  if self.n < 2 {
    raise @numeric.InvalidInput(
      "OnlineLinRegress::slope: requires at least 2 observations",
    )
  }
  if self.m2_x <= 1.0e-30 {
    raise @numeric.InvalidInput("OnlineLinRegress::slope: zero variance in x")
  }
  self.c_xy / self.m2_x
}

///|
/// Returns the ordinary least-squares intercept
/// `(y0 + shifted_mean_y) - slope * (x0 + shifted_mean_x)`.
pub fn OnlineLinRegress::intercept(
  self : OnlineLinRegress,
) -> Double raise @numeric.NumericError {
  if self.has_non_finite {
    raise @numeric.InvalidInput("OnlineLinRegress received non-finite input")
  }
  if self.n < 2 {
    raise @numeric.InvalidInput(
      "OnlineLinRegress::intercept: requires at least 2 observations",
    )
  }
  if self.m2_x <= 1.0e-30 {
    raise @numeric.InvalidInput(
      "OnlineLinRegress::intercept: zero variance in x",
    )
  }
  let slope = self.c_xy / self.m2_x
  let mean_x = self.x0 + self.shifted_mean_x
  let mean_y = self.y0 + self.shifted_mean_y
  mean_y - slope * mean_x
}

///|
/// Returns the coefficient of determination `R^2` in `[0, 1]`.
/// For constant `y` (`m2_y <= 1e-30`), returns `1.0` since the zero-slope line
/// fits all observations with zero residual (whereas `finish().r_value` returns
/// `0.0` to match `linregress`).
pub fn OnlineLinRegress::r_squared(
  self : OnlineLinRegress,
) -> Double raise @numeric.NumericError {
  if self.has_non_finite {
    raise @numeric.InvalidInput("OnlineLinRegress received non-finite input")
  }
  if self.n < 2 {
    raise @numeric.InvalidInput(
      "OnlineLinRegress::r_squared: requires at least 2 observations",
    )
  }
  if self.m2_x <= 1.0e-30 {
    raise @numeric.InvalidInput(
      "OnlineLinRegress::r_squared: zero variance in x",
    )
  }
  if self.m2_y <= 1.0e-30 {
    return 1.0
  }
  let slope = self.c_xy / self.m2_x
  @numeric.clamp(slope * self.c_xy / self.m2_y, 0.0, 1.0)
}

///|
/// Fast non-raising OLS evaluation returning `Some((slope, intercept, r_squared))`
/// when no non-finite inputs were seen, `count() >= 2`, and `m2_x > 1e-30`, or
/// `None` otherwise. For constant `y` (`m2_y <= 1e-30`), `r_squared` is `1.0`.
/// Designed for tight inner search loops without error-handling overhead.
pub fn OnlineLinRegress::try_fit(
  self : OnlineLinRegress,
) -> (Double, Double, Double)? {
  if self.has_non_finite || self.n < 2 || self.m2_x <= 1.0e-30 {
    return None
  }
  let slope = self.c_xy / self.m2_x
  let mean_x = self.x0 + self.shifted_mean_x
  let mean_y = self.y0 + self.shifted_mean_y
  let intercept = mean_y - slope * mean_x
  let r_squared = if self.m2_y <= 1.0e-30 {
    1.0
  } else {
    @numeric.clamp(slope * self.c_xy / self.m2_y, 0.0, 1.0)
  }
  Some((slope, intercept, r_squared))
}

///|
/// Finalizes full linear regression statistics (`slope`, `intercept`, `r_value`,
/// `p_value`, `std_err`) matching `linregress(xs, ys)`.
/// Raises `@numeric.InvalidInput` if any non-finite observation was passed or if
/// `x` has zero variance, and `@numeric.InvalidDimension` when `count() < 3`
/// (matching `linregress`). For constant `y` (`m2_y <= 1e-30`), `r_value` is
/// `0.0`, `p_value` is `1.0`, and `std_err` is `0.0` (matching `linregress`, in
/// contrast to `r_squared() == 1.0`).
///
/// Note on single-pass `std_err` precision: because residual variance is
/// recovered from `ss_res = max(0, m2_y - slope * c_xy)` without storing raw
/// samples, `std_err` has an inherent floating-point floor of approximately
/// `sqrt(eps * m2_y / (dof * m2_x))` (`~1e-8 * |slope|`) on exact collinear
/// data.
pub fn OnlineLinRegress::finish(
  self : OnlineLinRegress,
) -> LinRegressResult raise @numeric.NumericError {
  if self.has_non_finite {
    raise @numeric.InvalidInput("OnlineLinRegress received non-finite input")
  }
  if self.n < 3 {
    raise @numeric.InvalidDimension(
      "OnlineLinRegress::finish: requires at least 3 observations",
    )
  }
  if self.m2_x <= 1.0e-30 {
    raise @numeric.InvalidInput("OnlineLinRegress::finish: zero variance in x")
  }
  let slope = self.c_xy / self.m2_x
  let mean_x = self.x0 + self.shifted_mean_x
  let mean_y = self.y0 + self.shifted_mean_y
  let intercept = mean_y - slope * mean_x
  let r = if self.m2_y > 1.0e-30 {
    @numeric.clamp(self.c_xy / (self.m2_x * self.m2_y).sqrt(), -1.0, 1.0)
  } else {
    0.0
  }
  let dof = (self.n - 2).to_double()
  let ss_res = if self.m2_y <= 1.0e-30 {
    0.0
  } else {
    let raw = self.m2_y - slope * self.c_xy
    if raw > 0.0 {
      raw
    } else {
      0.0
    }
  }
  let std_err = (ss_res / (dof * self.m2_x)).sqrt()
  let r2 = r * r
  let one_minus_r2 = if 1.0 - r2 < 0.0 { 0.0 } else { 1.0 - r2 }
  let p_value = if one_minus_r2 == 0.0 {
    0.0
  } else {
    let t_stat = r.abs() * (dof / one_minus_r2).sqrt()
    2.0 * (1.0 - student_t_cdf(t_stat, dof))
  }
  { slope, intercept, r_value: r, p_value, std_err, }
}
