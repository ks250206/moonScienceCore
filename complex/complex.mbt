///|
/// Double-precision complex number `re + i * im`.
#derive(Eq, Debug)
pub(all) struct Complex {
  re : Double
  im : Double
}

///|
/// Constructs a complex number from real and imaginary parts.
pub fn Complex::new(re : Double, im : Double) -> Complex {
  { re, im }
}

///|
/// Additive identity 0 + 0i.
pub fn Complex::zero() -> Complex {
  { re: 0.0, im: 0.0 }
}

///|
/// Multiplicative identity 1 + 0i.
pub fn Complex::one() -> Complex {
  { re: 1.0, im: 0.0 }
}

///|
/// Imaginary unit 0 + 1i.
pub fn Complex::i() -> Complex {
  { re: 0.0, im: 1.0 }
}

///|
/// Embeds a real number as `x + 0i`.
pub fn Complex::from_real(x : Double) -> Complex {
  { re: x, im: 0.0 }
}

///|
/// Constructs a purely imaginary number `0 + y*i`.
pub fn Complex::from_imag(y : Double) -> Complex {
  { re: 0.0, im: y }
}

///|
/// Constructs a complex number from polar coordinates `(r, theta)` = `r * exp(i * theta)`.
pub fn Complex::from_polar(r : Double, theta : Double) -> Complex {
  { re: r * @math.cos(theta), im: r * @math.sin(theta) }
}

///|
/// Complex addition.
pub impl Add for Complex with fn add(self, other) {
  { re: self.re + other.re, im: self.im + other.im }
}

///|
/// Complex subtraction.
pub impl Sub for Complex with fn sub(self, other) {
  { re: self.re - other.re, im: self.im - other.im }
}

///|
/// Complex negation.
pub impl Neg for Complex with fn neg(self) {
  { re: -self.re, im: -self.im }
}

///|
/// Complex multiplication.
pub impl Mul for Complex with fn mul(self, other) {
  {
    re: self.re * other.re - self.im * other.im,
    im: self.re * other.im + self.im * other.re,
  }
}

///|
/// Overflow-safe complex division using Smith's algorithm.
pub impl Div for Complex with fn div(self, other) {
  let c = other.re
  let d = other.im
  if c.abs() >= d.abs() {
    let r = d / c
    let denom = c + d * r
    { re: (self.re + self.im * r) / denom, im: (self.im - self.re * r) / denom }
  } else {
    let r = c / d
    let denom = d + c * r
    { re: (self.re * r + self.im) / denom, im: (self.im * r - self.re) / denom }
  }
}

///|
/// Scalar multiplication by a real number.
pub fn Complex::scale(self : Complex, s : Double) -> Complex {
  { re: self.re * s, im: self.im * s }
}

///|
/// Complex conjugate `re - i * im`.
pub fn Complex::conj(self : Complex) -> Complex {
  { re: self.re, im: -self.im }
}

///|
/// Squared modulus `re^2 + im^2`.
pub fn Complex::norm_sq(self : Complex) -> Double {
  self.re * self.re + self.im * self.im
}

///|
/// Overflow-safe modulus `|z| = sqrt(re^2 + im^2)`.
pub fn Complex::norm(self : Complex) -> Double {
  @math.hypot(self.re, self.im)
}

///|
/// Principal argument `arg(z)` in `(-pi, pi]`.
pub fn Complex::arg(self : Complex) -> Double {
  @math.atan2(self.im, self.re)
}

///|
/// Converts to polar coordinates `(r, theta)`.
pub fn Complex::to_polar(self : Complex) -> (Double, Double) {
  (self.norm(), self.arg())
}

///|
/// Multiplicative inverse `1 / z`.
pub fn Complex::inv(self : Complex) -> Complex {
  Complex::one() / self
}

///|
/// Returns true if both real and imaginary parts are finite.
pub fn Complex::is_finite(self : Complex) -> Bool {
  @numeric.is_finite(self.re) && @numeric.is_finite(self.im)
}

///|
/// Approximate equality for complex numbers.
pub fn Complex::approx_eq(
  self : Complex,
  other : Complex,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  @numeric.approx_eq(self.re, other.re, rtol~, atol~) &&
  @numeric.approx_eq(self.im, other.im, rtol~, atol~)
}

///|
/// Complex exponential `exp(z) = exp(re) * (cos(im) + i * sin(im))`.
pub fn Complex::exp(self : Complex) -> Complex {
  let r = @math.exp(self.re)
  { re: r * @math.cos(self.im), im: r * @math.sin(self.im) }
}

///|
/// Principal complex natural logarithm `ln(z) = ln|z| + i * arg(z)`.
pub fn Complex::ln(self : Complex) -> Complex {
  { re: @math.ln(self.norm()), im: self.arg() }
}

///|
/// Principal complex square root using overflow-safe and cancellation-free formula.
pub fn Complex::sqrt(self : Complex) -> Complex {
  if self.im.is_inf() {
    let inf = 1.0 / 0.0
    return { re: inf, im: self.im }
  }
  if self.re.is_nan() || self.im.is_nan() {
    let nan = 0.0 / 0.0
    return { re: nan, im: nan }
  }
  if self.re.is_inf() {
    let inf = 1.0 / 0.0
    return if self.re > 0.0 {
      { re: inf, im: if self.im < 0.0 { -0.0 } else { 0.0 } }
    } else {
      { re: 0.0, im: if self.im < 0.0 { -inf } else { inf } }
    }
  }
  let ar = self.re.abs()
  let ai = self.im.abs()
  if ar == 0.0 && ai == 0.0 {
    return Complex::zero()
  }
  // Rescale by 1/4 before hypot/addition if components are huge to avoid overflow near DBL_MAX
  let scale_big = ar > 1.0e150 || ai > 1.0e150
  let (x, y, post) = if scale_big {
    (self.re * 0.25, self.im * 0.25, 2.0)
  } else {
    (self.re, self.im, 1.0)
  }
  let r = @math.hypot(x, y)
  if x >= 0.0 {
    let u = ((r + x) * 0.5).sqrt()
    let v = y / (2.0 * u)
    { re: u * post, im: v * post }
  } else {
    let v_abs = ((r - x) * 0.5).sqrt()
    let v = if y < 0.0 { -v_abs } else { v_abs }
    let u = y / (2.0 * v)
    { re: u * post, im: v * post }
  }
}

///|
/// Complex power `self^exponent = exp(exponent * ln(self))`.
pub fn Complex::pow(self : Complex, exponent : Complex) -> Complex {
  if self.re == 0.0 && self.im == 0.0 {
    if exponent.re == 0.0 && exponent.im == 0.0 {
      return Complex::one()
    }
    return Complex::zero()
  }
  (exponent * self.ln()).exp()
}

///|
/// Real power `self^p`.
pub fn Complex::pow_real(self : Complex, p : Double) -> Complex {
  let (r, theta) = self.to_polar()
  Complex::from_polar(@math.pow(r, p), theta * p)
}

///|
/// Complex sine `sin(a + bi) = sin(a)cosh(b) + i*cos(a)sinh(b)`.
pub fn Complex::sin(self : Complex) -> Complex {
  {
    re: @math.sin(self.re) * @math.cosh(self.im),
    im: @math.cos(self.re) * @math.sinh(self.im),
  }
}

///|
/// Complex cosine `cos(a + bi) = cos(a)cosh(b) - i*sin(a)sinh(b)`.
pub fn Complex::cos(self : Complex) -> Complex {
  {
    re: @math.cos(self.re) * @math.cosh(self.im),
    im: -@math.sin(self.re) * @math.sinh(self.im),
  }
}

///|
/// Complex tangent `tan(z) = sin(z) / cos(z)`, overflow-safe for large `|im|`.
pub fn Complex::tan(self : Complex) -> Complex {
  if self.re.is_nan() || self.im.is_nan() {
    let nan = 0.0 / 0.0
    return { re: nan, im: nan }
  }
  if self.im > 20.0 {
    return { re: 0.0, im: 1.0 }
  }
  if self.im < -20.0 {
    return { re: 0.0, im: -1.0 }
  }
  self.sin() / self.cos()
}

///|
/// Complex hyperbolic sine `sinh(a + bi) = sinh(a)cos(b) + i*cosh(a)sin(b)`.
pub fn Complex::sinh(self : Complex) -> Complex {
  {
    re: @math.sinh(self.re) * @math.cos(self.im),
    im: @math.cosh(self.re) * @math.sin(self.im),
  }
}

///|
/// Complex hyperbolic cosine `cosh(a + bi) = cosh(a)cos(b) + i*sinh(a)sin(b)`.
pub fn Complex::cosh(self : Complex) -> Complex {
  {
    re: @math.cosh(self.re) * @math.cos(self.im),
    im: @math.sinh(self.re) * @math.sin(self.im),
  }
}

///|
/// Complex hyperbolic tangent `tanh(z) = sinh(z) / cosh(z)`, overflow-safe for large `|re|`
/// (critical for high-frequency EIS Warburg diffusion impedance `tanh(sqrt(i * omega * tau))`).
pub fn Complex::tanh(self : Complex) -> Complex {
  if self.re.is_nan() || self.im.is_nan() {
    let nan = 0.0 / 0.0
    return { re: nan, im: nan }
  }
  if self.re > 20.0 {
    return { re: 1.0, im: 0.0 }
  }
  if self.re < -20.0 {
    return { re: -1.0, im: 0.0 }
  }
  self.sinh() / self.cosh()
}

///|
/// Principal complex inverse sine `asin(z)` using Kahan's cancellation-free branch formula
/// (matches C99 `casin` / Python `cmath.asin` / NumPy `arcsin` across all quadrants and large `|z|`).
pub fn Complex::asin(self : Complex) -> Complex {
  let u = self.re
  let v = self.im
  if u.is_nan() || v.is_nan() {
    let nan = 0.0 / 0.0
    return { re: nan, im: nan }
  }
  let au = u.abs()
  let av = v.abs()
  let r1 = @math.hypot(au + 1.0, av)
  let r2 = @math.hypot(au - 1.0, av)
  let a = 0.5 * (r1 + r2)
  let a_safe = if a < 1.0 { 1.0 } else { a }
  let re = if au > 1.0e8 || av > 1.0e8 {
    @math.atan2(u, av)
  } else {
    @math.asin(@numeric.clamp(u / a_safe, -1.0, 1.0))
  }
  let mag_im = if a_safe > 1.0e8 {
    @math.ln(2.0 * a_safe)
  } else {
    // Cancellation-free a - 1 for both |u| < 1 and |u| >= 1
    let a_minus_1 = if au < 1.0 {
      0.5 * (av * av / (r1 + (1.0 + au)) + av * av / (r2 + (1.0 - au)))
    } else {
      0.5 * ((au - 1.0) + r2 + av * av / (r1 + (au + 1.0)))
    }
    let am1 = if a_minus_1 > 0.0 { a_minus_1 } else { 0.0 }
    let s = (am1 * (a_safe + 1.0)).sqrt()
    @math.ln(a_safe + s)
  }
  let im = if v < 0.0 { -mag_im } else { mag_im }
  { re, im }
}

///|
/// Principal complex inverse cosine `acos(z) = pi/2 - asin(z)`.
pub fn Complex::acos(self : Complex) -> Complex {
  Complex::from_real(@numeric.PI * 0.5) - self.asin()
}

///|
/// Principal complex inverse tangent `atan(z) = (i/2) * ln((1 - iz) / (1 + iz))`.
pub fn Complex::atan(self : Complex) -> Complex {
  let iz = Complex::new(-self.im, self.re)
  let ratio = (Complex::one() - iz) / (Complex::one() + iz)
  let l = ratio.ln()
  { re: -0.5 * l.im, im: 0.5 * l.re }
}
