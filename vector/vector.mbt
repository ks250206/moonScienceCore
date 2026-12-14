///|
/// 2D Euclidean vector.
#derive(Eq, Debug)
pub(all) struct Vec2 {
  x : Double
  y : Double
}

///|
pub fn Vec2::new(x : Double, y : Double) -> Vec2 {
  { x, y }
}

///|
pub fn Vec2::zero() -> Vec2 {
  { x: 0.0, y: 0.0 }
}

///|
pub fn Vec2::unit_x() -> Vec2 {
  { x: 1.0, y: 0.0 }
}

///|
pub fn Vec2::unit_y() -> Vec2 {
  { x: 0.0, y: 1.0 }
}

///|
pub impl Add for Vec2 with fn add(self, other) {
  { x: self.x + other.x, y: self.y + other.y }
}

///|
pub impl Sub for Vec2 with fn sub(self, other) {
  { x: self.x - other.x, y: self.y - other.y }
}

///|
pub impl Neg for Vec2 with fn neg(self) {
  { x: -self.x, y: -self.y }
}

///|
pub fn Vec2::scale(self : Vec2, s : Double) -> Vec2 {
  { x: self.x * s, y: self.y * s }
}

///|
pub fn Vec2::dot(self : Vec2, other : Vec2) -> Double {
  self.x * other.x + self.y * other.y
}

///|
/// 2D scalar cross product (z-component of 3D cross product).
pub fn Vec2::cross(self : Vec2, other : Vec2) -> Double {
  self.x * other.y - self.y * other.x
}

///|
pub fn Vec2::norm_sq(self : Vec2) -> Double {
  self.x * self.x + self.y * self.y
}

///|
pub fn Vec2::norm(self : Vec2) -> Double {
  @math.hypot(self.x, self.y)
}

///|
pub fn Vec2::normalize(self : Vec2) -> Vec2 raise @numeric.NumericError {
  let n = self.norm()
  if n == 0.0 {
    raise @numeric.InvalidInput("Vec2::normalize: zero vector")
  }
  { x: self.x / n, y: self.y / n }
}

///|
pub fn Vec2::distance(self : Vec2, other : Vec2) -> Double {
  (self - other).norm()
}

///|
pub fn Vec2::rotate(self : Vec2, radians : Double) -> Vec2 {
  let c = @math.cos(radians)
  let s = @math.sin(radians)
  { x: c * self.x - s * self.y, y: s * self.x + c * self.y }
}

///|
pub fn Vec2::lerp(self : Vec2, other : Vec2, t : Double) -> Vec2 {
  { x: self.x + t * (other.x - self.x), y: self.y + t * (other.y - self.y) }
}

///|
pub fn Vec2::approx_eq(
  self : Vec2,
  other : Vec2,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  @numeric.approx_eq(self.x, other.x, rtol~, atol~) &&
  @numeric.approx_eq(self.y, other.y, rtol~, atol~)
}

///|
/// 3D Euclidean vector (stack-friendly for crystallography, diffraction, and 3D geometry).
#derive(Eq, Debug)
pub(all) struct Vec3 {
  x : Double
  y : Double
  z : Double
}

///|
pub fn Vec3::new(x : Double, y : Double, z : Double) -> Vec3 {
  { x, y, z }
}

///|
pub fn Vec3::zero() -> Vec3 {
  { x: 0.0, y: 0.0, z: 0.0 }
}

///|
pub fn Vec3::unit_x() -> Vec3 {
  { x: 1.0, y: 0.0, z: 0.0 }
}

///|
pub fn Vec3::unit_y() -> Vec3 {
  { x: 0.0, y: 1.0, z: 0.0 }
}

///|
pub fn Vec3::unit_z() -> Vec3 {
  { x: 0.0, y: 0.0, z: 1.0 }
}

///|
pub impl Add for Vec3 with fn add(self, other) {
  { x: self.x + other.x, y: self.y + other.y, z: self.z + other.z }
}

///|
pub impl Sub for Vec3 with fn sub(self, other) {
  { x: self.x - other.x, y: self.y - other.y, z: self.z - other.z }
}

///|
pub impl Neg for Vec3 with fn neg(self) {
  { x: -self.x, y: -self.y, z: -self.z }
}

///|
pub fn Vec3::scale(self : Vec3, s : Double) -> Vec3 {
  { x: self.x * s, y: self.y * s, z: self.z * s }
}

///|
pub fn Vec3::dot(self : Vec3, other : Vec3) -> Double {
  self.x * other.x + self.y * other.y + self.z * other.z
}

///|
pub fn Vec3::cross(self : Vec3, other : Vec3) -> Vec3 {
  {
    x: self.y * other.z - self.z * other.y,
    y: self.z * other.x - self.x * other.z,
    z: self.x * other.y - self.y * other.x,
  }
}

///|
/// Scalar triple product `self . (b x c)`.
pub fn Vec3::triple_product(self : Vec3, b : Vec3, c : Vec3) -> Double {
  self.dot(b.cross(c))
}

///|
pub fn Vec3::norm_sq(self : Vec3) -> Double {
  self.x * self.x + self.y * self.y + self.z * self.z
}

///|
pub fn Vec3::norm(self : Vec3) -> Double {
  @math.hypot(@math.hypot(self.x, self.y), self.z)
}

///|
pub fn Vec3::normalize(self : Vec3) -> Vec3 raise @numeric.NumericError {
  let n = self.norm()
  if n == 0.0 {
    raise @numeric.InvalidInput("Vec3::normalize: zero vector")
  }
  { x: self.x / n, y: self.y / n, z: self.z / n }
}

///|
pub fn Vec3::distance(self : Vec3, other : Vec3) -> Double {
  (self - other).norm()
}

///|
/// Angle in radians in `[0, pi]` between two non-zero 3D vectors (numerically stable via atan2).
pub fn Vec3::angle(self : Vec3, other : Vec3) -> Double raise @numeric.NumericError {
  let n1 = self.norm()
  let n2 = other.norm()
  if n1 == 0.0 || n2 == 0.0 {
    raise @numeric.InvalidInput("Vec3::angle: zero vector")
  }
  @math.atan2(self.cross(other).norm(), self.dot(other))
}

///|
/// Orthogonal projection of `self` onto `onto`.
pub fn Vec3::project(self : Vec3, onto : Vec3) -> Vec3 raise @numeric.NumericError {
  let denom = onto.norm_sq()
  if denom == 0.0 {
    raise @numeric.InvalidInput("Vec3::project: zero target vector")
  }
  onto.scale(self.dot(onto) / denom)
}

///|
pub fn Vec3::lerp(self : Vec3, other : Vec3, t : Double) -> Vec3 {
  {
    x: self.x + t * (other.x - self.x),
    y: self.y + t * (other.y - self.y),
    z: self.z + t * (other.z - self.z),
  }
}

///|
pub fn Vec3::to_array(self : Vec3) -> Array[Double] {
  [self.x, self.y, self.z]
}

///|
pub fn Vec3::approx_eq(
  self : Vec3,
  other : Vec3,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  @numeric.approx_eq(self.x, other.x, rtol~, atol~) &&
  @numeric.approx_eq(self.y, other.y, rtol~, atol~) &&
  @numeric.approx_eq(self.z, other.z, rtol~, atol~)
}

///|
/// Dense N-dimensional vector stored in a contiguous `FixedArray[Double]`.
#derive(Eq, Debug)
pub struct Vector {
  data : FixedArray[Double]
}

///|
pub fn Vector::new(values : Array[Double]) -> Vector {
  let n = values.length()
  let data = FixedArray::makei(n, fn(i) { values[i] })
  { data, }
}

///|
pub fn Vector::from_fixed(data : FixedArray[Double]) -> Vector {
  { data: data.copy() }
}

///|
pub fn Vector::zeros(n : Int) -> Vector raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("Vector::zeros: negative length \{n}")
  }
  { data: FixedArray::make(n, 0.0) }
}

///|
pub fn Vector::ones(n : Int) -> Vector raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("Vector::ones: negative length \{n}")
  }
  { data: FixedArray::make(n, 1.0) }
}

///|
pub fn Vector::filled(n : Int, value : Double) -> Vector raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("Vector::filled: negative length \{n}")
  }
  { data: FixedArray::make(n, value) }
}

///|
pub fn Vector::from_fn(
  n : Int,
  f : (Int) -> Double,
) -> Vector raise @numeric.NumericError {
  if n < 0 {
    raise @numeric.InvalidDimension("Vector::from_fn: negative length \{n}")
  }
  { data: FixedArray::makei(n, f) }
}

///|
pub fn Vector::len(self : Vector) -> Int {
  self.data.length()
}

///|
pub fn Vector::get(self : Vector, i : Int) -> Double raise @numeric.NumericError {
  if i < 0 || i >= self.data.length() {
    raise @numeric.BoundsError(
      "Vector::get: index \{i} out of bounds for length \{self.data.length()}",
    )
  }
  self.data[i]
}

///|
/// Unchecked fast element access for internal numerical kernels.
pub fn Vector::unsafe_get(self : Vector, i : Int) -> Double {
  self.data[i]
}

///|
/// Returns a new vector with element `i` replaced by `value`.
pub fn Vector::with_set(
  self : Vector,
  i : Int,
  value : Double,
) -> Vector raise @numeric.NumericError {
  if i < 0 || i >= self.data.length() {
    raise @numeric.BoundsError(
      "Vector::with_set: index \{i} out of bounds for length \{self.data.length()}",
    )
  }
  let next = self.data.copy()
  next[i] = value
  { data: next }
}

///|
/// In-place element mutation (explicit allocation control).
pub fn Vector::set_in_place(
  self : Vector,
  i : Int,
  value : Double,
) -> Unit raise @numeric.NumericError {
  if i < 0 || i >= self.data.length() {
    raise @numeric.BoundsError(
      "Vector::set_in_place: index \{i} out of bounds for length \{self.data.length()}",
    )
  }
  self.data[i] = value
}

///|
pub fn Vector::copy(self : Vector) -> Vector {
  { data: self.data.copy() }
}

///|
pub fn Vector::to_array(self : Vector) -> Array[Double] {
  Array::makei(self.data.length(), fn(i) { self.data[i] })
}

///|
pub fn Vector::add(self : Vector, other : Vector) -> Vector raise @numeric.NumericError {
  let n = self.data.length()
  if n != other.data.length() {
    raise @numeric.InvalidDimension(
      "Vector::add: dimension mismatch (\{n} vs \{other.data.length()})",
    )
  }
  { data: FixedArray::makei(n, fn(i) { self.data[i] + other.data[i] }) }
}

///|
pub fn Vector::sub(self : Vector, other : Vector) -> Vector raise @numeric.NumericError {
  let n = self.data.length()
  if n != other.data.length() {
    raise @numeric.InvalidDimension(
      "Vector::sub: dimension mismatch (\{n} vs \{other.data.length()})",
    )
  }
  { data: FixedArray::makei(n, fn(i) { self.data[i] - other.data[i] }) }
}

///|
pub impl Neg for Vector with fn neg(self) {
  { data: FixedArray::makei(self.data.length(), fn(i) { -self.data[i] }) }
}

///|
pub fn Vector::scale(self : Vector, s : Double) -> Vector {
  { data: FixedArray::makei(self.data.length(), fn(i) { self.data[i] * s }) }
}

///|
/// In-place scaling: `self[i] *= s`.
pub fn Vector::scale_in_place(self : Vector, s : Double) -> Unit {
  for i = 0; i < self.data.length(); i = i + 1 {
    self.data[i] = self.data[i] * s
  }
}

///|
/// In-place BLAS AXPY: `self[i] += alpha * x[i]`.
pub fn Vector::axpy_in_place(
  self : Vector,
  alpha : Double,
  x : Vector,
) -> Unit raise @numeric.NumericError {
  let n = self.data.length()
  if n != x.data.length() {
    raise @numeric.InvalidDimension(
      "Vector::axpy_in_place: dimension mismatch (\{n} vs \{x.data.length()})",
    )
  }
  for i = 0; i < n; i = i + 1 {
    self.data[i] = self.data[i] + alpha * x.data[i]
  }
}

///|
/// Element-wise (Hadamard) product.
pub fn Vector::hadamard(
  self : Vector,
  other : Vector,
) -> Vector raise @numeric.NumericError {
  let n = self.data.length()
  if n != other.data.length() {
    raise @numeric.InvalidDimension(
      "Vector::hadamard: dimension mismatch (\{n} vs \{other.data.length()})",
    )
  }
  { data: FixedArray::makei(n, fn(i) { self.data[i] * other.data[i] }) }
}

///|
/// Compensated Euclidean inner product.
pub fn Vector::dot(self : Vector, other : Vector) -> Double raise @numeric.NumericError {
  let n = self.data.length()
  if n != other.data.length() {
    raise @numeric.InvalidDimension(
      "Vector::dot: dimension mismatch (\{n} vs \{other.data.length()})",
    )
  }
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < n; i = i + 1 {
    let prod = self.data[i] * other.data[i]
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
/// L1 norm `sum(|x_i|)`.
pub fn Vector::norm_l1(self : Vector) -> Double {
  let mut s = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    s += self.data[i].abs()
  }
  s
}

///|
/// Scaled overflow-safe L2 (Euclidean) norm.
pub fn Vector::norm_l2(self : Vector) -> Double {
  let n = self.data.length()
  if n == 0 {
    return 0.0
  }
  let mut scale = 0.0
  let mut ssq = 1.0
  for i = 0; i < n; i = i + 1 {
    let absxi = self.data[i].abs()
    if absxi != 0.0 {
      if scale < absxi {
        let ratio = scale / absxi
        ssq = 1.0 + ssq * ratio * ratio
        scale = absxi
      } else {
        let ratio = absxi / scale
        ssq += ratio * ratio
      }
    }
  }
  scale * ssq.sqrt()
}

///|
/// L-infinity (max absolute value) norm.
pub fn Vector::norm_inf(self : Vector) -> Double {
  let mut m = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let v = self.data[i].abs()
    if v > m {
      m = v
    }
  }
  m
}

///|
pub fn Vector::normalize(self : Vector) -> Vector raise @numeric.NumericError {
  let n = self.norm_l2()
  if n == 0.0 {
    raise @numeric.InvalidInput("Vector::normalize: zero vector")
  }
  self.scale(1.0 / n)
}

///|
pub fn Vector::sum(self : Vector) -> Double {
  let mut sum = 0.0
  let mut c = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    let x = self.data[i]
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
pub fn Vector::mean(self : Vector) -> Double raise @numeric.NumericError {
  if self.data.length() == 0 {
    raise @numeric.InvalidInput("Vector::mean: empty vector")
  }
  self.sum() / self.data.length().to_double()
}

///|
pub fn Vector::approx_eq(
  self : Vector,
  other : Vector,
  rtol? : Double = @numeric.DEFAULT_RTOL,
  atol? : Double = @numeric.DEFAULT_ATOL,
) -> Bool {
  if self.data.length() != other.data.length() {
    return false
  }
  for i = 0; i < self.data.length(); i = i + 1 {
    if !@numeric.approx_eq(self.data[i], other.data[i], rtol~, atol~) {
      return false
    }
  }
  true
}
