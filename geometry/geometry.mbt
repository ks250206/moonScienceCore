///|
/// Unit-capable quaternion `w + x*i + y*j + z*k` for 3D rotations and orientation interpolation.
#derive(Eq, Debug)
pub(all) struct Quaternion {
  w : Double
  x : Double
  y : Double
  z : Double
}

///|
pub fn Quaternion::new(
  w : Double,
  x : Double,
  y : Double,
  z : Double,
) -> Quaternion {
  { w, x, y, z }
}

///|
pub fn Quaternion::identity() -> Quaternion {
  { w: 1.0, x: 0.0, y: 0.0, z: 0.0 }
}

///|
pub fn Quaternion::norm(self : Quaternion) -> Double {
  (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
}

///|
pub fn Quaternion::normalize(
  self : Quaternion,
) -> Quaternion raise @numeric.NumericError {
  let n = self.norm()
  if n == 0.0 {
    raise @numeric.InvalidInput("Quaternion::normalize: zero quaternion")
  }
  { w: self.w / n, x: self.x / n, y: self.y / n, z: self.z / n }
}

///|
pub fn Quaternion::conj(self : Quaternion) -> Quaternion {
  { w: self.w, x: -self.x, y: -self.y, z: -self.z }
}

///|
pub fn Quaternion::inv(
  self : Quaternion,
) -> Quaternion raise @numeric.NumericError {
  let n2 = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
  if n2 == 0.0 {
    raise @numeric.InvalidInput("Quaternion::inv: zero quaternion")
  }
  { w: self.w / n2, x: -self.x / n2, y: -self.y / n2, z: -self.z / n2 }
}

///|
/// Hamilton quaternion product.
pub impl Mul for Quaternion with fn mul(self, other) {
  {
    w: self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
    x: self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
    y: self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
    z: self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
  }
}

///|
/// Constructs a unit rotation quaternion from an axis and rotation angle in radians.
pub fn Quaternion::from_axis_angle(
  axis : @vector.Vec3,
  angle : Double,
) -> Quaternion raise @numeric.NumericError {
  let u = axis.normalize()
  let half = 0.5 * angle
  let s = @math.sin(half)
  { w: @math.cos(half), x: u.x * s, y: u.y * s, z: u.z * s }
}

///|
/// Constructs a unit rotation quaternion from intrinsic ZYX Euler angles (yaw, pitch, roll).
pub fn Quaternion::from_euler_zyx(
  yaw : Double,
  pitch : Double,
  roll : Double,
) -> Quaternion {
  let cy = @math.cos(yaw * 0.5)
  let sy = @math.sin(yaw * 0.5)
  let cp = @math.cos(pitch * 0.5)
  let sp = @math.sin(pitch * 0.5)
  let cr = @math.cos(roll * 0.5)
  let sr = @math.sin(roll * 0.5)
  {
    w: cr * cp * cy + sr * sp * sy,
    x: sr * cp * cy - cr * sp * sy,
    y: cr * sp * cy + sr * cp * sy,
    z: cr * cp * sy - sr * sp * cy,
  }
}

///|
/// Constructs a unit quaternion from a 3x3 proper rotation matrix (Shepperd's method).
pub fn Quaternion::from_rotation_matrix(
  m : @matrix.Mat3,
) -> Quaternion raise @numeric.NumericError {
  let tr = m.trace()
  let q = if tr > 0.0 {
    let s = (tr + 1.0).sqrt() * 2.0
    {
      w: 0.25 * s,
      x: (m.m21 - m.m12) / s,
      y: (m.m02 - m.m20) / s,
      z: (m.m10 - m.m01) / s,
    }
  } else if m.m00 > m.m11 && m.m00 > m.m22 {
    let s = (1.0 + m.m00 - m.m11 - m.m22).sqrt() * 2.0
    {
      w: (m.m21 - m.m12) / s,
      x: 0.25 * s,
      y: (m.m01 + m.m10) / s,
      z: (m.m02 + m.m20) / s,
    }
  } else if m.m11 > m.m22 {
    let s = (1.0 + m.m11 - m.m00 - m.m22).sqrt() * 2.0
    {
      w: (m.m02 - m.m20) / s,
      x: (m.m01 + m.m10) / s,
      y: 0.25 * s,
      z: (m.m12 + m.m21) / s,
    }
  } else {
    let s = (1.0 + m.m22 - m.m00 - m.m11).sqrt() * 2.0
    {
      w: (m.m10 - m.m01) / s,
      x: (m.m02 + m.m20) / s,
      y: (m.m12 + m.m21) / s,
      z: 0.25 * s,
    }
  }
  q.normalize()
}

///|
/// Converts this quaternion to a 3x3 rotation matrix.
pub fn Quaternion::to_rotation_matrix(
  self : Quaternion,
) -> @matrix.Mat3 raise @numeric.NumericError {
  let q = self.normalize()
  let xx = q.x * q.x
  let yy = q.y * q.y
  let zz = q.z * q.z
  let xy = q.x * q.y
  let xz = q.x * q.z
  let yz = q.y * q.z
  let wx = q.w * q.x
  let wy = q.w * q.y
  let wz = q.w * q.z
  @matrix.Mat3::new(
    1.0 - 2.0 * (yy + zz),
    2.0 * (xy - wz),
    2.0 * (xz + wy),
    2.0 * (xy + wz),
    1.0 - 2.0 * (xx + zz),
    2.0 * (yz - wx),
    2.0 * (xz - wy),
    2.0 * (yz + wx),
    1.0 - 2.0 * (xx + yy),
  )
}

///|
/// Rotates a 3D vector by this quaternion (automatically normalized).
pub fn Quaternion::rotate_vec3(
  self : Quaternion,
  v : @vector.Vec3,
) -> @vector.Vec3 raise @numeric.NumericError {
  let q = self.normalize()
  let u = @vector.Vec3::new(q.x, q.y, q.z)
  let t = u.cross(v).scale(2.0)
  v + t.scale(q.w) + u.cross(t)
}

///|
/// Spherical linear interpolation (SLERP) between two unit quaternions.
pub fn Quaternion::slerp(
  self : Quaternion,
  other : Quaternion,
  t : Double,
) -> Quaternion raise @numeric.NumericError {
  let q0 = self.normalize()
  let mut q1 = other.normalize()
  let mut dot = q0.w * q1.w + q0.x * q1.x + q0.y * q1.y + q0.z * q1.z
  if dot < 0.0 {
    dot = -dot
    q1 = { w: -q1.w, x: -q1.x, y: -q1.y, z: -q1.z }
  }
  if dot > 0.9995 {
    let res = {
      w: q0.w + t * (q1.w - q0.w),
      x: q0.x + t * (q1.x - q0.x),
      y: q0.y + t * (q1.y - q0.y),
      z: q0.z + t * (q1.z - q0.z),
    }
    return res.normalize()
  }
  let theta0 = @math.acos(@numeric.clamp(dot, -1.0, 1.0))
  let theta = theta0 * t
  let sin_theta0 = @math.sin(theta0)
  let s0 = @math.cos(theta) - dot * @math.sin(theta) / sin_theta0
  let s1 = @math.sin(theta) / sin_theta0
  {
    w: s0 * q0.w + s1 * q1.w,
    x: s0 * q0.x + s1 * q1.x,
    y: s0 * q0.y + s1 * q1.y,
    z: s0 * q0.z + s1 * q1.z,
  }
}

///|
/// Rodrigues rotation matrix for rotation by `angle` radians about `axis`.
pub fn rodrigues_rotation(
  axis : @vector.Vec3,
  angle : Double,
) -> @matrix.Mat3 raise @numeric.NumericError {
  Quaternion::from_axis_angle(axis, angle).to_rotation_matrix()
}

///|
/// 3D rigid/affine coordinate transformation: `x' = linear * x + translation`.
#derive(Eq, Debug)
pub(all) struct Transform3D {
  linear : @matrix.Mat3
  translation : @vector.Vec3
}

///|
pub fn Transform3D::identity() -> Transform3D {
  { linear: @matrix.Mat3::identity(), translation: @vector.Vec3::zero() }
}

///|
pub fn Transform3D::from_rotation_translation(
  q : Quaternion,
  translation : @vector.Vec3,
) -> Transform3D raise @numeric.NumericError {
  { linear: q.to_rotation_matrix(), translation }
}

///|
pub fn Transform3D::apply(self : Transform3D, p : @vector.Vec3) -> @vector.Vec3 {
  self.linear.mul_vec3(p) + self.translation
}

///|
pub fn Transform3D::compose(
  self : Transform3D,
  other : Transform3D,
) -> Transform3D {
  {
    linear: self.linear * other.linear,
    translation: self.linear.mul_vec3(other.translation) + self.translation,
  }
}

///|
pub fn Transform3D::inverse(
  self : Transform3D,
) -> Transform3D raise @numeric.NumericError {
  let lin_inv = self.linear.inv()
  { linear: lin_inv, translation: -lin_inv.mul_vec3(self.translation) }
}

///|
/// Converts spherical coordinates `(r, theta [polar], phi [azimuth])` to Cartesian `Vec3`.
pub fn spherical_to_cartesian(
  r : Double,
  theta : Double,
  phi : Double,
) -> @vector.Vec3 {
  let st = @math.sin(theta)
  @vector.Vec3::new(r * st * @math.cos(phi), r * st * @math.sin(phi), r * @math.cos(theta))
}

///|
/// Converts Cartesian `Vec3` to spherical coordinates `(r, theta [0..pi], phi [-pi..pi])`.
pub fn cartesian_to_spherical(v : @vector.Vec3) -> (Double, Double, Double) {
  let r = v.norm()
  if r == 0.0 {
    return (0.0, 0.0, 0.0)
  }
  let theta = @math.acos(@numeric.clamp(v.z / r, -1.0, 1.0))
  let phi = @math.atan2(v.y, v.x)
  (r, theta, phi)
}

///|
/// Converts cylindrical coordinates `(rho, phi, z)` to Cartesian `Vec3`.
pub fn cylindrical_to_cartesian(
  rho : Double,
  phi : Double,
  z : Double,
) -> @vector.Vec3 {
  @vector.Vec3::new(rho * @math.cos(phi), rho * @math.sin(phi), z)
}

///|
/// Converts Cartesian `Vec3` to cylindrical coordinates `(rho, phi, z)`.
pub fn cartesian_to_cylindrical(v : @vector.Vec3) -> (Double, Double, Double) {
  (@math.hypot(v.x, v.y), @math.atan2(v.y, v.x), v.z)
}
