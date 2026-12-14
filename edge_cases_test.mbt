///|
test "edge cases & error paths across Layer 1-3 packages" {
  // numeric: empty log_sum_exp, dimension mismatch dot_kahan
  let e1 = try { ignore(@numeric.log_sum_exp([])); false } catch { @numeric.InvalidInput(_) => true; _ => false }
  let e2 = try { ignore(@numeric.dot_kahan([1.0], [1.0, 2.0])); false } catch { @numeric.InvalidDimension(_) => true; _ => false }
  assert_true(e1 && e2)

  // vector & matrix: zero normalize, out-of-bounds access, Mat3 singular inverse
  let e3 = try { ignore(@vector.Vec3::zero().normalize()); false } catch { @numeric.InvalidInput(_) => true; _ => false }
  let e4 = try { ignore(@matrix.Mat3::zero().inv()); false } catch { @numeric.SingularMatrix(_) => true; _ => false }
  let e5 = try { ignore(@matrix.Matrix::identity(2).get(5, 0)); false } catch { @numeric.BoundsError(_) => true; _ => false }
  assert_true(e3 && e4 && e5)

  // geometry: cylindrical roundtrip
  let cyl = @geometry.cylindrical_to_cartesian(2.0, @numeric.PI / 3.0, -4.0)
  let (rho, phi, z) = @geometry.cartesian_to_cylindrical(cyl)
  assert_true(@numeric.approx_eq(rho, 2.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(phi, @numeric.PI / 3.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(z, -4.0, atol=1.0e-12))

  // fft: non-pow2 fft_in_place raises InvalidDimension; kaiser_window symmetry
  let e6 = try {
    @fft.fft_in_place([@complex.Complex::one(), @complex.Complex::zero(), @complex.Complex::zero()])
    false
  } catch {
    @numeric.InvalidDimension(_) => true
    _ => false
  }
  assert_true(e6)
  let kw = @fft.kaiser_window(9, 5.0)
  assert_true(@numeric.approx_eq(kw[4], 1.0, atol=1.0e-6))
  assert_true(@numeric.approx_eq(kw[0], kw[8], atol=1.0e-12))

  // roots: same-sign bracket raises InvalidInput
  let e7 = try { ignore(@roots.brentq(fn(x) { x * x + 1.0 }, -1.0, 1.0)); false } catch { @numeric.InvalidInput(_) => true; _ => false }
  assert_true(e7)

  // tensor: incompatible broadcast raises InvalidDimension
  let e8 = try {
    ignore(@tensor.broadcast_shape([2, 3], [2, 4]))
    false
  } catch {
    @numeric.InvalidDimension(_) => true
    _ => false
  }
  assert_true(e8)
}
