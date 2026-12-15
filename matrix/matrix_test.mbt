///|
test "Mat3 inverse, multiplication, and solve" {
  let m = @matrix.Mat3::new(1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0)
  assert_true(@numeric.approx_eq(m.det(), 1.0))
  let inv = m.inv()
  assert_true((m * inv).approx_eq(@matrix.Mat3::identity(), atol=1.0e-12))
  let b = @vector.Vec3::new(14.0, 14.0, 17.0)
  let x = m.solve(b)
  assert_true(m.mul_vec3(x).approx_eq(b, atol=1.0e-12))
}

///|
test "Matrix operations and zero-copy MatrixView" {
  let a = @matrix.Matrix::from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  let b = @matrix.Matrix::from_rows([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
  let c = a.mat_mul(b)
  assert_eq(c.shape(), (2, 2))
  assert_true(@numeric.approx_eq(c.get(0, 0), 58.0))
  assert_true(@numeric.approx_eq(c.get(0, 1), 64.0))
  assert_true(@numeric.approx_eq(c.get(1, 0), 139.0))
  assert_true(@numeric.approx_eq(c.get(1, 1), 154.0))
  let v = a.view(0, 1, 2, 2)
  assert_true(@numeric.approx_eq(v.get(0, 0), 2.0))
  assert_true(@numeric.approx_eq(v.get(1, 1), 6.0))
  let sub = v.to_matrix()
  assert_true(
    sub.approx_eq(@matrix.Matrix::from_rows([[2.0, 3.0], [5.0, 6.0]])),
  )
}

///|
test "Matrix BLIS/SIMD GEMM, transpose, norm_1, mat_vec, ComplexMatrix GEMM parity" {
  let m = 37
  let k = 53
  let n = 41
  let a = @matrix.Matrix::from_fn(m, k, fn(i, j) {
    ((i * 7 + j * 13) % 19 - 9).to_double() * 0.125
  })
  let b = @matrix.Matrix::from_fn(k, n, fn(i, j) {
    ((i * 11 + j * 5) % 17 - 8).to_double() * 0.125
  })
  let c_fast = a.mat_mul(b)
  // Compare against Pure MoonBit BLIS directly and naive reference on spot checks + full matrix
  let c_pure_buf = FixedArray::make(m * n, 0.0)
  @matrix.dgemm_pure_offset(m, n, k, 1.0, a.raw_data(), 0, b.raw_data(), 0, 0.0, c_pure_buf, 0)
  let c_pure = @matrix.Matrix::from_fixed(m, n, c_pure_buf)
  assert_true(c_fast.approx_eq(c_pure, rtol=1.0e-12, atol=1.0e-12))
  // Check against naive triple loop on every entry
  let c_ref = @matrix.Matrix::zeros(m, n)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut s = 0.0
      for p = 0; p < k; p = p + 1 {
        s += a.unsafe_get(i, p) * b.unsafe_get(p, j)
      }
      c_ref.unsafe_set(i, j, s)
    }
  }
  assert_true(c_fast.approx_eq(c_ref, rtol=1.0e-12, atol=1.0e-12))
  // Bounds checking and aliasing safety on dgemm_raw / dgemm_pure_offset
  let tiny = FixedArray::make(4, 1.0)
  let bad_raw = try {
    @matrix.dgemm_raw(32, 32, 32, 1.0, tiny, tiny, 0.0, tiny)
    false
  } catch {
    _ => true
  }
  assert_true(bad_raw)
  let aliased_a = FixedArray::from_array([2.0, 1.0, 0.0, 3.0])
  let aliased_b = FixedArray::from_array([1.0, 4.0, 2.0, 5.0])
  @matrix.dgemm_raw(2, 2, 2, 1.0, aliased_a, aliased_b, 0.0, aliased_a)
  assert_true((aliased_a[0] - 4.0).abs() < 1.0e-12 && (aliased_a[3] - 15.0).abs() < 1.0e-12)
  // mat_mul_into overwrites cleanly
  let c_into = @matrix.Matrix::ones(m, n)
  a.mat_mul_into(b, c_into)
  assert_true(c_into.approx_eq(c_ref, rtol=1.0e-12, atol=1.0e-12))
  // Tiled transpose
  let at = a.transpose()
  assert_eq(at.shape(), (k, m))
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      assert_eq(at.unsafe_get(j, i), a.unsafe_get(i, j))
    }
  }
  // Row-major norm_1 matches column-sum definition
  let mut expected_n1 = 0.0
  for j = 0; j < k; j = j + 1 {
    let mut cs = 0.0
    for i = 0; i < m; i = i + 1 {
      cs += a.unsafe_get(i, j).abs()
    }
    if cs > expected_n1 { expected_n1 = cs }
  }
  assert_true(@numeric.approx_eq(a.norm_1(), expected_n1, rtol=1.0e-13, atol=1.0e-13))
  // 4-row unrolled mat_vec & mul_vector
  let x = Array::makei(k, fn(j) { (j - 20).to_double() * 0.1 })
  let y = a.mat_vec(x)
  let yv = a.mul_vector(@vector.Vector::new(x))
  for i = 0; i < m; i = i + 1 {
    let mut s = 0.0
    for j = 0; j < k; j = j + 1 {
      s += a.unsafe_get(i, j) * x[j]
    }
    assert_true(@numeric.approx_eq(y[i], s, rtol=1.0e-12, atol=1.0e-12))
    assert_true(@numeric.approx_eq(yv.unsafe_get(i), s, rtol=1.0e-12, atol=1.0e-12))
  }
  // Large ComplexMatrix 4-GEMM mat_mul & tiled adjoint
  let cm = 25
  let ck = 31
  let cn = 27
  let ca = @matrix.ComplexMatrix::zeros(cm, ck)
  let cb = @matrix.ComplexMatrix::zeros(ck, cn)
  for i = 0; i < cm; i = i + 1 {
    for j = 0; j < ck; j = j + 1 {
      ca.unsafe_set_parts(i, j, ((i + j) % 7 - 3).to_double() * 0.2, ((i * 3 - j) % 5 - 2).to_double() * 0.2)
    }
  }
  for i = 0; i < ck; i = i + 1 {
    for j = 0; j < cn; j = j + 1 {
      cb.unsafe_set_parts(i, j, ((i * 2 + j) % 9 - 4).to_double() * 0.2, ((i - j * 2) % 7 - 3).to_double() * 0.2)
    }
  }
  let cab = ca.mat_mul(cb)
  for i = 0; i < cm; i = i + 1 {
    for j = 0; j < cn; j = j + 1 {
      let mut sr = 0.0
      let mut si = 0.0
      for p = 0; p < ck; p = p + 1 {
        let ar = ca.unsafe_get_re(i, p)
        let ai = ca.unsafe_get_im(i, p)
        let br = cb.unsafe_get_re(p, j)
        let bi = cb.unsafe_get_im(p, j)
        sr += ar * br - ai * bi
        si += ar * bi + ai * br
      }
      assert_true((cab.unsafe_get_re(i, j) - sr).abs() < 1.0e-12)
      assert_true((cab.unsafe_get_im(i, j) - si).abs() < 1.0e-12)
    }
  }
  let cah = ca.adjoint()
  assert_eq(cah.rows(), ck)
  assert_eq(cah.cols(), cm)
  assert_true((cah.unsafe_get_re(5, 3) - ca.unsafe_get_re(3, 5)).abs() < 1.0e-15)
  assert_true((cah.unsafe_get_im(5, 3) + ca.unsafe_get_im(3, 5)).abs() < 1.0e-15)
}
