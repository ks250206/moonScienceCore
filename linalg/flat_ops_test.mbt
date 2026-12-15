///|
test "linalg::solve_flat_into and invert_flat_into for n = 1..6 match @linalg.solve / @linalg.inv" {
  // Deterministic well-conditioned non-symmetric matrices of size n = 1..6
  for n = 1; n <= 6; n = n + 1 {
    let rows : Array[Array[Double]] = Array::makei(n, fn(r) {
      Array::makei(n, fn(c) {
        let base = if r == c {
          (n + 2).to_double() + 0.37 * r.to_double()
        } else {
          ((r * 7 + c * 13 + 3) % 11 - 5).to_double() * 0.25
        }
        base
      })
    })
    let b_arr : Array[Double] = Array::makei(n, fn(r) {
      1.5 * (r + 1).to_double() - 0.4 * (r * r % 5).to_double()
    })
    let a_mat = @matrix.Matrix::from_rows(rows)
    let x_ref = @linalg.solve(a_mat, b_arr)
    let inv_ref = @linalg.inv(a_mat)

    // Test solve_flat_into
    let a_flat = FixedArray::make(n * n, 0.0)
    let b_flat = FixedArray::make(n, 0.0)
    let x_out = FixedArray::make(n, 0.0)
    for r = 0; r < n; r = r + 1 {
      for c = 0; c < n; c = c + 1 {
        a_flat[r * n + c] = rows[r][c]
      }
      b_flat[r] = b_arr[r]
    }
    assert_true(@linalg.solve_flat_into(a_flat, b_flat, n, x_out))
    // Check accuracy against @linalg.solve and direct residual ||A x - b||_inf < 1e-13
    for r = 0; r < n; r = r + 1 {
      assert_true((x_out[r] - x_ref[r]).abs() < 1.0e-13)
      let mut ax_r = 0.0
      for c = 0; c < n; c = c + 1 {
        ax_r += rows[r][c] * x_out[c]
      }
      assert_true((ax_r - b_arr[r]).abs() < 1.0e-13)
    }

    // Test invert_flat_into (inv_offset = 0)
    for r = 0; r < n; r = r + 1 {
      for c = 0; c < n; c = c + 1 {
        a_flat[r * n + c] = rows[r][c]
      }
    }
    let inv_out = FixedArray::make(n * n, 0.0)
    assert_true(@linalg.invert_flat_into(a_flat, inv_out, n))
    for r = 0; r < n; r = r + 1 {
      for c = 0; c < n; c = c + 1 {
        assert_true((inv_out[r * n + c] - inv_ref.get(r, c)).abs() < 1.0e-13)
        // Check A * A^{-1} = I
        let mut prod = 0.0
        for k = 0; k < n; k = k + 1 {
          prod += rows[r][k] * inv_out[k * n + c]
        }
        let target = if r == c { 1.0 } else { 0.0 }
        assert_true((prod - target).abs() < 1.0e-13)
      }
    }
  }
}

///|
test "linalg::solve_flat_into requires partial pivoting" {
  // Zero leading diagonal forces row swaps at every step.
  let a : FixedArray[Double] = [0.0, 0.0, 2.0, 0.0, 4.0, 1.0, 3.0, 1.0, 0.5]
  let b : FixedArray[Double] = [6.0, 11.0, 6.5]
  let x_out = FixedArray::make(3, 0.0)
  assert_true(@linalg.solve_flat_into(a, b, 3, x_out))
  // Exact solution: z = 3, y = (11 - 3)/4 = 2, x = (6.5 - 2 - 1.5)/3 = 1
  assert_true((x_out[0] - 1.0).abs() < 1.0e-14)
  assert_true((x_out[1] - 2.0).abs() < 1.0e-14)
  assert_true((x_out[2] - 3.0).abs() < 1.0e-14)
}

///|
test "linalg::invert_flat_into with inv_offset > 0 preserves surrounding sentinel elements" {
  let offset = 7
  let inv_out = FixedArray::make(25, -999.0)
  let a : FixedArray[Double] = [0.0, 2.0, 1.0, 1.0, 0.0, 3.0, 4.0, 1.0, 2.0]
  let a_orig = a.copy()
  assert_true(@linalg.invert_flat_into(a, inv_out, 3, inv_offset=offset))
  // Verify sentinels before and after slice are untouched.
  for i = 0; i < offset; i = i + 1 {
    assert_eq(inv_out[i], -999.0)
  }
  for i = offset + 9; i < inv_out.length(); i = i + 1 {
    assert_eq(inv_out[i], -999.0)
  }
  // Verify A * inv_A = I
  for r = 0; r < 3; r = r + 1 {
    for c = 0; c < 3; c = c + 1 {
      let mut s = 0.0
      for k = 0; k < 3; k = k + 1 {
        s += a_orig[r * 3 + k] * inv_out[offset + k * 3 + c]
      }
      let target = if r == c { 1.0 } else { 0.0 }
      assert_true((s - target).abs() < 1.0e-14)
    }
  }
}

///|
test "linalg::flat_ops reject singular, ill-conditioned, non-finite, and invalid buffer inputs" {
  // Exact singular matrix (row 2 = row 0 + row 1)
  let sing : FixedArray[Double] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 7.0, 9.0]
  let b : FixedArray[Double] = [1.0, 2.0, 3.0]
  let x_out = FixedArray::make(3, 0.0)
  let inv_out = FixedArray::make(9, 0.0)
  assert_false(@linalg.solve_flat_into(sing.copy(), b.copy(), 3, x_out))
  assert_false(@linalg.invert_flat_into(sing.copy(), inv_out, 3))

  // Nearly singular matrix below piv_tol
  let ill : FixedArray[Double] = [1.0, 0.0, 0.0, 1.0e-15]
  let b2 : FixedArray[Double] = [1.0, 1.0]
  let x2 = FixedArray::make(2, 0.0)
  let inv2 = FixedArray::make(4, 0.0)
  assert_false(@linalg.solve_flat_into(ill.copy(), b2.copy(), 2, x2))
  assert_false(@linalg.invert_flat_into(ill.copy(), inv2, 2))
  // Custom looser/tighter piv_tol works as expected
  assert_true(
    @linalg.solve_flat_into(ill.copy(), b2.copy(), 2, x2, piv_tol=1.0e-16),
  )
  assert_true(@linalg.invert_flat_into(ill.copy(), inv2, 2, piv_tol=1.0e-16))

  // NaN / Inf rejection
  let nan_val = 0.0 / 0.0
  let inf_val = 1.0 / 0.0
  let a_nan : FixedArray[Double] = [1.0, nan_val, 0.0, 1.0]
  assert_false(@linalg.solve_flat_into(a_nan.copy(), b2.copy(), 2, x2))
  assert_false(@linalg.invert_flat_into(a_nan.copy(), inv2, 2))
  let b_inf : FixedArray[Double] = [1.0, inf_val]
  let id2 : FixedArray[Double] = [1.0, 0.0, 0.0, 1.0]
  assert_false(@linalg.solve_flat_into(id2.copy(), b_inf, 2, x2))

  // Invalid dimensions & buffer bounds
  assert_false(@linalg.solve_flat_into(id2.copy(), b2.copy(), 0, x2))
  assert_false(@linalg.solve_flat_into(id2.copy(), b2.copy(), -1, x2))
  assert_false(@linalg.solve_flat_into([1.0, 2.0, 3.0], b2.copy(), 2, x2))
  assert_false(@linalg.solve_flat_into(id2.copy(), [1.0], 2, x2))
  assert_false(@linalg.solve_flat_into(id2.copy(), b2.copy(), 2, [0.0]))
  assert_false(
    @linalg.solve_flat_into(id2.copy(), b2.copy(), 2, x2, piv_tol=-1.0),
  )

  assert_false(@linalg.invert_flat_into(id2.copy(), inv2, 0))
  assert_false(@linalg.invert_flat_into(id2.copy(), inv2, -2))
  assert_false(@linalg.invert_flat_into(id2.copy(), inv2, 2, inv_offset=-1))
  assert_false(@linalg.invert_flat_into(id2.copy(), inv2, 2, inv_offset=1))
  assert_false(@linalg.invert_flat_into([1.0, 0.0], inv2, 2))
  assert_false(@linalg.invert_flat_into(id2.copy(), inv2, 2, piv_tol=-1.0))
}
