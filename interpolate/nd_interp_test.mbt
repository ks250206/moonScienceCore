///|
test "RegularGridInterpolator 3D, Akima1D, and UnivariateSpline" {
  // 1. 3D RegularGridInterpolator on f(x, y, z) = 2x + 3y - 4z + xy (exact for linear!)
  let gx = [0.0, 1.0, 2.0, 3.0]
  let gy = [0.0, 1.0, 2.0, 3.0]
  let gz = [0.0, 1.0, 2.0]
  let vals : Array[Double] = []
  for x in gx {
    for y in gy {
      for z in gz {
        vals.push(2.0 * x + 3.0 * y - 4.0 * z + x * y)
      }
    }
  }
  let rgi_lin = @interpolate.RegularGridInterpolator::new([gx, gy, gz], vals)
  let p = [1.4, 2.3, 0.7]
  let expected = 2.0 * 1.4 + 3.0 * 2.3 - 4.0 * 0.7 + 1.4 * 2.3
  assert_true((rgi_lin.eval(p) - expected).abs() < 1.0e-12)

  // 3D Cubic on smooth nonlinear function f(x, y, z) = x^2 + y^2 + z^2
  let vals_c : Array[Double] = []
  for x in gx {
    for y in gy {
      for z in gz {
        vals_c.push(x * x + y * y + z)
      }
    }
  }
  let rgi_cub = @interpolate.RegularGridInterpolator::new(
    [gx, gy, gz],
    vals_c,
    kind=@interpolate.GridInterpMethod::Cubic,
  )
  let exp_c = 1.4 * 1.4 + 2.3 * 2.3 + 0.7
  assert_true((rgi_cub.eval(p) - exp_c).abs() < 1.0e-10)

  // 2. Akima1DInterpolator on step-like data (no overshoot on flat plateaus!)
  let ax = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let ay = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
  let akima = @interpolate.Akima1DInterpolator::new(ax, ay)
  assert_true(akima.eval(0.5).abs() < 1.0e-12)
  assert_true((akima.eval(5.5) - 1.0).abs() < 1.0e-12)
  let mid = akima.eval(2.5)
  assert_true(mid > 0.0 && mid < 1.0)

  // 3. UnivariateSpline smoothing spline on noisy quadratic
  let ux = Array::makei(21, fn(i) { i.to_double() * 0.2 })
  let uy = Array::makei(21, fn(i) {
    let x = ux[i]
    let noise = if i % 2 == 0 { 0.1 } else { -0.1 }
    0.5 * x * x + noise
  })
  let usp = @interpolate.UnivariateSpline::new(ux, uy, s=0.2)
  assert_true((usp.residual_sum - 0.2).abs() < 0.02)
  // Smoothed curve at x=2.0 should be close to 0.5 * 4 = 2.0
  assert_true((usp.eval(2.0) - 2.0).abs() < 0.08)
}
