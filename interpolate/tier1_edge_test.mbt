///|
test "cubic spline clamped with n == 2 exact hermite" {
  // f(x) = x^3 on [0, 1]: f(0)=0, f(1)=1, f'(0)=0, f'(1)=3
  let sp = @interpolate.CubicSpline::new(
    [0.0, 1.0],
    [0.0, 1.0],
    bc=@interpolate.SplineBoundary::Clamped(0.0, 3.0),
  )
  assert_true((sp.eval(0.5) - 0.125).abs() < 1.0e-13)
  assert_true((sp.deriv(0.5) - 0.75).abs() < 1.0e-13)
  assert_true((sp.deriv(1.0) - 3.0).abs() < 1.0e-13)
}
