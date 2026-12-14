///|
test "fit_array supports NelderMead and Bfgs solvers" {
  let xs : Array[Double] = [0.0, 1.0, 2.0, 3.0, 4.0]
  let ys : Array[Double] = [1.0, 3.0, 5.0, 7.0, 9.0]
  let res_fn = fn(p : Array[Double]) -> Array[Double] {
    Array::makei(xs.length(), fn(i) { p[0] * xs[i] + p[1] - ys[i] })
  }
  let p_nm = [
    @fit.Parameter::new("a", 0.5, min=0.0, max=10.0),
    @fit.Parameter::new("b", 0.2, min=-5.0, max=5.0),
  ]
  let r_nm = @fit.fit_array(
    p_nm,
    res_fn,
    solver=@fit.FitMethod::NelderMead,
    ftol=1.0e-12,
    max_iter=1000,
  )
  assert_true((r_nm.values[0] - 2.0).abs() < 1.0e-4)
  assert_true((r_nm.values[1] - 1.0).abs() < 1.0e-4)

  let r_bfgs = @fit.fit_array(
    p_nm,
    res_fn,
    solver=@fit.FitMethod::Bfgs,
    gtol=1.0e-10,
    max_iter=500,
  )
  assert_true((r_bfgs.values[0] - 2.0).abs() < 1.0e-5)
  assert_true((r_bfgs.values[1] - 1.0).abs() < 1.0e-5)
}
