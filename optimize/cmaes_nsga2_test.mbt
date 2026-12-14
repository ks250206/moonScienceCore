///|
test "CMA-ES on Rosenbrock and NSGA-II on ZDT1-like bi-objective problem" {
  // 1. 2D Rosenbrock: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2, global min at (1, 1)
  let rosen = fn(x : Array[Double]) -> Double {
    let a = 1.0 - x[0]
    let b = x[1] - x[0] * x[0]
    a * a + 100.0 * b * b
  }
  let res = @optimize.cma_es(rosen, [-1.0, 1.5], 0.8, max_gen=350, tol=1.0e-8, seed=7UL)
  assert_true(res.fun < 1.0e-6)
  assert_true((res.x[0] - 1.0).abs() < 1.0e-3)
  assert_true((res.x[1] - 1.0).abs() < 1.0e-3)

  // 2. NSGA-II on bi-objective problem: f1(x) = x[0]^2 + x[1]^2, f2(x) = (x[0] - 1)^2 + x[1]^2
  // True Pareto front: x[0] in [0, 1], x[1] = 0 -> f1 + f2 - 2*sqrt(f1*f2)? Specifically sqrt(f1) + sqrt(f2) = 1
  let bi_obj = fn(x : Array[Double]) -> Array[Double] {
    let f1 = x[0] * x[0] + x[1] * x[1]
    let f2 = (x[0] - 1.0) * (x[0] - 1.0) + x[1] * x[1]
    [f1, f2]
  }
  let mo = @optimize.nsga2(bi_obj, [-1.0, -1.0], [2.0, 1.0], pop_size=40, n_gen=45, seed=11UL)
  assert_true(mo.pareto_x.length() >= 8)
  for px in mo.pareto_x {
    assert_true(px[1].abs() < 0.15)
    assert_true(px[0] >= -0.05 && px[0] <= 1.05)
  }
}
