///|
test "Multi-Objective Bayesian Optimization (2D EHVI and ParEGO) and hypervolume_2d" {
  // Exact 2D hypervolume check: points (1, 3), (2, 1) with ref (4, 4)
  // Area = (2 - 1)*(4 - 3) + (4 - 2)*(4 - 1) = 1 + 6 = 7.0
  let hv = @bayes.hypervolume_2d([[1.0, 3.0], [2.0, 1.0], [2.5, 2.5]], [4.0, 4.0])
  assert_true((hv - 7.0).abs() < 1.0e-12)

  // 2D EHVI MOBO on bi-objective convex problem: f1 = x^2, f2 = (x - 1)^2, x in [0, 1]
  let f2 = fn(x : Array[Double]) -> Array[Double] {
    [x[0] * x[0], (x[0] - 1.0) * (x[0] - 1.0)]
  }
  let res_ehvi = @bayes.multi_objective_bo(
    f2,
    [0.0],
    [1.0],
    2,
    n_init=6,
    n_iter=10,
    ref_point=[1.2, 1.2],
    use_ehvi=true,
    n_candidates=64,
    seed=42UL,
  )
  assert_true(res_ehvi.pareto_x.length() >= 5)
  assert_true(res_ehvi.hypervolume > 1.0)

  // ParEGO mode
  let res_parego = @bayes.multi_objective_bo(
    f2,
    [0.0],
    [1.0],
    2,
    n_init=6,
    n_iter=8,
    ref_point=[1.2, 1.2],
    use_ehvi=false,
    n_candidates=64,
    seed=13UL,
  )
  assert_true(res_parego.pareto_x.length() >= 4)
  assert_true(res_parego.hypervolume > 0.9)

  // 2D Pareto front sweep with duplicates and dominated points
  let xs = [[0.0], [1.0], [2.0], [3.0], [4.0]]
  let ys = [[1.0, 3.0], [1.0, 3.0], [2.0, 3.0], [2.0, 1.0], [3.0, 2.0]]
  let (px, py) = @bayes.pareto_front(xs, ys)
  assert_eq(px.length(), 3)
  assert_eq(py, [[1.0, 3.0], [1.0, 3.0], [2.0, 1.0]])
}
