///|
test "bayes::tpe_optimize_multivariate correlated ridge optimization" {
  // Strongly correlated valley along x1 = x0 with global min at (0.6, 0.6)
  let ridge = fn(p : Array[Double]) -> Double {
    let diff = p[1] - p[0]
    50.0 * diff * diff + (p[0] - 0.6) * (p[0] - 0.6)
  }
  let res = @bayes.tpe_optimize_multivariate(
    ridge,
    [-1.0, -1.0],
    [2.0, 2.0],
    n_trials=100,
    n_startup=15,
    seed=123UL,
  )
  assert_true(res.best_y < 0.05)
  assert_true((res.best_x[0] - 0.6).abs() < 0.25)
  assert_true((res.best_x[1] - 0.6).abs() < 0.25)
}

///|
test "bayes::tpe_optimize_mixed continuous + int + categorical space" {
  let space = [
    @bayes.SearchDim::Float(0.01, 10.0, true), // log-scale float, opt near 1.0
    @bayes.SearchDim::Int(1, 5), // opt = 3
    @bayes.SearchDim::Categorical(3), // opt = category 2
  ]
  let obj = fn(ps : Array[@bayes.ParamValue]) -> Double {
    let x = ps[0].as_float()
    let k = ps[1].as_int()
    let c = ps[2].as_cat()
    let cat_pen = if c == 2 { 0.0 } else if c == 1 { 2.0 } else { 5.0 }
    let lx = @math.ln(x)
    lx * lx + ((k - 3) * (k - 3)).to_double() + cat_pen
  }
  let res = @bayes.tpe_optimize_mixed(space, obj, n_trials=70, n_startup=15, seed=7UL)
  assert_true(res.best_y < 0.15)
  assert_eq(res.best_params[1].as_int(), 3)
  assert_eq(res.best_params[2].as_cat(), 2)
}

///|
test "bayes::tpe_optimize_pruned MedianPruner and SuccessiveHalvingPruner save evaluations" {
  let space = [
    @bayes.SearchDim::Float(-3.0, 3.0, false),
    @bayes.SearchDim::Categorical(2),
  ]
  // Iterative decaying loss: final loss = base + 0.5 / (step + 1)
  let step_obj = fn(ps : Array[@bayes.ParamValue], step : Int) -> Double {
    let x = ps[0].as_float()
    let c = ps[1].as_cat()
    let base = (x - 1.0) * (x - 1.0) + (if c == 1 { 0.0 } else { 4.0 })
    base + 0.5 / (step + 1).to_double()
  }
  let max_steps = 8
  let res_med = @bayes.tpe_optimize_pruned(
    space,
    step_obj,
    max_steps,
    pruner=@bayes.Pruner::MedianPruner(5, 2),
    n_trials=40,
    n_startup=8,
    seed=99UL,
  )
  assert_true(res_med.n_pruned > 5)
  assert_true(res_med.total_step_evals < 40 * max_steps)
  assert_true(res_med.best_y < 0.2)

  let res_sh = @bayes.tpe_optimize_pruned(
    space,
    step_obj,
    max_steps,
    pruner=@bayes.Pruner::SuccessiveHalvingPruner(2, 2),
    n_trials=40,
    n_startup=8,
    seed=99UL,
  )
  assert_true(res_sh.n_pruned > 5)
  assert_true(res_sh.total_step_evals < 40 * max_steps)
  assert_true(res_sh.best_y < 0.2)
}
