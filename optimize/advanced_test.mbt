///|
test "optimize: Differential Evolution on multimodal Rastrigin and linprog_bounded" {
  // 2D Rastrigin function: global minimum 0 at (0, 0), surrounded by many local minima
  let rastrigin = fn(v : Array[Double]) -> Double {
    let mut s = 20.0
    for x in v {
      s += x * x - 10.0 * @math.cos(@numeric.TAU * x)
    }
    s
  }
  let de = @optimize.differential_evolution(
    rastrigin,
    [-5.12, -5.12],
    [5.12, 5.12],
    pop_size=40,
    max_gen=250,
    seed=123UL,
  )
  assert_true(de.fun < 1.0e-3)
  assert_true(de.x[0].abs() < 0.02 && de.x[1].abs() < 0.02)

  // linprog_bounded with negative lower bound & free variable:
  // min x0 + 2*x1 s.t. x0 + x1 >= 1 (i.e. -x0 - x1 <= -1), -3 <= x0 <= 2, x1 in [-1, 5]
  // Optimal: x0 = 2, x1 = -1 => x0 + x1 = 1, obj = 2 + (-2) = 0
  let aub = @matrix.Matrix::from_rows([[-1.0, -1.0]])
  let bnd = @optimize.Bounds::new([Some(-3.0), Some(-1.0)], [Some(2.0), Some(5.0)])
  let lp = @optimize.linprog_bounded([1.0, 2.0], aub, [-1.0], bnd)
  assert_true(lp.converged)
  assert_true(@numeric.approx_eq(lp.x[0], 2.0, atol=1.0e-8))
  assert_true(@numeric.approx_eq(lp.x[1], -1.0, atol=1.0e-8))
  assert_true(@numeric.approx_eq(lp.fun, 0.0, atol=1.0e-8))
}
