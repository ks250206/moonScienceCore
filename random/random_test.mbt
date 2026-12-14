///|
test "Rng distributions and reproducibility" {
  let rng1 = @random.Rng::new(12345UL)
  let rng2 = @random.Rng::new(12345UL)
  for _i = 0; _i < 10; _i = _i + 1 {
    assert_eq(rng1.next_u64(), rng2.next_u64())
  }
  // Normal distribution mean ~= 2.0, std ~= 0.5
  let n = 4000
  let xs = rng1.normal_array(n, mean=2.0, std=0.5)
  let mean = @numeric.neumaier_sum(xs) / n.to_double()
  assert_true((mean - 2.0).abs() < 0.05)
  let mut var_s = 0.0
  for v in xs {
    var_s += (v - mean) * (v - mean)
  }
  let std = (var_s / n.to_double()).sqrt()
  assert_true((std - 0.5).abs() < 0.05)

  // Gamma(shape=3, scale=2) has mean 6.0
  let mut g_sum = 0.0
  for _i = 0; _i < 2000; _i = _i + 1 {
    g_sum += rng1.gamma(3.0, scale=2.0)
  }
  assert_true((g_sum / 2000.0 - 6.0).abs() < 0.3)
}

///|
test "Sobol quasi-Monte Carlo and Latin Hypercube" {
  // Sobol integration of f(x, y) = x * y over [0, 1]^2 == 0.25 with tiny error
  let sobol = @random.SobolSeq::new(2)
  let pts = sobol.take(1023)
  let mut acc = 0.0
  for p in pts {
    acc += p[0] * p[1]
  }
  assert_true((acc / 1023.0 - 0.25).abs() < 0.005)

  let rng = @random.Rng::new(99UL)
  let lhs = @random.latin_hypercube(50, 3, rng)
  assert_eq(lhs.length(), 50)
  assert_eq(lhs[0].length(), 3)
}
