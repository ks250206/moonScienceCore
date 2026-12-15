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

///|
test "Rng::normal_array exact Box-Muller sequence parity with Rng::normal" {
  // Test odd, even, and spare-primed sequences match Rng::normal bit-for-bit
  let r1 = @random.Rng::new(777UL)
  let r2 = @random.Rng::new(777UL)
  let a1 = r1.normal_array(7, mean=1.5, std=2.0)
  for i = 0; i < 7; i = i + 1 {
    assert_eq(a1[i], r2.normal(mean=1.5, std=2.0))
  }
  // Now both have a cached spare; next array consumes spare first
  let a2 = r1.normal_array(6, mean=-0.5, std=0.25)
  for i = 0; i < 6; i = i + 1 {
    assert_eq(a2[i], r2.normal(mean=-0.5, std=0.25))
  }
  // Verify multi-dim Sobol (dim=10) generates valid points in [0, 1)^10
  let s10 = @random.SobolSeq::new(10)
  let pts10 = s10.take(64)
  assert_eq(pts10.length(), 64)
  for pt in pts10 {
    assert_eq(pt.length(), 10)
    for v in pt {
      assert_true(v >= 0.0 && v < 1.0)
    }
  }
}
