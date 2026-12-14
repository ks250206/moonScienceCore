///|
test "bench: 1. mat_mul 128x128" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(128, 128, fn(i, j) {
    ((i * 7 + j * 13) % 29).to_double() * 0.1
  })
  let m = @matrix.Matrix::from_fn(128, 128, fn(i, j) {
    ((i * 11 + j * 5) % 31).to_double() * 0.1
  })
  b.bench(fn() { b.keep(a.mat_mul(m) catch { _ => abort("mat_mul") }) })
}

///|
test "bench: 2. linalg::solve 64x64" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(64, 64, fn(i, j) {
    if i == j {
      10.0
    } else {
      1.0 / ((i - j).abs() + 1).to_double()
    }
  })
  let rhs = Array::makei(64, fn(i) { (i + 1).to_double() * 0.1 })
  b.bench(fn() { b.keep(@linalg.solve(a, rhs) catch { _ => abort("solve") }) })
}

///|
test "bench: 3. linalg::svd 32x32" (b : @bench.T) {
  let m = @matrix.Matrix::from_fn(32, 32, fn(i, j) {
    1.0 / (i + j + 1).to_double() + (if i == j { 1.0 } else { 0.0 })
  })
  b.bench(fn() { b.keep(@linalg.svd(m) catch { _ => abort("svd") }) })
}

///|
test "bench: 4. fft 1024-pt complex" (b : @bench.T) {
  let x = Array::makei(1024, fn(i) {
    @complex.Complex::new((i % 17).to_double(), -0.5)
  })
  b.bench(fn() { b.keep(@fft.fft(x)) })
}

///|
test "bench: 5. special::voigt_profile 1000-pt" (b : @bench.T) {
  let xs = @numeric.linspace(-10.0, 10.0, 1000)
  b.bench(fn() {
    let mut s = 0.0
    for x in xs {
      s += @special.voigt_profile(x, 0.5, 0.3) catch { _ => 0.0 }
    }
    b.keep(s)
  })
}

///|
test "bench: 6. signal::baseline_als 2000-pt" (b : @bench.T) {
  let y = Array::makei(2000, fn(i) {
    let t = i.to_double() * 0.05
    10.0 + 0.05 * t + @signal.gaussian(t, 50.0, 50.0, 3.0)
  })
  b.bench(fn() {
    b.keep(
      @signal.baseline_als(y, lam=1.0e5, p=0.005, max_iter=15) catch {
        _ => abort("als")
      },
    )
  })
}

///|
test "bench: 7. signal::gaussian_filter2d 128x128" (b : @bench.T) {
  let img = @matrix.Matrix::from_fn(128, 128, fn(r, c) {
    ((r * 13 + c * 7) % 100).to_double() * 0.01
  })
  b.bench(fn() {
    b.keep(@signal.gaussian_filter2d(img, 2.0) catch { _ => abort("gauss2d") })
  })
}

///|
test "bench: 8. sparse::mat_vec 10000-DOF Laplacian" (b : @bench.T) {
  let nx = 100
  let n = nx * nx
  let coo = @sparse.CooMatrix::new(n, n)
  for iy = 0; iy < nx; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = iy * nx + ix
      coo.push(id, id, 4.0)
      if ix > 0 { coo.push(id, id - 1, -1.0) }
      if ix + 1 < nx { coo.push(id, id + 1, -1.0) }
      if iy > 0 { coo.push(id, id - nx, -1.0) }
      if iy + 1 < nx { coo.push(id, id + nx, -1.0) }
    }
  }
  let csr = coo.to_csr()
  let x = Array::makei(n, fn(i) { (i % 13).to_double() * 0.1 })
  b.bench(fn() { b.keep(csr.mat_vec(x) catch { _ => abort("spmv") }) })
}

///|
test "bench: 9. ode::rk45 harmonic oscillator [0, 50]" (b : @bench.T) {
  let osc = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [y[1], -y[0]]
  }
  b.bench(fn() {
    b.keep(
      @ode.rk45(osc, [1.0, 0.0], 0.0, 50.0, rtol=1.0e-7, atol=1.0e-10) catch {
        _ => abort("rk45")
      },
    )
  })
}

///|
test "bench: 10. fit::fit 2-Gaussian + Linear 200-pt" (b : @bench.T) {
  let x = @numeric.linspace(0.0, 20.0, 200)
  let y = x.map(fn(t) {
    @signal.gaussian(t, 40.0, 7.0, 1.1) +
    @signal.gaussian(t, 25.0, 12.5, 0.9) +
    0.15 * t +
    1.2
  })
  let model = @fit.gaussian_model(prefix="g1_") +
    @fit.gaussian_model(prefix="g2_") +
    @fit.linear_model(prefix="bg_")
  b.bench(fn() {
    let params = @fit.Parameters::new()
    params.add("g1_amplitude", 32.0, min=0.0)
    params.add("g1_center", 6.6)
    params.add("g1_sigma", 1.4, min=0.1)
    params.add("g2_amplitude", 18.0, min=0.0)
    params.add("g2_center", 12.1)
    params.add("g2_sigma", 1.2, min=0.1)
    params.add("bg_slope", 0.0)
    params.add("bg_intercept", 1.0)
    b.keep(@fit.fit(model, x, y, params) catch { _ => abort("fit") })
  })
}

///|
test "bench: 11. linalg::eigh 48x48 symmetric" (b : @bench.T) {
  let s = @matrix.Matrix::from_fn(48, 48, fn(i, j) {
    if i == j {
      5.0 + i.to_double() * 0.1
    } else {
      1.0 / ((i - j).abs() + 1).to_double()
    }
  })
  b.bench(fn() { b.keep(@linalg.eigh(s) catch { _ => abort("eigh") }) })
}

///|
test "bench: 12. fft::rfft 1024-pt real" (b : @bench.T) {
  let x = Array::makei(1024, fn(i) {
    ((i * 7) % 19).to_double() * 0.1 - 0.5
  })
  b.bench(fn() { b.keep(@fft.rfft(x)) })
}

///|
test "bench: 13. signal::median_filter2d 128x128 3x3" (b : @bench.T) {
  let img = @matrix.Matrix::from_fn(128, 128, fn(r, c) {
    ((r * 13 + c * 7) % 100).to_double() * 0.01
  })
  b.bench(fn() {
    b.keep(@signal.median_filter2d(img, 3) catch { _ => abort("median2d") })
  })
}

///|
test "bench: 14. spatial::delaunay_2d 200-pt" (b : @bench.T) {
  let rng = @random.Rng::new(42UL)
  let pts = Array::makei(200, fn(_) {
    @vector.Vec2::new(rng.uniform(), rng.uniform())
  })
  b.bench(fn() {
    b.keep(@spatial.delaunay_2d(pts) catch { _ => abort("delaunay2d") })
  })
}

///|
test "bench: 15. spatial::kdtree build 5000-pt 3D" (b : @bench.T) {
  let rng = @random.Rng::new(123UL)
  let pts = Array::makei(5000, fn(_) {
    [rng.uniform(), rng.uniform(), rng.uniform()]
  })
  b.bench(fn() {
    b.keep(@spatial.KdTree::new(pts) catch { _ => abort("kdtree") })
  })
}

///|
test "bench: 16. sparse::cg_ic0 2500-DOF Poisson" (b : @bench.T) {
  let nx = 50
  let n = nx * nx
  let coo = @sparse.CooMatrix::new(n, n)
  for iy = 0; iy < nx; iy = iy + 1 {
    for ix = 0; ix < nx; ix = ix + 1 {
      let id = iy * nx + ix
      coo.push(id, id, 4.0)
      if ix > 0 { coo.push(id, id - 1, -1.0) }
      if ix + 1 < nx { coo.push(id, id + 1, -1.0) }
      if iy > 0 { coo.push(id, id - nx, -1.0) }
      if iy + 1 < nx { coo.push(id, id + nx, -1.0) }
    }
  }
  let csr = coo.to_csr()
  let rhs = Array::make(n, 1.0)
  b.bench(fn() {
    b.keep(
      @sparse.cg_ic0(csr, rhs, tol=1.0e-8, max_iter=500) catch {
        _ => abort("cg_ic0")
      },
    )
  })
}

///|
test "bench: 17. blas::mat_mul 128x128" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(128, 128, fn(i, j) {
    ((i * 7 + j * 13) % 29).to_double() * 0.1
  })
  let m = @matrix.Matrix::from_fn(128, 128, fn(i, j) {
    ((i * 11 + j * 5) % 31).to_double() * 0.1
  })
  b.bench(fn() { b.keep(@blas.mat_mul(a, m) catch { _ => abort("blas_mm") }) })
}

///|
test "bench: 18. blas::solve 64x64" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(64, 64, fn(i, j) {
    if i == j { 10.0 } else { 1.0 / ((i - j).abs() + 1).to_double() }
  })
  let rhs = Array::makei(64, fn(i) { (i + 1).to_double() * 0.1 })
  b.bench(fn() { b.keep(@blas.solve(a, rhs) catch { _ => abort("blas_solve") }) })
}

///|
test "bench: 19. blas::svd 32x32" (b : @bench.T) {
  let m = @matrix.Matrix::from_fn(32, 32, fn(i, j) {
    1.0 / (i + j + 1).to_double() + (if i == j { 1.0 } else { 0.0 })
  })
  b.bench(fn() { b.keep(@blas.svd(m) catch { _ => abort("blas_svd") }) })
}

///|
test "bench: 20. blas::eigh 48x48" (b : @bench.T) {
  let s = @matrix.Matrix::from_fn(48, 48, fn(i, j) {
    if i == j {
      5.0 + i.to_double() * 0.1
    } else {
      1.0 / ((i - j).abs() + 1).to_double()
    }
  })
  b.bench(fn() { b.keep(@blas.eigh(s) catch { _ => abort("blas_eigh") }) })
}
