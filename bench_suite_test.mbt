///|
/// Comprehensive performance benchmark suite covering all major moonScienceCore
/// v0.2 domains (tensor, complex linalg, sparse, fft, signal, special, ode, pde,
/// mesh, interpolate, spatial, optimize, stats, bayes, roots, autodiff, graph, io).

///|
test "suite: 01. tensor::einsum matmul 64x64" (b : @bench.T) {
  let a = @tensor.Tensor::from_matrix(
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 7 + j * 13) % 29).to_double() * 0.1
    }),
  )
  let m = @tensor.Tensor::from_matrix(
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 11 + j * 5) % 31).to_double() * 0.1
    }),
  )
  b.bench(fn() {
    b.keep(@tensor.einsum("ij,jk->ik", [a, m]) catch { _ => abort("einsum") })
  })
}

///|
test "suite: 02. tensor::sum_axis 32x32x32" (b : @bench.T) {
  let t = @tensor.Tensor::new(
    [32, 32, 32],
    Array::makei(32768, fn(i) { (i % 97).to_double() * 0.01 }),
  ) catch {
    _ => abort("tensor")
  }
  b.bench(fn() {
    b.keep(t.sum_axis(1) catch { _ => abort("sum_axis") })
  })
}

///|
test "suite: 03. matrix::ComplexMatrix::mat_mul 64x64" (b : @bench.T) {
  let a = @matrix.ComplexMatrix::from_real_imag(
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 7 + j * 13) % 29).to_double() * 0.1
    }),
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 3 - j * 5) % 19).to_double() * 0.1
    }),
  ) catch {
    _ => abort("ca")
  }
  let m = @matrix.ComplexMatrix::from_real_imag(
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 11 + j * 5) % 31).to_double() * 0.1
    }),
    @matrix.Matrix::from_fn(64, 64, fn(i, j) {
      ((i * 2 + j * 7) % 17).to_double() * 0.1
    }),
  ) catch {
    _ => abort("cm")
  }
  b.bench(fn() {
    b.keep(a.mat_mul(m) catch { _ => abort("cmat_mul") })
  })
}

///|
test "suite: 04. linalg::eigh_complex 32x32" (b : @bench.T) {
  let h = @matrix.ComplexMatrix::from_real_imag(
    @matrix.Matrix::from_fn(32, 32, fn(i, j) {
      if i == j {
        5.0 + i.to_double() * 0.1
      } else {
        1.0 / ((i - j).abs() + 1).to_double()
      }
    }),
    @matrix.Matrix::from_fn(32, 32, fn(i, j) {
      if i == j {
        0.0
      } else if i < j {
        0.3 / ((j - i) + 2).to_double()
      } else {
        -0.3 / ((i - j) + 2).to_double()
      }
    }),
  ) catch {
    _ => abort("ch")
  }
  b.bench(fn() {
    b.keep(@linalg.eigh_complex(h) catch { _ => abort("eigh_complex") })
  })
}

///|
test "suite: 05. linalg::svd_complex 24x24" (b : @bench.T) {
  let a = @matrix.ComplexMatrix::from_real_imag(
    @matrix.Matrix::from_fn(24, 24, fn(i, j) {
      1.0 / (i + j + 1).to_double() + (if i == j { 1.0 } else { 0.0 })
    }),
    @matrix.Matrix::from_fn(24, 24, fn(i, j) {
      0.2 / ((i - j).abs() + 1).to_double()
    }),
  ) catch {
    _ => abort("ca2")
  }
  b.bench(fn() {
    b.keep(@linalg.svd_complex(a) catch { _ => abort("svd_complex") })
  })
}

///|
test "suite: 06. linalg::sqrtm 24x24" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(24, 24, fn(i, j) {
    if i == j {
      4.0 + i.to_double() * 0.1
    } else {
      0.15 / ((i - j).abs() + 1).to_double()
    }
  })
  b.bench(fn() {
    b.keep(@linalg.sqrtm(a) catch { _ => abort("sqrtm") })
  })
}

///|
test "suite: 07. sparse::mat_mul 900-DOF Laplacian^2" (b : @bench.T) {
  let nx = 30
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
  b.bench(fn() {
    b.keep(csr.mat_mul(csr) catch { _ => abort("spgemm") })
  })
}

///|
test "suite: 08. sparse::sparse_lu_solve 400-DOF 2D grid" (b : @bench.T) {
  let nx = 20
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
    b.keep(@sparse.sparse_lu_solve(csr, rhs) catch { _ => abort("slu") })
  })
}

///|
test "suite: 09. fft::rfft2 64x64" (b : @bench.T) {
  let img = Array::makei(64, fn(r) {
    Array::makei(64, fn(c) { ((r * 13 + c * 7) % 100).to_double() * 0.01 })
  })
  b.bench(fn() {
    b.keep(@fft.rfft2(img) catch { _ => abort("rfft2") })
  })
}

///|
test "suite: 10. fft::dct 512-pt" (b : @bench.T) {
  let x = Array::makei(512, fn(i) { @math.sin(i.to_double() * 0.07) })
  b.bench(fn() { b.keep(@fft.dct(x)) })
}

///|
test "suite: 11. signal::cwt_morlet 512-pt x 12 scales" (b : @bench.T) {
  let x = Array::makei(512, fn(i) {
    let t = i.to_double() * 0.02
    @math.sin(2.0 * t) + 0.5 * @math.cos(7.0 * t)
  })
  let scales = Array::makei(12, fn(k) { 2.0 + k.to_double() * 2.0 })
  b.bench(fn() {
    b.keep(@signal.cwt_morlet(x, scales) catch { _ => abort("cwt") })
  })
}

///|
test "suite: 12. signal::baseline_modpoly 500-pt deg 5" (b : @bench.T) {
  let xs = @numeric.linspace(0.0, 100.0, 500)
  let ys = xs.map(fn(t) {
    2.0 + 0.05 * t - 0.0002 * t * t + @signal.gaussian(t, 30.0, 45.0, 3.0)
  })
  b.bench(fn() {
    b.keep(
      @signal.baseline_modpoly(xs, ys, poly_order=5, max_iter=50) catch {
        _ => abort("modpoly")
      },
    )
  })
}

///|
test "suite: 13. special::fermi_dirac 50-pt" (b : @bench.T) {
  let etas = @numeric.linspace(-5.0, 20.0, 50)
  b.bench(fn() {
    let mut s = 0.0
    for eta in etas {
      s += @special.fermi_dirac(0.5, eta) catch { _ => 0.0 }
    }
    b.keep(s)
  })
}

///|
test "suite: 14. special::bessel_k0 200-pt" (b : @bench.T) {
  let xs = @numeric.linspace(0.5, 25.0, 200)
  b.bench(fn() {
    let mut s = 0.0
    for x in xs {
      s += @special.bessel_k0(x) catch { _ => 0.0 }
    }
    b.keep(s)
  })
}

///|
test "suite: 15. ode::radau Robertson stiff [0, 100]" (b : @bench.T) {
  let rob = fn(_t : Double, y : Array[Double]) -> Array[Double] {
    [
      -0.04 * y[0] + 1.0e4 * y[1] * y[2],
      0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
      3.0e7 * y[1] * y[1],
    ]
  }
  b.bench(fn() {
    b.keep(
      @ode.radau(rob, [1.0, 0.0, 0.0], 0.0, 100.0, rtol=1.0e-5, atol=1.0e-8) catch {
        _ => abort("radau")
      },
    )
  })
}

///|
test "suite: 16. pde::solve_poisson_2d_fdm 32x32" (b : @bench.T) {
  let grid = @mesh.Grid2D::uniform(0.0, 1.0, 32, 0.0, 1.0, 32) catch {
    _ => abort("grid")
  }
  let rhs = fn(x : Double, y : Double) -> Double {
    2.0 * @numeric.PI * @numeric.PI * @math.sin(@numeric.PI * x) * @math.sin(@numeric.PI * y)
  }
  let bc = fn(_x : Double, _y : Double) -> Double { 0.0 }
  b.bench(fn() {
    b.keep(@pde.solve_poisson_2d_fdm(grid, rhs, bc) catch { _ => abort("poisson") })
  })
}

///|
test "suite: 17. pde::solve_cahn_hilliard_2d 32x32 x 20 steps" (b : @bench.T) {
  let init = Array::makei(32, fn(r) {
    Array::makei(32, fn(c) {
      0.1 * @math.sin(r.to_double() * 0.4) * @math.cos(c.to_double() * 0.4)
    })
  })
  b.bench(fn() {
    b.keep(
      @pde.solve_cahn_hilliard_2d(init, 1.0, 1.0, 0.01, 20) catch {
        _ => abort("ch")
      },
    )
  })
}

///|
test "suite: 18. interpolate::BicubicInterpolator 500 evals" (b : @bench.T) {
  let xs = @numeric.linspace(0.0, 5.0, 20)
  let ys = @numeric.linspace(0.0, 5.0, 20)
  let z = Array::makei(20, fn(iy) {
    Array::makei(20, fn(ix) { @math.sin(xs[ix]) * @math.cos(ys[iy]) })
  })
  let interp = @interpolate.BicubicInterpolator::new(xs, ys, z) catch {
    _ => abort("bicubic")
  }
  let qx = @numeric.linspace(0.1, 4.9, 500)
  let qy = @numeric.linspace(0.2, 4.8, 500)
  b.bench(fn() {
    let mut s = 0.0
    for i = 0; i < 500; i = i + 1 {
      s += interp.eval(qx[i], qy[i]) catch { _ => 0.0 }
    }
    b.keep(s)
  })
}

///|
test "suite: 19. spatial::voronoi_2d 200-pt" (b : @bench.T) {
  let rng = @random.Rng::new(42UL)
  let pts = Array::makei(200, fn(_) {
    @vector.Vec2::new(rng.uniform(), rng.uniform())
  })
  b.bench(fn() {
    b.keep(@spatial.voronoi_2d(pts) catch { _ => abort("voronoi") })
  })
}

///|
test "suite: 20. spatial::convex_hull_3d 200-pt" (b : @bench.T) {
  let rng = @random.Rng::new(77UL)
  let pts = Array::makei(200, fn(_) {
    @vector.Vec3::new(rng.uniform(), rng.uniform(), rng.uniform())
  })
  b.bench(fn() {
    b.keep(@spatial.convex_hull_3d(pts) catch { _ => abort("hull3d") })
  })
}

///|
test "suite: 21. optimize::trust_region_reflective 200x8" (b : @bench.T) {
  let xs = @numeric.linspace(0.0, 20.0, 200)
  let ys = xs.map(fn(t) {
    @signal.gaussian(t, 40.0, 7.0, 1.1) +
    @signal.gaussian(t, 25.0, 12.5, 0.9) +
    0.15 * t +
    1.2
  })
  let resid = fn(p : Array[Double]) -> Array[Double] {
    let out = Array::make(200, 0.0)
    for i = 0; i < 200; i = i + 1 {
      let t = xs[i]
      out[i] = @signal.gaussian(t, p[0], p[1], p[2]) +
        @signal.gaussian(t, p[3], p[4], p[5]) +
        p[6] * t +
        p[7] -
        ys[i]
    }
    out
  }
  let p0 = [32.0, 6.6, 1.4, 18.0, 12.1, 1.2, 0.0, 1.0]
  let bounds = @optimize.Bounds::new(
    [Some(0.0), None, Some(0.1), Some(0.0), None, Some(0.1), None, None],
    Array::make(8, None),
  ) catch {
    _ => abort("bounds")
  }
  b.bench(fn() {
    b.keep(
      @optimize.trust_region_reflective(resid, p0, bounds~) catch {
        _ => abort("trf")
      },
    )
  })
}

///|
test "suite: 22. stats::kde_1d 1000-sample x 200-grid" (b : @bench.T) {
  let rng = @random.Rng::new(99UL)
  let samples = Array::makei(1000, fn(_) { rng.normal() })
  let grid = @numeric.linspace(-4.0, 4.0, 200)
  b.bench(fn() {
    b.keep(@stats.kde_1d(samples, grid) catch { _ => abort("kde") })
  })
}

///|
test "suite: 23. stats::kmeans 500x8 k=5" (b : @bench.T) {
  let rng = @random.Rng::new(11UL)
  let data = Array::makei(500, fn(i) {
    let c = (i % 5).to_double() * 3.0
    Array::makei(8, fn(_) { c + rng.normal() * 0.5 })
  })
  b.bench(fn() {
    b.keep(@stats.kmeans(data, 5, seed=42UL) catch { _ => abort("kmeans") })
  })
}

///|
test "suite: 24. roots::chebyshev_fit N=128" (b : @bench.T) {
  b.bench(fn() {
    b.keep(
      @roots.chebyshev_fit(fn(x) { @math.exp(x) * @math.cos(3.0 * x) }, 128) catch {
        _ => abort("cheb")
      },
    )
  })
}

///|
test "suite: 25. graph::linear_sum_assignment 50x50" (b : @bench.T) {
  let rng = @random.Rng::new(55UL)
  let cost = @matrix.Matrix::from_fn(50, 50, fn(_, _) { rng.uniform() * 100.0 })
  b.bench(fn() {
    b.keep(@graph.linear_sum_assignment(cost) catch { _ => abort("hungarian") })
  })
}

///|
test "suite: 26. io::parse_csv_matrix 200x10" (b : @bench.T) {
  let sb = StringBuilder()
  for r = 0; r < 200; r = r + 1 {
    for c = 0; c < 10; c = c + 1 {
      if c > 0 {
        sb.write_char(',')
      }
      sb.write_string("\{((r * 7 + c * 3) % 100).to_double() * 0.125}")
    }
    sb.write_char('\n')
  }
  let csv = sb.to_string()
  b.bench(fn() {
    b.keep(@io.parse_csv_matrix(csv) catch { _ => abort("csv") })
  })
}

///|
test "suite: 27. tensor::conv2d 4x8x16x16 -> 16ch 3x3" (b : @bench.T) {
  let x = @tensor.Tensor::new(
    [4, 8, 16, 16],
    Array::makei(4 * 8 * 16 * 16, fn(i) { ((i * 7) % 23 - 11).to_double() * 0.05 }),
  ) catch {
    _ => abort("conv_x")
  }
  let w = @tensor.Tensor::new(
    [16, 8, 3, 3],
    Array::makei(16 * 8 * 9, fn(i) { ((i * 5) % 19 - 9).to_double() * 0.05 }),
  ) catch {
    _ => abort("conv_w")
  }
  let bias = @tensor.Tensor::new([16], Array::make(16, 0.01)) catch {
    _ => abort("conv_b")
  }
  b.bench(fn() {
    b.keep(@tensor.conv2d(x, w, bias~, stride=1, padding=1) catch { _ => abort("conv2d") })
  })
}

///|
test "suite: 28. autodiff::tensor_value_and_grad MLP 32x16->32->8" (b : @bench.T) {
  let x = @tensor.Tensor::new(
    [32, 16],
    Array::makei(32 * 16, fn(i) { ((i * 7) % 17 - 8).to_double() * 0.1 }),
  ) catch {
    _ => abort("mlp_x")
  }
  let targets = Array::makei(32, fn(i) { i % 8 })
  let w1 = @tensor.Tensor::new(
    [16, 32],
    Array::makei(16 * 32, fn(i) { ((i * 3) % 13 - 6).to_double() * 0.05 }),
  ) catch {
    _ => abort("w1")
  }
  let b1 = @tensor.Tensor::new([1, 32], Array::make(32, 0.01)) catch { _ => abort("b1") }
  let w2 = @tensor.Tensor::new(
    [32, 8],
    Array::makei(32 * 8, fn(i) { ((i * 5) % 11 - 5).to_double() * 0.05 }),
  ) catch {
    _ => abort("w2")
  }
  let b2 = @tensor.Tensor::new([1, 8], Array::make(8, 0.01)) catch { _ => abort("b2") }
  b.bench(fn() {
    b.keep(
      @autodiff.tensor_value_and_grad(
        (t, p) => {
          let xv = t.const_tensor(x)
          let h = t.layer_norm(t.gelu(t.add(t.matmul(xv, p[0]), p[1])), 1)
          let logits = t.add(t.matmul(h, p[2]), p[3])
          t.cross_entropy_loss(logits, targets)
        },
        [w1, b1, w2, b2],
      ) catch {
        _ => abort("mlp_ad")
      },
    )
  })
}

///|
test "suite: 29. autodiff::tensor_value_and_grad CNN 2x4x8x8" (b : @bench.T) {
  let x = @tensor.Tensor::new(
    [2, 4, 8, 8],
    Array::makei(2 * 4 * 64, fn(i) { ((i * 9) % 19 - 9).to_double() * 0.1 }),
  ) catch {
    _ => abort("cnn_x")
  }
  let cw = @tensor.Tensor::new(
    [8, 4, 3, 3],
    Array::makei(8 * 4 * 9, fn(i) { ((i * 5) % 13 - 6).to_double() * 0.05 }),
  ) catch {
    _ => abort("cw")
  }
  let cb = @tensor.Tensor::new([8], Array::make(8, 0.01)) catch { _ => abort("cb") }
  let fcw = @tensor.Tensor::new(
    [128, 4],
    Array::makei(128 * 4, fn(i) { ((i * 3) % 11 - 5).to_double() * 0.05 }),
  ) catch {
    _ => abort("fcw")
  }
  let targets = [0, 2]
  b.bench(fn() {
    b.keep(
      @autodiff.tensor_value_and_grad(
        (t, p) => {
          let xv = t.const_tensor(x)
          let c = t.silu(t.conv2d(xv, p[0], bias=p[1], stride=1, padding=1))
          let pool = t.max_pool2d(c, 2)
          let flat = t.reshape(pool, [2, 128])
          t.cross_entropy_loss(t.matmul(flat, p[2]), targets)
        },
        [cw, cb, fcw],
      ) catch {
        _ => abort("cnn_ad")
      },
    )
  })
}

///|
test "suite: 30. linalg::logm 24x24 general" (b : @bench.T) {
  let a = @matrix.Matrix::from_fn(24, 24, fn(i, j) {
    if i == j {
      4.0 + i.to_double() * 0.1
    } else if i < j {
      0.2 / (j - i + 1).to_double()
    } else {
      -0.15 / (i - j + 1).to_double()
    }
  })
  b.bench(fn() { b.keep(@linalg.logm(a) catch { _ => abort("logm") }) })
}

///|
test "suite: 31. linalg::solve_care 12x12" (b : @bench.T) {
  let n = 12
  let a = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j { -0.5 - 0.1 * i.to_double() } else if j == i + 1 { 1.0 } else { 0.0 }
  })
  let bmat = @matrix.Matrix::from_fn(n, 2, fn(i, j) {
    if i == n - 1 && j == 0 { 1.0 } else if i == n / 2 && j == 1 { 1.0 } else { 0.0 }
  })
  let q = @matrix.Matrix::identity(n)
  let r = @matrix.Matrix::identity(2)
  b.bench(fn() { b.keep(@linalg.solve_care(a, bmat, q, r) catch { _ => abort("care") }) })
}

///|
test "suite: 32. linalg::solve_dare 12x12" (b : @bench.T) {
  let n = 12
  let a = @matrix.Matrix::from_fn(n, n, fn(i, j) {
    if i == j { 0.9 } else if j == i + 1 { 0.1 } else { 0.0 }
  })
  let bmat = @matrix.Matrix::from_fn(n, 2, fn(i, j) {
    if i == n - 1 && j == 0 { 0.5 } else if i == n / 2 && j == 1 { 0.5 } else { 0.0 }
  })
  let q = @matrix.Matrix::identity(n)
  let r = @matrix.Matrix::identity(2)
  b.bench(fn() { b.keep(@linalg.solve_dare(a, bmat, q, r) catch { _ => abort("dare") }) })
}

///|
test "suite: 33. sparse::lobpcg 200-DOF k=4" (b : @bench.T) {
  let n = 200
  let mv = fn(v : Array[Double]) -> Array[Double] raise @numeric.NumericError {
    if v.length() != n {
      raise @numeric.InvalidDimension("mv")
    }
    Array::makei(n, fn(i) {
      let mut s = (2.0 + 0.05 * i.to_double()) * v.unsafe_get(i)
      if i > 0 { s -= 0.4 * v.unsafe_get(i - 1) }
      if i + 1 < n { s -= 0.4 * v.unsafe_get(i + 1) }
      s
    })
  }
  b.bench(fn() {
    b.keep(@sparse.lobpcg(mv, n, 4, tol=1.0e-7, max_iter=80) catch { _ => abort("lobpcg") })
  })
}

///|
test "suite: 34. sparse::davidson_complex 128-DOF k=4" (b : @bench.T) {
  let n = 128
  let diag = Array::makei(n, fn(i) { (i + 1).to_double() * 0.5 })
  let mv = fn(v : Array[@complex.Complex]) -> Array[@complex.Complex] raise @numeric.NumericError {
    if v.length() != n {
      raise @numeric.InvalidDimension("cmv")
    }
    Array::makei(n, fn(i) {
      let mut acc = v.unsafe_get(i).scale(diag.unsafe_get(i))
      if i > 0 {
        acc = acc + v.unsafe_get(i - 1) * @complex.Complex::new(0.08, -0.04)
      }
      if i + 1 < n {
        acc = acc + v.unsafe_get(i + 1) * @complex.Complex::new(0.08, 0.04)
      }
      acc
    })
  }
  b.bench(fn() {
    b.keep(@sparse.davidson_complex(mv, diag, n, 4, tol=1.0e-7, max_iter=60) catch { _ => abort("dav") })
  })
}

///|
test "suite: 35. fft::rfft3 16x16x16" (b : @bench.T) {
  let vol = Array::makei(16, fn(i) {
    Array::makei(16, fn(j) {
      Array::makei(16, fn(k) { ((i * 7 + j * 13 + k * 5) % 31).to_double() * 0.1 })
    })
  })
  b.bench(fn() { b.keep(@fft.rfft3(vol) catch { _ => abort("rfft3") }) })
}

///|
test "suite: 36. special::wigner_3j 100 calls (j=2..12)" (b : @bench.T) {
  b.bench(fn() {
    let mut s = 0.0
    for j = 2; j <= 11; j = j + 1 {
      let jf = j.to_double()
      for m = -2; m <= 2; m = m + 1 {
        let mf = m.to_double()
        s += @special.wigner_3j(jf, jf, 2.0, mf, -mf, 0.0) catch { _ => 0.0 }
        s += @special.wigner_3j(jf, jf + 1.0, 3.0, mf, -mf, 0.0) catch { _ => 0.0 }
      }
    }
    b.keep(s)
  })
}

///|
test "suite: 37. spatial::pdist 256x16 Euclidean" (b : @bench.T) {
  let rng = @random.Rng::new(123UL)
  let pts = @matrix.Matrix::from_fn(256, 16, fn(_, _) { rng.normal() })
  b.bench(fn() { b.keep(@spatial.pdist(pts) catch { _ => abort("pdist") }) })
}

///|
test "suite: 38. stats::nmf 100x40 k=6" (b : @bench.T) {
  let rng = @random.Rng::new(42UL)
  let w_true = @matrix.Matrix::from_fn(100, 6, fn(_, _) { rng.uniform() + 0.1 })
  let h_true = @matrix.Matrix::from_fn(6, 40, fn(_, _) { rng.uniform() + 0.1 })
  let v = w_true.mat_mul(h_true) catch { _ => abort("nmf_v") }
  b.bench(fn() {
    b.keep(@stats.nmf(v, 6, max_iter=60, seed=7UL) catch { _ => abort("nmf") })
  })
}

///|
test "suite: 39. stats::fast_ica 200x4" (b : @bench.T) {
  let x = @matrix.Matrix::from_fn(200, 4, fn(i, j) {
    let t = i.to_double() * 0.05
    let s0 = @math.sin(2.0 * t)
    let s1 = @math.cos(3.7 * t)
    let s2 = if (i / 13) % 2 == 0 { 1.0 } else { -1.0 }
    let s3 = ((i * 7) % 19).to_double() / 9.5 - 1.0
    match j {
      0 => 0.8 * s0 + 0.2 * s1 + 0.1 * s2 + 0.05 * s3
      1 => 0.1 * s0 + 0.9 * s1 - 0.3 * s2 + 0.2 * s3
      2 => -0.2 * s0 + 0.1 * s1 + 0.85 * s2 - 0.15 * s3
      _ => 0.3 * s0 - 0.2 * s1 + 0.1 * s2 + 0.9 * s3
    }
  })
  b.bench(fn() {
    b.keep(@stats.fast_ica(x, 4, max_iter=80, seed=11UL) catch { _ => abort("ica") })
  })
}

///|
test "suite: 40. signal::sosfilt 8th-order 4096-pt" (b : @bench.T) {
  let sos = @signal.butterworth_sos(8, 100.0, 1000.0) catch { _ => abort("sos") }
  let xs = Array::makei(4096, fn(i) {
    @math.sin(0.05 * i.to_double()) + 0.3 * @math.cos(0.7 * i.to_double())
  })
  b.bench(fn() { b.keep(@signal.sosfilt(sos, xs)) })
}

///|
test "suite: 41. signal::lock_in_demodulate 2048-pt" (b : @bench.T) {
  let fs = 1000.0
  let xs = Array::makei(2048, fn(i) {
    let t = i.to_double() / fs
    2.5 * @math.cos(2.0 * @numeric.PI * 50.0 * t + 0.4) + 0.2 * @math.sin(2.0 * @numeric.PI * 180.0 * t)
  })
  b.bench(fn() {
    b.keep(@signal.lock_in_demodulate(xs, 50.0, fs, 5.0, lpf_order=4) catch { _ => abort("lia") })
  })
}

///|
test "suite: 42. signal::hampel_filter 2048-pt hw=5" (b : @bench.T) {
  let xs = Array::makei(2048, fn(i) {
    let base = @math.sin(0.03 * i.to_double())
    if i % 97 == 0 { base + 15.0 } else { base }
  })
  b.bench(fn() {
    b.keep(@signal.hampel_filter(xs, half_window=5) catch { _ => abort("hampel") })
  })
}

///|
test "suite: 43. signal::unwrap_phase_2d 64x64" (b : @bench.T) {
  let w = @matrix.Matrix::from_fn(64, 64, fn(i, j) {
    let a = 0.25 * i.to_double() - 0.18 * j.to_double() +
      6.0 * @math.exp(-((i - 32) * (i - 32) + (j - 32) * (j - 32)).to_double() / 150.0)
    a - @numeric.TAU * ((a + @numeric.PI) / @numeric.TAU).floor()
  })
  b.bench(fn() { b.keep(@signal.unwrap_phase_2d(w) catch { _ => abort("unwrap2d") }) })
}

///|
test "suite: 44. control::rts_smoother 200-step 4D" (b : @bench.T) {
  let dt = 0.1
  let f = @matrix.Matrix::from_rows([
    [1.0, 0.0, dt, 0.0],
    [0.0, 1.0, 0.0, dt],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ]) catch { _ => abort("f") }
  let h = @matrix.Matrix::from_rows([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
  ]) catch { _ => abort("h") }
  let q = @matrix.Matrix::diag([1.0e-3, 1.0e-3, 1.0e-2, 1.0e-2])
  let r = @matrix.Matrix::diag([0.25, 0.25])
  let x0 = [0.0, 0.0, 1.0, 0.5]
  let p0 = @matrix.Matrix::identity(4)
  let zs = Array::makei(200, fn(k) { [k.to_double() * 0.1, k.to_double() * 0.05] })
  b.bench(fn() {
    b.keep(@control.rts_smoother(f, h, q, r, x0, p0, zs) catch { _ => abort("rts") })
  })
}
