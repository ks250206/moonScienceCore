///|
test "spatial::pdist and cdist Euclidean, SqEuclidean, Manhattan, Chebyshev" {
  let pts = @matrix.Matrix::from_rows([
    [0.0, 0.0],
    [3.0, 4.0],
    [1.0, 2.0],
  ])
  let de = @spatial.pdist(pts, metric=@spatial.DistanceMetric::Euclidean)
  assert_eq(de.rows(), 3)
  assert_eq(de.cols(), 3)
  assert_true(de.is_symmetric(atol=1.0e-12))
  assert_true(@numeric.approx_eq(de.get(0, 0), 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(de.get(0, 1), 5.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(de.get(0, 2), 5.0.sqrt(), atol=1.0e-12))
  assert_true(@numeric.approx_eq(de.get(1, 2), 8.0.sqrt(), atol=1.0e-12))

  let d2 = @spatial.pdist(pts, metric=@spatial.DistanceMetric::SqEuclidean)
  assert_true(@numeric.approx_eq(d2.get(0, 1), 25.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(d2.get(1, 2), 8.0, atol=1.0e-12))

  let dm = @spatial.pdist(pts, metric=@spatial.DistanceMetric::Manhattan)
  assert_true(@numeric.approx_eq(dm.get(0, 1), 7.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(dm.get(1, 2), 4.0, atol=1.0e-12))

  let dc = @spatial.pdist(pts, metric=@spatial.DistanceMetric::Chebyshev)
  assert_true(@numeric.approx_eq(dc.get(0, 1), 4.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(dc.get(1, 2), 2.0, atol=1.0e-12))

  let xb = @matrix.Matrix::from_rows([
    [3.0, 0.0],
    [0.0, 4.0],
  ])
  let cross = @spatial.cdist(pts, xb, metric=@spatial.DistanceMetric::Euclidean)
  assert_eq(cross.rows(), 3)
  assert_eq(cross.cols(), 2)
  assert_true(@numeric.approx_eq(cross.get(0, 0), 3.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(cross.get(1, 0), 4.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(cross.get(1, 1), 3.0, atol=1.0e-12))
}

///|
test "spatial::pdist and cdist Cosine and Mahalanobis" {
  let pts = @matrix.Matrix::from_rows([
    [1.0, 0.0],
    [0.0, 2.0],
    [-3.0, 0.0],
    [1.0, 1.0],
  ])
  let dcos = @spatial.pdist(pts, metric=@spatial.DistanceMetric::Cosine)
  assert_true(@numeric.approx_eq(dcos.get(0, 0), 0.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(dcos.get(0, 1), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(dcos.get(0, 2), 2.0, atol=1.0e-12))
  assert_true(
    @numeric.approx_eq(dcos.get(0, 3), 1.0 - 1.0 / 2.0.sqrt(), atol=1.0e-12),
  )

  // Mahalanobis with diagonal precision matrix diag(4, 9) => scales dx by 2, dy by 3
  let vi = @matrix.Matrix::from_rows([
    [4.0, 0.0],
    [0.0, 9.0],
  ])
  let xa = @matrix.Matrix::from_rows([
    [0.0, 0.0],
    [1.0, 1.0],
  ])
  let xb = @matrix.Matrix::from_rows([
    [1.5, 0.0],
    [0.0, 1.0],
  ])
  let pm = @spatial.pdist(xa, metric=@spatial.DistanceMetric::Mahalanobis(vi))
  assert_true(@numeric.approx_eq(pm.get(0, 1), 13.0.sqrt(), atol=1.0e-12))
  let cm = @spatial.cdist(xa, xb, metric=@spatial.DistanceMetric::Mahalanobis(vi))
  // (0,0) to (1.5,0) -> sqrt(4 * 2.25) = 3.0
  assert_true(@numeric.approx_eq(cm.get(0, 0), 3.0, atol=1.0e-12))
  // (0,0) to (0,1) -> sqrt(9 * 1) = 3.0
  assert_true(@numeric.approx_eq(cm.get(0, 1), 3.0, atol=1.0e-12))
  // (1,1) to (1.5,0) -> sqrt(4*0.25 + 9*1) = sqrt(10)
  assert_true(@numeric.approx_eq(cm.get(1, 0), 10.0.sqrt(), atol=1.0e-12))
}

///|
test "spatial::pdist large offset stability" {
  // Points clustered around 1e7: centering prevents catastrophic cancellation
  let pts = @matrix.Matrix::from_rows([
    [1.0e7, 1.0e7],
    [1.0e7 + 3.0, 1.0e7 + 4.0],
  ])
  let d = @spatial.pdist(pts)
  assert_true(@numeric.approx_eq(d.get(0, 1), 5.0, atol=1.0e-9))
}

///|
test "spatial::kernel_matrix all kernels" {
  let xa = @matrix.Matrix::from_rows([
    [0.0, 0.0],
    [1.0, 0.0],
  ])
  let xb = @matrix.Matrix::from_rows([
    [0.0, 0.0],
    [0.0, 2.0],
  ])
  let krbf = @spatial.kernel_matrix(xa, xb, @spatial.KernelKind::Rbf(2.0))
  assert_true(@numeric.approx_eq(krbf.get(0, 0), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(krbf.get(0, 1), @math.exp(-0.5), atol=1.0e-12))
  assert_true(@numeric.approx_eq(krbf.get(1, 1), @math.exp(-5.0 / 8.0), atol=1.0e-12))

  let km32 = @spatial.kernel_matrix(xa, xb, @spatial.KernelKind::Matern32(1.0))
  let s32 = 3.0.sqrt() * 2.0
  assert_true(@numeric.approx_eq(km32.get(0, 0), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(km32.get(0, 1), (1.0 + s32) * @math.exp(-s32), atol=1.0e-12))

  let km52 = @spatial.kernel_matrix(xa, xb, @spatial.KernelKind::Matern52(1.0))
  let s52 = 5.0.sqrt() * 2.0
  assert_true(
    @numeric.approx_eq(
      km52.get(0, 1),
      (1.0 + s52 + s52 * s52 / 3.0) * @math.exp(-s52),
      atol=1.0e-12,
    ),
  )

  let klin = @spatial.kernel_matrix(xa, xb, @spatial.KernelKind::Linear)
  assert_true(@numeric.approx_eq(klin.get(1, 0), 0.0, atol=1.0e-12))
  let kpoly = @spatial.kernel_matrix(
    xa,
    xa,
    @spatial.KernelKind::Polynomial(2, 1.0),
  )
  assert_true(@numeric.approx_eq(kpoly.get(0, 0), 1.0, atol=1.0e-12))
  assert_true(@numeric.approx_eq(kpoly.get(1, 1), 4.0, atol=1.0e-12))

  let klap = @spatial.kernel_matrix(xa, xb, @spatial.KernelKind::Laplacian(2.0))
  assert_true(@numeric.approx_eq(klap.get(0, 1), @math.exp(-1.0), atol=1.0e-12))
  assert_true(@numeric.approx_eq(klap.get(1, 1), @math.exp(-1.5), atol=1.0e-12))
}

///|
test "pdist and cdist avoid catastrophic cancellation for close points far from origin" {
  let pts = @matrix.Matrix::from_rows([
    [1.0e4, 1.0e4, 1.0e4],
    [1.0e4 + 1.0e-5, 1.0e4, 1.0e4],
    [-1.0e4, -1.0e4, -1.0e4],
  ])
  let expected = (1.0e4 + 1.0e-5) - 1.0e4
  let pd = @spatial.pdist(pts)
  assert_true(@numeric.approx_eq(pd.get(0, 1), expected, rtol=1.0e-12, atol=1.0e-15))
  let cd = @spatial.cdist(pts, pts)
  assert_true(@numeric.approx_eq(cd.get(0, 1), expected, rtol=1.0e-12, atol=1.0e-15))

  // NaN length_scale rejected
  let nan = 0.0 / 0.0
  let rejected = try {
    ignore(@spatial.kernel_matrix(pts, pts, @spatial.KernelKind::Rbf(nan)))
    false
  } catch {
    _ => true
  }
  assert_true(rejected)
}

///|
test "kernel_matrix self-path propagates NaN diagonal for non-finite rows" {
  let x = @matrix.Matrix::from_rows([[0.0, 0.0], [0.0 / 0.0, 1.0], [1.0, 0.0]])
  let k_rbf = @spatial.kernel_matrix(x, x, @spatial.KernelKind::Rbf(1.0))
  assert_true((k_rbf.get(0, 0) - 1.0).abs() < 1.0e-12)
  assert_true(k_rbf.get(1, 1) != k_rbf.get(1, 1))
  assert_true((k_rbf.get(2, 2) - 1.0).abs() < 1.0e-12)
}
