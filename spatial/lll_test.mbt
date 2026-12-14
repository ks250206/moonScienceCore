///|
test "periodic kdtree LLL reduction on highly skewed lattice" {
  // Highly skewed unimodular lattice equivalent to the unit cube Z^3
  let h = @matrix.Mat3::new(
    1.0, 10.0, 100.0,
    0.0, 1.0, 10.0,
    0.0, 0.0, 1.0,
  )
  let pts : Array[Array[Double]] = [
    [0.05, 0.05, 0.05],
    [0.95, 0.95, 0.95],
    [0.5, 0.5, 0.5],
  ]
  let tree = @spatial.KdTree::new(pts, boxsize=@spatial.BoxSize::Lattice(h))
  let nn = tree.knn([0.02, 0.02, 0.02], 2)
  assert_eq(nn.length(), 2)
  assert_eq(nn[0].index, 0)
  assert_eq(nn[1].index, 1)
  // Distance from (0.02,0.02,0.02) to (0.95,0.95,0.95) across unit-cube periodic image is sqrt(3 * 0.07^2)
  let expected_d1 = (3.0 * 0.07 * 0.07).sqrt()
  assert_true((nn[1].distance - expected_d1).abs() < 1.0e-12)
}
