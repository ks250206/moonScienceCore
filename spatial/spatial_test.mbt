///|
test "Periodic KD-Tree knn and radius_search (unit cube)" {
  let pts = [
    [0.05, 0.05, 0.05],
    [0.95, 0.05, 0.05],
    [0.5, 0.5, 0.5],
  ]
  let tree = @spatial.KdTree::new(pts, boxsize=@spatial.BoxSize::Uniform(1.0))
  let nn = tree.knn([0.05, 0.05, 0.05], 2)
  assert_eq(nn.length(), 2)
  assert_eq(nn[0].index, 0)
  assert_eq(nn[1].index, 1)
  assert_true(@numeric.approx_eq(nn[1].distance, 0.1, atol=1.0e-12))

  let hits = tree.radius_search([0.05, 0.05, 0.05], 0.15)
  assert_eq(hits.length(), 2)
}

///|
test "2D Convex Hull, Delaunay Triangulation, and Voronoi Diagram" {
  // Unit square + interior center point -> 4 hull vertices, 4 Delaunay triangles
  let pts = [
    @vector.Vec2::new(0.0, 0.0),
    @vector.Vec2::new(1.0, 0.0),
    @vector.Vec2::new(1.0, 1.0),
    @vector.Vec2::new(0.0, 1.0),
    @vector.Vec2::new(0.5, 0.5),
  ]
  let hull = @spatial.convex_hull_2d(pts)
  assert_eq(hull.length(), 4)
  let tris = @spatial.delaunay_2d(pts)
  assert_eq(tris.length(), 4)
  let vor = @spatial.voronoi_2d(pts)
  assert_eq(vor.vertices.length(), 4)
  assert_eq(vor.ridges.length(), 4)
}

///|
test "spatial: KdTree::from_flat & radius_search_indices parity with periodic radius_search" {
  let raw : FixedArray[Double] = [
    0.2, 0.2, 0.2,
    9.8, 0.2, 0.2,
    5.0, 5.0, 5.0,
    0.2, 9.7, 0.2,
  ]
  let tree = @spatial.KdTree::from_flat(raw, 3, boxsize=@spatial.BoxSize::Uniform(10.0))
  let idxs = tree.radius_search_indices([0.1, 0.1, 0.1], 1.0)
  let sorted_hits = tree.radius_search([0.1, 0.1, 0.1], 1.0)
  assert_eq(idxs.length(), sorted_hits.length())
  assert_eq(idxs.length(), 3)
  assert_true(idxs.contains(0) && idxs.contains(1) && idxs.contains(3))
}
