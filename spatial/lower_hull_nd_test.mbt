///|
/// Deterministic LCG pseudo-random generator returning values in `[0.0, 1.0)`.
fn lcg_next(state : Ref[UInt64]) -> Double {
  state.val = state.val * 6364136223846793005UL + 1442695040888963407UL
  let bits = (state.val >> 11).to_double()
  bits / 9007199254740992.0
}

///|
/// Verifies full KKT primal-dual optimality of a `LowerConvexHullND`:
/// 1. Primal feasibility & barycentric reconstruction for every input point
/// 2. Hull vertices lie on the hull (`|signed_distance| <= 1e-9`)
/// 3. Dual supporting hyperplane check: for every simplex facet, its dual hyperplane
///    `x . dmu` lies below (or on) EVERY input point `i` (`heights[i] - x_i . dmu >= -1e-8`)
/// 4. Complementary slackness on all facet vertices (`|heights[v] - x_v . dmu| <= 1e-9`).
fn verify_kkt_optimality(
  hull : @spatial.LowerConvexHullND,
  coords : Array[FixedArray[Double]],
  heights : Array[Double],
) -> Unit raise {
  let dim = hull.dim()
  let m = coords.length()
  let simplices = hull.simplices()
  assert_true(simplices.length() > 0)

  // 1. Primal check for all input points
  let is_vert = FixedArray::make(m, false)
  for v in hull.vertex_indices() {
    is_vert[v] = true
  }
  for i = 0; i < m; i = i + 1 {
    let res = hull.evaluate(coords[i], heights[i])
    assert_eq(res.simplex_vertices.length(), dim)
    assert_eq(res.barycentric_weights.length(), dim)
    // Weights sum to 1 and reconstruct coords[i]
    let mut w_sum = 0.0
    for j = 0; j < dim; j = j + 1 {
      let wj = res.barycentric_weights[j]
      assert_true(wj >= -1.0e-12)
      w_sum += wj
    }
    assert_true((w_sum - 1.0).abs() < 1.0e-9)
    for d = 0; d < dim; d = d + 1 {
      let mut rec = 0.0
      for j = 0; j < dim; j = j + 1 {
        rec += res.barycentric_weights[j] * coords[res.simplex_vertices[j]][d]
      }
      assert_true((rec - coords[i][d]).abs() < 1.0e-7)
    }
    // Lower hull property: every point has height >= hull_height
    assert_true(res.signed_distance >= -1.0e-8)
    if is_vert[i] {
      assert_true(res.signed_distance.abs() < 1.0e-8)
    }
  }

  // 2. Dual supporting hyperplane & complementary slackness for every simplex facet
  let a_buf = FixedArray::make(dim * dim, 0.0)
  let b_buf = FixedArray::make(dim, 0.0)
  let dmu = FixedArray::make(dim, 0.0)
  for s in simplices {
    assert_eq(s.length(), dim)
    for r = 0; r < dim; r = r + 1 {
      let v = s[r]
      for c = 0; c < dim; c = c + 1 {
        a_buf[r * dim + c] = coords[v][c]
      }
      b_buf[r] = heights[v]
    }
    assert_true(
      @linalg.solve_flat_into(a_buf, b_buf, dim, dmu, piv_tol=1.0e-13),
    )
    // Complementary slackness on facet vertices
    for r = 0; r < dim; r = r + 1 {
      let v = s[r]
      let mut plane_h = 0.0
      for c = 0; c < dim; c = c + 1 {
        plane_h += coords[v][c] * dmu[c]
      }
      assert_true((heights[v] - plane_h).abs() < 1.0e-8)
    }
    // Dual feasibility against ALL input points
    for i = 0; i < m; i = i + 1 {
      let mut plane_h = 0.0
      for c = 0; c < dim; c = c + 1 {
        plane_h += coords[i][c] * dmu[c]
      }
      assert_true(heights[i] - plane_h >= -1.0e-7)
    }
  }
}

///|
test "spatial::lower_convex_hull_nd 1D trivial and duplicate handling" {
  let coords : Array[FixedArray[Double]] = [[1.0], [1.0], [1.0]]
  let heights = [-1.0, -3.5, -2.0]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0])
  assert_eq(hull.dim(), 1)
  // Duplicate coordinates keep lowest-height index 1
  assert_eq(hull.vertex_indices(), [1])
  assert_eq(hull.simplices(), [[1]])
  let r = hull.evaluate([1.0], -2.0)
  assert_true((r.hull_height - -3.5).abs() < 1.0e-12)
  assert_true((r.signed_distance - 1.5).abs() < 1.0e-12)
  assert_eq(r.simplex_vertices, [1])
  assert_eq(r.barycentric_weights, [1.0])
}

///|
test "spatial::lower_convex_hull_nd 2D binary lower hull with duplicates, non-zero anchors, and below-hull queries" {
  // Anchors at indices 0 ([1, 0], h = -2.0) and 1 ([0, 1], h = -4.0).
  // Linear anchor plane: h_lin(x) = -2*x0 - 4*x1.
  // Point 2 at [0.5, 0.5]: h_lin = -3.0, actual = -3.8 (stable, -0.8 below anchor line).
  // Point 3 at [0.5, 0.5]: duplicate coord, higher height -3.5 (must be dropped in favor of idx 2).
  // Point 4 at [0.25, 0.75]: h_lin = -3.5, hull line between idx 2 (-3.8) and idx 1 (-4.0) is -3.9,
  //                          actual = -3.7 (above hull by +0.2).
  // Point 5 at [0.75, 0.25]: hull line between idx 0 (-2.0) and idx 2 (-3.8) is -2.9,
  //                          actual = -3.1 (stable, -0.2 below segment 0-2).
  let coords : Array[FixedArray[Double]] = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.5, 0.5],
    [0.5, 0.5],
    [0.25, 0.75],
    [0.75, 0.25],
  ]
  let heights = [-2.0, -4.0, -3.8, -3.5, -3.7, -3.1]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1])
  assert_eq(hull.dim(), 2)
  assert_eq(hull.vertex_indices(), [0, 1, 2, 5])
  assert_eq(hull.simplices().length(), 3)
  verify_kkt_optimality(hull, coords, heights)

  // Unstable point 4 should have signed_distance = +0.2
  let r4 = hull.evaluate([0.25, 0.75], -3.7)
  assert_true((r4.hull_height - -3.9).abs() < 1.0e-12)
  assert_true((r4.signed_distance - 0.2).abs() < 1.0e-12)

  // Candidate strictly below the hull gives exact negative signed_distance
  let r_below = hull.evaluate([0.25, 0.75], -4.25)
  assert_true((r_below.hull_height - -3.9).abs() < 1.0e-12)
  assert_true((r_below.signed_distance - -0.35).abs() < 1.0e-12)
}

///|
test "spatial::lower_convex_hull_nd 3D ternary lower hull" {
  let coords : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0], // 0: anchor A
    [0.0, 1.0, 0.0], // 1: anchor B
    [0.0, 0.0, 1.0], // 2: anchor C
    [0.5, 0.5, 0.0], // 3: AB binary (-0.4)
    [0.0, 0.5, 0.5], // 4: BC binary (-0.3)
    [0.5, 0.0, 0.5], // 5: AC binary (-0.2)
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], // 6: ternary center (-0.6, deepest)
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], // 7: duplicate ternary center (-0.5, ignored)
    [0.25, 0.25, 0.5], // 8: above hull (-0.1)
  ]
  let heights = [0.0, 0.0, 0.0, -0.4, -0.3, -0.2, -0.6, -0.5, -0.1]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2])
  assert_eq(hull.dim(), 3)
  assert_eq(hull.vertex_indices(), [0, 1, 2, 3, 4, 5, 6])
  assert_eq(hull.simplices().length(), 6)
  verify_kkt_optimality(hull, coords, heights)

  // Verify center vertex height and below-hull negative signed distance
  let r_center = hull.evaluate([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -0.85)
  assert_true((r_center.hull_height - -0.6).abs() < 1.0e-12)
  assert_true((r_center.signed_distance - -0.25).abs() < 1.0e-12)
}

///|
test "spatial::lower_convex_hull_nd 4D random hull with KKT optimality and non-zero anchor shift invariance" {
  let rng = Ref(0x123456789ABCDEF0UL)
  let dim = 4
  let coords : Array[FixedArray[Double]] = []
  let heights : Array[Double] = []
  // 4 anchors with 0 height
  for k = 0; k < dim; k = k + 1 {
    let x = FixedArray::make(dim, 0.0)
    x[k] = 1.0
    coords.push(x)
    heights.push(0.0)
  }
  // 60 random interior / face points with convex-paraboloid + noise heights
  for _i = 0; _i < 60; _i = _i + 1 {
    let x = FixedArray::make(dim, 0.0)
    let mut s = 0.0
    for d = 0; d < dim; d = d + 1 {
      let v = lcg_next(rng)
      x[d] = v
      s += v
    }
    let mut sum_sq = 0.0
    for d = 0; d < dim; d = d + 1 {
      x[d] = x[d] / s
      sum_sq += x[d] * x[d]
    }
    let h = -(1.0 - sum_sq) * (0.4 + 0.6 * lcg_next(rng))
    coords.push(x)
    heights.push(h)
  }
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2, 3])
  assert_eq(hull.dim(), 4)
  verify_kkt_optimality(hull, coords, heights)

  // Shift all heights by a linear functional c . x and verify exact topological invariance
  let linear_shift : FixedArray[Double] = [-3.2, -5.7, -1.4, -8.9]
  let shifted_heights = Array::makei(heights.length(), fn(i) {
    let mut sh = heights[i]
    for d = 0; d < dim; d = d + 1 {
      sh += coords[i][d] * linear_shift[d]
    }
    sh
  })
  let hull_shifted = @spatial.lower_convex_hull_nd(coords, shifted_heights, [
    0, 1, 2, 3,
  ])
  assert_eq(hull_shifted.vertex_indices(), hull.vertex_indices())
  assert_eq(hull_shifted.simplices(), hull.simplices())
  verify_kkt_optimality(hull_shifted, coords, shifted_heights)

  // Check below-hull negative signed_distance on interior barycenter
  let bary : FixedArray[Double] = [0.25, 0.25, 0.25, 0.25]
  let r_on = hull.evaluate(bary, 0.0)
  let r_below = hull.evaluate(bary, r_on.hull_height - 0.123)
  assert_true((r_below.signed_distance - -0.123).abs() < 1.0e-12)
}

///|
test "spatial::lower_convex_hull_nd 5D random hull with KKT optimality and dilute 2e-4 corner simplex coverage" {
  let rng = Ref(0xFEDCBA9876543210UL)
  let dim = 5
  let coords : Array[FixedArray[Double]] = []
  let heights : Array[Double] = []
  // 5 anchors
  for k = 0; k < dim; k = k + 1 {
    let x = FixedArray::make(dim, 0.0)
    x[k] = 1.0
    coords.push(x)
    heights.push(0.0)
  }
  // Add dilute 2e-4 corner points near anchor 0 (testing per-pivot 1e-13 vs naive det threshold)
  for k = 1; k < dim; k = k + 1 {
    let x = FixedArray::make(dim, 0.0)
    x[0] = 1.0 - 2.0e-4
    x[k] = 2.0e-4
    coords.push(x)
    heights.push(-5.0e-4)
  }
  // Add a dilute 5D interior corner point near anchor 0
  let x_dilute_int : FixedArray[Double] = [
    1.0 - 8.0e-4,
    2.0e-4,
    2.0e-4,
    2.0e-4,
    2.0e-4,
  ]
  coords.push(x_dilute_int)
  heights.push(-2.5e-3)

  // Add 50 random 5D interior points
  for _i = 0; _i < 50; _i = _i + 1 {
    let x = FixedArray::make(dim, 0.0)
    let mut s = 0.0
    for d = 0; d < dim; d = d + 1 {
      let v = lcg_next(rng)
      x[d] = v
      s += v
    }
    let mut sum_sq = 0.0
    for d = 0; d < dim; d = d + 1 {
      x[d] = x[d] / s
      sum_sq += x[d] * x[d]
    }
    let h = -(1.0 - sum_sq) * (0.3 + 0.5 * lcg_next(rng))
    coords.push(x)
    heights.push(h)
  }

  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2, 3, 4])
  assert_eq(hull.dim(), 5)
  verify_kkt_optimality(hull, coords, heights)

  // Verify dilute 2e-4 corner simplex coverage: query a point even closer to anchor 0 (1e-4)
  let q_dilute : FixedArray[Double] = [
    1.0 - 4.0e-4,
    1.0e-4,
    1.0e-4,
    1.0e-4,
    1.0e-4,
  ]
  let r_dil = hull.evaluate(q_dilute, -1.0e-2)
  // Must be strictly below hull (negative signed_distance) and accurately enclosed
  assert_true(r_dil.hull_height <= -1.25e-3 + 1.0e-9)
  assert_true(r_dil.signed_distance < -5.0e-3)
  let mut w_sum = 0.0
  for j = 0; j < dim; j = j + 1 {
    w_sum += r_dil.barycentric_weights[j]
  }
  assert_true((w_sum - 1.0).abs() < 1.0e-9)
}

///|
test "spatial::lower_convex_hull_nd 6D RidgeKey fallback (m >= 256) and error handling" {
  // dim = 6 (rlen = 5 > 4) with 260 points triggers pack_mode == 0 (RidgeKey fallback)
  let dim = 6
  let coords : Array[FixedArray[Double]] = []
  let heights : Array[Double] = []
  for k = 0; k < dim; k = k + 1 {
    let x = FixedArray::make(dim, 0.0)
    x[k] = 1.0
    coords.push(x)
    heights.push(0.0)
  }
  // 1 deep center point + 253 points above hull so total m = 260 >= 256
  let center = FixedArray::make(dim, 1.0 / 6.0)
  coords.push(center)
  heights.push(-1.0)
  for i = 0; i < 253; i = i + 1 {
    let x = FixedArray::make(dim, 0.0)
    let a = i % dim
    let b = (i / dim + 1) % dim
    let t = 0.1 + 0.8 * (i % 9).to_double() / 8.0
    x[a] = t
    x[b] = 1.0 - t
    coords.push(x)
    heights.push(0.5)
  }
  let hull6 = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2, 3, 4, 5])
  assert_eq(hull6.dim(), 6)
  assert_eq(hull6.vertex_indices(), [0, 1, 2, 3, 4, 5, 6])
  assert_eq(hull6.simplices().length(), 6)
  let r6 = hull6.evaluate(center, -1.25)
  assert_true((r6.hull_height - -1.0).abs() < 1.0e-12)
  assert_true((r6.signed_distance - -0.25).abs() < 1.0e-12)

  // Error handling checks
  let mut caught = false
  try {
    let _ = @spatial.lower_convex_hull_nd([], [], [0])
  } catch {
    @numeric.InvalidInput(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    // Linearly dependent anchors
    let _ = @spatial.lower_convex_hull_nd(
      [[1.0, 0.0], [2.0, 0.0]],
      [0.0, 0.0],
      [0, 1],
    )
  } catch {
    @numeric.SingularMatrix(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    // Out-of-domain query
    let _ = hull6.evaluate([2.0, -1.0, 0.0, 0.0, 0.0, 0.0], 0.0)
  } catch {
    @numeric.OutOfRange(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  caught = false
  try {
    // Wrong coordinate dimension
    let _ = hull6.evaluate([0.5, 0.5], 0.0)
  } catch {
    @numeric.InvalidDimension(_) => caught = true
    _ => ()
  }
  assert_true(caught)
}

///|
/// Helper: computes `|det(A)|` for a `dim x dim` matrix whose columns are `coords[verts[c]]`.
fn simplex_abs_det(
  verts : Array[Int32],
  coords : Array[FixedArray[Double]],
) -> Double raise {
  let dim = verts.length()
  let rows = Array::makei(dim, fn(r) {
    Array::makei(dim, fn(c) { coords[verts[c]][r] })
  })
  let mat = @matrix.Matrix::from_rows(rows)
  @linalg.det(mat).abs()
}

///|
/// Helper: checks that a hull has no duplicate simplices, no multi-coverage (every facet
/// centroid is strictly enclosed by exactly 1 simplex), and exact tiling volume `sum |det| == expected_vol`.
fn verify_exact_tiling(
  hull : @spatial.LowerConvexHullND,
  coords : Array[FixedArray[Double]],
  expected_vol : Double,
  vol_tol : Double,
) -> Unit raise {
  let dim = hull.dim()
  let simplices = hull.simplices()
  assert_true(simplices.length() > 0)

  // 1. No duplicate simplices
  for i = 0; i < simplices.length(); i = i + 1 {
    for j = i + 1; j < simplices.length(); j = j + 1 {
      assert_true(simplices[i] != simplices[j])
    }
  }

  // 2. Sum of simplex |det| equals anchor |det|
  let mut vol_sum = 0.0
  for s in simplices {
    let d = simplex_abs_det(s, coords)
    assert_true(d > 0.0)
    vol_sum += d
  }
  assert_true((vol_sum - expected_vol).abs() <= vol_tol)

  // 3. No overlapping simplices / multi-coverage: each facet's centroid must be strictly
  // inside exactly 1 simplex (itself).
  let a_buf = FixedArray::make(dim * dim, 0.0)
  let b_buf = FixedArray::make(dim, 0.0)
  let w_buf = FixedArray::make(dim, 0.0)
  for fi = 0; fi < simplices.length(); fi = fi + 1 {
    let s = simplices[fi]
    let centroid = FixedArray::make(dim, 0.0)
    let inv_d = 1.0 / dim.to_double()
    for d = 0; d < dim; d = d + 1 {
      let mut acc = 0.0
      for k = 0; k < dim; k = k + 1 {
        acc += coords[s[k]][d]
      }
      centroid[d] = acc * inv_d
    }
    let mut strict_covers = 0
    for fj = 0; fj < simplices.length(); fj = fj + 1 {
      let sj = simplices[fj]
      for r = 0; r < dim; r = r + 1 {
        for c = 0; c < dim; c = c + 1 {
          a_buf[r * dim + c] = coords[sj[c]][r]
        }
        b_buf[r] = centroid[r]
      }
      if @linalg.solve_flat_into(a_buf, b_buf, dim, w_buf, piv_tol=1.0e-14) {
        let mut all_pos = true
        let mut w_sum = 0.0
        for k = 0; k < dim; k = k + 1 {
          if w_buf[k] <= 1.0e-9 {
            all_pos = false
            break
          }
          w_sum += w_buf[k]
        }
        if all_pos && (w_sum - 1.0).abs() <= 1.0e-8 {
          strict_covers += 1
        }
      }
    }
    assert_eq(strict_covers, 1)
  }
}

///|
test "spatial::lower_convex_hull_nd P1-1 regression: reject out-of-anchor and project boundary-tolerance points" {
  // Out-of-anchor counterexample: p3 has w2 = -1e-10 < -1e-12 and must be ignored.
  let coords : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.5 + 5.0e-11, 0.5 + 5.0e-11, -1.0e-10],
    [0.3, 0.3, 0.4],
    [0.2, 0.6, 0.2],
  ]
  let heights = [0.0, 0.0, 0.0, -0.5, -0.2, -0.25]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2])
  // p3 (idx 3) lies outside the anchor simplex (w2 = -1e-10 < -1e-12) so it is excluded.
  assert_true(!hull.vertex_indices().contains(3))
  verify_exact_tiling(hull, coords, 1.0, 1.0e-12)

  // Verify KKT optimality over all in-domain points (indices 0, 1, 2, 4, 5)
  let in_coords : Array[FixedArray[Double]] = [
    coords[0],
    coords[1],
    coords[2],
    coords[4],
    coords[5],
  ]
  let in_heights = [heights[0], heights[1], heights[2], heights[4], heights[5]]
  for i = 0; i < in_coords.length(); i = i + 1 {
    let r = hull.evaluate(in_coords[i], in_heights[i])
    assert_true(r.signed_distance >= -1.0e-9)
  }

  // Boundary-tolerance point: w2 = -5e-13 in [-1e-12, 0) must be projected onto [0.5, 0.5, 0.0]
  // cleanly with zero sliver facets and exact tiling volume 1.0.
  let coords_bnd : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.5 + 2.5e-13, 0.5 + 2.5e-13, -5.0e-13],
    [0.3, 0.3, 0.4],
    [0.2, 0.6, 0.2],
  ]
  let hull_bnd = @spatial.lower_convex_hull_nd(coords_bnd, heights, [0, 1, 2])
  assert_true(hull_bnd.vertex_indices().contains(3))
  // Projected coordinates for p3 are [0.5, 0.5, 0.0], so volume check against projected coords
  // (and within 1e-12 against original coords_bnd) holds cleanly.
  verify_exact_tiling(hull_bnd, coords_bnd, 1.0, 1.0e-11)
  let r_mid = hull_bnd.evaluate([0.5, 0.5, 0.0], -0.5)
  assert_true((r_mid.hull_height - -0.5).abs() < 1.0e-11)
  assert_true(r_mid.signed_distance.abs() < 1.0e-11)
}

///|
test "spatial::lower_convex_hull_nd P1-2 regression: J/mol 1e5-scale ternary (nn=11) and quaternary (nn=7) lattices" {
  // 1. Ternary lattice nn=11 with piecewise-linear J/mol-scale heights
  let nn3 = 11
  let coords3 : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
  ]
  let heights3 : Array[Double] = [0.0, 0.0, 0.0]
  let inv_n3 = 1.0 / nn3.to_double()
  for i = 0; i <= nn3; i = i + 1 {
    for j = 0; j <= nn3 - i; j = j + 1 {
      let k = nn3 - i - j
      if (i == nn3 && j == 0 && k == 0) ||
        (i == 0 && j == nn3 && k == 0) ||
        (i == 0 && j == 0 && k == nn3) {
        continue
      }
      let x0 = i.to_double() * inv_n3
      let x1 = j.to_double() * inv_n3
      let x2 = k.to_double() * inv_n3
      let m01 = if x0 < x1 { x0 } else { x1 }
      let m12 = if x1 < x2 { x1 } else { x2 }
      let h = (-m01 * 0.731 - 0.37 * m12) * 1.0e5
      coords3.push([x0, x1, x2])
      heights3.push(h)
    }
  }
  let hull3 = @spatial.lower_convex_hull_nd(coords3, heights3, [0, 1, 2])
  verify_exact_tiling(hull3, coords3, 1.0, 1.0e-12)

  // Precompute brute-force facet dual hyperplanes and verify primal/dual agreement
  let simps3 = hull3.simplices()
  let dmus3 : Array[FixedArray[Double]] = []
  let a3 = FixedArray::make(9, 0.0)
  let b3 = FixedArray::make(3, 0.0)
  for s in simps3 {
    let dmu = FixedArray::make(3, 0.0)
    for r = 0; r < 3; r = r + 1 {
      for c = 0; c < 3; c = c + 1 {
        a3[r * 3 + c] = coords3[s[r]][c]
      }
      b3[r] = heights3[s[r]]
    }
    assert_true(@linalg.solve_flat_into(a3, b3, 3, dmu, piv_tol=1.0e-13))
    dmus3.push(dmu)
  }
  for idx = 0; idx < coords3.length(); idx = idx + 1 {
    let x = coords3[idx]
    let h = heights3[idx]
    let res = hull3.evaluate(x, h)
    // Lower hull property: every lattice point lies on or above the hull
    assert_true(res.signed_distance >= -1.0e-4)
    // Brute-force max over all supporting facet planes must match evaluate()
    let mut bf_max = -1.0e300
    for dmu in dmus3 {
      let ph = x[0] * dmu[0] + x[1] * dmu[1] + x[2] * dmu[2]
      assert_true(h - ph >= -1.0e-4)
      if ph > bf_max {
        bf_max = ph
      }
    }
    assert_true((res.hull_height - bf_max).abs() < 1.0e-4)
  }

  // 2. Quaternary lattice nn=7 at 1e5 J/mol scale
  let nn4 = 7
  let coords4 : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ]
  let heights4 : Array[Double] = [0.0, 0.0, 0.0, 0.0]
  let inv_n4 = 1.0 / nn4.to_double()
  for i = 0; i <= nn4; i = i + 1 {
    for j = 0; j <= nn4 - i; j = j + 1 {
      for k = 0; k <= nn4 - i - j; k = k + 1 {
        let l = nn4 - i - j - k
        if (i == nn4 && j == 0 && k == 0 && l == 0) ||
          (i == 0 && j == nn4 && k == 0 && l == 0) ||
          (i == 0 && j == 0 && k == nn4 && l == 0) ||
          (i == 0 && j == 0 && k == 0 && l == nn4) {
          continue
        }
        let x0 = i.to_double() * inv_n4
        let x1 = j.to_double() * inv_n4
        let x2 = k.to_double() * inv_n4
        let x3 = l.to_double() * inv_n4
        let m01 = if x0 < x1 { x0 } else { x1 }
        let m12 = if x1 < x2 { x1 } else { x2 }
        let m23 = if x2 < x3 { x2 } else { x3 }
        let h = (-m01 * 0.731 - 0.37 * m12 - 0.29 * m23) * 1.0e5
        coords4.push([x0, x1, x2, x3])
        heights4.push(h)
      }
    }
  }
  let hull4 = @spatial.lower_convex_hull_nd(coords4, heights4, [0, 1, 2, 3])
  verify_exact_tiling(hull4, coords4, 1.0, 1.0e-12)

  let simps4 = hull4.simplices()
  let dmus4 : Array[FixedArray[Double]] = []
  let a4 = FixedArray::make(16, 0.0)
  let b4 = FixedArray::make(4, 0.0)
  for s in simps4 {
    let dmu = FixedArray::make(4, 0.0)
    for r = 0; r < 4; r = r + 1 {
      for c = 0; c < 4; c = c + 1 {
        a4[r * 4 + c] = coords4[s[r]][c]
      }
      b4[r] = heights4[s[r]]
    }
    assert_true(@linalg.solve_flat_into(a4, b4, 4, dmu, piv_tol=1.0e-13))
    dmus4.push(dmu)
  }
  for idx = 0; idx < coords4.length(); idx = idx + 1 {
    let x = coords4[idx]
    let h = heights4[idx]
    let res = hull4.evaluate(x, h)
    assert_true(res.signed_distance >= -1.0e-4)
    let mut bf_max = -1.0e300
    for dmu in dmus4 {
      let ph = x[0] * dmu[0] + x[1] * dmu[1] + x[2] * dmu[2] + x[3] * dmu[3]
      assert_true(h - ph >= -1.0e-4)
      if ph > bf_max {
        bf_max = ph
      }
    }
    assert_true((res.hull_height - bf_max).abs() < 1.0e-4)
  }
}

///|
test "spatial::lower_convex_hull_nd P1-3 regression: evaluate does not truncate valid positive weights < tol" {
  let coords : Array[FixedArray[Double]] = [[1.0, 0.0], [0.0, 1.0]]
  let heights = [0.0, 1.0]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1])

  // Case 1: tol = 0.5, weight 0.3 < tol must NOT be clamped to 0.0
  let r1 = hull.evaluate([0.7, 0.3], 0.5, tol=0.5)
  assert_true((r1.hull_height - 0.3).abs() < 1.0e-12)
  assert_true((r1.signed_distance - 0.2).abs() < 1.0e-12)
  assert_eq(r1.simplex_vertices, [0, 1])
  assert_true((r1.barycentric_weights[0] - 0.7).abs() < 1.0e-12)
  assert_true((r1.barycentric_weights[1] - 0.3).abs() < 1.0e-12)

  // Case 2: tol = 1e-3, weight 5e-4 < tol must NOT be clamped to 0.0
  let r2 = hull.evaluate([0.9995, 0.0005], 0.1, tol=1.0e-3)
  assert_true((r2.hull_height - 5.0e-4).abs() < 1.0e-12)
  assert_true((r2.signed_distance - (0.1 - 5.0e-4)).abs() < 1.0e-12)
  assert_true((r2.barycentric_weights[0] - 0.9995).abs() < 1.0e-12)
  assert_true((r2.barycentric_weights[1] - 0.0005).abs() < 1.0e-12)
}

///|
test "spatial::lower_convex_hull_nd P3 polish: defensive copies and clean OutOfRange message" {
  let coords : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
  ]
  let heights = [0.0, 0.0, 0.0, -0.6]
  let hull = @spatial.lower_convex_hull_nd(coords, heights, [0, 1, 2])

  // Mutate returned copies from simplices() and vertex_indices()
  let s_copy = hull.simplices()
  s_copy[0][0] = 999
  s_copy.push([99, 99, 99])
  let v_copy = hull.vertex_indices()
  v_copy[0] = 999
  v_copy.push(999)

  // Internal state must remain completely intact
  assert_eq(hull.simplices().length(), 3)
  assert_eq(hull.vertex_indices(), [0, 1, 2, 3])
  for s in hull.simplices() {
    assert_true(!s.contains(999))
  }
  let r = hull.evaluate([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -0.6)
  assert_true((r.hull_height - -0.6).abs() < 1.0e-12)

  // Query outside the affine hull must produce a clean OutOfRange message without -1e300
  let mut msg = ""
  try {
    let _ = hull.evaluate([2.0, 2.0, 2.0], 0.0)
  } catch {
    @numeric.OutOfRange(s) => msg = s
    _ => ()
  }
  assert_true(msg.length() > 0)
  assert_true(!msg.contains("300"))
}

///|
test "lower_convex_hull_nd excludes above-anchor outliers from visibility scale" {
  // 2D case: huge positive outlier (1e12) must not suppress genuine -1.0 vertex
  let coords2 : Array[FixedArray[Double]] = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.75, 0.25],
    [0.25, 0.75],
  ]
  let heights2 = [0.0, 0.0, -1.0, 1.0e12]
  let hull2 = @spatial.lower_convex_hull_nd(coords2, heights2, [0, 1])
  let ev2 = hull2.evaluate([0.75, 0.25], -1.0)
  assert_true((ev2.hull_height - -1.0).abs() < 1.0e-12)

  // 3D case: huge positive outlier (1e12) must not suppress genuine -1.0 interior vertex
  let coords3 : Array[FixedArray[Double]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.4, 0.3, 0.3],
    [0.2, 0.2, 0.6],
  ]
  let heights3 = [0.0, 0.0, 0.0, -1.0, 1.0e12]
  let hull3 = @spatial.lower_convex_hull_nd(coords3, heights3, [0, 1, 2])
  let ev3 = hull3.evaluate([0.4, 0.3, 0.3], -1.0)
  assert_true((ev3.hull_height - -1.0).abs() < 1.0e-12)
}
