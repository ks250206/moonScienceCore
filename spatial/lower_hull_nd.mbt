///|
/// N-dimensional lower convex hull over an anchor `(dim - 1)`-simplex:
/// - `dim == 1`: single-point trivial hull
/// - `dim == 2`: Andrew's monotone chain in O(M log M)
/// - `dim >= 3`: Quickhull-style Beneath-Beyond triangulation with per-facet outside-point
///   conflict lists, `UInt64` bit-packed ridge keys (+ `RidgeKey` fallback), local
///   ridge-adjacency BFS visibility with relative vertical tolerance, per-pivot degeneracy
///   threshold (`1e-13`), 2-pass verification sweep, and exact tiling volume invariant check
/// - Fast `evaluate`: per-facet AABB early rejection + O(dim^2) precomputed flat `inv_A * coord`
///   with early exit and boundary fallback.

///|
/// Result of evaluating a query point `(coord, height)` against a `LowerConvexHullND`.
///
/// - `hull_height`: interpolated lower convex hull height `sum_j w_j * heights[v_j]`
/// - `signed_distance`: `height - hull_height` (`< 0` strictly below the hull, `0` on the hull,
///   `> 0` above the hull)
/// - `simplex_vertices`: input point indices of the enclosing `(dim - 1)`-simplex (length `dim`)
/// - `barycentric_weights`: non-negative barycentric weights summing to `1.0` (length `dim`)
#derive(Eq, Debug)
pub struct HullEvalResult {
  hull_height : Double
  signed_distance : Double
  simplex_vertices : Array[Int32]
  barycentric_weights : Array[Double]
}

///|
/// N-dimensional lower convex hull over an anchor `(dim - 1)`-simplex with precomputed
/// per-facet axis-aligned bounding boxes and flat `dim x dim` matrix inverses for fast
/// barycentric evaluation.
#derive(Eq, Debug)
pub struct LowerConvexHullND {
  dim : Int32
  simplices : Array[Array[Int32]]
  vertex_indices : Array[Int32]
  priv coords : Array[FixedArray[Double]]
  priv heights : Array[Double]
  priv facet_min : FixedArray[Double]
  priv facet_max : FixedArray[Double]
  priv facet_inv_a : FixedArray[Double]
  priv facet_valid : FixedArray[Bool]
}

///|
/// Returns the ambient coordinate dimension `dim` (number of vertices per simplex).
pub fn LowerConvexHullND::dim(self : LowerConvexHullND) -> Int32 {
  self.dim
}

///|
/// Returns defensive copies of the simplices of the lower convex hull as arrays of input point indices.
pub fn LowerConvexHullND::simplices(
  self : LowerConvexHullND,
) -> Array[Array[Int32]] {
  self.simplices.map(fn(s) { s.copy() })
}

///|
/// Returns a defensive copy of the sorted unique input point indices appearing as vertices on the lower hull.
pub fn LowerConvexHullND::vertex_indices(
  self : LowerConvexHullND,
) -> Array[Int32] {
  self.vertex_indices.copy()
}

///|
priv struct LowerHullFacet {
  mut active_pos : Int32
  mut alive : Bool
  verts : FixedArray[Int32]
  dmu : FixedArray[Double]
  outside : Array[Int32]
  mut furthest_pt : Int32
  mut furthest_delta : Double
}

///|
/// Adjacency pair storing up to two active facet IDs sharing a `(dim - 1)`-vertex ridge.
priv struct RidgeAdj {
  mut f0 : Int32
  mut f1 : Int32
}

///|
/// Zero-String-allocation general ridge key for high-dimensional convex hull horizon detection.
priv struct RidgeKey {
  verts : FixedArray[Int32]
}

///|
impl Eq for RidgeKey with fn equal(self, other) {
  let len = self.verts.length()
  if len != other.verts.length() {
    return false
  }
  for i = 0; i < len; i = i + 1 {
    if self.verts[i] != other.verts[i] {
      return false
    }
  }
  true
}

///|
impl Hash for RidgeKey with fn hash_combine(self, hasher) {
  let mut h : UInt64 = 14695981039346656037UL
  for i = 0; i < self.verts.length(); i = i + 1 {
    h = (h ^ self.verts[i].reinterpret_as_uint().to_uint64()) * 1099511628211UL
  }
  hasher.combine_uint64(h)
}

///|
/// Quantized coordinate hash key for O(M) duplicate coordinate deduplication.
priv struct CoordKey {
  coords : FixedArray[Int64]
}

///|
impl Eq for CoordKey with fn equal(self, other) {
  let len = self.coords.length()
  if len != other.coords.length() {
    return false
  }
  for i = 0; i < len; i = i + 1 {
    if self.coords[i] != other.coords[i] {
      return false
    }
  }
  true
}

///|
impl Hash for CoordKey with fn hash_combine(self, hasher) {
  let mut h : UInt64 = 14695981039346656037UL
  for i = 0; i < self.coords.length(); i = i + 1 {
    h = (h ^ self.coords[i].reinterpret_as_uint64()) * 1099511628211UL
  }
  hasher.combine_uint64(h)
}

///|
fn dot_fixed_hull(a : FixedArray[Double], b : FixedArray[Double]) -> Double {
  let mut s = 0.0
  let n = a.length()
  for i = 0; i < n; i = i + 1 {
    s = s + a.unsafe_get(i) * b.unsafe_get(i)
  }
  s
}

///|
fn same_coords_fixed(a : FixedArray[Double], b : FixedArray[Double]) -> Bool {
  let n = a.length()
  for i = 0; i < n; i = i + 1 {
    if (a.unsafe_get(i) - b.unsafe_get(i)).abs() > 1.0e-11 {
      return false
    }
  }
  true
}

///|
/// O(M) quantized hash-bucket deduplication keeping the lowest-height index per unique
/// coordinate (preferring anchor indices on exact height ties). Falls back to exact scan
/// only if a coordinate lies near a 0.5 quantization boundary or has large magnitude,
/// preserving exact equivalence with pairwise `same_coords_fixed` checks at `1e-11`.
/// Returns `(unique_indices, rep_pos_of_input)`.
fn deduplicate_coords(
  coords : Array[FixedArray[Double]],
  heights : Array[Double],
  is_anchor : FixedArray[Bool],
) -> (Array[Int32], FixedArray[Int32]) {
  let m = coords.length()
  let unique_indices : Array[Int32] = []
  let rep_pos = FixedArray::make(m, -1)
  if m == 0 {
    return (unique_indices, rep_pos)
  }
  let dim = coords[0].length()
  let buckets : Map[CoordKey, Array[Int32]] = Map([], capacity=m)
  for i = 0; i < m; i = i + 1 {
    let xv = coords[i]
    let qcoords = FixedArray::make(dim, 0L)
    let mut near_boundary = false
    for d = 0; d < dim; d = d + 1 {
      let scaled = xv.unsafe_get(d) * 1.0e6
      if scaled.abs() > 1.0e15 {
        near_boundary = true
      } else {
        let fl = @math.floor(scaled)
        let frac = scaled - fl
        if (frac - 0.5).abs() < 1.0e-3 || scaled.abs() > 0.99e15 {
          near_boundary = true
        }
        qcoords[d] = @math.floor(scaled + 0.5).to_int64()
      }
    }
    let key : CoordKey = { coords: qcoords, }
    let mut found_pos = -1
    if !near_boundary {
      match buckets.get(key) {
        Some(pos_list) =>
          for pos in pos_list {
            if same_coords_fixed(xv, coords[unique_indices[pos]]) {
              found_pos = pos
              break
            }
          }
        None => ()
      }
    } else {
      for j = 0; j < unique_indices.length(); j = j + 1 {
        if same_coords_fixed(xv, coords[unique_indices[j]]) {
          found_pos = j
          break
        }
      }
    }
    if found_pos < 0 {
      let pos = unique_indices.length()
      unique_indices.push(i)
      rep_pos[i] = pos
      match buckets.get(key) {
        Some(pos_list) => pos_list.push(pos)
        None => buckets.set(key, [pos])
      }
    } else {
      rep_pos[i] = found_pos
      let prev = unique_indices[found_pos]
      if heights[i] < heights[prev] ||
        (heights[i] == heights[prev] && is_anchor[i] && !is_anchor[prev]) {
        unique_indices[found_pos] = i
      }
    }
  }
  (unique_indices, rep_pos)
}

///|
/// Packs sorted facet vertices `verts` skipping index `drop` into a single `UInt64`
/// (valid when `pack_mode == 16` or `pack_mode == 8`).
fn pack_ridge_u64(
  verts : FixedArray[Int32],
  drop : Int32,
  pack_mode : Int32,
) -> UInt64 {
  let n = verts.length()
  let mut packed : UInt64 = 0UL
  let mut shift = 0
  for j = 0; j < n; j = j + 1 {
    if j != drop {
      packed = packed |
        (verts.unsafe_get(j).reinterpret_as_uint().to_uint64() << shift)
      shift += pack_mode
    }
  }
  packed
}

///|
/// Builds a `RidgeKey` from sorted facet vertices `verts` skipping index `drop`.
fn make_ridge_key(verts : FixedArray[Int32], drop : Int32) -> RidgeKey {
  let n = verts.length()
  let arr = FixedArray::make(n - 1, 0)
  let mut dst = 0
  for j = 0; j < n; j = j + 1 {
    if j != drop {
      arr[dst] = verts.unsafe_get(j)
      dst += 1
    }
  }
  { verts: arr, }
}

///|
/// Creates sorted vertex array of length `n` from `verts` (skipping `drop`) with `v` inserted.
fn make_sorted_facet_verts(
  verts : FixedArray[Int32],
  drop : Int32,
  v : Int32,
) -> FixedArray[Int32] {
  let n = verts.length()
  let out = FixedArray::make(n, 0)
  let mut dst = 0
  let mut inserted = false
  for j = 0; j < n; j = j + 1 {
    if j == drop {
      continue
    }
    let cur = verts.unsafe_get(j)
    if !inserted && v < cur {
      out[dst] = v
      dst += 1
      inserted = true
    }
    out[dst] = cur
    dst += 1
  }
  if !inserted {
    out[dst] = v
  }
  out
}

///|
/// Solves the facet hyperplane `coords[verts[r]] . dmu = heights[verts[r]]` on reusable flat
/// scratch buffers using `@linalg.solve_flat_into` with per-pivot degeneracy threshold `1e-13`.
fn build_hull_facet_if_nondegenerate(
  verts : FixedArray[Int32],
  coords : Array[FixedArray[Double]],
  heights : FixedArray[Double],
  a_buf : FixedArray[Double],
  b_buf : FixedArray[Double],
) -> LowerHullFacet? {
  let n = verts.length()
  for r = 0; r < n; r = r + 1 {
    let v_idx = verts.unsafe_get(r)
    let xv = coords[v_idx]
    let row_off = r * n
    for c = 0; c < n; c = c + 1 {
      a_buf.unsafe_set(row_off + c, xv.unsafe_get(c))
    }
    b_buf.unsafe_set(r, heights.unsafe_get(v_idx))
  }
  let dmu = FixedArray::make(n, 0.0)
  if !@linalg.solve_flat_into(a_buf, b_buf, n, dmu, piv_tol=1.0e-13) {
    return None
  }
  Some({
    active_pos: -1,
    alive: false,
    verts,
    dmu,
    outside: [],
    furthest_pt: -1,
    furthest_delta: 0.0,
  })
}

///|
/// Solves barycentric weights `w` such that `sum_c w[c] * coords[verts[c]] = x_p`.
fn solve_barycentric_into(
  verts : FixedArray[Int32],
  x_p : FixedArray[Double],
  coords : Array[FixedArray[Double]],
  a_buf : FixedArray[Double],
  b_buf : FixedArray[Double],
  w_buf : FixedArray[Double],
) -> Bool {
  let n = verts.length()
  for r = 0; r < n; r = r + 1 {
    let row_off = r * n
    for c = 0; c < n; c = c + 1 {
      a_buf.unsafe_set(row_off + c, coords[verts.unsafe_get(c)].unsafe_get(r))
    }
    b_buf.unsafe_set(r, x_p.unsafe_get(r))
  }
  @linalg.solve_flat_into(a_buf, b_buf, n, w_buf, piv_tol=1.0e-14)
}

///|
/// Computes `|det(A)|` in-place on an `n x n` row-major flat matrix `a` via
/// Gaussian elimination with partial pivoting.
fn abs_det_flat(a : FixedArray[Double], n : Int32) -> Double {
  let mut det = 1.0
  for k = 0; k < n; k = k + 1 {
    let mut piv_row = k
    let mut piv_abs = a.unsafe_get(k * n + k).abs()
    for r = k + 1; r < n; r = r + 1 {
      let v = a.unsafe_get(r * n + k).abs()
      if v > piv_abs {
        piv_abs = v
        piv_row = r
      }
    }
    if piv_abs == 0.0 || piv_abs.is_nan() || piv_abs.is_inf() {
      return 0.0
    }
    if piv_row != k {
      let k_off = k * n
      let p_off = piv_row * n
      for c = k; c < n; c = c + 1 {
        let tmp = a.unsafe_get(k_off + c)
        a.unsafe_set(k_off + c, a.unsafe_get(p_off + c))
        a.unsafe_set(p_off + c, tmp)
      }
    }
    let k_off = k * n
    let piv = a.unsafe_get(k_off + k)
    det = det * piv.abs()
    let inv_piv = 1.0 / piv
    for r = k + 1; r < n; r = r + 1 {
      let r_off = r * n
      let factor = a.unsafe_get(r_off + k) * inv_piv
      if factor != 0.0 {
        for c = k + 1; c < n; c = c + 1 {
          a.unsafe_set(
            r_off + c,
            a.unsafe_get(r_off + c) - factor * a.unsafe_get(k_off + c),
          )
        }
      }
    }
  }
  det
}

///|
/// Checks whether `x` lies inside the `(dim - 1)`-simplex spanned by `eff_anchors`
/// (whose inverse column matrix is `inv_anchor`).
/// - Rejects any point with barycentric weight `< -1e-12` or `|sum(w) - 1| > 1e-10`.
/// - For points with slight boundary noise (`min_w in [-1e-12, 0)` or `|sum(w) - 1| > 1e-13`),
///   clamps negative weights to `0.0`, renormalizes, and projects `x` in-place onto
///   `A_anchor * w_clamped` so it lies strictly within the anchor simplex.
fn filter_and_project_in_anchor_simplex(
  x : FixedArray[Double],
  eff_anchors : Array[Int32],
  coords : Array[FixedArray[Double]],
  inv_anchor : FixedArray[Double],
  w_buf : FixedArray[Double],
  dim : Int32,
) -> Bool {
  let mut w_sum = 0.0
  let mut min_w = 1.0e300
  for j = 0; j < dim; j = j + 1 {
    let row_off = j * dim
    let mut wj = 0.0
    for k = 0; k < dim; k = k + 1 {
      wj = wj + inv_anchor.unsafe_get(row_off + k) * x.unsafe_get(k)
    }
    if wj < -1.0e-12 || wj.is_nan() || wj.is_inf() {
      return false
    }
    w_buf.unsafe_set(j, wj)
    w_sum = w_sum + wj
    if wj < min_w {
      min_w = wj
    }
  }
  if (w_sum - 1.0).abs() > 1.0e-10 {
    return false
  }
  if min_w < 0.0 || (w_sum - 1.0).abs() > 1.0e-13 {
    let mut clamped_sum = 0.0
    for j = 0; j < dim; j = j + 1 {
      let wj = w_buf.unsafe_get(j)
      let cj = if wj < 0.0 { 0.0 } else { wj }
      w_buf.unsafe_set(j, cj)
      clamped_sum = clamped_sum + cj
    }
    if clamped_sum <= 0.0 {
      return false
    }
    let inv_sum = 1.0 / clamped_sum
    for j = 0; j < dim; j = j + 1 {
      w_buf.unsafe_set(j, w_buf.unsafe_get(j) * inv_sum)
    }
    for r = 0; r < dim; r = r + 1 {
      let mut xr = 0.0
      for c = 0; c < dim; c = c + 1 {
        xr = xr + coords[eff_anchors[c]].unsafe_get(r) * w_buf.unsafe_get(c)
      }
      x.unsafe_set(r, xr)
    }
  }
  true
}

///|
/// Builds a 2-anchor (1D simplex) lower convex hull using Andrew's monotone chain in O(M log M).
fn build_binary_lower_hull_nd(
  eff_anchors : Array[Int32],
  unique_indices : Array[Int32],
  coords : Array[FixedArray[Double]],
  heights : Array[Double],
  init_dmu : FixedArray[Double],
  inv_anchor : FixedArray[Double],
  tol : Double,
) -> Array[Array[Int32]] {
  let a0 = eff_anchors[0]
  let a1 = eff_anchors[1]
  let w_buf = FixedArray::make(2, 0.0)
  let raw_pts : Array[(Double, Double, Int32)] = [
    (0.0, 0.0, a0),
    (1.0, 0.0, a1),
  ]
  let mut h_scale = 1.0
  for idx in unique_indices {
    if idx == a0 || idx == a1 {
      continue
    }
    let xv = coords[idx]
    if !filter_and_project_in_anchor_simplex(
        xv, eff_anchors, coords, inv_anchor, w_buf, 2,
      ) {
      continue
    }
    let h_rel = heights[idx] - dot_fixed_hull(xv, init_dmu)
    if h_rel < 0.0 && -h_rel > h_scale {
      h_scale = -h_rel
    }
    raw_pts.push((w_buf.unsafe_get(1), h_rel, idx))
  }
  let base_tol = if tol < 1.0e-12 { 1.0e-12 } else { tol }
  let vis_tol = base_tol * h_scale
  let pts : Array[(Double, Double, Int32)] = []
  for p in raw_pts {
    if p.2 == a0 || p.2 == a1 || p.1 <= vis_tol {
      pts.push(p)
    }
  }
  pts.sort_by(fn(a, b) {
    if (a.0 - b.0).abs() > 1.0e-12 {
      a.0.compare(b.0)
    } else if a.1 != b.1 {
      a.1.compare(b.1)
    } else {
      a.2.compare(b.2)
    }
  })
  let dedup_pts : Array[(Double, Double, Int32)] = []
  for p in pts {
    if dedup_pts.is_empty() ||
      (p.0 - dedup_pts[dedup_pts.length() - 1].0).abs() > 1.0e-12 {
      dedup_pts.push(p)
    }
  }
  let hull : Array[(Double, Double, Int32)] = []
  for p in dedup_pts {
    while hull.length() >= 2 {
      let m = hull.length()
      let a = hull[m - 2]
      let b = hull[m - 1]
      let cross = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
      if cross <= vis_tol {
        let _ = hull.pop()
      } else {
        break
      }
    }
    hull.push(p)
  }
  let simplices : Array[Array[Int32]] = []
  for i = 0; i + 1 < hull.length(); i = i + 1 {
    let v0 = hull[i].2
    let v1 = hull[i + 1].2
    if v0 < v1 {
      simplices.push([v0, v1])
    } else {
      simplices.push([v1, v0])
    }
  }
  simplices
}

///|
/// Builds an N-dimensional (`dim >= 3`) lower convex hull over the `(dim - 1)`-simplex spanned
/// by `eff_anchors` via Quickhull-style Beneath-Beyond triangulation with per-facet outside-point
/// conflict lists, `UInt64` bit-packed ridge keys (+ `RidgeKey` fallback), local ridge-adjacency
/// BFS visibility with relative vertical tolerance, and a 2-pass verification sweep.
fn build_nd_lower_hull_core(
  eff_anchors : Array[Int32],
  unique_indices : Array[Int32],
  coords : Array[FixedArray[Double]],
  heights : Array[Double],
  init_verts : FixedArray[Int32],
  init_dmu : FixedArray[Double],
  inv_anchor : FixedArray[Double],
  tol : Double,
) -> Array[Array[Int32]] raise @numeric.NumericError {
  let n = eff_anchors.length()
  let max_v = coords.length()
  let rlen = n - 1
  let pack_mode = if rlen <= 4 && max_v < 65536 {
    16
  } else if rlen <= 8 && max_v < 256 {
    8
  } else {
    0
  }

  let is_ref = FixedArray::make(max_v, false)
  let is_inserted = FixedArray::make(max_v, false)
  for r in eff_anchors {
    is_ref[r] = true
    is_inserted[r] = true
  }

  // Subtract the anchor hyperplane so anchors have exact zero relative height and
  // compute the vertical height scale from below-anchor candidates only
  // (`h_scale = max(1.0, max_{h_rel < 0} (-h_rel))`) so arbitrarily high above-hull
  // outliers cannot inflate `vis_tol` and suppress genuine lower-hull vertices.
  let h_rel = FixedArray::make(max_v, 0.0)
  let w_buf = FixedArray::make(n, 0.0)
  let candidates : Array[Int32] = []
  let mut h_scale = 1.0
  for idx in unique_indices {
    if !is_ref[idx] {
      let xv = coords[idx]
      if filter_and_project_in_anchor_simplex(
          xv, eff_anchors, coords, inv_anchor, w_buf, n,
        ) {
        let d = heights[idx] - dot_fixed_hull(xv, init_dmu)
        h_rel[idx] = d
        if d < 0.0 && -d > h_scale {
          h_scale = -d
        }
        candidates.push(idx)
      }
    }
  }

  let base_tol = if tol < 1.0e-12 { 1.0e-12 } else { tol }
  let vis_tol = base_tol * h_scale
  let base_verify_tol = if base_tol > 1.0e-9 { base_tol } else { 1.0e-9 }
  let verify_tol = base_verify_tol * h_scale

  // Initial anchor facet has exact zero relative hyperplane dmu = [0, ..., 0].
  let init_facet : LowerHullFacet = {
    active_pos: 0,
    alive: true,
    verts: init_verts,
    dmu: FixedArray::make(n, 0.0),
    outside: [],
    furthest_pt: -1,
    furthest_delta: 0.0,
  }
  let interior : Array[Int32] = []
  for idx in candidates {
    let d = h_rel.unsafe_get(idx)
    if d < -vis_tol {
      interior.push(idx)
      init_facet.outside.push(idx)
      if d < init_facet.furthest_delta ||
        (
          d == init_facet.furthest_delta &&
          (init_facet.furthest_pt < 0 || idx < init_facet.furthest_pt)
        ) {
        init_facet.furthest_delta = d
        init_facet.furthest_pt = idx
      }
    }
  }

  let facets : Array[LowerHullFacet] = [init_facet]
  let active_ids : Array[Int32] = [0]
  let vis_stamp : Array[Int32] = [0]
  let mut cur_stamp = 0
  let visible_ids : Array[Int32] = []
  let new_facets : Array[LowerHullFacet] = []
  let packed_adj : Map[UInt64, RidgeAdj] = Map([], capacity=128)
  let key_adj : Map[RidgeKey, RidgeAdj] = Map([], capacity=32)
  let a_buf = FixedArray::make(n * n, 0.0)
  let b_buf = FixedArray::make(n, 0.0)

  let add_facet_ridges = fn(
    fid : Int32,
    fv : FixedArray[Int32],
  ) -> Unit raise @numeric.NumericError {
    if pack_mode > 0 {
      for drop = 0; drop < n; drop = drop + 1 {
        let key = pack_ridge_u64(fv, drop, pack_mode)
        match packed_adj.get(key) {
          Some(adj) =>
            if adj.f0 < 0 {
              adj.f0 = fid
            } else if adj.f1 < 0 {
              adj.f1 = fid
            } else {
              raise @numeric.NumericalInstability(
                "spatial::lower_convex_hull_nd: non-manifold ridge adjacency detected",
              )
            }
          None => packed_adj.set(key, { f0: fid, f1: -1, })
        }
      }
    } else {
      for drop = 0; drop < n; drop = drop + 1 {
        let key = make_ridge_key(fv, drop)
        match key_adj.get(key) {
          Some(adj) =>
            if adj.f0 < 0 {
              adj.f0 = fid
            } else if adj.f1 < 0 {
              adj.f1 = fid
            } else {
              raise @numeric.NumericalInstability(
                "spatial::lower_convex_hull_nd: non-manifold ridge adjacency detected",
              )
            }
          None => key_adj.set(key, { f0: fid, f1: -1, })
        }
      }
    }
  }

  let remove_facet_ridges = fn(fid : Int32, fv : FixedArray[Int32]) -> Unit {
    if pack_mode > 0 {
      for drop = 0; drop < n; drop = drop + 1 {
        let key = pack_ridge_u64(fv, drop, pack_mode)
        match packed_adj.get(key) {
          Some(adj) => {
            if adj.f0 == fid {
              adj.f0 = -1
            } else if adj.f1 == fid {
              adj.f1 = -1
            }
            if adj.f0 < 0 && adj.f1 < 0 {
              packed_adj.remove(key)
            }
          }
          None => ()
        }
      }
    } else {
      for drop = 0; drop < n; drop = drop + 1 {
        let key = make_ridge_key(fv, drop)
        match key_adj.get(key) {
          Some(adj) => {
            if adj.f0 == fid {
              adj.f0 = -1
            } else if adj.f1 == fid {
              adj.f1 = -1
            }
            if adj.f0 < 0 && adj.f1 < 0 {
              key_adj.remove(key)
            }
          }
          None => ()
        }
      }
    }
  }

  let get_neighbor = fn(
    fv : FixedArray[Int32],
    drop : Int32,
    fid : Int32,
  ) -> Int32 {
    if pack_mode > 0 {
      let key = pack_ridge_u64(fv, drop, pack_mode)
      match packed_adj.get(key) {
        Some(adj) =>
          if adj.f0 == fid {
            adj.f1
          } else if adj.f1 == fid {
            adj.f0
          } else {
            -1
          }
        None => -1
      }
    } else {
      let key = make_ridge_key(fv, drop)
      match key_adj.get(key) {
        Some(adj) =>
          if adj.f0 == fid {
            adj.f1
          } else if adj.f1 == fid {
            adj.f0
          } else {
            -1
          }
        None => -1
      }
    }
  }

  add_facet_ridges(0, init_facet.verts)

  let insert_point = fn(
    p_idx : Int32,
    seed_fid : Int32,
    cur_vis_tol : Double,
    reassign_orphans : Bool,
  ) -> Bool raise @numeric.NumericError {
    if is_inserted[p_idx] || seed_fid < 0 || !facets[seed_fid].alive {
      return false
    }
    let x_p = coords[p_idx]
    let y_p = h_rel.unsafe_get(p_idx)
    if y_p - dot_fixed_hull(x_p, facets[seed_fid].dmu) >= -cur_vis_tol {
      return false
    }

    // Local ridge-adjacency BFS visibility starting from `seed_fid`.
    // Expands across any shared ridge whose neighbor is visible OR across which `p_idx`
    // has non-positive barycentric orientation (preventing folded/overlapping simplices
    // and T-junctions on coplanar/degenerate ridges).
    cur_stamp += 1
    visible_ids.clear()
    vis_stamp[seed_fid] = cur_stamp
    visible_ids.push(seed_fid)

    let mut head = 0
    let mut expanded = true
    while expanded {
      expanded = false
      while head < visible_ids.length() {
        let fid = visible_ids[head]
        head += 1
        let fv = facets[fid].verts
        let mut has_unvisited = false
        for drop = 0; drop < n; drop = drop + 1 {
          let nbr = get_neighbor(fv, drop, fid)
          if nbr >= 0 && facets[nbr].alive && vis_stamp[nbr] != cur_stamp {
            let delta = y_p - dot_fixed_hull(x_p, facets[nbr].dmu)
            if delta < -cur_vis_tol {
              vis_stamp[nbr] = cur_stamp
              visible_ids.push(nbr)
            } else {
              has_unvisited = true
            }
          }
        }
        if has_unvisited {
          if solve_barycentric_into(fv, x_p, coords, a_buf, b_buf, w_buf) {
            for drop = 0; drop < n; drop = drop + 1 {
              let nbr = get_neighbor(fv, drop, fid)
              if nbr >= 0 && facets[nbr].alive && vis_stamp[nbr] != cur_stamp {
                if w_buf.unsafe_get(drop) <= 1.0e-13 {
                  vis_stamp[nbr] = cur_stamp
                  visible_ids.push(nbr)
                }
              }
            }
          }
        }
      }

      // Extract horizon ridges: every ridge of a visible facet whose opposite neighbor is
      // either outside the anchor simplex (`nbr < 0`) or a non-visible alive facet.
      new_facets.clear()
      let mut need_expand = false
      for vi = 0; vi < visible_ids.length(); vi = vi + 1 {
        let fid = visible_ids[vi]
        let fv = facets[fid].verts
        for drop = 0; drop < n; drop = drop + 1 {
          let nbr = get_neighbor(fv, drop, fid)
          if nbr >= 0 && facets[nbr].alive && vis_stamp[nbr] == cur_stamp {
            continue
          }
          let cand_verts = make_sorted_facet_verts(fv, drop, p_idx)
          match
            build_hull_facet_if_nondegenerate(
              cand_verts, coords, h_rel, a_buf, b_buf,
            ) {
            Some(nf) => new_facets.push(nf)
            None =>
              if nbr >= 0 && facets[nbr].alive && vis_stamp[nbr] != cur_stamp {
                vis_stamp[nbr] = cur_stamp
                visible_ids.push(nbr)
                need_expand = true
              }
          }
        }
      }
      if need_expand {
        expanded = true
      }
    }

    if new_facets.is_empty() {
      raise @numeric.NumericalInstability(
        "spatial::lower_convex_hull_nd: failed to create valid horizon facets for point index \{p_idx}",
      )
    }

    // Reassign orphan outside points from removed visible facets only to new facets,
    // immediately discarding any point now above or on the lower hull.
    if reassign_orphans {
      let n_new = new_facets.length()
      for fid in visible_ids {
        let vf = facets[fid]
        for q in vf.outside {
          if q == p_idx || is_inserted[q] {
            continue
          }
          let x_q = coords[q]
          let y_q = h_rel.unsafe_get(q)
          let mut best_nf = -1
          let mut best_d = -vis_tol
          for ni = 0; ni < n_new; ni = ni + 1 {
            let d = y_q - dot_fixed_hull(x_q, new_facets[ni].dmu)
            if d < best_d {
              best_d = d
              best_nf = ni
            }
          }
          if best_nf >= 0 {
            let nf = new_facets[best_nf]
            nf.outside.push(q)
            if best_d < nf.furthest_delta ||
              (
                best_d == nf.furthest_delta &&
                (nf.furthest_pt < 0 || q < nf.furthest_pt)
              ) {
              nf.furthest_delta = best_d
              nf.furthest_pt = q
            }
          }
        }
      }
    }

    // Remove visible facets from ridge adjacency and active list.
    for fid in visible_ids {
      let vf = facets[fid]
      vf.alive = false
      vf.outside.clear()
      remove_facet_ridges(fid, vf.verts)
      let pos = vf.active_pos
      let last_fid = active_ids.pop().unwrap()
      if last_fid != fid {
        active_ids[pos] = last_fid
        facets[last_fid].active_pos = pos
      }
      vf.active_pos = -1
    }

    // Register new cone facets into the facet pool, active list, and ridge adjacency.
    for nf in new_facets {
      let new_id = facets.length()
      nf.alive = true
      nf.active_pos = active_ids.length()
      facets.push(nf)
      active_ids.push(new_id)
      vis_stamp.push(0)
      add_facet_ridges(new_id, nf.verts)
    }

    is_inserted[p_idx] = true
    true
  }

  // Quickhull main loop: repeatedly insert the deepest outside point below any active facet.
  while true {
    let mut best_fid = -1
    let mut best_delta = 0.0
    for fid in active_ids {
      let f = facets[fid]
      if !f.outside.is_empty() && f.furthest_delta < best_delta {
        best_delta = f.furthest_delta
        best_fid = fid
      }
    }
    if best_fid < 0 {
      break
    }
    let p_idx = facets[best_fid].furthest_pt
    if !insert_point(p_idx, best_fid, vis_tol, true) {
      // Degenerate numerical tie guard: remove p_idx from best_fid.outside and refresh furthest.
      let f = facets[best_fid]
      let next_out : Array[Int32] = []
      let mut nf_pt = -1
      let mut nf_delta = 0.0
      for q in f.outside {
        if q != p_idx && !is_inserted[q] {
          let d = h_rel.unsafe_get(q) - dot_fixed_hull(coords[q], f.dmu)
          if d < -vis_tol {
            next_out.push(q)
            if d < nf_delta || (d == nf_delta && (nf_pt < 0 || q < nf_pt)) {
              nf_delta = d
              nf_pt = q
            }
          }
        }
      }
      f.outside.clear()
      for q in next_out {
        f.outside.push(q)
      }
      f.furthest_pt = nf_pt
      f.furthest_delta = nf_delta
    }
  }

  // Final verification sweep for full exactness on near-coplanar degeneracies.
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    let mut changed = false
    for p_idx in interior {
      if is_inserted[p_idx] {
        continue
      }
      let x_p = coords[p_idx]
      let y_p = h_rel.unsafe_get(p_idx)
      let mut best_seed = -1
      let mut best_delta = -verify_tol
      for fid in active_ids {
        let d = y_p - dot_fixed_hull(x_p, facets[fid].dmu)
        if d < best_delta {
          best_delta = d
          best_seed = fid
        }
      }
      if best_seed >= 0 {
        if insert_point(p_idx, best_seed, verify_tol, false) {
          changed = true
        }
      }
    }
    if !changed {
      break
    }
  }

  Array::makei(active_ids.length(), fn(i) {
    let fv = facets[active_ids[i]].verts
    Array::makei(fv.length(), fn(j) { fv[j] })
  })
}

///|
/// Builds the lower convex hull of points `(coords[i], heights[i])` over the `(dim - 1)`-simplex
/// spanned by `anchor_indices` (where `dim = anchor_indices.length()`).
///
/// Each coordinate vector `coords[i]` has length `dim`, and the `dim` anchor coordinate vectors
/// must be linearly independent (for example, barycentric / compositional vectors summing to 1,
/// or homogeneous coordinates `[x_0, ..., x_{d-1}, 1.0]`). Candidate points must lie inside the
/// anchor `(dim - 1)`-simplex (anchor barycentric weights `>= -1e-12` and summing to `1` within
/// `1e-10`): points outside this domain are ignored, and points within boundary tolerance
/// `[-1e-12, 0)` are projected onto the anchor simplex boundary.
///
/// Duplicate coordinates within `1e-11` are automatically deduplicated keeping the lowest-height
/// input index (preserving caller indices in `simplices` and `vertex_indices`). For `dim >= 2`,
/// verifies the exact simplex tiling volume invariant (`|sum |det(facet)| - |det(anchor)|| <= 1e-9 * |det(anchor)|`).
/// Precomputes per-facet axis-aligned bounding boxes and flat `dim x dim` matrix inverses for fast
/// per-facet AABB early rejection and O(dim^2) evaluation via `LowerConvexHullND::evaluate`.
///
/// Raises `@numeric.InvalidInput`, `@numeric.InvalidDimension`, `@numeric.BoundsError`,
/// `@numeric.SingularMatrix`, or `@numeric.NumericalInstability` on invalid or degenerate inputs.
pub fn lower_convex_hull_nd(
  coords : Array[FixedArray[Double]],
  heights : Array[Double],
  anchor_indices : Array[Int32],
  tol~ : Double = 1.0e-11,
) -> LowerConvexHullND raise @numeric.NumericError {
  let m = coords.length()
  if m == 0 {
    raise @numeric.InvalidInput(
      "spatial::lower_convex_hull_nd: coords cannot be empty",
    )
  }
  if heights.length() != m {
    raise @numeric.InvalidDimension(
      "spatial::lower_convex_hull_nd: coords and heights length mismatch",
    )
  }
  let dim = anchor_indices.length()
  if dim <= 0 {
    raise @numeric.InvalidDimension(
      "spatial::lower_convex_hull_nd: anchor_indices cannot be empty",
    )
  }
  if tol.is_nan() || tol.is_inf() || tol < 0.0 {
    raise @numeric.InvalidInput(
      "spatial::lower_convex_hull_nd: tol must be finite and >= 0",
    )
  }
  for i = 0; i < m; i = i + 1 {
    let xv = coords[i]
    if xv.length() != dim {
      raise @numeric.InvalidDimension(
        "spatial::lower_convex_hull_nd: coords[\{i}] length \{xv.length()} != dim \{dim}",
      )
    }
    if heights[i].is_nan() || heights[i].is_inf() {
      raise @numeric.InvalidInput(
        "spatial::lower_convex_hull_nd: heights[\{i}] must be finite",
      )
    }
    for d = 0; d < dim; d = d + 1 {
      let c = xv.unsafe_get(d)
      if c.is_nan() || c.is_inf() {
        raise @numeric.InvalidInput(
          "spatial::lower_convex_hull_nd: coords[\{i}][\{d}] must be finite",
        )
      }
    }
  }
  let is_anchor = FixedArray::make(m, false)
  for k = 0; k < dim; k = k + 1 {
    let a = anchor_indices[k]
    if a < 0 || a >= m {
      raise @numeric.BoundsError(
        "spatial::lower_convex_hull_nd: anchor index \{a} out of range [0, \{m})",
      )
    }
    if is_anchor[a] {
      raise @numeric.InvalidInput(
        "spatial::lower_convex_hull_nd: duplicate anchor index \{a}",
      )
    }
    is_anchor[a] = true
  }

  // Defensive copy of input arrays so later caller mutations cannot corrupt the hull.
  let coords_copy : Array[FixedArray[Double]] = Array::makei(m, fn(i) {
    coords[i].copy()
  })
  let heights_copy : Array[Double] = heights.copy()

  // O(M) quantized hash-bucket deduplication preserving lowest-height original indices.
  let (unique_indices, rep_pos) = deduplicate_coords(
    coords_copy, heights_copy, is_anchor,
  )

  // Map each anchor to the lowest-height representative at its coordinate and check uniqueness.
  let eff_anchors : Array[Int32] = Array::makei(dim, fn(k) {
    unique_indices[rep_pos[anchor_indices[k]]]
  })
  let seen_eff = FixedArray::make(m, false)
  for k = 0; k < dim; k = k + 1 {
    let ea = eff_anchors[k]
    if seen_eff[ea] {
      raise @numeric.InvalidInput(
        "spatial::lower_convex_hull_nd: duplicate anchor coordinates",
      )
    }
    seen_eff[ea] = true
  }

  // Validate anchor linear independence and compute initial anchor hyperplane & inverse.
  let init_sorted = eff_anchors.copy()
  init_sorted.sort()
  let init_verts = FixedArray::makei(dim, fn(k) { init_sorted[k] })
  let a_buf = FixedArray::make(dim * dim, 0.0)
  let det_buf = FixedArray::make(dim * dim, 0.0)
  let b_buf = FixedArray::make(dim, 0.0)
  let init_dmu = FixedArray::make(dim, 0.0)
  for r = 0; r < dim; r = r + 1 {
    let v_idx = init_verts.unsafe_get(r)
    let xv = coords_copy[v_idx]
    let row_off = r * dim
    for c = 0; c < dim; c = c + 1 {
      a_buf.unsafe_set(row_off + c, xv.unsafe_get(c))
    }
    b_buf.unsafe_set(r, heights_copy[v_idx])
  }
  if !@linalg.solve_flat_into(a_buf, b_buf, dim, init_dmu, piv_tol=1.0e-13) {
    raise @numeric.SingularMatrix(
      "spatial::lower_convex_hull_nd: anchor coordinates are linearly dependent",
    )
  }

  let inv_anchor = FixedArray::make(dim * dim, 0.0)
  for r = 0; r < dim; r = r + 1 {
    let row_off = r * dim
    for c = 0; c < dim; c = c + 1 {
      let v = coords_copy[eff_anchors[c]].unsafe_get(r)
      a_buf.unsafe_set(row_off + c, v)
      det_buf.unsafe_set(row_off + c, v)
    }
  }
  let vol_anchor = abs_det_flat(det_buf, dim)
  if !@linalg.invert_flat_into(a_buf, inv_anchor, dim, piv_tol=1.0e-14) {
    raise @numeric.SingularMatrix(
      "spatial::lower_convex_hull_nd: anchor coordinate matrix is singular",
    )
  }

  let simplices : Array[Array[Int32]] = if dim == 1 {
    [[eff_anchors[0]]]
  } else if dim == 2 {
    build_binary_lower_hull_nd(
      eff_anchors, unique_indices, coords_copy, heights_copy, init_dmu, inv_anchor,
      tol,
    )
  } else {
    build_nd_lower_hull_core(
      eff_anchors, unique_indices, coords_copy, heights_copy, init_verts, init_dmu,
      inv_anchor, tol,
    )
  }

  // Collect sorted unique vertex indices appearing in the hull simplices.
  let is_vert = FixedArray::make(m, false)
  let vertex_indices : Array[Int32] = []
  for s in simplices {
    for idx in s {
      if !is_vert[idx] {
        is_vert[idx] = true
        vertex_indices.push(idx)
      }
    }
  }
  vertex_indices.sort()

  // Precompute per-facet axis-aligned bounding boxes, flat dim x dim matrix inverses,
  // and accumulate facet volumes to verify the exact tiling invariant (dim >= 2).
  let n_facets = simplices.length()
  let nn = dim * dim
  let facet_min = FixedArray::make(n_facets * dim, 0.0)
  let facet_max = FixedArray::make(n_facets * dim, 0.0)
  let facet_inv_a = FixedArray::make(n_facets * nn, 0.0)
  let facet_valid = FixedArray::make(n_facets, false)
  let mut vol_sum = 0.0
  for fi = 0; fi < n_facets; fi = fi + 1 {
    let s = simplices[fi]
    let bbox_off = fi * dim
    let xv0 = coords_copy[s[0]]
    for k = 0; k < dim; k = k + 1 {
      let v = xv0.unsafe_get(k)
      facet_min.unsafe_set(bbox_off + k, v)
      facet_max.unsafe_set(bbox_off + k, v)
    }
    for j = 1; j < dim; j = j + 1 {
      let xv = coords_copy[s[j]]
      for k = 0; k < dim; k = k + 1 {
        let v = xv.unsafe_get(k)
        if v < facet_min.unsafe_get(bbox_off + k) {
          facet_min.unsafe_set(bbox_off + k, v)
        }
        if v > facet_max.unsafe_get(bbox_off + k) {
          facet_max.unsafe_set(bbox_off + k, v)
        }
      }
    }
    for r = 0; r < dim; r = r + 1 {
      let row_off = r * dim
      for c = 0; c < dim; c = c + 1 {
        let v = coords_copy[s[c]].unsafe_get(r)
        a_buf.unsafe_set(row_off + c, v)
        det_buf.unsafe_set(row_off + c, v)
      }
    }
    if dim >= 2 {
      vol_sum = vol_sum + abs_det_flat(det_buf, dim)
    }
    facet_valid[fi] = @linalg.invert_flat_into(
      a_buf,
      facet_inv_a,
      dim,
      inv_offset=fi * nn,
      piv_tol=1.0e-14,
    )
  }

  if dim >= 2 {
    if !(vol_anchor > 0.0) || (vol_sum - vol_anchor).abs() > 1.0e-9 * vol_anchor {
      raise @numeric.NumericalInstability(
        "lower_convex_hull_nd: facet tiling volume mismatch (vol_sum=\{vol_sum}, vol_anchor=\{vol_anchor})",
      )
    }
  }

  {
    dim,
    simplices,
    vertex_indices,
    coords: coords_copy,
    heights: heights_copy,
    facet_min,
    facet_max,
    facet_inv_a,
    facet_valid,
  }
}

///|
/// Evaluates a query point `(coord, height)` against the lower convex hull `self`.
///
/// Uses per-facet AABB early rejection (`tol`, default `1e-9`) and O(dim^2) cached
/// `inv_A * coord` matrix-vector multiplication with early exit, plus a boundary fallback
/// pass (tolerance `max(tol, 1e-6)`) for points near simplex boundaries.
///
/// Returns `HullEvalResult` containing `hull_height`, `signed_distance = height - hull_height`,
/// enclosing `simplex_vertices`, and normalized `barycentric_weights`.
///
/// Raises `@numeric.InvalidDimension`, `@numeric.InvalidInput`, `@numeric.OutOfRange` (if `coord`
/// lies outside the hull domain), or `@numeric.NumericalInstability`.
pub fn LowerConvexHullND::evaluate(
  self : LowerConvexHullND,
  coord : FixedArray[Double],
  height : Double,
  tol~ : Double = 1.0e-9,
) -> HullEvalResult raise @numeric.NumericError {
  let dim = self.dim
  if coord.length() != dim {
    raise @numeric.InvalidDimension(
      "spatial::LowerConvexHullND::evaluate: coord length \{coord.length()} != dim \{dim}",
    )
  }
  if height.is_nan() || height.is_inf() {
    raise @numeric.InvalidInput(
      "spatial::LowerConvexHullND::evaluate: height must be finite",
    )
  }
  if tol.is_nan() || tol.is_inf() || tol < 0.0 {
    raise @numeric.InvalidInput(
      "spatial::LowerConvexHullND::evaluate: tol must be finite and >= 0",
    )
  }
  for k = 0; k < dim; k = k + 1 {
    let ck = coord.unsafe_get(k)
    if ck.is_nan() || ck.is_inf() {
      raise @numeric.InvalidInput(
        "spatial::LowerConvexHullND::evaluate: coord[\{k}] must be finite",
      )
    }
  }

  let n_facets = self.simplices.length()
  let nn = dim * dim
  let fast_tol = tol
  let fast_sum_tol = if fast_tol * (dim + 1).to_double() > 1.0e-8 {
    fast_tol * (dim + 1).to_double()
  } else {
    1.0e-8
  }
  let w_buf = FixedArray::make(dim, 0.0)

  // Fast pass: per-facet AABB early rejection + early-exit O(dim^2) mat-vec on precomputed inv_A.
  let mut chosen_fi = -1
  for fi = 0; fi < n_facets; fi = fi + 1 {
    if !self.facet_valid[fi] {
      continue
    }
    let bbox_off = fi * dim
    let mut in_bbox = true
    for k = 0; k < dim; k = k + 1 {
      let xk = coord.unsafe_get(k)
      if xk < self.facet_min.unsafe_get(bbox_off + k) - fast_tol ||
        xk > self.facet_max.unsafe_get(bbox_off + k) + fast_tol {
        in_bbox = false
        break
      }
    }
    if !in_bbox {
      continue
    }
    let inv_off = fi * nn
    let mut valid_weights = true
    let mut w_sum_raw = 0.0
    for j = 0; j < dim; j = j + 1 {
      let row_off = inv_off + j * dim
      let mut wj = 0.0
      for k = 0; k < dim; k = k + 1 {
        wj = wj + self.facet_inv_a.unsafe_get(row_off + k) * coord.unsafe_get(k)
      }
      if wj < -fast_tol || wj.is_nan() || wj.is_inf() {
        valid_weights = false
        break
      }
      w_buf.unsafe_set(j, wj)
      w_sum_raw = w_sum_raw + wj
    }
    if valid_weights && (w_sum_raw - 1.0).abs() <= fast_sum_tol {
      chosen_fi = fi
      break
    }
  }

  // Fallback pass for points with slight numerical noise in [-1e-6, -fast_tol).
  if chosen_fi < 0 {
    let fallback_tol = if fast_tol > 1.0e-6 { fast_tol } else { 1.0e-6 }
    let fallback_sum_tol = if fallback_tol * (dim + 1).to_double() > 1.0e-6 {
      fallback_tol * (dim + 1).to_double()
    } else {
      1.0e-6
    }
    let mut best_fi = -1
    let mut best_min_w = -1.0e300
    let cand_w = FixedArray::make(dim, 0.0)
    for fi = 0; fi < n_facets; fi = fi + 1 {
      if !self.facet_valid[fi] {
        continue
      }
      let inv_off = fi * nn
      let mut ok = true
      let mut min_w = 1.0e300
      let mut w_sum_raw = 0.0
      for j = 0; j < dim; j = j + 1 {
        let row_off = inv_off + j * dim
        let mut wj = 0.0
        for k = 0; k < dim; k = k + 1 {
          wj = wj +
            self.facet_inv_a.unsafe_get(row_off + k) * coord.unsafe_get(k)
        }
        if wj.is_nan() || wj.is_inf() {
          ok = false
          break
        }
        cand_w.unsafe_set(j, wj)
        w_sum_raw = w_sum_raw + wj
        if wj < min_w {
          min_w = wj
        }
      }
      if ok && (w_sum_raw - 1.0).abs() <= fallback_sum_tol && min_w > best_min_w {
        best_min_w = min_w
        best_fi = fi
        for j = 0; j < dim; j = j + 1 {
          w_buf.unsafe_set(j, cand_w.unsafe_get(j))
        }
      }
    }
    if best_fi < 0 {
      raise @numeric.OutOfRange(
        "spatial::LowerConvexHullND::evaluate: query point lies outside the affine hull of all hull simplices",
      )
    }
    if best_min_w < -fallback_tol {
      raise @numeric.OutOfRange(
        "spatial::LowerConvexHullND::evaluate: query point could not be enclosed by any hull simplex (min weight \{best_min_w})",
      )
    }
    chosen_fi = best_fi
  }

  let simplex = self.simplices[chosen_fi]

  // Clamp negative boundary noise to zero and renormalize weights to sum to 1.
  let mut w_sum = 0.0
  for j = 0; j < dim; j = j + 1 {
    let raw_w = w_buf.unsafe_get(j)
    let wj = if raw_w < 0.0 { 0.0 } else { raw_w }
    w_buf.unsafe_set(j, wj)
    w_sum = w_sum + wj
  }
  if w_sum <= 0.0 {
    raise @numeric.NumericalInstability(
      "spatial::LowerConvexHullND::evaluate: degenerate barycentric weights",
    )
  }
  let inv_w_sum = 1.0 / w_sum

  let mut hull_height = 0.0
  let simplex_vertices : Array[Int32] = Array::makei(dim, fn(j) { simplex[j] })
  let barycentric_weights : Array[Double] = Array::makei(dim, fn(j) {
    let wj = w_buf.unsafe_get(j) * inv_w_sum
    hull_height = hull_height + wj * self.heights[simplex[j]]
    wj
  })
  let signed_distance = height - hull_height
  { hull_height, signed_distance, simplex_vertices, barycentric_weights, }
}
