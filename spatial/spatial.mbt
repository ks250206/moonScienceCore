///|
/// Computational geometry & spatial indexing:
/// - Periodic-boundary N-dimensional KD-Tree (k-NN and radius queries, ideal for crystallography/RDF)
/// - 2D Convex Hull (Andrew's monotone chain)
/// - 2D Delaunay Triangulation (Bowyer-Watson)
/// - 2D Voronoi Diagram (Delaunay dual)

///|
/// Periodic boundary specification for `KdTree` — supports open space, uniform cubic boxes,
/// orthogonal boxes, and general non-orthogonal 3D crystallographic lattices (`Lattice(Mat3)`
/// where columns of `Mat3` are lattice vectors `a, b, c`, supporting all 230 space groups / triclinic cells).
#derive(Eq, Debug)
pub(all) enum BoxSize {
  Open
  Uniform(Double)
  Orthogonal(Array[Double])
  Lattice(@matrix.Mat3)
}

///|
/// Neighbor search hit: original point index and Euclidean (minimum-image) distance.
#derive(Eq, Debug)
pub(all) struct Neighbor {
  index : Int
  distance : Double
}

///|
priv enum KdNode {
  Leaf(Array[Int])
  Branch(Int, Double, KdNode, KdNode) // axis, split_val, left, right
}

///|
/// Spatial KD-Tree supporting open, orthogonal-periodic, and general triclinic lattice-periodic boundaries.
/// Coordinates are stored in a flat contiguous `FixedArray[Double]` (`n_points * dim`) for cache-friendly
/// traversal and zero inner-array pointer indirection.
pub struct KdTree {
  points : Array[Array[Double]]
  dim : Int
  box : Array[Double]? // None = open or lattice; Some(L) = orthogonal periodic box lengths
  lattice : @matrix.Mat3? // Some(H) for general 3D non-orthogonal crystal lattice (columns = a, b, c)
  lattice_inv : @matrix.Mat3?
  priv n_points : Int
  priv coords : FixedArray[Double]
  priv box_flat : FixedArray[Double] // length dim when orthogonal periodic, else length 0
  priv root : KdNode
}

///|
fn wrap_coord(v : Double, box_len : Double) -> Double {
  let r = v - @math.floor(v / box_len) * box_len
  if r >= box_len { 0.0 } else { r }
}

///|
fn axis_dist_periodic(a : Double, b : Double, l : Double) -> Double {
  let d = (a - b).abs()
  let w = if d >= l { d - @math.floor(d / l) * l } else { d }
  if w > 0.5 * l { l - w } else { w }
}

///|
/// Exact minimum-image squared distance in a general 3D non-orthogonal (triclinic/hexagonal) crystal lattice.
/// Converts Cartesian displacement to fractional coordinates, wraps to `[-0.5, 0.5)`, and searches all 27
/// nearest lattice shifts `(-1, 0, +1)^3` to guarantee the exact shortest periodic image even for oblique cells.
fn lattice_dist_sq_flat(
  coords : FixedArray[Double],
  off : Int,
  qx : Double,
  qy : Double,
  qz : Double,
  h : @matrix.Mat3,
  h_inv : @matrix.Mat3,
) -> Double {
  let diff = @vector.Vec3::new(
    coords.unsafe_get(off) - qx,
    coords.unsafe_get(off + 1) - qy,
    coords.unsafe_get(off + 2) - qz,
  )
  let frac = h_inv.mul_vec3(diff)
  let fx = frac.x - @math.round(frac.x)
  let fy = frac.y - @math.round(frac.y)
  let fz = frac.z - @math.round(frac.z)
  let mut best = 1.0e300
  for sx = -1; sx <= 1; sx = sx + 1 {
    for sy = -1; sy <= 1; sy = sy + 1 {
      for sz = -1; sz <= 1; sz = sz + 1 {
        let v = h.mul_vec3(
          @vector.Vec3::new(
            fx + sx.to_double(),
            fy + sy.to_double(),
            fz + sz.to_double(),
          ),
        )
        let d2 = v.norm_sq()
        if d2 < best {
          best = d2
        }
      }
    }
  }
  best
}

///|
fn flat_dist_sq(
  coords : FixedArray[Double],
  idx : Int,
  q : FixedArray[Double],
  dim : Int,
  box_flat : FixedArray[Double],
) -> Double {
  let off = idx * dim
  let has_box = box_flat.length() == dim
  if dim == 3 {
    if has_box {
      let lx = box_flat.unsafe_get(0)
      let ly = box_flat.unsafe_get(1)
      let lz = box_flat.unsafe_get(2)
      let dx = axis_dist_periodic(coords.unsafe_get(off), q.unsafe_get(0), lx)
      let dy = axis_dist_periodic(coords.unsafe_get(off + 1), q.unsafe_get(1), ly)
      let dz = axis_dist_periodic(coords.unsafe_get(off + 2), q.unsafe_get(2), lz)
      return dx * dx + dy * dy + dz * dz
    } else {
      let dx = coords.unsafe_get(off) - q.unsafe_get(0)
      let dy = coords.unsafe_get(off + 1) - q.unsafe_get(1)
      let dz = coords.unsafe_get(off + 2) - q.unsafe_get(2)
      return dx * dx + dy * dy + dz * dz
    }
  }
  let mut s = 0.0
  if has_box {
    for d = 0; d < dim; d = d + 1 {
      let dd = axis_dist_periodic(
        coords.unsafe_get(off + d),
        q.unsafe_get(d),
        box_flat.unsafe_get(d),
      )
      s += dd * dd
    }
  } else {
    for d = 0; d < dim; d = d + 1 {
      let dd = coords.unsafe_get(off + d) - q.unsafe_get(d)
      s += dd * dd
    }
  }
  s
}

///|
/// In-place Hoare Quickselect partitioning `indices[lo..hi]` around the `k`-th smallest
/// element along coordinate `axis` directly on flat packed `coords` (`O(hi - lo)` expected).
fn quickselect_axis_flat(
  coords : FixedArray[Double],
  dim : Int,
  indices : FixedArray[Int],
  lo_in : Int,
  hi_in : Int,
  k : Int,
  axis : Int,
) -> Unit {
  let mut lo = lo_in
  let mut hi = hi_in
  while lo < hi {
    let mid = lo + ((hi - lo) >> 1)
    let vlo = coords.unsafe_get(indices.unsafe_get(lo) * dim + axis)
    let vmid = coords.unsafe_get(indices.unsafe_get(mid) * dim + axis)
    let vhi = coords.unsafe_get(indices.unsafe_get(hi) * dim + axis)
    let piv_idx = if (vlo <= vmid && vmid <= vhi) || (vhi <= vmid && vmid <= vlo) {
      mid
    } else if (vmid <= vlo && vlo <= vhi) || (vhi <= vlo && vlo <= vmid) {
      lo
    } else {
      hi
    }
    let piv_pt = indices.unsafe_get(piv_idx)
    indices.unsafe_set(piv_idx, indices.unsafe_get(hi))
    indices.unsafe_set(hi, piv_pt)
    let piv_val = coords.unsafe_get(piv_pt * dim + axis)
    let mut store = lo
    for i = lo; i < hi; i = i + 1 {
      let cur = indices.unsafe_get(i)
      if coords.unsafe_get(cur * dim + axis) < piv_val {
        let tmp = indices.unsafe_get(store)
        indices.unsafe_set(store, cur)
        indices.unsafe_set(i, tmp)
        store += 1
      }
    }
    let tmp = indices.unsafe_get(store)
    indices.unsafe_set(store, indices.unsafe_get(hi))
    indices.unsafe_set(hi, tmp)
    if k == store {
      return
    } else if k < store {
      hi = store - 1
    } else {
      lo = store + 1
    }
  }
}

///|
fn build_kd_range_flat(
  coords : FixedArray[Double],
  dim : Int,
  indices : FixedArray[Int],
  lo : Int,
  hi : Int,
  depth : Int,
  leaf_size : Int,
) -> KdNode {
  let n = hi - lo
  if n <= leaf_size {
    return KdNode::Leaf(Array::makei(n, fn(i) { indices.unsafe_get(lo + i) }))
  }
  let axis = depth % dim
  let mid = lo + (n >> 1)
  quickselect_axis_flat(coords, dim, indices, lo, hi - 1, mid, axis)
  let split_val = coords.unsafe_get(indices.unsafe_get(mid) * dim + axis)
  KdNode::Branch(
    axis,
    split_val,
    build_kd_range_flat(coords, dim, indices, lo, mid, depth + 1, leaf_size),
    build_kd_range_flat(coords, dim, indices, mid, hi, depth + 1, leaf_size),
  )
}

///|
///|
/// 3D LLL (Lenstra–Lenstra–Lovász) unimodular lattice basis reduction on column vectors of `Mat3`.
/// Produces a nearly orthogonal basis spanning the exact same 3D Bravais lattice, ensuring that
/// the 27-image `(-1, 0, +1)^3` search in `lattice_dist_sq_flat` finds the exact minimum image
/// even for severely sheared triclinic cells.
fn lll_reduce_mat3(h : @matrix.Mat3) -> @matrix.Mat3 {
  let b : Array[@vector.Vec3] = [
    @vector.Vec3::new(h.m00, h.m10, h.m20),
    @vector.Vec3::new(h.m01, h.m11, h.m21),
    @vector.Vec3::new(h.m02, h.m12, h.m22),
  ]
  let delta = 0.99
  let mut iter = 0
  let mut k = 1
  while k < 3 && iter < 200 {
    iter += 1
    let bstar : Array[@vector.Vec3] = [b[0], b[1], b[2]]
    let mu : Array[Array[Double]] = [
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
    ]
    let norm2 = [0.0, 0.0, 0.0]
    for i = 0; i < 3; i = i + 1 {
      let mut v = b[i]
      for j = 0; j < i; j = j + 1 {
        if norm2[j] > 1.0e-300 {
          let m_ij = b[i].dot(bstar[j]) / norm2[j]
          mu[i][j] = m_ij
          v = v - bstar[j].scale(m_ij)
        }
      }
      bstar[i] = v
      norm2[i] = v.norm_sq()
    }
    let mut reduced = false
    for j = k - 1; j >= 0; j = j - 1 {
      if mu[k][j].abs() > 0.5 {
        let q = @math.round(mu[k][j])
        b[k] = b[k] - b[j].scale(q)
        for r = 0; r < j; r = r + 1 {
          mu[k][r] -= q * mu[j][r]
        }
        mu[k][j] -= q
        reduced = true
      }
    }
    if reduced {
      continue
    }
    let lhs = norm2[k]
    let rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]
    if lhs >= rhs {
      k += 1
    } else {
      let tmp = b[k]
      b[k] = b[k - 1]
      b[k - 1] = tmp
      k = if k > 1 { k - 1 } else { 1 }
    }
  }
  @matrix.Mat3::new(
    b[0].x, b[1].x, b[2].x,
    b[0].y, b[1].y, b[2].y,
    b[0].z, b[1].z, b[2].z,
  )
}

///|
fn resolve_box_config(
  dim : Int,
  boxsize : BoxSize,
) -> (Array[Double]?, FixedArray[Double], @matrix.Mat3?, @matrix.Mat3?) raise @numeric.NumericError {
  match boxsize {
    Open => (None, FixedArray::make(0, 0.0), None, None)
    Uniform(l) => {
      if l <= 0.0 {
        raise @numeric.InvalidInput("KdTree: periodic box size must be > 0")
      }
      (Some(Array::make(dim, l)), FixedArray::make(dim, l), None, None)
    }
    Orthogonal(ls) => {
      if ls.length() != dim {
        raise @numeric.InvalidDimension("KdTree: boxsize dimension mismatch")
      }
      let bf = FixedArray::make(dim, 0.0)
      for d = 0; d < dim; d = d + 1 {
        let l = ls[d]
        if l <= 0.0 {
          raise @numeric.InvalidInput("KdTree: periodic box lengths must be > 0")
        }
        bf.unsafe_set(d, l)
      }
      (Some(ls.copy()), bf, None, None)
    }
    Lattice(h) => {
      if dim != 3 {
        raise @numeric.InvalidDimension("KdTree: BoxSize::Lattice requires 3D points")
      }
      let _ = h.inv()
      let h_red = lll_reduce_mat3(h)
      (None, FixedArray::make(0, 0.0), Some(h_red), Some(h_red.inv()))
    }
  }
}

///|
/// Builds a KD-Tree directly from a flat contiguous `FixedArray[Double]` of length `n * dim`
/// (avoids allocating `n` separate coordinate arrays; ideal for crystal neighbor search).
pub fn KdTree::from_flat(
  raw_coords : FixedArray[Double],
  dim : Int,
  boxsize? : BoxSize = BoxSize::Open,
  leaf_size? : Int = 16,
) -> KdTree raise @numeric.NumericError {
  if dim <= 0 {
    raise @numeric.InvalidDimension("KdTree::from_flat: dim must be positive")
  }
  if leaf_size <= 0 {
    raise @numeric.InvalidInput("KdTree::from_flat: leaf_size must be >= 1")
  }
  if raw_coords.length() == 0 || raw_coords.length() % dim != 0 {
    raise @numeric.InvalidDimension(
      "KdTree::from_flat: coords length must be a positive multiple of dim",
    )
  }
  let n = raw_coords.length() / dim
  let (box, box_flat, lattice, lattice_inv) = resolve_box_config(dim, boxsize)
  let coords = FixedArray::make(n * dim, 0.0)
  match (lattice, lattice_inv) {
    (Some(h), Some(hi)) =>
      for i = 0; i < n; i = i + 1 {
        let off = i * 3
        let f = hi.mul_vec3(
          @vector.Vec3::new(
            raw_coords.unsafe_get(off),
            raw_coords.unsafe_get(off + 1),
            raw_coords.unsafe_get(off + 2),
          ),
        )
        let wf = @vector.Vec3::new(
          wrap_coord(f.x, 1.0),
          wrap_coord(f.y, 1.0),
          wrap_coord(f.z, 1.0),
        )
        let c = h.mul_vec3(wf)
        coords.unsafe_set(off, c.x)
        coords.unsafe_set(off + 1, c.y)
        coords.unsafe_set(off + 2, c.z)
      }
    _ =>
      if box_flat.length() == dim {
        for i = 0; i < n; i = i + 1 {
          let off = i * dim
          for d = 0; d < dim; d = d + 1 {
            coords.unsafe_set(
              off + d,
              wrap_coord(raw_coords.unsafe_get(off + d), box_flat.unsafe_get(d)),
            )
          }
        }
      } else {
        for i = 0; i < n * dim; i = i + 1 {
          coords.unsafe_set(i, raw_coords.unsafe_get(i))
        }
      }
  }
  let idx = FixedArray::makei(n, fn(i) { i })
  let root = build_kd_range_flat(coords, dim, idx, 0, n, 0, leaf_size)
  { points: [], dim, box, lattice, lattice_inv, n_points: n, coords, box_flat, root }
}

///|
/// Builds a KD-Tree over `points` with optional periodic `boxsize` (`Open`, `Uniform(L)`, `Orthogonal(Ls)`, or `Lattice(Mat3)`).
pub fn KdTree::new(
  points : Array[Array[Double]],
  boxsize? : BoxSize = BoxSize::Open,
  leaf_size? : Int = 16,
) -> KdTree raise @numeric.NumericError {
  if points.is_empty() {
    raise @numeric.InvalidInput("KdTree::new: empty point set")
  }
  let dim = points[0].length()
  if dim == 0 {
    raise @numeric.InvalidDimension("KdTree::new: 0-dimensional points")
  }
  let n = points.length()
  let raw = FixedArray::make(n * dim, 0.0)
  for i = 0; i < n; i = i + 1 {
    let p = points.unsafe_get(i)
    if p.length() != dim {
      raise @numeric.InvalidDimension("KdTree::new: ragged point at index \{i}")
    }
    let off = i * dim
    for d = 0; d < dim; d = d + 1 {
      raw.unsafe_set(off + d, p.unsafe_get(d))
    }
  }
  let tree = KdTree::from_flat(raw, dim, boxsize~, leaf_size~)
  let wrapped = Array::makei(n, fn(i) {
    let off = i * dim
    Array::makei(dim, fn(d) { tree.coords.unsafe_get(off + d) })
  })
  { ..tree, points: wrapped }
}

///|
/// Finds the `k` nearest neighbors to `query`, sorted ascending by distance.
pub fn KdTree::knn(
  self : KdTree,
  query : Array[Double],
  k : Int,
) -> Array[Neighbor] raise @numeric.NumericError {
  if query.length() != self.dim {
    raise @numeric.InvalidDimension("KdTree::knn: query dimension mismatch")
  }
  if k <= 0 {
    return []
  }
  let n = self.n_points
  let max_k = if k < n { k } else { n }
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let qx = query.unsafe_get(0)
      let qy = query.unsafe_get(1)
      let qz = query.unsafe_get(2)
      let best : Array[(Int, Double)] = []
      for i = 0; i < n; i = i + 1 {
        let d2 = lattice_dist_sq_flat(self.coords, i * 3, qx, qy, qz, h, hi)
        if best.length() < max_k || d2 < best[best.length() - 1].1 {
          best.push((i, d2))
          let mut pos = best.length() - 1
          while pos > 0 && best[pos - 1].1 > best[pos].1 {
            let tmp = best[pos - 1]
            best[pos - 1] = best[pos]
            best[pos] = tmp
            pos -= 1
          }
          if best.length() > max_k {
            ignore(best.pop())
          }
        }
      }
      return best.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt() } })
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let best : Array[(Int, Double)] = []
  let stack : Array[(KdNode, Double)] = [(self.root, 0.0)]
  while !stack.is_empty() {
    let (cur, min_d2) = stack.pop().unwrap()
    let worst_d2 = if best.length() == max_k {
      best[max_k - 1].1
    } else {
      1.0e300
    }
    if min_d2 > worst_d2 {
      continue
    }
    match cur {
      Leaf(idxs) =>
        for idx in idxs {
          let d2 = flat_dist_sq(self.coords, idx, q, self.dim, self.box_flat)
          if best.length() < max_k || d2 < best[best.length() - 1].1 {
            best.push((idx, d2))
            let mut pos = best.length() - 1
            while pos > 0 && best[pos - 1].1 > best[pos].1 {
              let tmp = best[pos - 1]
              best[pos - 1] = best[pos]
              best[pos] = tmp
              pos -= 1
            }
            if best.length() > max_k {
              ignore(best.pop())
            }
          }
        }
      Branch(axis, split, left, right) => {
        let qv = q.unsafe_get(axis)
        let diff = qv - split
        let (near, far) = if diff <= 0.0 { (left, right) } else { (right, left) }
        let far_d = if has_box {
          let l = self.box_flat.unsafe_get(axis)
          let d_split = axis_dist_periodic(qv, split, l)
          let d_edge = axis_dist_periodic(qv, 0.0, l)
          if d_split < d_edge { d_split } else { d_edge }
        } else {
          diff.abs()
        }
        stack.push((far, far_d * far_d))
        stack.push((near, 0.0))
      }
    }
  }
  best.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt() } })
}

///|
/// Fast unsorted radius query returning only point indices within `radius` (skips `sqrt` and sorting).
/// Ideal for crystal neighbor enumeration where exact minimum-image vectors are computed afterwards.
pub fn KdTree::radius_search_indices(
  self : KdTree,
  query : Array[Double],
  radius : Double,
) -> Array[Int] raise @numeric.NumericError {
  if query.length() != self.dim {
    raise @numeric.InvalidDimension(
      "KdTree::radius_search_indices: query dimension mismatch",
    )
  }
  if radius < 0.0 {
    return []
  }
  let r2 = radius * radius
  let hits : Array[Int] = []
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let qx = query.unsafe_get(0)
      let qy = query.unsafe_get(1)
      let qz = query.unsafe_get(2)
      for i = 0; i < self.n_points; i = i + 1 {
        if lattice_dist_sq_flat(self.coords, i * 3, qx, qy, qz, h, hi) <= r2 {
          hits.push(i)
        }
      }
      return hits
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let stack : Array[KdNode] = [self.root]
  while !stack.is_empty() {
    let cur = stack.pop().unwrap()
    match cur {
      Leaf(idxs) =>
        for idx in idxs {
          if flat_dist_sq(self.coords, idx, q, self.dim, self.box_flat) <= r2 {
            hits.push(idx)
          }
        }
      Branch(axis, split, left, right) => {
        let qv = q.unsafe_get(axis)
        let diff = qv - split
        let (near, far) = if diff <= 0.0 { (left, right) } else { (right, left) }
        stack.push(near)
        let far_d = if has_box {
          let l = self.box_flat.unsafe_get(axis)
          let d_split = axis_dist_periodic(qv, split, l)
          let d_edge = axis_dist_periodic(qv, 0.0, l)
          if d_split < d_edge { d_split } else { d_edge }
        } else {
          diff.abs()
        }
        if far_d * far_d <= r2 {
          stack.push(far)
        }
      }
    }
  }
  hits
}

///|
/// Returns all points within Euclidean (or periodic minimum-image) `radius` of `query`, sorted ascending.
pub fn KdTree::radius_search(
  self : KdTree,
  query : Array[Double],
  radius : Double,
) -> Array[Neighbor] raise @numeric.NumericError {
  if query.length() != self.dim {
    raise @numeric.InvalidDimension("KdTree::radius_search: query dimension mismatch")
  }
  if radius < 0.0 {
    return []
  }
  let r2 = radius * radius
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let qx = query.unsafe_get(0)
      let qy = query.unsafe_get(1)
      let qz = query.unsafe_get(2)
      let hits : Array[(Int, Double)] = []
      for i = 0; i < self.n_points; i = i + 1 {
        let d2 = lattice_dist_sq_flat(self.coords, i * 3, qx, qy, qz, h, hi)
        if d2 <= r2 {
          hits.push((i, d2))
        }
      }
      hits.sort_by(fn(a, b) { if a.1 < b.1 { -1 } else if a.1 > b.1 { 1 } else { 0 } })
      return hits.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt() } })
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let hits : Array[(Int, Double)] = []
  let stack : Array[KdNode] = [self.root]
  while !stack.is_empty() {
    let cur = stack.pop().unwrap()
    match cur {
      Leaf(idxs) =>
        for idx in idxs {
          let d2 = flat_dist_sq(self.coords, idx, q, self.dim, self.box_flat)
          if d2 <= r2 {
            hits.push((idx, d2))
          }
        }
      Branch(axis, split, left, right) => {
        let qv = q.unsafe_get(axis)
        let diff = qv - split
        let (near, far) = if diff <= 0.0 { (left, right) } else { (right, left) }
        stack.push(near)
        let far_d = if has_box {
          let l = self.box_flat.unsafe_get(axis)
          let d_split = axis_dist_periodic(qv, split, l)
          let d_edge = axis_dist_periodic(qv, 0.0, l)
          if d_split < d_edge { d_split } else { d_edge }
        } else {
          diff.abs()
        }
        if far_d * far_d <= r2 {
          stack.push(far)
        }
      }
    }
  }
  hits.sort_by(fn(a, b) { if a.1 < b.1 { -1 } else if a.1 > b.1 { 1 } else { 0 } })
  hits.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt() } })
}

///|
fn cross2d(o : @vector.Vec2, a : @vector.Vec2, b : @vector.Vec2) -> Double {
  (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

///|
/// 2D Convex Hull via Andrew's Monotone Chain (`O(N log N)`).
/// Returns vertex indices in counter-clockwise order.
pub fn convex_hull_2d(points : Array[@vector.Vec2]) -> Array[Int] {
  let n = points.length()
  if n <= 1 {
    return Array::makei(n, fn(i) { i })
  }
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) {
    let pa = points[a]
    let pb = points[b]
    if pa.x < pb.x {
      -1
    } else if pa.x > pb.x {
      1
    } else if pa.y < pb.y {
      -1
    } else if pa.y > pb.y {
      1
    } else {
      0
    }
  })
  let lower : Array[Int] = []
  for idx in order {
    while lower.length() >= 2 &&
      cross2d(
        points[lower[lower.length() - 2]],
        points[lower[lower.length() - 1]],
        points[idx],
      ) <=
      0.0 {
      ignore(lower.pop())
    }
    lower.push(idx)
  }
  let upper : Array[Int] = []
  for k = n - 1; k >= 0; k = k - 1 {
    let idx = order[k]
    while upper.length() >= 2 &&
      cross2d(
        points[upper[upper.length() - 2]],
        points[upper[upper.length() - 1]],
        points[idx],
      ) <=
      0.0 {
      ignore(upper.pop())
    }
    upper.push(idx)
  }
  ignore(lower.pop())
  ignore(upper.pop())
  for idx in upper {
    lower.push(idx)
  }
  lower
}

///|
/// Computes the circumcenter and squared circumradius of triangle `(a, b, c)`.
fn circumcircle(
  a : @vector.Vec2,
  b : @vector.Vec2,
  c : @vector.Vec2,
) -> (@vector.Vec2, Double)? {
  let ax = a.x
  let ay = a.y
  let bx = b.x
  let by = b.y
  let cx = c.x
  let cy = c.y
  let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
  if d.abs() <= 1.0e-18 {
    return None
  }
  let a2 = ax * ax + ay * ay
  let b2 = bx * bx + by * by
  let c2 = cx * cx + cy * cy
  let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
  let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
  let center = @vector.Vec2::new(ux, uy)
  let r2 = (ax - ux) * (ax - ux) + (ay - uy) * (ay - uy)
  Some((center, r2))
}

///|
/// Cached triangle record for sweepline Bowyer-Watson 2D Delaunay triangulation.
priv struct Tri2DCache {
  a : Int
  b : Int
  c : Int
  ux : Double
  uy : Double
  r2 : Double
  max_x : Double
  valid : Bool
}

///|
fn make_tri2d_cache(pts : Array[@vector.Vec2], a : Int, b : Int, c : Int) -> Tri2DCache {
  match circumcircle(pts.unsafe_get(a), pts.unsafe_get(b), pts.unsafe_get(c)) {
    Some((center, r2)) => {
      let r = r2.sqrt()
      { a, b, c, ux: center.x, uy: center.y, r2, max_x: center.x + r, valid: true }
    }
    None => { a, b, c, ux: 0.0, uy: 0.0, r2: 0.0, max_x: 1.0e300, valid: false }
  }
}

///|
/// 2D Delaunay Triangulation via sweepline-pruned Bowyer-Watson algorithm:
/// sorts points by `x`, caches circumcircles per triangle, retires completed triangles
/// once `p.x > cx + r`, and deduplicates cavity edges in O(E log E).
/// Returns counter-clockwise triangle index triples `(i, j, k)`.
pub fn delaunay_2d(
  points : Array[@vector.Vec2],
) -> Array[(Int, Int, Int)] raise @numeric.NumericError {
  let n = points.length()
  if n < 3 {
    raise @numeric.InvalidInput("delaunay_2d: requires at least 3 points")
  }
  let mut min_x = points[0].x
  let mut max_x = points[0].x
  let mut min_y = points[0].y
  let mut max_y = points[0].y
  for p in points {
    if p.x < min_x { min_x = p.x }
    if p.x > max_x { max_x = p.x }
    if p.y < min_y { min_y = p.y }
    if p.y > max_y { max_y = p.y }
  }
  let dx = max_x - min_x
  let dy = max_y - min_y
  let dmax = if dx > dy { dx } else { dy }
  let d_safe = if dmax > 0.0 { dmax } else { 1.0 }
  let mid_x = 0.5 * (min_x + max_x)
  let mid_y = 0.5 * (min_y + max_y)
  // Super-triangle vertices at indices n, n+1, n+2
  let pts = points.copy()
  pts.push(@vector.Vec2::new(mid_x - 20.0 * d_safe, mid_y - d_safe))
  pts.push(@vector.Vec2::new(mid_x, mid_y + 20.0 * d_safe))
  pts.push(@vector.Vec2::new(mid_x + 20.0 * d_safe, mid_y - d_safe))
  // Sort insertion order by x ascending for sweepline retirement
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(i, j) {
    let xi = points.unsafe_get(i).x
    let xj = points.unsafe_get(j).x
    if xi < xj { -1 } else if xi > xj { 1 } else { 0 }
  })
  let mut active : Array[Tri2DCache] = [make_tri2d_cache(pts, n, n + 1, n + 2)]
  let completed : Array[(Int, Int, Int)] = []
  let eps = 1.0e-12
  for oi = 0; oi < n; oi = oi + 1 {
    let pi = order.unsafe_get(oi)
    let p = pts.unsafe_get(pi)
    let px = p.x
    let py = p.y
    let edges : Array[(Int, Int, Int, Int)] = [] // (lo, hi, orig_u, orig_v)
    let next_active : Array[Tri2DCache] = []
    for tri in active {
      if tri.valid && px > tri.max_x + 1.0e-9 {
        // Circumcircle lies strictly left of all remaining points: permanently Delaunay!
        if tri.a < n && tri.b < n && tri.c < n {
          completed.push((tri.a, tri.b, tri.c))
        }
        continue
      }
      if tri.valid {
        let ddx = px - tri.ux
        let ddy = py - tri.uy
        if ddx * ddx + ddy * ddy < tri.r2 + eps {
          let e1 = if tri.a < tri.b { (tri.a, tri.b, tri.a, tri.b) } else { (tri.b, tri.a, tri.a, tri.b) }
          let e2 = if tri.b < tri.c { (tri.b, tri.c, tri.b, tri.c) } else { (tri.c, tri.b, tri.b, tri.c) }
          let e3 = if tri.c < tri.a { (tri.c, tri.a, tri.c, tri.a) } else { (tri.a, tri.c, tri.c, tri.a) }
          edges.push(e1)
          edges.push(e2)
          edges.push(e3)
          continue
        }
      }
      next_active.push(tri)
    }
    // Sort canonical edges in O(E log E) and emit boundary edges (count == 1)
    edges.sort_by(fn(x, y) {
      if x.0 != y.0 { x.0 - y.0 } else { x.1 - y.1 }
    })
    let ne = edges.length()
    let mut i = 0
    while i < ne {
      let cur = edges.unsafe_get(i)
      let mut j = i + 1
      while j < ne &&
        edges.unsafe_get(j).0 == cur.0 &&
        edges.unsafe_get(j).1 == cur.1 {
        j += 1
      }
      if j == i + 1 {
        let u = cur.2
        let v = cur.3
        if cross2d(pts.unsafe_get(u), pts.unsafe_get(v), p) >= 0.0 {
          next_active.push(make_tri2d_cache(pts, u, v, pi))
        } else {
          next_active.push(make_tri2d_cache(pts, v, u, pi))
        }
      }
      i = j
    }
    active = next_active
  }
  for tri in active {
    if tri.a < n && tri.b < n && tri.c < n {
      completed.push((tri.a, tri.b, tri.c))
    }
  }
  completed
}

///|
/// 2D Voronoi diagram dual to a Delaunay triangulation.
#derive(Debug)
pub struct Voronoi2D {
  vertices : Array[@vector.Vec2]
  ridges : Array[(Int, Int)] // pairs of Voronoi vertex indices (finite edges)
  triangles : Array[(Int, Int, Int)]
}

///|
/// Computes the 2D Voronoi diagram (circumcenter vertices and finite dual ridges) via Delaunay duality.
pub fn voronoi_2d(
  points : Array[@vector.Vec2],
) -> Voronoi2D raise @numeric.NumericError {
  let tris = delaunay_2d(points)
  let verts : Array[@vector.Vec2] = []
  for tri in tris {
    let (a, b, c) = tri
    match circumcircle(points[a], points[b], points[c]) {
      Some((center, _)) => verts.push(center)
      None => verts.push(@vector.Vec2::zero())
    }
  }
  // Two triangles sharing an undirected edge produce a finite Voronoi ridge between their circumcenters
  let ridges : Array[(Int, Int)] = []
  let nt = tris.length()
  let tri_edges = fn(t : (Int, Int, Int)) -> Array[(Int, Int)] {
    let (a, b, c) = t
    let norm = fn(u : Int, v : Int) { if u < v { (u, v) } else { (v, u) } }
    [norm(a, b), norm(b, c), norm(c, a)]
  }
  for i = 0; i < nt; i = i + 1 {
    let ei = tri_edges(tris[i])
    for j = i + 1; j < nt; j = j + 1 {
      let ej = tri_edges(tris[j])
      let mut found = false
      for e1 in ei {
        for e2 in ej {
          if e1 == e2 {
            found = true
            break
          }
        }
        if found {
          break
        }
      }
      if found {
        ridges.push((i, j))
      }
    }
  }
  { vertices: verts, ridges, triangles: tris }
}
