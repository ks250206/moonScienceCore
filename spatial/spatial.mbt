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
  index : Int32
  distance : Double
}

///|
/// Spatial KD-Tree supporting open, orthogonal-periodic, and general triclinic lattice-periodic boundaries.
/// Coordinates are stored in flat contiguous `FixedArray[Double]` (`n_points * dim`) reordered in tree-leaf
/// order, with flat array nodes for zero-allocation traversal and fast periodic lattice search.
pub struct KdTree {
  points : Array[Array[Double]]
  dim : Int32
  box : Array[Double]? // None = open or lattice; Some(L) = orthogonal periodic box lengths
  lattice : @matrix.Mat3? // Some(H) for general 3D non-orthogonal crystal lattice (columns = a, b, c)
  lattice_inv : @matrix.Mat3?
  priv n_points : Int32
  priv coords_perm : FixedArray[Double] // tree-leaf order (n * dim) for cache-local leaf scans
  priv perm : FixedArray[Int32] // tree-leaf position -> original point index
  priv box_flat : FixedArray[Double] // length dim when orthogonal periodic, else length 0
  priv node_axis : FixedArray[Int32] // >= 0: split axis, -1: leaf
  priv node_split : FixedArray[Double]
  priv node_left : FixedArray[Int32] // branch: left child index; leaf: start in perm
  priv node_right : FixedArray[Int32] // branch: right child index; leaf: end (exclusive) in perm
  priv bbox_min : FixedArray[Double] // length 3 when lattice is Some, else 0
  priv bbox_max : FixedArray[Double] // length 3 when lattice is Some, else 0
}

///|
fn wrap_coord(v : Double, box_len : Double) -> Double {
  let r = v - @math.floor(v / box_len) * box_len
  if r >= box_len {
    0.0
  } else {
    r
  }
}

///|
fn axis_dist_periodic(a : Double, b : Double, l : Double) -> Double {
  let d = (a - b).abs()
  let w = if d >= l { d - @math.floor(d / l) * l } else { d }
  if w > 0.5 * l {
    l - w
  } else {
    w
  }
}

///|
fn flat_dist_sq(
  coords : FixedArray[Double],
  idx : Int32,
  q : FixedArray[Double],
  dim : Int32,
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
      let dy = axis_dist_periodic(
        coords.unsafe_get(off + 1),
        q.unsafe_get(1),
        ly,
      )
      let dz = axis_dist_periodic(
        coords.unsafe_get(off + 2),
        q.unsafe_get(2),
        lz,
      )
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
/// In-place Hoare two-pointer Quickselect partitioning `indices[lo..hi]` around the `k`-th smallest
/// element along coordinate `axis` directly on flat packed `coords` (`O(hi - lo)` even with duplicates).
fn quickselect_axis_flat(
  coords : FixedArray[Double],
  dim : Int32,
  indices : FixedArray[Int32],
  lo_in : Int32,
  hi_in : Int32,
  k : Int32,
  axis : Int32,
) -> Unit {
  let mut lo = lo_in
  let mut hi = hi_in
  while lo < hi {
    let mid = lo + ((hi - lo) >> 1)
    let ilo = indices.unsafe_get(lo)
    let imid = indices.unsafe_get(mid)
    let ihi = indices.unsafe_get(hi)
    let vlo = coords.unsafe_get(ilo * dim + axis)
    let vmid = coords.unsafe_get(imid * dim + axis)
    let vhi = coords.unsafe_get(ihi * dim + axis)
    // Median-of-three pivot value
    let piv_val = if (vlo <= vmid && vmid <= vhi) ||
      (vhi <= vmid && vmid <= vlo) {
      vmid
    } else if (vmid <= vlo && vlo <= vhi) || (vhi <= vlo && vlo <= vmid) {
      vlo
    } else {
      vhi
    }
    let mut i = lo
    let mut j = hi
    while true {
      while coords.unsafe_get(indices.unsafe_get(i) * dim + axis) < piv_val {
        i += 1
      }
      while coords.unsafe_get(indices.unsafe_get(j) * dim + axis) > piv_val {
        j -= 1
      }
      if i >= j {
        break
      }
      let tmp = indices.unsafe_get(i)
      indices.unsafe_set(i, indices.unsafe_get(j))
      indices.unsafe_set(j, tmp)
      i += 1
      j -= 1
    }
    if k <= j {
      hi = j
    } else {
      lo = j + 1
    }
  }
}

///|
/// In-place Hoare two-pointer Quickselect on a single contiguous coordinate array `axis_vals`
/// (SoA layout for 3D KD-Tree build: zero index multiplication and 3x higher cache density).
fn quickselect_1d_soa(
  axis_vals : FixedArray[Double],
  indices : FixedArray[Int32],
  lo_in : Int32,
  hi_in : Int32,
  k : Int32,
) -> Unit {
  let mut lo = lo_in
  let mut hi = hi_in
  while lo < hi {
    let mid = lo + ((hi - lo) >> 1)
    let vlo = axis_vals.unsafe_get(indices.unsafe_get(lo))
    let vmid = axis_vals.unsafe_get(indices.unsafe_get(mid))
    let vhi = axis_vals.unsafe_get(indices.unsafe_get(hi))
    let piv_val = if (vlo <= vmid && vmid <= vhi) ||
      (vhi <= vmid && vmid <= vlo) {
      vmid
    } else if (vmid <= vlo && vlo <= vhi) || (vhi <= vlo && vlo <= vmid) {
      vlo
    } else {
      vhi
    }
    let mut i = lo
    let mut j = hi
    while true {
      while axis_vals.unsafe_get(indices.unsafe_get(i)) < piv_val {
        i += 1
      }
      while axis_vals.unsafe_get(indices.unsafe_get(j)) > piv_val {
        j -= 1
      }
      if i >= j {
        break
      }
      let tmp = indices.unsafe_get(i)
      indices.unsafe_set(i, indices.unsafe_get(j))
      indices.unsafe_set(j, tmp)
      i += 1
      j -= 1
    }
    if k <= j {
      hi = j
    } else {
      lo = j + 1
    }
  }
}

///|
fn build_kd_flat_nodes_3d(
  xs : FixedArray[Double],
  ys : FixedArray[Double],
  zs : FixedArray[Double],
  indices : FixedArray[Int32],
  lo : Int32,
  hi : Int32,
  depth : Int32,
  leaf_size : Int32,
  node_axis : Array[Int32],
  node_split : Array[Double],
  node_left : Array[Int32],
  node_right : Array[Int32],
) -> Int32 {
  let my_id = node_axis.length()
  let n = hi - lo
  if n <= leaf_size {
    node_axis.push(-1)
    node_split.push(0.0)
    node_left.push(lo)
    node_right.push(hi)
    return my_id
  }
  let axis = depth % 3
  let axis_vals = if axis == 0 { xs } else if axis == 1 { ys } else { zs }
  let mid = lo + (n >> 1)
  quickselect_1d_soa(axis_vals, indices, lo, hi - 1, mid)
  let split_val = axis_vals.unsafe_get(indices.unsafe_get(mid))
  node_axis.push(axis)
  node_split.push(split_val)
  node_left.push(0)
  node_right.push(0)
  let left_id = build_kd_flat_nodes_3d(
    xs,
    ys,
    zs,
    indices,
    lo,
    mid,
    depth + 1,
    leaf_size,
    node_axis,
    node_split,
    node_left,
    node_right,
  )
  let right_id = build_kd_flat_nodes_3d(
    xs,
    ys,
    zs,
    indices,
    mid,
    hi,
    depth + 1,
    leaf_size,
    node_axis,
    node_split,
    node_left,
    node_right,
  )
  node_left[my_id] = left_id
  node_right[my_id] = right_id
  my_id
}

///|
fn build_kd_flat_nodes(
  coords : FixedArray[Double],
  dim : Int32,
  indices : FixedArray[Int32],
  lo : Int32,
  hi : Int32,
  depth : Int32,
  leaf_size : Int32,
  node_axis : Array[Int32],
  node_split : Array[Double],
  node_left : Array[Int32],
  node_right : Array[Int32],
) -> Int32 {
  let my_id = node_axis.length()
  let n = hi - lo
  if n <= leaf_size {
    node_axis.push(-1)
    node_split.push(0.0)
    node_left.push(lo)
    node_right.push(hi)
    return my_id
  }
  let axis = depth % dim
  let mid = lo + (n >> 1)
  quickselect_axis_flat(coords, dim, indices, lo, hi - 1, mid, axis)
  let split_val = coords.unsafe_get(indices.unsafe_get(mid) * dim + axis)
  node_axis.push(axis)
  node_split.push(split_val)
  node_left.push(0)
  node_right.push(0)
  let left_id = build_kd_flat_nodes(
    coords,
    dim,
    indices,
    lo,
    mid,
    depth + 1,
    leaf_size,
    node_axis,
    node_split,
    node_left,
    node_right,
  )
  let right_id = build_kd_flat_nodes(
    coords,
    dim,
    indices,
    mid,
    hi,
    depth + 1,
    leaf_size,
    node_axis,
    node_split,
    node_left,
    node_right,
  )
  node_left[my_id] = left_id
  node_right[my_id] = right_id
  my_id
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
    b[0].x,
    b[1].x,
    b[2].x,
    b[0].y,
    b[1].y,
    b[2].y,
    b[0].z,
    b[1].z,
    b[2].z,
  )
}

///|
fn resolve_box_config(
  dim : Int32,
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
          raise @numeric.InvalidInput(
            "KdTree: periodic box lengths must be > 0",
          )
        }
        bf.unsafe_set(d, l)
      }
      (Some(ls.copy()), bf, None, None)
    }
    Lattice(h) => {
      if dim != 3 {
        raise @numeric.InvalidDimension(
          "KdTree: BoxSize::Lattice requires 3D points",
        )
      }
      let _ = h.inv()
      let h_red = lll_reduce_mat3(h)
      (None, FixedArray::make(0, 0.0), Some(h_red), Some(h_red.inv()))
    }
  }
}

///|
fn finalize_kdtree_from_wrapped(
  coords : FixedArray[Double],
  n : Int32,
  dim : Int32,
  box : Array[Double]?,
  box_flat : FixedArray[Double],
  lattice : @matrix.Mat3?,
  lattice_inv : @matrix.Mat3?,
  leaf_size : Int32,
  points : Array[Array[Double]],
) -> KdTree {
  let perm = FixedArray::makei(n, fn(i) { i })
  let est_nodes = if n / leaf_size > 1 { 2 * (n / leaf_size) + 4 } else { 4 }
  let na : Array[Int32] = Array(capacity=est_nodes)
  let ns : Array[Double] = Array(capacity=est_nodes)
  let nl : Array[Int32] = Array(capacity=est_nodes)
  let nr : Array[Int32] = Array(capacity=est_nodes)
  if dim == 3 {
    let xs = FixedArray::make(n, 0.0)
    let ys = FixedArray::make(n, 0.0)
    let zs = FixedArray::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let off = i * 3
      xs.unsafe_set(i, coords.unsafe_get(off))
      ys.unsafe_set(i, coords.unsafe_get(off + 1))
      zs.unsafe_set(i, coords.unsafe_get(off + 2))
    }
    let _ = build_kd_flat_nodes_3d(
      xs, ys, zs, perm, 0, n, 0, leaf_size, na, ns, nl, nr,
    )
  } else {
    let _ = build_kd_flat_nodes(
      coords, dim, perm, 0, n, 0, leaf_size, na, ns, nl, nr,
    )
  }
  let nn = na.length()
  let node_axis = FixedArray::makei(nn, fn(i) { na.unsafe_get(i) })
  let node_split = FixedArray::makei(nn, fn(i) { ns.unsafe_get(i) })
  let node_left = FixedArray::makei(nn, fn(i) { nl.unsafe_get(i) })
  let node_right = FixedArray::makei(nn, fn(i) { nr.unsafe_get(i) })
  let coords_perm = FixedArray::make(n * dim, 0.0)
  if dim == 3 {
    for p = 0; p < n; p = p + 1 {
      let src = perm.unsafe_get(p) * 3
      let dst = p * 3
      coords_perm.unsafe_set(dst, coords.unsafe_get(src))
      coords_perm.unsafe_set(dst + 1, coords.unsafe_get(src + 1))
      coords_perm.unsafe_set(dst + 2, coords.unsafe_get(src + 2))
    }
  } else {
    for p = 0; p < n; p = p + 1 {
      let src = perm.unsafe_get(p) * dim
      let dst = p * dim
      for d = 0; d < dim; d = d + 1 {
        coords_perm.unsafe_set(dst + d, coords.unsafe_get(src + d))
      }
    }
  }
  let (bbox_min, bbox_max) = match lattice {
    Some(_) => {
      let bmin = FixedArray::make(3, 1.0e300)
      let bmax = FixedArray::make(3, -1.0e300)
      for i = 0; i < n; i = i + 1 {
        let off = i * 3
        let x = coords.unsafe_get(off)
        let y = coords.unsafe_get(off + 1)
        let z = coords.unsafe_get(off + 2)
        if x < bmin.unsafe_get(0) {
          bmin.unsafe_set(0, x)
        }
        if x > bmax.unsafe_get(0) {
          bmax.unsafe_set(0, x)
        }
        if y < bmin.unsafe_get(1) {
          bmin.unsafe_set(1, y)
        }
        if y > bmax.unsafe_get(1) {
          bmax.unsafe_set(1, y)
        }
        if z < bmin.unsafe_get(2) {
          bmin.unsafe_set(2, z)
        }
        if z > bmax.unsafe_get(2) {
          bmax.unsafe_set(2, z)
        }
      }
      (bmin, bmax)
    }
    None => (FixedArray::make(0, 0.0), FixedArray::make(0, 0.0))
  }
  {
    points,
    dim,
    box,
    lattice,
    lattice_inv,
    n_points: n,
    coords_perm,
    perm,
    box_flat,
    node_axis,
    node_split,
    node_left,
    node_right,
    bbox_min,
    bbox_max,
  }
}

///|
/// Builds a KD-Tree directly from a flat contiguous `FixedArray[Double]` of length `n * dim`
/// (avoids allocating `n` separate coordinate arrays; ideal for crystal neighbor search).
pub fn KdTree::from_flat(
  raw_coords : FixedArray[Double],
  dim : Int32,
  boxsize~ : BoxSize = BoxSize::Open,
  leaf_size~ : Int32 = 16,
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
  finalize_kdtree_from_wrapped(
    coords,
    n,
    dim,
    box,
    box_flat,
    lattice,
    lattice_inv,
    leaf_size,
    [],
  )
}

///|
/// Builds a KD-Tree over `points` with optional periodic `boxsize` (`Open`, `Uniform(L)`, `Orthogonal(Ls)`, or `Lattice(Mat3)`).
pub fn KdTree::new(
  points : Array[Array[Double]],
  boxsize~ : BoxSize = BoxSize::Open,
  leaf_size~ : Int32 = 16,
) -> KdTree raise @numeric.NumericError {
  if points.is_empty() {
    raise @numeric.InvalidInput("KdTree::new: empty point set")
  }
  if leaf_size <= 0 {
    raise @numeric.InvalidInput("KdTree::from_flat: leaf_size must be >= 1")
  }
  let dim = points[0].length()
  if dim == 0 {
    raise @numeric.InvalidDimension("KdTree::new: 0-dimensional points")
  }
  let n = points.length()
  let (box, box_flat, lattice, lattice_inv) = resolve_box_config(dim, boxsize)
  let coords = FixedArray::make(n * dim, 0.0)
  let wrapped = Array::make(n, [])
  match (lattice, lattice_inv) {
    (Some(h), Some(hi)) =>
      for i = 0; i < n; i = i + 1 {
        let p = points.unsafe_get(i)
        if p.length() != 3 {
          raise @numeric.InvalidDimension(
            "KdTree::new: ragged point at index \{i}",
          )
        }
        let f = hi.mul_vec3(
          @vector.Vec3::new(p.unsafe_get(0), p.unsafe_get(1), p.unsafe_get(2)),
        )
        let wf = @vector.Vec3::new(
          wrap_coord(f.x, 1.0),
          wrap_coord(f.y, 1.0),
          wrap_coord(f.z, 1.0),
        )
        let c = h.mul_vec3(wf)
        let off = i * 3
        coords.unsafe_set(off, c.x)
        coords.unsafe_set(off + 1, c.y)
        coords.unsafe_set(off + 2, c.z)
        wrapped[i] = [c.x, c.y, c.z]
      }
    _ =>
      if box_flat.length() == dim {
        for i = 0; i < n; i = i + 1 {
          let p = points.unsafe_get(i)
          if p.length() != dim {
            raise @numeric.InvalidDimension(
              "KdTree::new: ragged point at index \{i}",
            )
          }
          let off = i * dim
          let row = Array::make(dim, 0.0)
          for d = 0; d < dim; d = d + 1 {
            let v = wrap_coord(p.unsafe_get(d), box_flat.unsafe_get(d))
            coords.unsafe_set(off + d, v)
            row[d] = v
          }
          wrapped[i] = row
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          let p = points.unsafe_get(i)
          if p.length() != dim {
            raise @numeric.InvalidDimension(
              "KdTree::new: ragged point at index \{i}",
            )
          }
          let off = i * dim
          for d = 0; d < dim; d = d + 1 {
            coords.unsafe_set(off + d, p.unsafe_get(d))
          }
          wrapped[i] = p.copy()
        }
      }
  }
  finalize_kdtree_from_wrapped(
    coords, n, dim, box, box_flat, lattice, lattice_inv, leaf_size, wrapped,
  )
}

///|
/// Squared Euclidean distance from 3D point `(qx, qy, qz)` to axis-aligned box `[bmin, bmax]`.
fn bbox_dist_sq_3d(
  qx : Double,
  qy : Double,
  qz : Double,
  bmin : FixedArray[Double],
  bmax : FixedArray[Double],
) -> Double {
  let mut d2 = 0.0
  let x0 = bmin.unsafe_get(0)
  let x1 = bmax.unsafe_get(0)
  if qx < x0 {
    let dx = x0 - qx
    d2 += dx * dx
  } else if qx > x1 {
    let dx = qx - x1
    d2 += dx * dx
  }
  let y0 = bmin.unsafe_get(1)
  let y1 = bmax.unsafe_get(1)
  if qy < y0 {
    let dy = y0 - qy
    d2 += dy * dy
  } else if qy > y1 {
    let dy = qy - y1
    d2 += dy * dy
  }
  let z0 = bmin.unsafe_get(2)
  let z1 = bmax.unsafe_get(2)
  if qz < z0 {
    let dz = z0 - qz
    d2 += dz * dz
  } else if qz > z1 {
    let dz = qz - z1
    d2 += dz * dz
  }
  d2
}

///|
/// Inserts `(idx, d2)` into sorted top-`max_k` list `best`, deduplicating by `idx` when `dedup` is true.
fn knn_insert_best(
  best : Array[(Int32, Double)],
  max_k : Int32,
  idx : Int32,
  d2 : Double,
  dedup : Bool,
) -> Unit {
  if best.length() == max_k && d2 >= best[max_k - 1].1 {
    return
  }
  if dedup {
    for i = 0; i < best.length(); i = i + 1 {
      if best[i].0 == idx {
        if d2 < best[i].1 {
          best[i] = (idx, d2)
          let mut pos = i
          while pos > 0 && best[pos - 1].1 > best[pos].1 {
            let tmp = best[pos - 1]
            best[pos - 1] = best[pos]
            best[pos] = tmp
            pos -= 1
          }
        }
        return
      }
    }
  }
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

///|
/// Open-space 3D Cartesian KD-tree k-NN pass accumulating into shared `best` (used by periodic Lattice queries).
fn kdtree_knn_3d_open(
  self : KdTree,
  qx : Double,
  qy : Double,
  qz : Double,
  max_k : Int32,
  best : Array[(Int32, Double)],
  st_node : FixedArray[Int32],
  st_d2 : FixedArray[Double],
  dedup : Bool,
) -> Unit {
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  st_d2.unsafe_set(0, 0.0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let min_d2 = st_d2.unsafe_get(sp)
    let worst_d2 = if best.length() == max_k {
      best[max_k - 1].1
    } else {
      1.0e300
    }
    if min_d2 > worst_d2 {
      continue
    }
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        let off = p * 3
        let dx = coords_p.unsafe_get(off) - qx
        let dy = coords_p.unsafe_get(off + 1) - qy
        let dz = coords_p.unsafe_get(off + 2) - qz
        let d2 = dx * dx + dy * dy + dz * dz
        if best.length() < max_k || d2 < best[best.length() - 1].1 {
          knn_insert_best(best, max_k, perm.unsafe_get(p), d2, dedup)
        }
      }
    } else {
      let qv = if axis == 0 { qx } else if axis == 1 { qy } else { qz }
      let diff = qv - n_split.unsafe_get(cur)
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      let far_d2 = diff * diff
      if best.length() < max_k || far_d2 <= best[max_k - 1].1 {
        st_node.unsafe_set(sp, far)
        st_d2.unsafe_set(sp, far_d2)
        sp += 1
      }
      st_node.unsafe_set(sp, near)
      st_d2.unsafe_set(sp, 0.0)
      sp += 1
    }
  }
}

///|
/// Open-space 3D Cartesian KD-tree radius pass collecting `(orig_idx, d2)` into `hits`.
fn kdtree_radius_3d_open(
  self : KdTree,
  qx : Double,
  qy : Double,
  qz : Double,
  r2 : Double,
  hits : Array[(Int32, Double)],
  st_node : FixedArray[Int32],
) -> Unit {
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        let off = p * 3
        let dx = coords_p.unsafe_get(off) - qx
        let dy = coords_p.unsafe_get(off + 1) - qy
        let dz = coords_p.unsafe_get(off + 2) - qz
        let d2 = dx * dx + dy * dy + dz * dz
        if d2 <= r2 {
          hits.push((perm.unsafe_get(p), d2))
        }
      }
    } else {
      let qv = if axis == 0 { qx } else if axis == 1 { qy } else { qz }
      let diff = qv - n_split.unsafe_get(cur)
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      if diff * diff <= r2 {
        st_node.unsafe_set(sp, far)
        sp += 1
      }
      st_node.unsafe_set(sp, near)
      sp += 1
    }
  }
}

///|
/// Open-space 3D Cartesian KD-tree radius pass collecting only indices into `hits`.
fn kdtree_radius_indices_3d_open(
  self : KdTree,
  qx : Double,
  qy : Double,
  qz : Double,
  r2 : Double,
  hits : Array[Int32],
  st_node : FixedArray[Int32],
) -> Unit {
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        let off = p * 3
        let dx = coords_p.unsafe_get(off) - qx
        let dy = coords_p.unsafe_get(off + 1) - qy
        let dz = coords_p.unsafe_get(off + 2) - qz
        if dx * dx + dy * dy + dz * dz <= r2 {
          hits.push(perm.unsafe_get(p))
        }
      }
    } else {
      let qv = if axis == 0 { qx } else if axis == 1 { qy } else { qz }
      let diff = qv - n_split.unsafe_get(cur)
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      if diff * diff <= r2 {
        st_node.unsafe_set(sp, far)
        sp += 1
      }
      st_node.unsafe_set(sp, near)
      sp += 1
    }
  }
}

///|
/// Wraps a 3D query point into the reduced lattice cell `[0, 1)^3` in Cartesian coordinates.
fn wrap_lattice_query(
  query : Array[Double],
  h : @matrix.Mat3,
  hi : @matrix.Mat3,
) -> (Double, Double, Double) {
  let f = hi.mul_vec3(
    @vector.Vec3::new(
      query.unsafe_get(0),
      query.unsafe_get(1),
      query.unsafe_get(2),
    ),
  )
  let c = h.mul_vec3(
    @vector.Vec3::new(
      wrap_coord(f.x, 1.0),
      wrap_coord(f.y, 1.0),
      wrap_coord(f.z, 1.0),
    ),
  )
  (c.x, c.y, c.z)
}

///|
/// Finds the `k` nearest neighbors to `query`, sorted ascending by distance.
pub fn KdTree::knn(
  self : KdTree,
  query : Array[Double],
  k : Int32,
) -> Array[Neighbor] raise @numeric.NumericError {
  if query.length() != self.dim {
    raise @numeric.InvalidDimension("KdTree::knn: query dimension mismatch")
  }
  if k <= 0 {
    return []
  }
  let n = self.n_points
  let max_k = if k < n { k } else { n }
  let st_node = FixedArray::make(64, 0)
  let st_d2 = FixedArray::make(64, 0.0)
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let (q0x, q0y, q0z) = wrap_lattice_query(query, h, hi)
      let best : Array[(Int32, Double)] = []
      // Query central cell (0,0,0) first to tighten best_d2 immediately
      kdtree_knn_3d_open(
        self, q0x, q0y, q0z, max_k, best, st_node, st_d2, false,
      )
      // Query remaining 26 periodic shifts, pruning any shift whose AABB distance exceeds worst_d2
      let bmin = self.bbox_min
      let bmax = self.bbox_max
      for sx = -1; sx <= 1; sx = sx + 1 {
        let fx = sx.to_double()
        for sy = -1; sy <= 1; sy = sy + 1 {
          let fy = sy.to_double()
          for sz = -1; sz <= 1; sz = sz + 1 {
            if sx == 0 && sy == 0 && sz == 0 {
              continue
            }
            let fz = sz.to_double()
            let qs_x = q0x - (h.m00 * fx + h.m01 * fy + h.m02 * fz)
            let qs_y = q0y - (h.m10 * fx + h.m11 * fy + h.m12 * fz)
            let qs_z = q0z - (h.m20 * fx + h.m21 * fy + h.m22 * fz)
            let worst_d2 = if best.length() == max_k {
              best[max_k - 1].1
            } else {
              1.0e300
            }
            if bbox_dist_sq_3d(qs_x, qs_y, qs_z, bmin, bmax) > worst_d2 {
              continue
            }
            kdtree_knn_3d_open(
              self, qs_x, qs_y, qs_z, max_k, best, st_node, st_d2, true,
            )
          }
        }
      }
      return best.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  if self.dim == 3 && !has_box {
    let best : Array[(Int32, Double)] = []
    kdtree_knn_3d_open(
      self,
      query.unsafe_get(0),
      query.unsafe_get(1),
      query.unsafe_get(2),
      max_k,
      best,
      st_node,
      st_d2,
      false,
    )
    return best.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
  }
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let best : Array[(Int32, Double)] = []
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  st_d2.unsafe_set(0, 0.0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let min_d2 = st_d2.unsafe_get(sp)
    let worst_d2 = if best.length() == max_k {
      best[max_k - 1].1
    } else {
      1.0e300
    }
    if min_d2 > worst_d2 {
      continue
    }
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        let d2 = flat_dist_sq(coords_p, p, q, self.dim, self.box_flat)
        if best.length() < max_k || d2 < best[best.length() - 1].1 {
          knn_insert_best(best, max_k, perm.unsafe_get(p), d2, false)
        }
      }
    } else {
      let qv = q.unsafe_get(axis)
      let split = n_split.unsafe_get(cur)
      let diff = qv - split
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      let far_d = if has_box {
        let l = self.box_flat.unsafe_get(axis)
        let d_split = axis_dist_periodic(qv, split, l)
        let d_edge = axis_dist_periodic(qv, 0.0, l)
        if d_split < d_edge {
          d_split
        } else {
          d_edge
        }
      } else {
        diff.abs()
      }
      st_node.unsafe_set(sp, far)
      st_d2.unsafe_set(sp, far_d * far_d)
      sp += 1
      st_node.unsafe_set(sp, near)
      st_d2.unsafe_set(sp, 0.0)
      sp += 1
    }
  }
  best.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
}

///|
/// Fast unsorted radius query returning only point indices within `radius` (skips `sqrt` and sorting).
/// Ideal for crystal neighbor enumeration where exact minimum-image vectors are computed afterwards.
pub fn KdTree::radius_search_indices(
  self : KdTree,
  query : Array[Double],
  radius : Double,
) -> Array[Int32] raise @numeric.NumericError {
  if query.length() != self.dim {
    raise @numeric.InvalidDimension(
      "KdTree::radius_search_indices: query dimension mismatch",
    )
  }
  if radius < 0.0 {
    return []
  }
  let r2 = radius * radius
  let hits : Array[Int32] = []
  let st_node = FixedArray::make(64, 0)
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let (q0x, q0y, q0z) = wrap_lattice_query(query, h, hi)
      let bmin = self.bbox_min
      let bmax = self.bbox_max
      let mut shifts_visited = 0
      for sx = -1; sx <= 1; sx = sx + 1 {
        let fx = sx.to_double()
        for sy = -1; sy <= 1; sy = sy + 1 {
          let fy = sy.to_double()
          for sz = -1; sz <= 1; sz = sz + 1 {
            let fz = sz.to_double()
            let qs_x = q0x - (h.m00 * fx + h.m01 * fy + h.m02 * fz)
            let qs_y = q0y - (h.m10 * fx + h.m11 * fy + h.m12 * fz)
            let qs_z = q0z - (h.m20 * fx + h.m21 * fy + h.m22 * fz)
            if bbox_dist_sq_3d(qs_x, qs_y, qs_z, bmin, bmax) > r2 {
              continue
            }
            shifts_visited += 1
            kdtree_radius_indices_3d_open(
              self, qs_x, qs_y, qs_z, r2, hits, st_node,
            )
          }
        }
      }
      if shifts_visited > 1 && hits.length() > 1 {
        hits.sort()
        let unique : Array[Int32] = [hits[0]]
        for i = 1; i < hits.length(); i = i + 1 {
          if hits[i] != hits[i - 1] {
            unique.push(hits[i])
          }
        }
        return unique
      }
      return hits
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  if self.dim == 3 && !has_box {
    kdtree_radius_indices_3d_open(
      self,
      query.unsafe_get(0),
      query.unsafe_get(1),
      query.unsafe_get(2),
      r2,
      hits,
      st_node,
    )
    return hits
  }
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        if flat_dist_sq(coords_p, p, q, self.dim, self.box_flat) <= r2 {
          hits.push(perm.unsafe_get(p))
        }
      }
    } else {
      let qv = q.unsafe_get(axis)
      let split = n_split.unsafe_get(cur)
      let diff = qv - split
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      let far_d = if has_box {
        let l = self.box_flat.unsafe_get(axis)
        let d_split = axis_dist_periodic(qv, split, l)
        let d_edge = axis_dist_periodic(qv, 0.0, l)
        if d_split < d_edge {
          d_split
        } else {
          d_edge
        }
      } else {
        diff.abs()
      }
      if far_d * far_d <= r2 {
        st_node.unsafe_set(sp, far)
        sp += 1
      }
      st_node.unsafe_set(sp, near)
      sp += 1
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
    raise @numeric.InvalidDimension(
      "KdTree::radius_search: query dimension mismatch",
    )
  }
  if radius < 0.0 {
    return []
  }
  let r2 = radius * radius
  let st_node = FixedArray::make(64, 0)
  match (self.lattice, self.lattice_inv) {
    (Some(h), Some(hi)) => {
      let (q0x, q0y, q0z) = wrap_lattice_query(query, h, hi)
      let bmin = self.bbox_min
      let bmax = self.bbox_max
      let raw_hits : Array[(Int32, Double)] = []
      let mut shifts_visited = 0
      for sx = -1; sx <= 1; sx = sx + 1 {
        let fx = sx.to_double()
        for sy = -1; sy <= 1; sy = sy + 1 {
          let fy = sy.to_double()
          for sz = -1; sz <= 1; sz = sz + 1 {
            let fz = sz.to_double()
            let qs_x = q0x - (h.m00 * fx + h.m01 * fy + h.m02 * fz)
            let qs_y = q0y - (h.m10 * fx + h.m11 * fy + h.m12 * fz)
            let qs_z = q0z - (h.m20 * fx + h.m21 * fy + h.m22 * fz)
            if bbox_dist_sq_3d(qs_x, qs_y, qs_z, bmin, bmax) > r2 {
              continue
            }
            shifts_visited += 1
            kdtree_radius_3d_open(self, qs_x, qs_y, qs_z, r2, raw_hits, st_node)
          }
        }
      }
      let hits = if shifts_visited > 1 && raw_hits.length() > 1 {
        raw_hits.sort_by(fn(a, b) {
          if a.0 != b.0 {
            a.0 - b.0
          } else if a.1 < b.1 {
            -1
          } else if a.1 > b.1 {
            1
          } else {
            0
          }
        })
        let dedup : Array[(Int32, Double)] = [raw_hits[0]]
        for i = 1; i < raw_hits.length(); i = i + 1 {
          if raw_hits[i].0 != raw_hits[i - 1].0 {
            dedup.push(raw_hits[i])
          }
        }
        dedup
      } else {
        raw_hits
      }
      hits.sort_by(fn(a, b) {
        if a.1 < b.1 {
          -1
        } else if a.1 > b.1 {
          1
        } else {
          0
        }
      })
      return hits.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
    }
    _ => ()
  }
  let has_box = self.box_flat.length() == self.dim
  let hits : Array[(Int32, Double)] = []
  if self.dim == 3 && !has_box {
    kdtree_radius_3d_open(
      self,
      query.unsafe_get(0),
      query.unsafe_get(1),
      query.unsafe_get(2),
      r2,
      hits,
      st_node,
    )
    hits.sort_by(fn(a, b) {
      if a.1 < b.1 {
        -1
      } else if a.1 > b.1 {
        1
      } else {
        0
      }
    })
    return hits.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
  }
  let q = FixedArray::makei(self.dim, fn(d) {
    if has_box {
      wrap_coord(query.unsafe_get(d), self.box_flat.unsafe_get(d))
    } else {
      query.unsafe_get(d)
    }
  })
  let coords_p = self.coords_perm
  let perm = self.perm
  let n_axis = self.node_axis
  let n_split = self.node_split
  let n_left = self.node_left
  let n_right = self.node_right
  st_node.unsafe_set(0, 0)
  let mut sp = 1
  while sp > 0 {
    sp -= 1
    let cur = st_node.unsafe_get(sp)
    let axis = n_axis.unsafe_get(cur)
    if axis < 0 {
      let lo = n_left.unsafe_get(cur)
      let hi = n_right.unsafe_get(cur)
      for p = lo; p < hi; p = p + 1 {
        let d2 = flat_dist_sq(coords_p, p, q, self.dim, self.box_flat)
        if d2 <= r2 {
          hits.push((perm.unsafe_get(p), d2))
        }
      }
    } else {
      let qv = q.unsafe_get(axis)
      let split = n_split.unsafe_get(cur)
      let diff = qv - split
      let (near, far) = if diff <= 0.0 {
        (n_left.unsafe_get(cur), n_right.unsafe_get(cur))
      } else {
        (n_right.unsafe_get(cur), n_left.unsafe_get(cur))
      }
      let far_d = if has_box {
        let l = self.box_flat.unsafe_get(axis)
        let d_split = axis_dist_periodic(qv, split, l)
        let d_edge = axis_dist_periodic(qv, 0.0, l)
        if d_split < d_edge {
          d_split
        } else {
          d_edge
        }
      } else {
        diff.abs()
      }
      if far_d * far_d <= r2 {
        st_node.unsafe_set(sp, far)
        sp += 1
      }
      st_node.unsafe_set(sp, near)
      sp += 1
    }
  }
  hits.sort_by(fn(a, b) {
    if a.1 < b.1 {
      -1
    } else if a.1 > b.1 {
      1
    } else {
      0
    }
  })
  hits.map(fn(pair) { { index: pair.0, distance: pair.1.sqrt(), } })
}

///|
fn cross2d(o : @vector.Vec2, a : @vector.Vec2, b : @vector.Vec2) -> Double {
  (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

///|
/// 2D Convex Hull via Andrew's Monotone Chain (`O(N log N)`).
/// Returns vertex indices in counter-clockwise order.
pub fn convex_hull_2d(points : Array[@vector.Vec2]) -> Array[Int32] {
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
  let lower : Array[Int32] = []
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
  let upper : Array[Int32] = []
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
/// 2D Delaunay Triangulation via sweepline-pruned Bowyer-Watson algorithm on flat SoA arrays:
/// sorts points by `x`, caches circumcircles per triangle in flat unboxed arrays, uses in-place
/// swap-remove (zero copying of surviving triangles) and retires completed triangles once `p.x > cx + r`.
/// Returns counter-clockwise triangle index triples `(i, j, k)`.
pub fn delaunay_2d(
  points : Array[@vector.Vec2],
) -> Array[(Int32, Int32, Int32)] raise @numeric.NumericError {
  let n = points.length()
  if n < 3 {
    raise @numeric.InvalidInput("delaunay_2d: requires at least 3 points")
  }
  let mut min_x = points[0].x
  let mut max_x = points[0].x
  let mut min_y = points[0].y
  let mut max_y = points[0].y
  for p in points {
    if p.x < min_x {
      min_x = p.x
    }
    if p.x > max_x {
      max_x = p.x
    }
    if p.y < min_y {
      min_y = p.y
    }
    if p.y > max_y {
      max_y = p.y
    }
  }
  let dx = max_x - min_x
  let dy = max_y - min_y
  let dmax = if dx > dy { dx } else { dy }
  let d_safe = if dmax > 0.0 { dmax } else { 1.0 }
  let mid_x = 0.5 * (min_x + max_x)
  let mid_y = 0.5 * (min_y + max_y)
  // Flat coordinate arrays including 3 super-triangle vertices at indices n, n+1, n+2
  let px_arr = FixedArray::make(n + 3, 0.0)
  let py_arr = FixedArray::make(n + 3, 0.0)
  for i = 0; i < n; i = i + 1 {
    let pt = points.unsafe_get(i)
    px_arr.unsafe_set(i, pt.x)
    py_arr.unsafe_set(i, pt.y)
  }
  px_arr.unsafe_set(n, mid_x - 20.0 * d_safe)
  py_arr.unsafe_set(n, mid_y - d_safe)
  px_arr.unsafe_set(n + 1, mid_x)
  py_arr.unsafe_set(n + 1, mid_y + 20.0 * d_safe)
  px_arr.unsafe_set(n + 2, mid_x + 20.0 * d_safe)
  py_arr.unsafe_set(n + 2, mid_y - d_safe)
  // Sort insertion order by x ascending for sweepline retirement
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(i, j) {
    let xi = px_arr.unsafe_get(i)
    let xj = px_arr.unsafe_get(j)
    if xi < xj {
      -1
    } else if xi > xj {
      1
    } else {
      0
    }
  })
  // Flat SoA active triangle storage with in-place swap-remove (no per-point copying)
  let cap = 2 * n + 16
  let ta : Array[Int32] = Array(capacity=cap)
  let tb : Array[Int32] = Array(capacity=cap)
  let tc : Array[Int32] = Array(capacity=cap)
  let tux : Array[Double] = Array(capacity=cap)
  let tuy : Array[Double] = Array(capacity=cap)
  let tr2 : Array[Double] = Array(capacity=cap)
  let tmax_x : Array[Double] = Array(capacity=cap)
  let tvalid : Array[Bool] = Array(capacity=cap)
  let mut n_act = 0
  let push_tri = fn(a : Int32, b : Int32, c : Int32) {
    let ax = px_arr.unsafe_get(a)
    let ay = py_arr.unsafe_get(a)
    let bx = px_arr.unsafe_get(b)
    let by = py_arr.unsafe_get(b)
    let cx = px_arr.unsafe_get(c)
    let cy = py_arr.unsafe_get(c)
    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    let (ux, uy, r2, mx, valid) = if d.abs() <= 1.0e-18 {
      (0.0, 0.0, 0.0, 1.0e300, false)
    } else {
      let a2 = ax * ax + ay * ay
      let b2 = bx * bx + by * by
      let c2 = cx * cx + cy * cy
      let ux0 = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
      let uy0 = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
      let rr2 = (ax - ux0) * (ax - ux0) + (ay - uy0) * (ay - uy0)
      (ux0, uy0, rr2, ux0 + rr2.sqrt(), true)
    }
    if n_act < ta.length() {
      ta[n_act] = a
      tb[n_act] = b
      tc[n_act] = c
      tux[n_act] = ux
      tuy[n_act] = uy
      tr2[n_act] = r2
      tmax_x[n_act] = mx
      tvalid[n_act] = valid
    } else {
      ta.push(a)
      tb.push(b)
      tc.push(c)
      tux.push(ux)
      tuy.push(uy)
      tr2.push(r2)
      tmax_x.push(mx)
      tvalid.push(valid)
    }
    n_act += 1
  }
  push_tri(n, n + 1, n + 2)
  let completed : Array[(Int32, Int32, Int32)] = Array(capacity=2 * n)
  // Reusable edge scratch arrays (unboxed) for cavity boundary extraction
  let elo : Array[Int32] = Array(capacity=64)
  let ehi : Array[Int32] = Array(capacity=64)
  let eu : Array[Int32] = Array(capacity=64)
  let ev : Array[Int32] = Array(capacity=64)
  let eps = 1.0e-12
  for oi = 0; oi < n; oi = oi + 1 {
    let pi = order.unsafe_get(oi)
    let px = px_arr.unsafe_get(pi)
    let py = py_arr.unsafe_get(pi)
    let mut ne = 0
    let mut idx = 0
    while idx < n_act {
      let valid = tvalid.unsafe_get(idx)
      if valid && px > tmax_x.unsafe_get(idx) + 1.0e-9 {
        let a = ta.unsafe_get(idx)
        let b = tb.unsafe_get(idx)
        let c = tc.unsafe_get(idx)
        if a < n && b < n && c < n {
          completed.push((a, b, c))
        }
        // Swap-remove active[idx]
        n_act -= 1
        if idx < n_act {
          ta[idx] = ta.unsafe_get(n_act)
          tb[idx] = tb.unsafe_get(n_act)
          tc[idx] = tc.unsafe_get(n_act)
          tux[idx] = tux.unsafe_get(n_act)
          tuy[idx] = tuy.unsafe_get(n_act)
          tr2[idx] = tr2.unsafe_get(n_act)
          tmax_x[idx] = tmax_x.unsafe_get(n_act)
          tvalid[idx] = tvalid.unsafe_get(n_act)
        }
        continue
      }
      if valid {
        let ddx = px - tux.unsafe_get(idx)
        let ddy = py - tuy.unsafe_get(idx)
        if ddx * ddx + ddy * ddy < tr2.unsafe_get(idx) + eps {
          let a = ta.unsafe_get(idx)
          let b = tb.unsafe_get(idx)
          let c = tc.unsafe_get(idx)
          // Push 3 edges into reusable scratch buffers
          let add_edge = fn(u : Int32, v : Int32) {
            let lo = if u < v { u } else { v }
            let hi = if u < v { v } else { u }
            if ne < elo.length() {
              elo[ne] = lo
              ehi[ne] = hi
              eu[ne] = u
              ev[ne] = v
            } else {
              elo.push(lo)
              ehi.push(hi)
              eu.push(u)
              ev.push(v)
            }
            ne += 1
          }
          add_edge(a, b)
          add_edge(b, c)
          add_edge(c, a)
          // Swap-remove active[idx]
          n_act -= 1
          if idx < n_act {
            ta[idx] = ta.unsafe_get(n_act)
            tb[idx] = tb.unsafe_get(n_act)
            tc[idx] = tc.unsafe_get(n_act)
            tux[idx] = tux.unsafe_get(n_act)
            tuy[idx] = tuy.unsafe_get(n_act)
            tr2[idx] = tr2.unsafe_get(n_act)
            tmax_x[idx] = tmax_x.unsafe_get(n_act)
            tvalid[idx] = tvalid.unsafe_get(n_act)
          }
          continue
        }
      }
      idx += 1
    }
    // Sort cavity edges in-place (insertion sort for tiny cavities, comb/shell sort for larger)
    if ne <= 32 {
      for i = 1; i < ne; i = i + 1 {
        let klo = elo.unsafe_get(i)
        let khi = ehi.unsafe_get(i)
        let ku = eu.unsafe_get(i)
        let kv = ev.unsafe_get(i)
        let mut j = i - 1
        while j >= 0 &&
              (
                elo.unsafe_get(j) > klo ||
                (elo.unsafe_get(j) == klo && ehi.unsafe_get(j) > khi)
              ) {
          elo[j + 1] = elo.unsafe_get(j)
          ehi[j + 1] = ehi.unsafe_get(j)
          eu[j + 1] = eu.unsafe_get(j)
          ev[j + 1] = ev.unsafe_get(j)
          j -= 1
        }
        elo[j + 1] = klo
        ehi[j + 1] = khi
        eu[j + 1] = ku
        ev[j + 1] = kv
      }
    } else {
      let mut gap = ne / 2
      while gap > 0 {
        for i = gap; i < ne; i = i + 1 {
          let klo = elo.unsafe_get(i)
          let khi = ehi.unsafe_get(i)
          let ku = eu.unsafe_get(i)
          let kv = ev.unsafe_get(i)
          let mut j = i - gap
          while j >= 0 &&
                (
                  elo.unsafe_get(j) > klo ||
                  (elo.unsafe_get(j) == klo && ehi.unsafe_get(j) > khi)
                ) {
            elo[j + gap] = elo.unsafe_get(j)
            ehi[j + gap] = ehi.unsafe_get(j)
            eu[j + gap] = eu.unsafe_get(j)
            ev[j + gap] = ev.unsafe_get(j)
            j -= gap
          }
          elo[j + gap] = klo
          ehi[j + gap] = khi
          eu[j + gap] = ku
          ev[j + gap] = kv
        }
        gap = gap / 2
      }
    }
    let mut i = 0
    while i < ne {
      let clo = elo.unsafe_get(i)
      let chi = ehi.unsafe_get(i)
      let mut j = i + 1
      while j < ne && elo.unsafe_get(j) == clo && ehi.unsafe_get(j) == chi {
        j += 1
      }
      if j == i + 1 {
        let u = eu.unsafe_get(i)
        let v = ev.unsafe_get(i)
        let cr = (px_arr.unsafe_get(v) - px_arr.unsafe_get(u)) *
          (py - py_arr.unsafe_get(u)) -
          (py_arr.unsafe_get(v) - py_arr.unsafe_get(u)) *
          (px - px_arr.unsafe_get(u))
        if cr >= 0.0 {
          push_tri(u, v, pi)
        } else {
          push_tri(v, u, pi)
        }
      }
      i = j
    }
  }
  for idx = 0; idx < n_act; idx = idx + 1 {
    let a = ta.unsafe_get(idx)
    let b = tb.unsafe_get(idx)
    let c = tc.unsafe_get(idx)
    if a < n && b < n && c < n {
      completed.push((a, b, c))
    }
  }
  completed
}

///|
/// 2D Voronoi diagram dual to a Delaunay triangulation.
#derive(Debug)
pub struct Voronoi2D {
  vertices : Array[@vector.Vec2]
  ridges : Array[(Int32, Int32)] // pairs of Voronoi vertex indices (finite edges)
  triangles : Array[(Int32, Int32, Int32)]
}

///|
/// Computes the 2D Voronoi diagram (circumcenter vertices and finite dual ridges) via Delaunay duality.
/// Finds shared triangle edges in O(T log T) by sorting canonical `(min(u,v), max(u,v), tri_idx)` triples.
pub fn voronoi_2d(
  points : Array[@vector.Vec2],
) -> Voronoi2D raise @numeric.NumericError {
  let tris = delaunay_2d(points)
  let nt = tris.length()
  let verts : Array[@vector.Vec2] = Array(capacity=nt)
  let edge_list : Array[(Int32, Int32, Int32)] = Array(capacity=3 * nt)
  for i = 0; i < nt; i = i + 1 {
    let (a, b, c) = tris.unsafe_get(i)
    match circumcircle(points[a], points[b], points[c]) {
      Some((center, _)) => verts.push(center)
      None => verts.push(@vector.Vec2::zero())
    }
    edge_list.push(if a < b { (a, b, i) } else { (b, a, i) })
    edge_list.push(if b < c { (b, c, i) } else { (c, b, i) })
    edge_list.push(if c < a { (c, a, i) } else { (a, c, i) })
  }
  edge_list.sort_by(fn(x, y) {
    if x.0 != y.0 {
      x.0 - y.0
    } else if x.1 != y.1 {
      x.1 - y.1
    } else {
      x.2 - y.2
    }
  })
  let ridges : Array[(Int32, Int32)] = []
  let ne = edge_list.length()
  let mut k = 0
  while k + 1 < ne {
    let e0 = edge_list.unsafe_get(k)
    let e1 = edge_list.unsafe_get(k + 1)
    if e0.0 == e1.0 && e0.1 == e1.1 {
      ridges.push((e0.2, e1.2))
      k += 2
    } else {
      k += 1
    }
  }
  { vertices: verts, ridges, triangles: tris, }
}
