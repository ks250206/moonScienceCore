///|
/// 3D Computational Geometry: 3D Convex Hull (incremental) and
/// 3D Delaunay Tetrahedralization (Bowyer-Watson).

///|
/// Result of 3D convex hull computation:
/// - `vertices`: sorted unique hull vertex indices into the input `points` array
/// - `faces`: outward-oriented triangular faces `(i, j, k)`
/// - `area`: total surface area of the convex hull
/// - `volume`: enclosed volume of the convex hull
#derive(Debug)
pub struct ConvexHull3D {
  vertices : Array[Int]
  faces : Array[(Int, Int, Int)]
  area : Double
  volume : Double
}

///|
/// Six times the signed volume of tetrahedron `(a, b, c, d)`:
/// `((b - a) x (c - a)) . (d - a)`.
fn orient3d(
  a : @vector.Vec3,
  b : @vector.Vec3,
  c : @vector.Vec3,
  d : @vector.Vec3,
) -> Double {
  (b - a).cross(c - a).dot(d - a)
}

///|
/// Outward normal vector `(b - a) x (c - a)` of triangle `(a, b, c)`.
fn face_normal(
  a : @vector.Vec3,
  b : @vector.Vec3,
  c : @vector.Vec3,
) -> @vector.Vec3 {
  (b - a).cross(c - a)
}

///|
/// Construct a face `(i, j, k)` oriented away from an interior reference point `ref_pt`.
fn orient_face_away(
  pts : Array[@vector.Vec3],
  i : Int,
  j : Int,
  k : Int,
  ref_pt : @vector.Vec3,
) -> (Int, Int, Int) {
  let n = face_normal(pts[i], pts[j], pts[k])
  if n.dot(ref_pt - pts[i]) > 0.0 {
    (i, k, j)
  } else {
    (i, j, k)
  }
}

///|
/// 3D Convex Hull via exact incremental horizon algorithm.
/// Returns outward-oriented triangular faces, unique hull vertex indices,
/// surface area, and enclosed volume.
pub fn convex_hull_3d(
  points : Array[@vector.Vec3],
) -> ConvexHull3D raise @numeric.NumericError {
  let n = points.length()
  if n < 4 {
    raise @numeric.InvalidInput("convex_hull_3d: need at least 4 points")
  }
  // 1. Find initial non-degenerate seed tetrahedron (i0, i1, i2, i3)
  let mut i0 = 0
  for i = 1; i < n; i = i + 1 {
    if points[i].x < points[i0].x ||
      (points[i].x == points[i0].x && points[i].y < points[i0].y) {
      i0 = i
    }
  }
  let mut i1 = -1
  let mut max_d2 = -1.0
  for i = 0; i < n; i = i + 1 {
    if i == i0 {
      continue
    }
    let d2 = (points[i] - points[i0]).norm_sq()
    if d2 > max_d2 {
      max_d2 = d2
      i1 = i
    }
  }
  if i1 < 0 || max_d2 <= 1.0e-24 {
    raise @numeric.InvalidInput("convex_hull_3d: degenerate point set")
  }
  let e01 = points[i1] - points[i0]
  let mut i2 = -1
  let mut max_area2 = -1.0
  for i = 0; i < n; i = i + 1 {
    if i == i0 || i == i1 {
      continue
    }
    let a2 = e01.cross(points[i] - points[i0]).norm_sq()
    if a2 > max_area2 {
      max_area2 = a2
      i2 = i
    }
  }
  if i2 < 0 || max_area2 <= 1.0e-24 {
    raise @numeric.InvalidInput("convex_hull_3d: points are collinear")
  }
  let mut i3 = -1
  let mut max_vol6 = -1.0
  for i = 0; i < n; i = i + 1 {
    if i == i0 || i == i1 || i == i2 {
      continue
    }
    let v6 = orient3d(points[i0], points[i1], points[i2], points[i]).abs()
    if v6 > max_vol6 {
      max_vol6 = v6
      i3 = i
    }
  }
  if i3 < 0 || max_vol6 <= 1.0e-18 {
    raise @numeric.InvalidInput("convex_hull_3d: points are coplanar")
  }
  let center = (points[i0] + points[i1] + points[i2] + points[i3]).scale(0.25)
  let mut faces : Array[(Int, Int, Int)] = [
    orient_face_away(points, i0, i1, i2, center),
    orient_face_away(points, i0, i1, i3, center),
    orient_face_away(points, i1, i2, i3, center),
    orient_face_away(points, i2, i0, i3, center),
  ]
  let scale = max_d2.sqrt()
  let eps = 1.0e-11 * scale * scale * scale
  // 2. Incrementally add remaining points
  for p = 0; p < n; p = p + 1 {
    if p == i0 || p == i1 || p == i2 || p == i3 {
      continue
    }
    let pt = points[p]
    let visible : Array[(Int, Int, Int)] = []
    let kept : Array[(Int, Int, Int)] = []
    for f in faces {
      let nrm = face_normal(points[f.0], points[f.1], points[f.2])
      if nrm.dot(pt - points[f.0]) > eps {
        visible.push(f)
      } else {
        kept.push(f)
      }
    }
    if visible.is_empty() {
      continue
    }
    // Collect directed horizon edges: edges (u, v) in visible whose reverse (v, u) is not in visible
    let vis_edges : Array[(Int, Int)] = []
    for f in visible {
      vis_edges.push((f.0, f.1))
      vis_edges.push((f.1, f.2))
      vis_edges.push((f.2, f.0))
    }
    for e in vis_edges {
      let mut has_twin = false
      for o in vis_edges {
        if o.0 == e.1 && o.1 == e.0 {
          has_twin = true
          break
        }
      }
      if !has_twin {
        kept.push((e.0, e.1, p))
      }
    }
    faces = kept
  }
  // 3. Gather unique vertices, surface area, and enclosed volume
  let used = Array::make(n, false)
  let mut area = 0.0
  let mut vol6 = 0.0
  for f in faces {
    used[f.0] = true
    used[f.1] = true
    used[f.2] = true
    let pa = points[f.0]
    let pb = points[f.1]
    let pc = points[f.2]
    area += 0.5 * (pb - pa).cross(pc - pa).norm()
    vol6 += pa.dot(pb.cross(pc))
  }
  let vertices : Array[Int] = []
  for i = 0; i < n; i = i + 1 {
    if used[i] {
      vertices.push(i)
    }
  }
  { vertices, faces, area, volume: (vol6 / 6.0).abs() }
}

///|
/// Ensure tetrahedron `(i, j, k, l)` has positive signed volume (`orient3d > 0`).
fn orient_tet_positive(
  pts : Array[@vector.Vec3],
  i : Int,
  j : Int,
  k : Int,
  l : Int,
) -> (Int, Int, Int, Int) {
  if orient3d(pts[i], pts[j], pts[k], pts[l]) < 0.0 {
    (i, k, j, l)
  } else {
    (i, j, k, l)
  }
}

///|
/// Canonical unordered triple key for triangular face matching in 3D Bowyer-Watson.
fn sorted_face_key(a : Int, b : Int, c : Int) -> (Int, Int, Int) {
  let mut x = a
  let mut y = b
  let mut z = c
  if x > y { let t = x; x = y; y = t }
  if y > z { let t = y; y = z; z = t }
  if x > y { let t = x; x = y; y = t }
  (x, y, z)
}

///|
/// Cached tetrahedron record storing precomputed circumsphere `(ox, oy, oz, r2, max_x)`
/// for sweepline-pruned 3D Bowyer-Watson tetrahedralization.
priv struct Tet3DCache {
  a : Int
  b : Int
  c : Int
  d : Int
  ox : Double
  oy : Double
  oz : Double
  r2 : Double
  max_x : Double
  valid : Bool
}

///|
fn make_tet3d_cache(
  pts : Array[@vector.Vec3],
  i : Int,
  j : Int,
  k : Int,
  l : Int,
) -> Tet3DCache {
  let (a, b, c, d) = orient_tet_positive(pts, i, j, k, l)
  let pa = pts.unsafe_get(a)
  let u = pts.unsafe_get(b) - pa
  let v = pts.unsafe_get(c) - pa
  let w = pts.unsafe_get(d) - pa
  let det = u.dot(v.cross(w))
  if det.abs() <= 1.0e-30 {
    return { a, b, c, d, ox: 0.0, oy: 0.0, oz: 0.0, r2: 0.0, max_x: 1.0e300, valid: false }
  }
  let num = v.cross(w).scale(u.norm_sq()) +
    w.cross(u).scale(v.norm_sq()) +
    u.cross(v).scale(w.norm_sq())
  let o = num.scale(0.5 / det)
  let r2 = o.norm_sq()
  let ox = pa.x + o.x
  let oy = pa.y + o.y
  let oz = pa.z + o.z
  { a, b, c, d, ox, oy, oz, r2, max_x: ox + r2.sqrt(), valid: true }
}

///|
/// 3D Delaunay Tetrahedralization via sweepline-pruned Bowyer-Watson incremental insertion:
/// caches circumspheres per tetrahedron, retires completed tetrahedra once `p.x > ox + r`,
/// and deduplicates cavity faces in O(F log F).
/// Returns positively oriented tetrahedra `(i, j, k, l)`.
pub fn delaunay_3d(
  points : Array[@vector.Vec3],
) -> Array[(Int, Int, Int, Int)] raise @numeric.NumericError {
  let n = points.length()
  if n < 4 {
    raise @numeric.InvalidInput("delaunay_3d: need at least 4 points")
  }
  let mut min_x = points[0].x
  let mut max_x = points[0].x
  let mut min_y = points[0].y
  let mut max_y = points[0].y
  let mut min_z = points[0].z
  let mut max_z = points[0].z
  for i = 1; i < n; i = i + 1 {
    let p = points[i]
    if p.x < min_x { min_x = p.x }
    if p.x > max_x { max_x = p.x }
    if p.y < min_y { min_y = p.y }
    if p.y > max_y { max_y = p.y }
    if p.z < min_z { min_z = p.z }
    if p.z > max_z { max_z = p.z }
  }
  let dx = max_x - min_x
  let dy = max_y - min_y
  let dz = max_z - min_z
  let mut span = dx
  if dy > span { span = dy }
  if dz > span { span = dz }
  if span <= 1.0e-15 {
    raise @numeric.InvalidInput("delaunay_3d: degenerate coincident points")
  }
  let j_scale = 1.0e-10 * span
  let work_pts : Array[@vector.Vec3] = Array::makei(n, fn(i) {
    let fi = (i + 1).to_double()
    let jx = j_scale * @math.sin(12.9898 * fi + 1.0)
    let jy = j_scale * @math.sin(78.233 * fi + 2.0)
    let jz = j_scale * @math.sin(37.719 * fi + 3.0)
    @vector.Vec3::new(points[i].x + jx, points[i].y + jy, points[i].z + jz)
  })
  // Sort insertion order by jittered x ascending for sweepline retirement
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(i, j) {
    let xi = work_pts.unsafe_get(i).x
    let xj = work_pts.unsafe_get(j).x
    if xi < xj { -1 } else if xi > xj { 1 } else { 0 }
  })
  let cx = 0.5 * (min_x + max_x)
  let cy = 0.5 * (min_y + max_y)
  let cz = 0.5 * (min_z + max_z)
  let big = 50.0 * span
  work_pts.push(@vector.Vec3::new(cx - big, cy - big, cz - big))
  work_pts.push(@vector.Vec3::new(cx + 3.0 * big, cy - big, cz - big))
  work_pts.push(@vector.Vec3::new(cx - big, cy + 3.0 * big, cz - big))
  work_pts.push(@vector.Vec3::new(cx - big, cy - big, cz + 3.0 * big))
  let mut active : Array[Tet3DCache] = [
    make_tet3d_cache(work_pts, n, n + 1, n + 2, n + 3),
  ]
  let completed : Array[(Int, Int, Int, Int)] = []
  let retire_eps = 1.0e-8 * span
  for oi = 0; oi < n; oi = oi + 1 {
    let p = order.unsafe_get(oi)
    let pt = work_pts.unsafe_get(p)
    let px = pt.x
    let py = pt.y
    let pz = pt.z
    let next_active : Array[Tet3DCache] = []
    // (k0, k1, k2, f0, f1, f2)
    let faces : Array[(Int, Int, Int, Int, Int, Int)] = []
    for t in active {
      if t.valid && px > t.max_x + retire_eps {
        if t.a < n && t.b < n && t.c < n && t.d < n {
          completed.push((t.a, t.b, t.c, t.d))
        }
        continue
      }
      if t.valid {
        let ddx = px - t.ox
        let ddy = py - t.oy
        let ddz = pz - t.oz
        if ddx * ddx + ddy * ddy + ddz * ddz < t.r2 * (1.0 - 1.0e-12) {
          let f0 = sorted_face_key(t.a, t.b, t.c)
          let f1 = sorted_face_key(t.a, t.b, t.d)
          let f2 = sorted_face_key(t.a, t.c, t.d)
          let f3 = sorted_face_key(t.b, t.c, t.d)
          faces.push((f0.0, f0.1, f0.2, t.a, t.b, t.c))
          faces.push((f1.0, f1.1, f1.2, t.a, t.b, t.d))
          faces.push((f2.0, f2.1, f2.2, t.a, t.c, t.d))
          faces.push((f3.0, f3.1, f3.2, t.b, t.c, t.d))
          continue
        }
      }
      next_active.push(t)
    }
    // Sort cavity faces in O(F log F) and keep boundary faces (count == 1)
    faces.sort_by(fn(x, y) {
      if x.0 != y.0 {
        x.0 - y.0
      } else if x.1 != y.1 {
        x.1 - y.1
      } else {
        x.2 - y.2
      }
    })
    let nf = faces.length()
    let mut i = 0
    while i < nf {
      let cur = faces.unsafe_get(i)
      let mut j = i + 1
      while j < nf &&
        faces.unsafe_get(j).0 == cur.0 &&
        faces.unsafe_get(j).1 == cur.1 &&
        faces.unsafe_get(j).2 == cur.2 {
        j += 1
      }
      if j == i + 1 {
        next_active.push(make_tet3d_cache(work_pts, cur.3, cur.4, cur.5, p))
      }
      i = j
    }
    active = next_active
  }
  for t in active {
    if t.a < n && t.b < n && t.c < n && t.d < n {
      completed.push((t.a, t.b, t.c, t.d))
    }
  }
  // Filter zero-volume slivers against original unjittered coordinates
  let vol_tol = 1.0e-12 * span * span * span
  let result : Array[(Int, Int, Int, Int)] = []
  for t in completed {
    let v6 = orient3d(points[t.0], points[t.1], points[t.2], points[t.3])
    if v6.abs() > vol_tol {
      if v6 > 0.0 {
        result.push(t)
      } else {
        result.push((t.0, t.2, t.1, t.3))
      }
    }
  }
  result
}
