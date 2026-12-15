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
  vertices : Array[Int32]
  faces : Array[(Int32, Int32, Int32)]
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
  i : Int32,
  j : Int32,
  k : Int32,
  ref_pt : @vector.Vec3,
) -> (Int32, Int32, Int32) {
  let n = face_normal(pts[i], pts[j], pts[k])
  if n.dot(ref_pt - pts[i]) > 0.0 {
    (i, k, j)
  } else {
    (i, j, k)
  }
}

///|
priv struct HullFace3D {
  a : Int32
  b : Int32
  c : Int32
  nx : Double
  ny : Double
  nz : Double
  offset : Double
  outside : Array[Int32]
}

///|
fn make_hull_face(
  px : FixedArray[Double],
  py : FixedArray[Double],
  pz : FixedArray[Double],
  a : Int32,
  b : Int32,
  c : Int32,
) -> HullFace3D {
  let ax = px.unsafe_get(a)
  let ay = py.unsafe_get(a)
  let az = pz.unsafe_get(a)
  let ux = px.unsafe_get(b) - ax
  let uy = py.unsafe_get(b) - ay
  let uz = pz.unsafe_get(b) - az
  let vx = px.unsafe_get(c) - ax
  let vy = py.unsafe_get(c) - ay
  let vz = pz.unsafe_get(c) - az
  let nx = uy * vz - uz * vy
  let ny = uz * vx - ux * vz
  let nz = ux * vy - uy * vx
  let offset = nx * ax + ny * ay + nz * az
  { a, b, c, nx, ny, nz, offset, outside: [], }
}

///|
/// 3D Convex Hull via Quickhull conflict lists with cached face planes `(nx, ny, nz, offset)`
/// and O(E log E) canonical horizon edge sorting.
/// Returns outward-oriented triangular faces, unique hull vertex indices,
/// surface area, and enclosed volume.
pub fn convex_hull_3d(
  points : Array[@vector.Vec3],
) -> ConvexHull3D raise @numeric.NumericError {
  let n = points.length()
  if n < 4 {
    raise @numeric.InvalidInput("convex_hull_3d: need at least 4 points")
  }
  let px = FixedArray::make(n, 0.0)
  let py = FixedArray::make(n, 0.0)
  let pz = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let pt = points.unsafe_get(i)
    px.unsafe_set(i, pt.x)
    py.unsafe_set(i, pt.y)
    pz.unsafe_set(i, pt.z)
  }
  // 1. Find initial non-degenerate seed tetrahedron (i0, i1, i2, i3)
  let mut i0 = 0
  for i = 1; i < n; i = i + 1 {
    if px.unsafe_get(i) < px.unsafe_get(i0) ||
      (
        px.unsafe_get(i) == px.unsafe_get(i0) &&
        py.unsafe_get(i) < py.unsafe_get(i0)
      ) {
      i0 = i
    }
  }
  let mut i1 = -1
  let mut max_d2 = -1.0
  let x0 = px.unsafe_get(i0)
  let y0 = py.unsafe_get(i0)
  let z0 = pz.unsafe_get(i0)
  for i = 0; i < n; i = i + 1 {
    if i == i0 {
      continue
    }
    let dx = px.unsafe_get(i) - x0
    let dy = py.unsafe_get(i) - y0
    let dz = pz.unsafe_get(i) - z0
    let d2 = dx * dx + dy * dy + dz * dz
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
  let f0 = orient_face_away(points, i0, i1, i2, center)
  let f1 = orient_face_away(points, i0, i1, i3, center)
  let f2 = orient_face_away(points, i1, i2, i3, center)
  let f3 = orient_face_away(points, i2, i0, i3, center)
  let active : Array[HullFace3D] = [
    make_hull_face(px, py, pz, f0.0, f0.1, f0.2),
    make_hull_face(px, py, pz, f1.0, f1.1, f1.2),
    make_hull_face(px, py, pz, f2.0, f2.1, f2.2),
    make_hull_face(px, py, pz, f3.0, f3.1, f3.2),
  ]
  let scale = max_d2.sqrt()
  let eps = 1.0e-11 * scale * scale * scale
  // Partition remaining points into initial face conflict lists (interior points discarded immediately)
  for p = 0; p < n; p = p + 1 {
    if p == i0 || p == i1 || p == i2 || p == i3 {
      continue
    }
    let x = px.unsafe_get(p)
    let y = py.unsafe_get(p)
    let z = pz.unsafe_get(p)
    for fi = 0; fi < 4; fi = fi + 1 {
      let fc = active[fi]
      if fc.nx * x + fc.ny * y + fc.nz * z - fc.offset > eps {
        fc.outside.push(p)
        break
      }
    }
  }
  // Reusable edge scratch arrays for O(E log E) horizon detection
  let vis_edges : Array[(Int32, Int32, Int32, Int32)] = []
  let orphans : Array[Int32] = []
  let new_faces : Array[HullFace3D] = []
  // 2. Quickhull loop: expand furthest conflict point until all conflict lists are empty
  while true {
    // Pick an active face with non-empty conflict list
    let mut seed_fi = -1
    for fi = 0; fi < active.length(); fi = fi + 1 {
      if !active[fi].outside.is_empty() {
        seed_fi = fi
        break
      }
    }
    if seed_fi < 0 {
      break
    }
    let seed = active[seed_fi]
    // Find furthest point p in seed.outside
    let mut best_p = seed.outside[0]
    let mut best_dist = -1.0e300
    for q in seed.outside {
      let d = seed.nx * px.unsafe_get(q) +
        seed.ny * py.unsafe_get(q) +
        seed.nz * pz.unsafe_get(q) -
        seed.offset
      if d > best_dist {
        best_dist = d
        best_p = q
      }
    }
    let bpx = px.unsafe_get(best_p)
    let bpy = py.unsafe_get(best_p)
    let bpz = pz.unsafe_get(best_p)
    vis_edges.clear()
    orphans.clear()
    // Find all visible faces in active via in-place swap-remove
    let mut idx = 0
    while idx < active.length() {
      let fc = active[idx]
      if fc.nx * bpx + fc.ny * bpy + fc.nz * bpz - fc.offset > eps {
        let a = fc.a
        let b = fc.b
        let c = fc.c
        vis_edges.push(if a < b { (a, b, a, b) } else { (b, a, a, b) })
        vis_edges.push(if b < c { (b, c, b, c) } else { (c, b, b, c) })
        vis_edges.push(if c < a { (c, a, c, a) } else { (a, c, c, a) })
        for q in fc.outside {
          if q != best_p {
            orphans.push(q)
          }
        }
        let last = active.pop().unwrap()
        if idx < active.length() {
          active[idx] = last
        }
      } else {
        idx += 1
      }
    }
    if vis_edges.is_empty() {
      seed.outside.clear()
      continue
    }
    // Sort canonical edges in O(E log E); edges appearing once form the horizon
    vis_edges.sort_by(fn(e1, e2) {
      if e1.0 != e2.0 {
        e1.0 - e2.0
      } else {
        e1.1 - e2.1
      }
    })
    new_faces.clear()
    let ne = vis_edges.length()
    let mut ei = 0
    while ei < ne {
      let cur = vis_edges[ei]
      let mut ej = ei + 1
      while ej < ne && vis_edges[ej].0 == cur.0 && vis_edges[ej].1 == cur.1 {
        ej += 1
      }
      if ej == ei + 1 {
        let nf = make_hull_face(px, py, pz, cur.2, cur.3, best_p)
        new_faces.push(nf)
        active.push(nf)
      }
      ei = ej
    }
    // Reassign orphaned conflict points exclusively to the newly created cone faces
    for q in orphans {
      let qx = px.unsafe_get(q)
      let qy = py.unsafe_get(q)
      let qz = pz.unsafe_get(q)
      for nf in new_faces {
        if nf.nx * qx + nf.ny * qy + nf.nz * qz - nf.offset > eps {
          nf.outside.push(q)
          break
        }
      }
    }
  }
  // 3. Gather unique vertices, surface area, and enclosed volume
  let used = FixedArray::make(n, false)
  let faces : Array[(Int32, Int32, Int32)] = Array(capacity=active.length())
  let mut area = 0.0
  let mut vol6 = 0.0
  for fc in active {
    let a = fc.a
    let b = fc.b
    let c = fc.c
    faces.push((a, b, c))
    used[a] = true
    used[b] = true
    used[c] = true
    area += 0.5 * (fc.nx * fc.nx + fc.ny * fc.ny + fc.nz * fc.nz).sqrt()
    let pa = points[a]
    let pb = points[b]
    let pc = points[c]
    vol6 += pa.dot(pb.cross(pc))
  }
  let vertices : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    if used[i] {
      vertices.push(i)
    }
  }
  { vertices, faces, area, volume: (vol6 / 6.0).abs(), }
}

///|
/// 3D Delaunay Tetrahedralization via sweepline-pruned Bowyer-Watson incremental insertion
/// on flat SoA arrays with in-place swap-remove (zero copying of surviving tetrahedra)
/// and reusable cavity-face scratch buffers.
/// Returns positively oriented tetrahedra `(i, j, k, l)`.
pub fn delaunay_3d(
  points : Array[@vector.Vec3],
) -> Array[(Int32, Int32, Int32, Int32)] raise @numeric.NumericError {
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
    if p.z < min_z {
      min_z = p.z
    }
    if p.z > max_z {
      max_z = p.z
    }
  }
  let dx = max_x - min_x
  let dy = max_y - min_y
  let dz = max_z - min_z
  let mut span = dx
  if dy > span {
    span = dy
  }
  if dz > span {
    span = dz
  }
  if span <= 1.0e-15 {
    raise @numeric.InvalidInput("delaunay_3d: degenerate coincident points")
  }
  let j_scale = 1.0e-10 * span
  let wx = FixedArray::make(n + 4, 0.0)
  let wy = FixedArray::make(n + 4, 0.0)
  let wz = FixedArray::make(n + 4, 0.0)
  for i = 0; i < n; i = i + 1 {
    let fi = (i + 1).to_double()
    let pt = points.unsafe_get(i)
    wx.unsafe_set(i, pt.x + j_scale * @math.sin(12.9898 * fi + 1.0))
    wy.unsafe_set(i, pt.y + j_scale * @math.sin(78.233 * fi + 2.0))
    wz.unsafe_set(i, pt.z + j_scale * @math.sin(37.719 * fi + 3.0))
  }
  // Sort insertion order by jittered x ascending for sweepline retirement
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(i, j) {
    let xi = wx.unsafe_get(i)
    let xj = wx.unsafe_get(j)
    if xi < xj {
      -1
    } else if xi > xj {
      1
    } else {
      0
    }
  })
  let cx = 0.5 * (min_x + max_x)
  let cy = 0.5 * (min_y + max_y)
  let cz = 0.5 * (min_z + max_z)
  let big = 50.0 * span
  wx.unsafe_set(n, cx - big)
  wy.unsafe_set(n, cy - big)
  wz.unsafe_set(n, cz - big)
  wx.unsafe_set(n + 1, cx + 3.0 * big)
  wy.unsafe_set(n + 1, cy - big)
  wz.unsafe_set(n + 1, cz - big)
  wx.unsafe_set(n + 2, cx - big)
  wy.unsafe_set(n + 2, cy + 3.0 * big)
  wz.unsafe_set(n + 2, cz - big)
  wx.unsafe_set(n + 3, cx - big)
  wy.unsafe_set(n + 3, cy - big)
  wz.unsafe_set(n + 3, cz + 3.0 * big)
  // Flat SoA active tetrahedra with in-place swap-remove
  let cap = 6 * n + 32
  let ta : Array[Int32] = Array(capacity=cap)
  let tb : Array[Int32] = Array(capacity=cap)
  let tc : Array[Int32] = Array(capacity=cap)
  let td : Array[Int32] = Array(capacity=cap)
  let tox : Array[Double] = Array(capacity=cap)
  let toy : Array[Double] = Array(capacity=cap)
  let toz : Array[Double] = Array(capacity=cap)
  let tr2 : Array[Double] = Array(capacity=cap)
  let tmax_x : Array[Double] = Array(capacity=cap)
  let tvalid : Array[Bool] = Array(capacity=cap)
  let mut n_act = 0
  let push_tet = fn(i : Int32, j : Int32, k : Int32, l : Int32) {
    let pax = wx.unsafe_get(i)
    let pay = wy.unsafe_get(i)
    let paz = wz.unsafe_get(i)
    let mut ux = wx.unsafe_get(j) - pax
    let mut uy = wy.unsafe_get(j) - pay
    let mut uz = wz.unsafe_get(j) - paz
    let mut vx = wx.unsafe_get(k) - pax
    let mut vy = wy.unsafe_get(k) - pay
    let mut vz = wz.unsafe_get(k) - paz
    let wxv = wx.unsafe_get(l) - pax
    let wyv = wy.unsafe_get(l) - pay
    let wzv = wz.unsafe_get(l) - paz
    let a = i
    let mut b = j
    let mut c = k
    let d = l
    // det = (u x v) . w
    let mut det = (uy * vz - uz * vy) * wxv +
      (uz * vx - ux * vz) * wyv +
      (ux * vy - uy * vx) * wzv
    if det < 0.0 {
      b = k
      c = j
      let tx = ux
      ux = vx
      vx = tx
      let ty = uy
      uy = vy
      vy = ty
      let tz = uz
      uz = vz
      vz = tz
      det = -det
    }
    let (ox, oy, oz, r2, mx, valid) = if det <= 1.0e-30 {
      (0.0, 0.0, 0.0, 0.0, 1.0e300, false)
    } else {
      let u2 = ux * ux + uy * uy + uz * uz
      let v2 = vx * vx + vy * vy + vz * vz
      let w2 = wxv * wxv + wyv * wyv + wzv * wzv
      let vcw_x = vy * wzv - vz * wyv
      let vcw_y = vz * wxv - vx * wzv
      let vcw_z = vx * wyv - vy * wxv
      let wcu_x = wyv * uz - wzv * uy
      let wcu_y = wzv * ux - wxv * uz
      let wcu_z = wxv * uy - wyv * ux
      let ucv_x = uy * vz - uz * vy
      let ucv_y = uz * vx - ux * vz
      let ucv_z = ux * vy - uy * vx
      let inv = 0.5 / det
      let rx = (vcw_x * u2 + wcu_x * v2 + ucv_x * w2) * inv
      let ry = (vcw_y * u2 + wcu_y * v2 + ucv_y * w2) * inv
      let rz = (vcw_z * u2 + wcu_z * v2 + ucv_z * w2) * inv
      let rr2 = rx * rx + ry * ry + rz * rz
      let ox0 = pax + rx
      (ox0, pay + ry, paz + rz, rr2, ox0 + rr2.sqrt(), true)
    }
    if n_act < ta.length() {
      ta[n_act] = a
      tb[n_act] = b
      tc[n_act] = c
      td[n_act] = d
      tox[n_act] = ox
      toy[n_act] = oy
      toz[n_act] = oz
      tr2[n_act] = r2
      tmax_x[n_act] = mx
      tvalid[n_act] = valid
    } else {
      ta.push(a)
      tb.push(b)
      tc.push(c)
      td.push(d)
      tox.push(ox)
      toy.push(oy)
      toz.push(oz)
      tr2.push(r2)
      tmax_x.push(mx)
      tvalid.push(valid)
    }
    n_act += 1
  }
  push_tet(n, n + 1, n + 2, n + 3)
  let completed : Array[(Int32, Int32, Int32, Int32)] = []
  let fk0 : Array[Int32] = Array(capacity=128)
  let fk1 : Array[Int32] = Array(capacity=128)
  let fk2 : Array[Int32] = Array(capacity=128)
  let ff0 : Array[Int32] = Array(capacity=128)
  let ff1 : Array[Int32] = Array(capacity=128)
  let ff2 : Array[Int32] = Array(capacity=128)
  let retire_eps = 1.0e-8 * span
  for oi = 0; oi < n; oi = oi + 1 {
    let p = order.unsafe_get(oi)
    let px = wx.unsafe_get(p)
    let py = wy.unsafe_get(p)
    let pz = wz.unsafe_get(p)
    let mut nf = 0
    let mut idx = 0
    while idx < n_act {
      let valid = tvalid.unsafe_get(idx)
      if valid && px > tmax_x.unsafe_get(idx) + retire_eps {
        let a = ta.unsafe_get(idx)
        let b = tb.unsafe_get(idx)
        let c = tc.unsafe_get(idx)
        let d = td.unsafe_get(idx)
        if a < n && b < n && c < n && d < n {
          completed.push((a, b, c, d))
        }
        n_act -= 1
        if idx < n_act {
          ta[idx] = ta.unsafe_get(n_act)
          tb[idx] = tb.unsafe_get(n_act)
          tc[idx] = tc.unsafe_get(n_act)
          td[idx] = td.unsafe_get(n_act)
          tox[idx] = tox.unsafe_get(n_act)
          toy[idx] = toy.unsafe_get(n_act)
          toz[idx] = toz.unsafe_get(n_act)
          tr2[idx] = tr2.unsafe_get(n_act)
          tmax_x[idx] = tmax_x.unsafe_get(n_act)
          tvalid[idx] = tvalid.unsafe_get(n_act)
        }
        continue
      }
      if valid {
        let ddx = px - tox.unsafe_get(idx)
        let ddy = py - toy.unsafe_get(idx)
        let ddz = pz - toz.unsafe_get(idx)
        if ddx * ddx + ddy * ddy + ddz * ddz <
          tr2.unsafe_get(idx) * (1.0 - 1.0e-12) {
          let a = ta.unsafe_get(idx)
          let b = tb.unsafe_get(idx)
          let c = tc.unsafe_get(idx)
          let d = td.unsafe_get(idx)
          let add_face = fn(u : Int32, v : Int32, w : Int32) {
            let mut k0 = u
            let mut k1 = v
            let mut k2 = w
            if k0 > k1 {
              let t = k0
              k0 = k1
              k1 = t
            }
            if k1 > k2 {
              let t = k1
              k1 = k2
              k2 = t
            }
            if k0 > k1 {
              let t = k0
              k0 = k1
              k1 = t
            }
            if nf < fk0.length() {
              fk0[nf] = k0
              fk1[nf] = k1
              fk2[nf] = k2
              ff0[nf] = u
              ff1[nf] = v
              ff2[nf] = w
            } else {
              fk0.push(k0)
              fk1.push(k1)
              fk2.push(k2)
              ff0.push(u)
              ff1.push(v)
              ff2.push(w)
            }
            nf += 1
          }
          add_face(a, b, c)
          add_face(a, b, d)
          add_face(a, c, d)
          add_face(b, c, d)
          n_act -= 1
          if idx < n_act {
            ta[idx] = ta.unsafe_get(n_act)
            tb[idx] = tb.unsafe_get(n_act)
            tc[idx] = tc.unsafe_get(n_act)
            td[idx] = td.unsafe_get(n_act)
            tox[idx] = tox.unsafe_get(n_act)
            toy[idx] = toy.unsafe_get(n_act)
            toz[idx] = toz.unsafe_get(n_act)
            tr2[idx] = tr2.unsafe_get(n_act)
            tmax_x[idx] = tmax_x.unsafe_get(n_act)
            tvalid[idx] = tvalid.unsafe_get(n_act)
          }
          continue
        }
      }
      idx += 1
    }
    // Sort cavity faces in-place via Shell sort (fast, zero allocations)
    let mut gap = nf / 2
    while gap > 0 {
      for i = gap; i < nf; i = i + 1 {
        let c0 = fk0.unsafe_get(i)
        let c1 = fk1.unsafe_get(i)
        let c2 = fk2.unsafe_get(i)
        let u0 = ff0.unsafe_get(i)
        let u1 = ff1.unsafe_get(i)
        let u2 = ff2.unsafe_get(i)
        let mut j = i - gap
        while j >= 0 {
          let j0 = fk0.unsafe_get(j)
          let j1 = fk1.unsafe_get(j)
          let j2 = fk2.unsafe_get(j)
          if j0 > c0 || (j0 == c0 && (j1 > c1 || (j1 == c1 && j2 > c2))) {
            fk0[j + gap] = j0
            fk1[j + gap] = j1
            fk2[j + gap] = j2
            ff0[j + gap] = ff0.unsafe_get(j)
            ff1[j + gap] = ff1.unsafe_get(j)
            ff2[j + gap] = ff2.unsafe_get(j)
            j -= gap
          } else {
            break
          }
        }
        fk0[j + gap] = c0
        fk1[j + gap] = c1
        fk2[j + gap] = c2
        ff0[j + gap] = u0
        ff1[j + gap] = u1
        ff2[j + gap] = u2
      }
      gap = gap / 2
    }
    let mut i = 0
    while i < nf {
      let c0 = fk0.unsafe_get(i)
      let c1 = fk1.unsafe_get(i)
      let c2 = fk2.unsafe_get(i)
      let mut j = i + 1
      while j < nf &&
            fk0.unsafe_get(j) == c0 &&
            fk1.unsafe_get(j) == c1 &&
            fk2.unsafe_get(j) == c2 {
        j += 1
      }
      if j == i + 1 {
        push_tet(ff0.unsafe_get(i), ff1.unsafe_get(i), ff2.unsafe_get(i), p)
      }
      i = j
    }
  }
  for idx = 0; idx < n_act; idx = idx + 1 {
    let a = ta.unsafe_get(idx)
    let b = tb.unsafe_get(idx)
    let c = tc.unsafe_get(idx)
    let d = td.unsafe_get(idx)
    if a < n && b < n && c < n && d < n {
      completed.push((a, b, c, d))
    }
  }
  // Filter zero-volume slivers against original unjittered coordinates
  let vol_tol = 1.0e-12 * span * span * span
  let result : Array[(Int32, Int32, Int32, Int32)] = []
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
