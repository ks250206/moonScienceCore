///|
/// Unstructured 3D tetrahedral mesh (`TetMesh3D`) supporting structured brick-to-Kuhn
/// tetrahedral generation, Delaunay 3D point-cloud meshing, volume/quality diagnostics,
/// and ParaView VTK legacy ASCII export (`VTK_TETRA`).

///|
/// Unstructured 3D tetrahedral mesh.
#derive(Debug)
pub struct TetMesh3D {
  points : Array[@vector.Vec3]
  tets : Array[(Int, Int, Int, Int)]
  boundary_nodes : Array[Bool]
}

///|
/// Quality diagnostics for a 3D tetrahedral mesh.
#derive(Debug)
pub struct TetQuality {
  min_volume : Double
  max_volume : Double
  total_volume : Double
  max_aspect_ratio : Double
  n_tets : Int
}

///|
/// Compute the signed volume of tetrahedron `(a, b, c, d)`.
fn signed_tet_vol(
  a : @vector.Vec3,
  b : @vector.Vec3,
  c : @vector.Vec3,
  d : @vector.Vec3,
) -> Double {
  (b - a).cross(c - a).dot(d - a) / 6.0
}

///|
/// Conforming 3D tetrahedral mesh on axis-aligned box `[ax, bx] x [ay, by] x [az, bz]`
/// with `nx x ny x nz` brick cells, each split into 6 conforming Kuhn tetrahedra
/// sharing the consistent `(000 -> 111)` diagonal.
pub fn TetMesh3D::box(
  ax : Double,
  bx : Double,
  nx : Int,
  ay : Double,
  by : Double,
  ny : Int,
  az : Double,
  bz : Double,
  nz : Int,
) -> TetMesh3D raise @numeric.NumericError {
  if nx < 1 || ny < 1 || nz < 1 || bx <= ax || by <= ay || bz <= az {
    raise @numeric.InvalidInput("TetMesh3D::box: invalid box dimensions or counts")
  }
  let px = nx + 1
  let py = ny + 1
  let pz = nz + 1
  let dx = (bx - ax) / nx.to_double()
  let dy = (by - ay) / ny.to_double()
  let dz = (bz - az) / nz.to_double()
  let points : Array[@vector.Vec3] = []
  let boundary_nodes : Array[Bool] = []
  for iz = 0; iz < pz; iz = iz + 1 {
    let z = az + iz.to_double() * dz
    for iy = 0; iy < py; iy = iy + 1 {
      let y = ay + iy.to_double() * dy
      for ix = 0; ix < px; ix = ix + 1 {
        let x = ax + ix.to_double() * dx
        points.push(@vector.Vec3::new(x, y, z))
        let is_b = ix == 0 || ix == nx || iy == 0 || iy == ny || iz == 0 || iz == nz
        boundary_nodes.push(is_b)
      }
    }
  }
  let idx = fn(ix : Int, iy : Int, iz : Int) -> Int {
    (iz * py + iy) * px + ix
  }
  let tets : Array[(Int, Int, Int, Int)] = Array(
    capacity=nx * ny * nz * 6,
  )
  for iz = 0; iz < nz; iz = iz + 1 {
    for iy = 0; iy < ny; iy = iy + 1 {
      for ix = 0; ix < nx; ix = ix + 1 {
        let v000 = idx(ix, iy, iz)
        let v100 = idx(ix + 1, iy, iz)
        let v010 = idx(ix, iy + 1, iz)
        let v110 = idx(ix + 1, iy + 1, iz)
        let v001 = idx(ix, iy, iz + 1)
        let v101 = idx(ix + 1, iy, iz + 1)
        let v011 = idx(ix, iy + 1, iz + 1)
        let v111 = idx(ix + 1, iy + 1, iz + 1)
        // 6 pre-oriented Kuhn tetrahedra with strictly positive volume (+dx*dy*dz / 6)
        tets.push((v000, v100, v110, v111))
        tets.push((v000, v110, v010, v111))
        tets.push((v000, v010, v011, v111))
        tets.push((v000, v011, v001, v111))
        tets.push((v000, v001, v101, v111))
        tets.push((v000, v101, v100, v111))
      }
    }
  }
  { points, tets, boundary_nodes }
}

///|
/// Build an unstructured 3D tetrahedral mesh from scattered 3D points via
/// `@spatial.delaunay_3d`, automatically tagging boundary nodes belonging to
/// exterior triangular faces (faces incident to only 1 tetrahedron) in O(T log T).
pub fn TetMesh3D::from_points(
  points : Array[@vector.Vec3],
) -> TetMesh3D raise @numeric.NumericError {
  let n = points.length()
  let tets = @spatial.delaunay_3d(points)
  let boundary_nodes = Array::make(n, false)
  let nt = tets.length()
  if nt == 0 {
    return { points: points.copy(), tets, boundary_nodes }
  }
  if n < (1 << 21) {
    // Pack canonical sorted face (a, b, c) into a single Int64 for zero-boxing O(T log T) sort
    let nf = nt * 4
    let keys = Array::make(nf, 0L)
    let pack = fn(a : Int, b : Int, c : Int) -> Int64 {
      let mut x = a
      let mut y = b
      let mut z = c
      if x > y { let t = x; x = y; y = t }
      if y > z { let t = y; y = z; z = t }
      if x > y { let t = x; x = y; y = t }
      (x.to_int64() << 42) | (y.to_int64() << 21) | z.to_int64()
    }
    for ti = 0; ti < nt; ti = ti + 1 {
      let t = tets.unsafe_get(ti)
      let base = ti * 4
      keys.unsafe_set(base, pack(t.0, t.1, t.2))
      keys.unsafe_set(base + 1, pack(t.0, t.1, t.3))
      keys.unsafe_set(base + 2, pack(t.0, t.2, t.3))
      keys.unsafe_set(base + 3, pack(t.1, t.2, t.3))
    }
    keys.sort()
    let mask = (1L << 21) - 1L
    let mut i = 0
    while i < nf {
      let k = keys.unsafe_get(i)
      let mut j = i + 1
      while j < nf && keys.unsafe_get(j) == k {
        j += 1
      }
      if j - i == 1 {
        let a = (k >> 42).to_int()
        let b = ((k >> 21) & mask).to_int()
        let c = (k & mask).to_int()
        boundary_nodes.unsafe_set(a, true)
        boundary_nodes.unsafe_set(b, true)
        boundary_nodes.unsafe_set(c, true)
      }
      i = j
    }
  } else {
    let keys : Array[(Int, Int, Int)] = Array(capacity=nt * 4)
    let canonical = fn(a : Int, b : Int, c : Int) -> (Int, Int, Int) {
      let mut x = a
      let mut y = b
      let mut z = c
      if x > y { let t = x; x = y; y = t }
      if y > z { let t = y; y = z; z = t }
      if x > y { let t = x; x = y; y = t }
      (x, y, z)
    }
    for t in tets {
      keys.push(canonical(t.0, t.1, t.2))
      keys.push(canonical(t.0, t.1, t.3))
      keys.push(canonical(t.0, t.2, t.3))
      keys.push(canonical(t.1, t.2, t.3))
    }
    keys.sort_by(fn(u, v) {
      if u.0 != v.0 {
        u.0 - v.0
      } else if u.1 != v.1 {
        u.1 - v.1
      } else {
        u.2 - v.2
      }
    })
    let nf = keys.length()
    let mut i = 0
    while i < nf {
      let ki = keys.unsafe_get(i)
      let mut j = i + 1
      while j < nf {
        let kj = keys.unsafe_get(j)
        if ki.0 == kj.0 && ki.1 == kj.1 && ki.2 == kj.2 {
          j += 1
        } else {
          break
        }
      }
      if j - i == 1 {
        boundary_nodes.unsafe_set(ki.0, true)
        boundary_nodes.unsafe_set(ki.1, true)
        boundary_nodes.unsafe_set(ki.2, true)
      }
      i = j
    }
  }
  { points: points.copy(), tets, boundary_nodes }
}

///|
/// Positive volume of tetrahedron `ti`.
pub fn TetMesh3D::tet_volume(self : TetMesh3D, ti : Int) -> Double {
  let t = self.tets[ti]
  signed_tet_vol(
    self.points[t.0],
    self.points[t.1],
    self.points[t.2],
    self.points[t.3],
  ).abs()
}

///|
/// Total volume of the 3D tetrahedral mesh.
pub fn TetMesh3D::total_volume(self : TetMesh3D) -> Double {
  let mut sum = 0.0
  for i = 0; i < self.tets.length(); i = i + 1 {
    sum += self.tet_volume(i)
  }
  sum
}

///|
/// Mesh quality metrics: minimum/maximum/total tet volume and maximum edge-to-inradius aspect ratio.
pub fn TetMesh3D::quality(self : TetMesh3D) -> TetQuality {
  let nt = self.tets.length()
  if nt == 0 {
    return {
      min_volume: 0.0,
      max_volume: 0.0,
      total_volume: 0.0,
      max_aspect_ratio: 0.0,
      n_tets: 0,
    }
  }
  let pts = self.points
  let tets = self.tets
  let inv_2sqrt6 = 1.0 / (2.0 * (6.0 : Double).sqrt())
  let mut min_v = 1.0e300
  let mut max_v = 0.0
  let mut tot_v = 0.0
  let mut max_ar = 0.0
  for ti = 0; ti < nt; ti = ti + 1 {
    let t = tets.unsafe_get(ti)
    let p0 = pts.unsafe_get(t.0)
    let p1 = pts.unsafe_get(t.1)
    let p2 = pts.unsafe_get(t.2)
    let p3 = pts.unsafe_get(t.3)
    // Edge vectors from p0
    let e1x = p1.x - p0.x
    let e1y = p1.y - p0.y
    let e1z = p1.z - p0.z
    let e2x = p2.x - p0.x
    let e2y = p2.y - p0.y
    let e2z = p2.z - p0.z
    let e3x = p3.x - p0.x
    let e3y = p3.y - p0.y
    let e3z = p3.z - p0.z
    // Cross products c12 = e1 x e2, c13 = e1 x e3, c23 = e2 x e3
    let c12x = e1y * e2z - e1z * e2y
    let c12y = e1z * e2x - e1x * e2z
    let c12z = e1x * e2y - e1y * e2x
    let c13x = e1y * e3z - e1z * e3y
    let c13y = e1z * e3x - e1x * e3z
    let c13z = e1x * e3y - e1y * e3x
    let c23x = e2y * e3z - e2z * e3y
    let c23y = e2z * e3x - e2x * e3z
    let c23z = e2x * e3y - e2y * e3x
    // Face 4 normal: (e2 - e1) x (e3 - e1) = c23 + c12 - c13
    let c4x = c23x + c12x - c13x
    let c4y = c23y + c12y - c13y
    let c4z = c23z + c12z - c13z
    let v = (c12x * e3x + c12y * e3y + c12z * e3z).abs() / 6.0
    tot_v += v
    if v < min_v { min_v = v }
    if v > max_v { max_v = v }
    let surf = 0.5 * (
        (c12x * c12x + c12y * c12y + c12z * c12z).sqrt() +
        (c13x * c13x + c13y * c13y + c13z * c13z).sqrt() +
        (c23x * c23x + c23y * c23y + c23z * c23z).sqrt() +
        (c4x * c4x + c4y * c4y + c4z * c4z).sqrt()
      )
    let inradius = if surf > 1.0e-30 { 3.0 * v / surf } else { 0.0 }
    // Track max squared edge length -> 1 sqrt per tet instead of 6
    let mut h_max_sq = e1x * e1x + e1y * e1y + e1z * e1z
    let d2 = e2x * e2x + e2y * e2y + e2z * e2z
    if d2 > h_max_sq { h_max_sq = d2 }
    let d3 = e3x * e3x + e3y * e3y + e3z * e3z
    if d3 > h_max_sq { h_max_sq = d3 }
    let dx12 = e2x - e1x
    let dy12 = e2y - e1y
    let dz12 = e2z - e1z
    let d12 = dx12 * dx12 + dy12 * dy12 + dz12 * dz12
    if d12 > h_max_sq { h_max_sq = d12 }
    let dx13 = e3x - e1x
    let dy13 = e3y - e1y
    let dz13 = e3z - e1z
    let d13 = dx13 * dx13 + dy13 * dy13 + dz13 * dz13
    if d13 > h_max_sq { h_max_sq = d13 }
    let dx23 = e3x - e2x
    let dy23 = e3y - e2y
    let dz23 = e3z - e2z
    let d23 = dx23 * dx23 + dy23 * dy23 + dz23 * dz23
    if d23 > h_max_sq { h_max_sq = d23 }
    let ar = if inradius > 1.0e-30 {
      h_max_sq.sqrt() * inv_2sqrt6 / inradius
    } else {
      1.0e30
    }
    if ar > max_ar { max_ar = ar }
  }
  {
    min_volume: min_v,
    max_volume: max_v,
    total_volume: tot_v,
    max_aspect_ratio: max_ar,
    n_tets: nt,
  }
}

///|
/// Export `TetMesh3D` (and optional nodal scalar field) to ParaView legacy ASCII VTK
/// (`UNSTRUCTURED_GRID` with cell type `10` = `VTK_TETRA`).
pub fn TetMesh3D::to_vtk(
  self : TetMesh3D,
  point_scalars? : Array[Double],
  field_name? : String = "u",
) -> String raise @numeric.NumericError {
  let np = self.points.length()
  let nt = self.tets.length()
  match point_scalars {
    Some(vals) =>
      if vals.length() != np {
        raise @numeric.InvalidDimension(
          "TetMesh3D::to_vtk: scalar field length != point count",
        )
      }
    None => ()
  }
  let sb = StringBuilder()
  sb.write_string("# vtk DataFile Version 3.0\n")
  sb.write_string("moonScienceCore TetMesh3D\n")
  sb.write_string("ASCII\n")
  sb.write_string("DATASET UNSTRUCTURED_GRID\n")
  sb.write_string("POINTS \{np} double\n")
  for p in self.points {
    sb.write_string("\{p.x} \{p.y} \{p.z}\n")
  }
  sb.write_string("CELLS \{nt} \{nt * 5}\n")
  for t in self.tets {
    sb.write_string("4 \{t.0} \{t.1} \{t.2} \{t.3}\n")
  }
  sb.write_string("CELL_TYPES \{nt}\n")
  for _i = 0; _i < nt; _i = _i + 1 {
    sb.write_string("10\n")
  }
  match point_scalars {
    Some(vals) => {
      sb.write_string("POINT_DATA \{np}\n")
      sb.write_string("SCALARS \{field_name} double 1\n")
      sb.write_string("LOOKUP_TABLE default\n")
      for v in vals {
        sb.write_string("\{v}\n")
      }
    }
    None => ()
  }
  sb.to_string()
}
