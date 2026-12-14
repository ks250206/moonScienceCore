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
  let tets : Array[(Int, Int, Int, Int)] = []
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
        // 6 Kuhn tetrahedra (every permutation of (x, y, z) steps from v000 to v111),
        // oriented with strictly positive volume
        let raw = [
          (v000, v100, v110, v111),
          (v000, v110, v010, v111),
          (v000, v010, v011, v111),
          (v000, v011, v001, v111),
          (v000, v001, v101, v111),
          (v000, v101, v100, v111),
        ]
        for t in raw {
          if signed_tet_vol(points[t.0], points[t.1], points[t.2], points[t.3]) < 0.0 {
            tets.push((t.0, t.2, t.1, t.3))
          } else {
            tets.push(t)
          }
        }
      }
    }
  }
  { points, tets, boundary_nodes }
}

///|
/// Build an unstructured 3D tetrahedral mesh from scattered 3D points via
/// `@spatial.delaunay_3d`, automatically tagging boundary nodes belonging to
/// exterior triangular faces (faces incident to only 1 tetrahedron).
pub fn TetMesh3D::from_points(
  points : Array[@vector.Vec3],
) -> TetMesh3D raise @numeric.NumericError {
  let n = points.length()
  let tets = @spatial.delaunay_3d(points)
  let boundary_nodes = Array::make(n, false)
  // Collect canonical sorted face triples
  let keys : Array[(Int, Int, Int)] = []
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
  let nf = keys.length()
  for i = 0; i < nf; i = i + 1 {
    let ki = keys[i]
    let mut count = 0
    for j = 0; j < nf; j = j + 1 {
      let kj = keys[j]
      if ki.0 == kj.0 && ki.1 == kj.1 && ki.2 == kj.2 {
        count += 1
        if count > 1 {
          break
        }
      }
    }
    if count == 1 {
      boundary_nodes[ki.0] = true
      boundary_nodes[ki.1] = true
      boundary_nodes[ki.2] = true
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
  let mut min_v = 1.0e300
  let mut max_v = 0.0
  let mut tot_v = 0.0
  let mut max_ar = 0.0
  for ti = 0; ti < nt; ti = ti + 1 {
    let t = self.tets[ti]
    let p0 = self.points[t.0]
    let p1 = self.points[t.1]
    let p2 = self.points[t.2]
    let p3 = self.points[t.3]
    let v = signed_tet_vol(p0, p1, p2, p3).abs()
    tot_v += v
    if v < min_v { min_v = v }
    if v > max_v { max_v = v }
    let a0 = 0.5 * (p1 - p0).cross(p2 - p0).norm()
    let a1 = 0.5 * (p1 - p0).cross(p3 - p0).norm()
    let a2 = 0.5 * (p2 - p0).cross(p3 - p0).norm()
    let a3 = 0.5 * (p2 - p1).cross(p3 - p1).norm()
    let surf = a0 + a1 + a2 + a3
    let inradius = if surf > 1.0e-30 { 3.0 * v / surf } else { 0.0 }
    let edges = [
      (p1 - p0).norm(),
      (p2 - p0).norm(),
      (p3 - p0).norm(),
      (p2 - p1).norm(),
      (p3 - p1).norm(),
      (p3 - p2).norm(),
    ]
    let mut h_max = 0.0
    for e in edges {
      if e > h_max { h_max = e }
    }
    let ar = if inradius > 1.0e-30 { h_max / (2.0 * (6.0).sqrt() * inradius) } else { 1.0e30 }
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
