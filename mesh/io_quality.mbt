///|
/// Mesh quality metrics and legacy VTK ASCII export (ParaView-compatible).

///|
/// Geometric quality summary for a 2D triangular mesh.
#derive(Debug)
pub struct MeshQuality {
  min_angle_deg : Double
  max_aspect_ratio : Double
  mean_aspect_ratio : Double
}

///|
/// Computes minimum interior angle (degrees) and triangle aspect ratios (longest edge / inradius-normalized).
pub fn TriMesh2D::quality(self : TriMesh2D) -> MeshQuality {
  let nt = self.triangles.length()
  if nt == 0 {
    return { min_angle_deg: 0.0, max_aspect_ratio: 0.0, mean_aspect_ratio: 0.0 }
  }
  let verts = self.vertices
  let tris = self.triangles
  let inv_2sqrt3 = 1.0 / (2.0 * (3.0 : Double).sqrt())
  let mut max_cos = -1.0
  let mut max_ar = 0.0
  let mut sum_ar = 0.0
  for t = 0; t < nt; t = t + 1 {
    let (i, j, k) = tris.unsafe_get(t)
    let p0 = verts.unsafe_get(i)
    let p1 = verts.unsafe_get(j)
    let p2 = verts.unsafe_get(k)
    let ax = p2.x - p1.x
    let ay = p2.y - p1.y
    let bx = p0.x - p2.x
    let by = p0.y - p2.y
    let cx = p1.x - p0.x
    let cy = p1.y - p0.y
    let a2 = ax * ax + ay * ay
    let b2 = bx * bx + by * by
    let c2 = cx * cx + cy * cy
    let a = a2.sqrt()
    let b = b2.sqrt()
    let c = c2.sqrt()
    let area = 0.5 * (cx * (p2.y - p0.y) - cy * (p2.x - p0.x)).abs()
    let s = 0.5 * (a + b + c)
    let inradius = if s > 1.0e-18 { area / s } else { 1.0e-18 }
    let lmax = if a >= b && a >= c { a } else if b >= c { b } else { c }
    // Normalized aspect ratio: 1.0 for equilateral triangle
    let ar = lmax * inv_2sqrt3 / inradius
    if ar > max_ar {
      max_ar = ar
    }
    sum_ar += ar
    // Smallest angle has maximum cosine (opposite shortest edge)
    let cos_ang = if a2 <= b2 && a2 <= c2 {
      let denom = 2.0 * b * c
      if denom > 0.0 { (b2 + c2 - a2) / denom } else { 1.0 }
    } else if b2 <= c2 {
      let denom = 2.0 * a * c
      if denom > 0.0 { (a2 + c2 - b2) / denom } else { 1.0 }
    } else {
      let denom = 2.0 * a * b
      if denom > 0.0 { (a2 + b2 - c2) / denom } else { 1.0 }
    }
    if cos_ang > max_cos {
      max_cos = cos_ang
    }
  }
  let clamped = @numeric.clamp(max_cos, -1.0, 1.0)
  let min_ang = @math.acos(clamped) * (180.0 / @numeric.PI)
  {
    min_angle_deg: min_ang,
    max_aspect_ratio: max_ar,
    mean_aspect_ratio: sum_ar / nt.to_double(),
  }
}

///|
/// Exports this 2D triangular mesh (and optional nodal scalar field) to legacy VTK ASCII format.
pub fn TriMesh2D::to_vtk(
  self : TriMesh2D,
  point_scalars? : Array[Double],
  field_name? : String = "solution",
) -> String {
  let sb = StringBuilder()
  sb.write_string("# vtk DataFile Version 3.0\n")
  sb.write_string("moonScienceCore TriMesh2D\n")
  sb.write_string("ASCII\n")
  sb.write_string("DATASET UNSTRUCTURED_GRID\n")
  let nv = self.vertices.length()
  sb.write_string("POINTS \{nv} double\n")
  for v in self.vertices {
    sb.write_string("\{v.x} \{v.y} 0.0\n")
  }
  let nt = self.triangles.length()
  sb.write_string("CELLS \{nt} \{nt * 4}\n")
  for tri in self.triangles {
    sb.write_string("3 \{tri.0} \{tri.1} \{tri.2}\n")
  }
  sb.write_string("CELL_TYPES \{nt}\n")
  for _i = 0; _i < nt; _i = _i + 1 {
    sb.write_string("5\n")
  }
  match point_scalars {
    Some(vals) =>
      if vals.length() == nv {
        sb.write_string("POINT_DATA \{nv}\n")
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
