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
  let mut min_ang = 180.0
  let mut max_ar = 0.0
  let mut sum_ar = 0.0
  for t = 0; t < nt; t = t + 1 {
    let (i, j, k) = self.triangles[t]
    let p0 = self.vertices[i]
    let p1 = self.vertices[j]
    let p2 = self.vertices[k]
    let a = p1.distance(p2)
    let b = p2.distance(p0)
    let c = p0.distance(p1)
    let area = self.triangle_area(t)
    let s = 0.5 * (a + b + c)
    let inradius = if s > 1.0e-18 { area / s } else { 1.0e-18 }
    let lmax = if a >= b && a >= c { a } else if b >= c { b } else { c }
    // Normalized aspect ratio: 1.0 for equilateral triangle
    let ar = lmax / (2.0 * (3.0).sqrt() * inradius)
    if ar > max_ar { max_ar = ar }
    sum_ar += ar
    // Smallest angle via law of cosines (opposite shortest edge)
    let (s_short, o1, o2) = if a <= b && a <= c {
      (a, b, c)
    } else if b <= c {
      (b, a, c)
    } else {
      (c, a, b)
    }
    let cos_ang = @numeric.clamp(
      (o1 * o1 + o2 * o2 - s_short * s_short) / (2.0 * o1 * o2),
      -1.0,
      1.0,
    )
    let ang_deg = @math.acos(cos_ang) * 180.0 / @numeric.PI
    if ang_deg < min_ang { min_ang = ang_deg }
  }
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
