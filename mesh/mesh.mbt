///|
/// Structured and unstructured computational meshes for FDM, FVM, and FEM simulations.

///|
/// 1D structured grid with node coordinates `x[0..n-1]`.
#derive(Debug)
pub struct Grid1D {
  x : Array[Double]
}

///|
pub fn Grid1D::uniform(
  a : Double,
  b : Double,
  n : Int,
) -> Grid1D raise @numeric.NumericError {
  if n < 2 || b <= a {
    raise @numeric.InvalidInput("Grid1D::uniform: requires n >= 2 and b > a")
  }
  { x: @numeric.linspace(a, b, n) }
}

///|
pub fn Grid1D::len(self : Grid1D) -> Int {
  self.x.length()
}

///|
pub fn Grid1D::dx(self : Grid1D, i : Int) -> Double {
  self.x[i + 1] - self.x[i]
}

///|
pub fn Grid1D::cell_centers(self : Grid1D) -> Array[Double] {
  Array::makei(self.x.length() - 1, fn(i) { 0.5 * (self.x[i] + self.x[i + 1]) })
}

///|
/// 2D structured Cartesian grid `(x[0..nx-1], y[0..ny-1])`.
#derive(Debug)
pub struct Grid2D {
  x : Array[Double]
  y : Array[Double]
}

///|
pub fn Grid2D::uniform(
  ax : Double,
  bx : Double,
  nx : Int,
  ay : Double,
  by : Double,
  ny : Int,
) -> Grid2D raise @numeric.NumericError {
  if nx < 2 || ny < 2 || bx <= ax || by <= ay {
    raise @numeric.InvalidInput("Grid2D::uniform: invalid grid specification")
  }
  { x: @numeric.linspace(ax, bx, nx), y: @numeric.linspace(ay, by, ny) }
}

///|
pub fn Grid2D::nx(self : Grid2D) -> Int {
  self.x.length()
}

///|
pub fn Grid2D::ny(self : Grid2D) -> Int {
  self.y.length()
}

///|
pub fn Grid2D::node_index(self : Grid2D, ix : Int, iy : Int) -> Int {
  iy * self.x.length() + ix
}

///|
/// Unstructured 2D triangular mesh for FEM / FVM.
#derive(Debug)
pub struct TriMesh2D {
  vertices : Array[@vector.Vec2]
  triangles : Array[(Int, Int, Int)]
  boundary_nodes : Array[Int]
}

///|
/// Generates a structured-topology triangular mesh over `[ax, bx] x [ay, by]` with `nx x ny` quads
/// (yielding `2 * nx * ny` CCW triangles) and automatically tags boundary vertices.
pub fn TriMesh2D::rectangle(
  ax : Double,
  bx : Double,
  nx : Int,
  ay : Double,
  by : Double,
  ny : Int,
) -> TriMesh2D raise @numeric.NumericError {
  if nx < 1 || ny < 1 || bx <= ax || by <= ay {
    raise @numeric.InvalidInput("TriMesh2D::rectangle: invalid dimensions")
  }
  let xs = @numeric.linspace(ax, bx, nx + 1)
  let ys = @numeric.linspace(ay, by, ny + 1)
  let verts : Array[@vector.Vec2] = []
  let bnodes : Array[Int] = []
  for j = 0; j <= ny; j = j + 1 {
    for i = 0; i <= nx; i = i + 1 {
      let id = verts.length()
      verts.push(@vector.Vec2::new(xs[i], ys[j]))
      if i == 0 || i == nx || j == 0 || j == ny {
        bnodes.push(id)
      }
    }
  }
  let stride = nx + 1
  let tris : Array[(Int, Int, Int)] = []
  for j = 0; j < ny; j = j + 1 {
    for i = 0; i < nx; i = i + 1 {
      let v00 = j * stride + i
      let v10 = v00 + 1
      let v01 = (j + 1) * stride + i
      let v11 = v01 + 1
      tris.push((v00, v10, v11))
      tris.push((v00, v11, v01))
    }
  }
  { vertices: verts, triangles: tris, boundary_nodes: bnodes }
}

///|
/// Builds an unstructured triangular mesh from arbitrary 2D points via Delaunay triangulation.
pub fn TriMesh2D::from_points(
  points : Array[@vector.Vec2],
) -> TriMesh2D raise @numeric.NumericError {
  let tris = @spatial.delaunay_2d(points)
  let hull = @spatial.convex_hull_2d(points)
  { vertices: points.copy(), triangles: tris, boundary_nodes: hull }
}

///|
pub fn TriMesh2D::triangle_area(self : TriMesh2D, tri_idx : Int) -> Double {
  let (i, j, k) = self.triangles[tri_idx]
  let a = self.vertices[i]
  let b = self.vertices[j]
  let c = self.vertices[k]
  0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs()
}

///|
pub fn TriMesh2D::total_area(self : TriMesh2D) -> Double {
  let mut s = 0.0
  for t = 0; t < self.triangles.length(); t = t + 1 {
    s += self.triangle_area(t)
  }
  s
}

///|
/// Uniform 1-to-4 midpoint refinement of every triangle in the mesh.
/// Uses a single-pass packed `Int64` edge map and flat boundary flags.
pub fn TriMesh2D::refine_uniform(self : TriMesh2D) -> TriMesh2D {
  let n_orig = self.vertices.length()
  let verts = self.vertices.copy()
  let is_bc = Array::make(n_orig, false)
  for bn in self.boundary_nodes {
    is_bc.unsafe_set(bn, true)
  }
  let edge_mid : Map[Int64, Int] = Map([], capacity=self.triangles.length() * 2)
  let get_mid = fn(u : Int, v : Int) -> Int {
    let key = if u < v {
      (u.to_int64() << 32) | v.to_int64()
    } else {
      (v.to_int64() << 32) | u.to_int64()
    }
    match edge_mid.get(key) {
      Some(id) => {
        // Shared interior edge -> midpoint is not on boundary
        is_bc.unsafe_set(id, false)
        id
      }
      None => {
        let id = verts.length()
        let p = verts.unsafe_get(u)
        let q = verts.unsafe_get(v)
        verts.push(@vector.Vec2::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y)))
        is_bc.push(is_bc.unsafe_get(u) && is_bc.unsafe_get(v))
        edge_mid.set(key, id)
        id
      }
    }
  }
  let new_tris : Array[(Int, Int, Int)] = Array(
    capacity=self.triangles.length() * 4,
  )
  for tri in self.triangles {
    let (a, b, c) = tri
    let ab = get_mid(a, b)
    let bc = get_mid(b, c)
    let ca = get_mid(c, a)
    new_tris.push((a, ab, ca))
    new_tris.push((ab, b, bc))
    new_tris.push((ca, bc, c))
    new_tris.push((ab, bc, ca))
  }
  let new_bn : Array[Int] = []
  let nv = verts.length()
  for id = 0; id < nv; id = id + 1 {
    if is_bc.unsafe_get(id) {
      new_bn.push(id)
    }
  }
  { vertices: verts, triangles: new_tris, boundary_nodes: new_bn }
}
