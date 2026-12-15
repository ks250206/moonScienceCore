///|
/// Specialized Gaussian, spectral, and spherical quadrature rules for physics & quantum chemistry:
/// - `gauss_laguerre_nodes`, `gauss_laguerre`: Generalized Gauss-Laguerre quadrature for `int_0^inf x^alpha e^{-x} f(x) dx`
/// - `gauss_hermite_nodes`, `gauss_hermite`: Gauss-Hermite quadrature for `int_{-inf}^inf e^{-x^2} f(x) dx`
/// - `clenshaw_curtis_nodes`, `clenshaw_curtis`: Clenshaw-Curtis Chebyshev-extremum quadrature on `[a, b]`
/// - `LebedevPoint`, `lebedev_grid`, `integrate_sphere_lebedev`: Octahedral-symmetric Lebedev spherical
///   quadrature rules on `S^2` (orders 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194) with weights summing to `4 * pi`.

///|
/// Single quadrature point on the unit sphere `S^2` for Lebedev spherical integration.
/// Coordinates satisfy `x^2 + y^2 + z^2 = 1`, and `sum_i weight_i = 4 * pi` so that
/// `sum_i weight_i * f(x_i, y_i, z_i) = int_{S^2} f dOmega`.
#derive(Debug)
pub struct LebedevPoint {
  x : Double
  y : Double
  z : Double
  weight : Double
}

///|
priv struct QuadRuleCache {
  nodes : FixedArray[Double]
  weights : FixedArray[Double]
}

///|
priv struct LebedevSoa {
  xs : FixedArray[Double]
  ys : FixedArray[Double]
  zs : FixedArray[Double]
  ws : FixedArray[Double]
}

///|
let gh_cache : FixedArray[QuadRuleCache?] = FixedArray::make(5, None)

///|
let glag_cache : FixedArray[QuadRuleCache?] = FixedArray::make(3, None)

///|
let cc_cache : FixedArray[QuadRuleCache?] = FixedArray::make(3, None)

///|
let lebedev_soa_cache : FixedArray[LebedevSoa?] = FixedArray::make(11, None)

///|
fn gh_slot(n : Int) -> Int {
  match n {
    8 => 0
    16 => 1
    24 => 2
    32 => 3
    64 => 4
    _ => -1
  }
}

///|
fn glag_slot(n : Int) -> Int {
  match n {
    8 => 0
    16 => 1
    32 => 2
    _ => -1
  }
}

///|
fn cc_slot(n : Int) -> Int {
  match n {
    17 => 0
    33 => 1
    65 => 2
    _ => -1
  }
}

///|
fn lebedev_slot(order : Int) -> Int {
  match order {
    6 => 0
    14 => 1
    26 => 2
    38 => 3
    50 => 4
    74 => 5
    86 => 6
    110 => 7
    146 => 8
    170 => 9
    194 => 10
    _ => -1
  }
}

///|
fn fixed_to_array(a : FixedArray[Double]) -> Array[Double] {
  Array::makei(a.length(), fn(i) { a.unsafe_get(i) })
}

///|
fn compute_gauss_laguerre_fixed(
  n : Int,
  alpha : Double,
) -> QuadRuleCache raise @numeric.NumericError {
  let mu0 = @special.gamma(alpha + 1.0)
  if n == 1 {
    return {
      nodes: FixedArray::make(1, 1.0 + alpha),
      weights: FixedArray::make(1, mu0),
    }
  }
  let jac = @matrix.Matrix::zeros(n, n)
  for k = 0; k < n; k = k + 1 {
    let fk = k.to_double()
    jac.unsafe_set(k, k, 2.0 * fk + alpha + 1.0)
    if k + 1 < n {
      let fk1 = (k + 1).to_double()
      let b = (fk1 * (fk1 + alpha)).sqrt()
      jac.unsafe_set(k, k + 1, b)
      jac.unsafe_set(k + 1, k, b)
    }
  }
  let eig = @linalg.eigh(jac)
  let ev = eig.eigenvalues
  let vecs = eig.eigenvectors
  let nodes = FixedArray::make(n, 0.0)
  let weights = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    nodes.unsafe_set(i, ev.unsafe_get(i))
    let v0 = vecs.unsafe_get(0, i)
    weights.unsafe_set(i, mu0 * v0 * v0)
  }
  { nodes, weights }
}

///|
fn get_gauss_laguerre_rule(
  n : Int,
  alpha : Double,
) -> QuadRuleCache raise @numeric.NumericError {
  if n < 1 {
    raise @numeric.InvalidInput("gauss_laguerre_nodes: n must be >= 1")
  }
  if alpha <= -1.0 || !@numeric.is_finite(alpha) {
    raise @numeric.OutOfRange(
      "gauss_laguerre_nodes: alpha must be finite and > -1",
    )
  }
  if alpha == 0.0 {
    let slot = glag_slot(n)
    if slot >= 0 {
      match glag_cache.unsafe_get(slot) {
        Some(rule) => return rule
        None => {
          let rule = compute_gauss_laguerre_fixed(n, 0.0)
          glag_cache.unsafe_set(slot, Some(rule))
          return rule
        }
      }
    }
  }
  compute_gauss_laguerre_fixed(n, alpha)
}

///|
/// Generalized Gauss-Laguerre nodes and weights of order `n >= 1` for the weight
/// `w(x) = x^alpha * exp(-x)` on `[0, +inf)` (`alpha > -1`).
/// Computed via the Golub-Welsch symmetric tridiagonal Jacobi matrix eigendecomposition.
pub fn gauss_laguerre_nodes(
  n : Int,
  alpha? : Double = 0.0,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let rule = get_gauss_laguerre_rule(n, alpha)
  (fixed_to_array(rule.nodes), fixed_to_array(rule.weights))
}

///|
/// Generalized Gauss-Laguerre quadrature approximating `int_0^inf x^alpha * exp(-x) * f(x) dx`.
pub fn gauss_laguerre(
  f : (Double) -> Double,
  n : Int,
  alpha? : Double = 0.0,
) -> Double raise @numeric.NumericError {
  let rule = get_gauss_laguerre_rule(n, alpha)
  let nodes = rule.nodes
  let weights = rule.weights
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += weights.unsafe_get(i) * f(nodes.unsafe_get(i))
  }
  sum
}

///|
fn compute_gauss_hermite_fixed(
  n : Int,
) -> QuadRuleCache raise @numeric.NumericError {
  let mu0 = @numeric.SQRT_PI
  if n == 1 {
    return {
      nodes: FixedArray::make(1, 0.0),
      weights: FixedArray::make(1, mu0),
    }
  }
  let jac = @matrix.Matrix::zeros(n, n)
  for k = 0; k + 1 < n; k = k + 1 {
    let b = (0.5 * (k + 1).to_double()).sqrt()
    jac.unsafe_set(k, k + 1, b)
    jac.unsafe_set(k + 1, k, b)
  }
  let eig = @linalg.eigh(jac)
  let ev = eig.eigenvalues
  let vecs = eig.eigenvectors
  let nodes = FixedArray::make(n, 0.0)
  let weights = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    nodes.unsafe_set(i, ev.unsafe_get(i))
    let v0 = vecs.unsafe_get(0, i)
    weights.unsafe_set(i, mu0 * v0 * v0)
  }
  // Enforce exact anti-symmetry of nodes and symmetry of weights
  let half = n / 2
  for i = 0; i < half; i = i + 1 {
    let j = n - 1 - i
    let x_avg = 0.5 * (nodes.unsafe_get(j) - nodes.unsafe_get(i))
    let w_avg = 0.5 * (weights.unsafe_get(i) + weights.unsafe_get(j))
    nodes.unsafe_set(i, -x_avg)
    nodes.unsafe_set(j, x_avg)
    weights.unsafe_set(i, w_avg)
    weights.unsafe_set(j, w_avg)
  }
  if (n & 1) == 1 {
    nodes.unsafe_set(half, 0.0)
  }
  { nodes, weights }
}

///|
fn get_gauss_hermite_rule(
  n : Int,
) -> QuadRuleCache raise @numeric.NumericError {
  if n < 1 {
    raise @numeric.InvalidInput("gauss_hermite_nodes: n must be >= 1")
  }
  let slot = gh_slot(n)
  if slot >= 0 {
    match gh_cache.unsafe_get(slot) {
      Some(rule) => return rule
      None => {
        let rule = compute_gauss_hermite_fixed(n)
        gh_cache.unsafe_set(slot, Some(rule))
        return rule
      }
    }
  }
  compute_gauss_hermite_fixed(n)
}

///|
/// Gauss-Hermite nodes and weights of order `n >= 1` for the weight `w(x) = exp(-x^2)` on `(-inf, +inf)`.
/// Computed via the Golub-Welsch symmetric tridiagonal Jacobi matrix eigendecomposition.
pub fn gauss_hermite_nodes(
  n : Int,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let rule = get_gauss_hermite_rule(n)
  (fixed_to_array(rule.nodes), fixed_to_array(rule.weights))
}

///|
/// Gauss-Hermite quadrature approximating `int_{-inf}^inf exp(-x^2) * f(x) dx`.
pub fn gauss_hermite(
  f : (Double) -> Double,
  n : Int,
) -> Double raise @numeric.NumericError {
  let rule = get_gauss_hermite_rule(n)
  let nodes = rule.nodes
  let weights = rule.weights
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += weights.unsafe_get(i) * f(nodes.unsafe_get(i))
  }
  sum
}

///|
fn compute_clenshaw_curtis_fixed(n : Int) -> QuadRuleCache {
  if n == 1 {
    return {
      nodes: FixedArray::make(1, 0.0),
      weights: FixedArray::make(1, 2.0),
    }
  }
  let m = n - 1
  let mf = m.to_double()
  let nodes = FixedArray::make(n, 0.0)
  let weights = FixedArray::make(n, 0.0)
  let half_m = m / 2
  let inv_mf = 1.0 / mf
  let pi_over_m = @numeric.PI * inv_mf
  // Exploit exact symmetry x_{m-k} = -x_k, w_{m-k} = w_k and 3-term Chebyshev recurrence
  for k = 0; k <= half_m; k = k + 1 {
    let theta = k.to_double() * pi_over_m
    let c1 = @math.cos(theta)
    let c2 = 2.0 * c1 * c1 - 1.0
    let two_c2 = 2.0 * c2
    nodes.unsafe_set(k, -c1)
    nodes.unsafe_set(m - k, c1)
    let mut s = 0.0
    let mut c_prev = 1.0
    let mut c_curr = c2
    for j = 1; j <= half_m; j = j + 1 {
      let bj = if 2 * j == m { 1.0 } else { 2.0 }
      let fj = j.to_double()
      s += bj * c_curr / (4.0 * fj * fj - 1.0)
      let c_next = two_c2 * c_curr - c_prev
      c_prev = c_curr
      c_curr = c_next
    }
    let ck = if k == 0 { 1.0 } else { 2.0 }
    let wk = ck * (1.0 - s) * inv_mf
    weights.unsafe_set(k, wk)
    weights.unsafe_set(m - k, wk)
  }
  // Exact endpoints and center
  nodes.unsafe_set(0, -1.0)
  nodes.unsafe_set(m, 1.0)
  if (m & 1) == 0 {
    nodes.unsafe_set(half_m, 0.0)
  }
  { nodes, weights }
}

///|
fn get_clenshaw_curtis_rule(
  n : Int,
) -> QuadRuleCache raise @numeric.NumericError {
  if n < 1 {
    raise @numeric.InvalidInput("clenshaw_curtis_nodes: n must be >= 1")
  }
  let slot = cc_slot(n)
  if slot >= 0 {
    match cc_cache.unsafe_get(slot) {
      Some(rule) => return rule
      None => {
        let rule = compute_clenshaw_curtis_fixed(n)
        cc_cache.unsafe_set(slot, Some(rule))
        return rule
      }
    }
  }
  compute_clenshaw_curtis_fixed(n)
}

///|
/// Clenshaw-Curtis quadrature nodes and weights of order `n >= 1` on `[-1, 1]`.
/// Nodes are the Chebyshev extrema `x_k = -cos(k * pi / (n - 1))` ordered ascending from `-1` to `+1`.
pub fn clenshaw_curtis_nodes(
  n : Int,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  let rule = get_clenshaw_curtis_rule(n)
  (fixed_to_array(rule.nodes), fixed_to_array(rule.weights))
}

///|
/// Clenshaw-Curtis quadrature approximating `int_a^b f(x) dx` using `n >= 1` Chebyshev extrema.
pub fn clenshaw_curtis(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  n : Int,
) -> Double raise @numeric.NumericError {
  let rule = get_clenshaw_curtis_rule(n)
  let nodes = rule.nodes
  let weights = rule.weights
  let mid = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += weights.unsafe_get(i) * f(mid + half * nodes.unsafe_get(i))
  }
  half * sum
}

///|
/// Appends the 6-point octahedral orbit A1: `(+-1, 0, 0)` and cyclic permutations.
fn push_orbit_a1(pts : Array[LebedevPoint], w_norm : Double) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  pts.push({ x: 1.0, y: 0.0, z: 0.0, weight: w })
  pts.push({ x: -1.0, y: 0.0, z: 0.0, weight: w })
  pts.push({ x: 0.0, y: 1.0, z: 0.0, weight: w })
  pts.push({ x: 0.0, y: -1.0, z: 0.0, weight: w })
  pts.push({ x: 0.0, y: 0.0, z: 1.0, weight: w })
  pts.push({ x: 0.0, y: 0.0, z: -1.0, weight: w })
}

///|
/// Appends the 12-point octahedral orbit A2: `(+-1/sqrt(2), +-1/sqrt(2), 0)` and permutations.
fn push_orbit_a2(pts : Array[LebedevPoint], w_norm : Double) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  let a = 1.0 / @numeric.SQRT_2
  let signs : FixedArray[Double] = [-a, a]
  for i = 0; i < 2; i = i + 1 {
    let s1 = signs.unsafe_get(i)
    for j = 0; j < 2; j = j + 1 {
      let s2 = signs.unsafe_get(j)
      pts.push({ x: s1, y: s2, z: 0.0, weight: w })
      pts.push({ x: s1, y: 0.0, z: s2, weight: w })
      pts.push({ x: 0.0, y: s1, z: s2, weight: w })
    }
  }
}

///|
/// Appends the 8-point octahedral orbit A3: `(+-1/sqrt(3), +-1/sqrt(3), +-1/sqrt(3))`.
fn push_orbit_a3(pts : Array[LebedevPoint], w_norm : Double) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  let a = 1.0 / 3.0.sqrt()
  let signs : FixedArray[Double] = [-a, a]
  for i = 0; i < 2; i = i + 1 {
    let s1 = signs.unsafe_get(i)
    for j = 0; j < 2; j = j + 1 {
      let s2 = signs.unsafe_get(j)
      for k = 0; k < 2; k = k + 1 {
        let s3 = signs.unsafe_get(k)
        pts.push({ x: s1, y: s2, z: s3, weight: w })
      }
    }
  }
}

///|
/// Appends a 24-point octahedral orbit B(l, m): `(+-l, +-l, +-m)` and permutations (`2l^2 + m^2 = 1`).
fn push_orbit_b(
  pts : Array[LebedevPoint],
  l : Double,
  m : Double,
  w_norm : Double,
) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  let signs : FixedArray[Double] = [-1.0, 1.0]
  for i = 0; i < 2; i = i + 1 {
    let s1 = signs.unsafe_get(i)
    for j = 0; j < 2; j = j + 1 {
      let s2 = signs.unsafe_get(j)
      for k = 0; k < 2; k = k + 1 {
        let s3 = signs.unsafe_get(k)
        pts.push({ x: s1 * l, y: s2 * l, z: s3 * m, weight: w })
        pts.push({ x: s1 * l, y: s2 * m, z: s3 * l, weight: w })
        pts.push({ x: s1 * m, y: s2 * l, z: s3 * l, weight: w })
      }
    }
  }
}

///|
/// Appends a 24-point octahedral orbit C(p, q): `(+-p, +-q, 0)` and all coordinate permutations (`p^2 + q^2 = 1`).
fn push_orbit_c(
  pts : Array[LebedevPoint],
  p : Double,
  q : Double,
  w_norm : Double,
) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  let signs : FixedArray[Double] = [-1.0, 1.0]
  for i = 0; i < 2; i = i + 1 {
    let s1 = signs.unsafe_get(i)
    for j = 0; j < 2; j = j + 1 {
      let s2 = signs.unsafe_get(j)
      pts.push({ x: s1 * p, y: s2 * q, z: 0.0, weight: w })
      pts.push({ x: s1 * q, y: s2 * p, z: 0.0, weight: w })
      pts.push({ x: s1 * p, y: 0.0, z: s2 * q, weight: w })
      pts.push({ x: s1 * q, y: 0.0, z: s2 * p, weight: w })
      pts.push({ x: 0.0, y: s1 * p, z: s2 * q, weight: w })
      pts.push({ x: 0.0, y: s1 * q, z: s2 * p, weight: w })
    }
  }
}

///|
/// Appends a 48-point octahedral orbit D(r, s, t): all 6 permutations and 8 sign combinations (`r^2+s^2+t^2=1`).
fn push_orbit_d(
  pts : Array[LebedevPoint],
  r : Double,
  s : Double,
  t : Double,
  w_norm : Double,
) -> Unit {
  let w = 4.0 * @numeric.PI * w_norm
  let px : FixedArray[Double] = [r, r, s, s, t, t]
  let py : FixedArray[Double] = [s, t, r, t, r, s]
  let pz : FixedArray[Double] = [t, s, t, r, s, r]
  let signs : FixedArray[Double] = [-1.0, 1.0]
  for p = 0; p < 6; p = p + 1 {
    let vx = px.unsafe_get(p)
    let vy = py.unsafe_get(p)
    let vz = pz.unsafe_get(p)
    for i = 0; i < 2; i = i + 1 {
      let s1 = signs.unsafe_get(i)
      for j = 0; j < 2; j = j + 1 {
        let s2 = signs.unsafe_get(j)
        for k = 0; k < 2; k = k + 1 {
          let s3 = signs.unsafe_get(k)
          pts.push({ x: s1 * vx, y: s2 * vy, z: s3 * vz, weight: w })
        }
      }
    }
  }
}

///|
/// Returns an exact octahedral-symmetric Lebedev spherical quadrature grid on the unit sphere `S^2`.
///
/// Supported point counts `order` (with exact spherical harmonic degree `L`):
/// - `6` (L=3), `14` (L=5), `26` (L=7), `38` (L=9), `50` (L=11), `74` (L=13),
///   `86` (L=15), `110` (L=17), `146` (L=19), `170` (L=21), `194` (L=23).
///
/// Weights sum to `4 * pi` so `sum(p.weight * f(p.x, p.y, p.z)) = int_{S^2} f dOmega`.
fn build_lebedev_points(
  order : Int,
) -> Array[LebedevPoint] raise @numeric.NumericError {
  let pts : Array[LebedevPoint] = Array(capacity=order)
  match order {
    6 => {
      // L = 3: A1(6)
      push_orbit_a1(pts, 1.0 / 6.0)
    }
    14 => {
      // L = 5: A1(6) + A3(8)
      push_orbit_a1(pts, 1.0 / 15.0)
      push_orbit_a3(pts, 0.075)
    }
    26 => {
      // L = 7: A1(6) + A2(12) + A3(8)
      push_orbit_a1(pts, 1.0 / 21.0)
      push_orbit_a2(pts, 4.0 / 105.0)
      push_orbit_a3(pts, 9.0 / 280.0)
    }
    38 => {
      // L = 9: A1(6) + A3(8) + C(24)
      push_orbit_a1(pts, 1.0 / 105.0)
      push_orbit_a3(pts, 9.0 / 280.0)
      push_orbit_c(
        pts, 0.45970084338098305, 0.8880738339771153, 1.0 / 35.0,
      )
    }
    50 => {
      // L = 11: A1(6) + A2(12) + A3(8) + B(24)
      push_orbit_a1(pts, 0.012698412698412698)
      push_orbit_a2(pts, 0.022574955908289243)
      push_orbit_a3(pts, 0.02109375)
      push_orbit_b(
        pts, 0.30151134457776363, 0.9045340337332909, 0.02017333553791887,
      )
    }
    74 => {
      // L = 13: A1(6) + A2(12) + A3(8) + B(24) + C(24)
      push_orbit_a1(pts, 0.0005130671797338464)
      push_orbit_a2(pts, 0.01660406956574204)
      push_orbit_a3(pts, -0.029586038961038962)
      push_orbit_b(
        pts, 0.4803844614152614, 0.7337993857053428, 0.026576207082159464,
      )
      push_orbit_c(
        pts, 0.32077264898077645, 0.9471562213625879, 0.01652217099371571,
      )
    }
    86 => {
      // L = 15: A1(6) + A3(8) + 2*B(48) + C(24)
      push_orbit_a1(pts, 0.011544011544011544)
      push_orbit_a3(pts, 0.011943909085856283)
      push_orbit_b(
        pts, 0.6943540066026663, 0.18906355288539547, 0.011876501294537142,
      )
      push_orbit_b(
        pts, 0.36960284645415026, 0.8525183117012676, 0.011110555710603402,
      )
      push_orbit_c(
        pts, 0.3742430390903412, 0.9273306571511725, 0.011812303746904475,
      )
    }
    110 => {
      // L = 17: A1(6) + A3(8) + 3*B(72) + C(24)
      push_orbit_a1(pts, 0.0038282704949371615)
      push_orbit_a3(pts, 0.009793737512487513)
      push_orbit_b(
        pts, 0.6904210483822921, 0.21595729184584883, 0.009942814891178103,
      )
      push_orbit_b(
        pts, 0.39568947305594193, 0.8287699812525922, 0.009595471336070962,
      )
      push_orbit_b(
        pts, 0.18511563534473616, 0.9651240350865941, 0.008211737283191111,
      )
      push_orbit_c(
        pts, 0.4783690288121502, 0.8781589106040661, 0.009694996361663029,
      )
    }
    146 => {
      // L = 19: A1(6) + A2(12) + A3(8) + 2*B(48) + C(24) + D(48)
      push_orbit_a1(pts, 0.0062311866635998605)
      push_orbit_a2(pts, 0.007913582690846072)
      push_orbit_a3(pts, 0.008559575701091362)
      push_orbit_b(
        pts, 0.675586904540603, 0.29523663191835187, 0.004644831901554378,
      )
      push_orbit_b(
        pts, 0.20174230665308415, 0.9584362698753558, 0.00773637393132387,
      )
      push_orbit_c(
        pts, 0.44366820780621363, 0.8961911187810457, 0.007625284539988765,
      )
      push_orbit_d(
        pts, 0.2995799659482638, 0.4961882891085466, 0.8148920331884283, 0.006646198191056433,
      )
    }
    170 => {
      // L = 21: A1(6) + A2(12) + A3(8) + 3*B(72) + C(24) + D(48)
      push_orbit_a1(pts, 0.005544842902037364)
      push_orbit_a2(pts, 0.006071332770670752)
      push_orbit_a3(pts, 0.006383674773515093)
      push_orbit_b(
        pts, 0.6743601460362766, 0.3007935951377015, 0.006317929009813725,
      )
      push_orbit_b(
        pts, 0.431891069671941, 0.7917955593934921, 0.006201670006589077,
      )
      push_orbit_b(
        pts, 0.25512526211141345, 0.9326425903126906, 0.00518338758774779,
      )
      push_orbit_c(
        pts, 0.26139313603359887, 0.9652324219764483, 0.005477143385137348,
      )
      push_orbit_d(
        pts, 0.14466307443251153, 0.49904531617960374, 0.8544158046846588, 0.005968383987681156,
      )
    }
    194 => {
      // L = 23: A1(6) + A2(12) + A3(8) + 4*B(96) + C(24) + D(48)
      push_orbit_a1(pts, 0.0017823404472446112)
      push_orbit_a2(pts, 0.005716905949977102)
      push_orbit_a3(pts, 0.005573383178848738)
      push_orbit_b(
        pts, 0.6712973442695226, 0.31419699418258606, 0.005608704082587997,
      )
      push_orbit_b(
        pts, 0.4446933178717437, 0.7774932193147671, 0.0055187714672736135,
      )
      push_orbit_b(
        pts, 0.28924656275754385, 0.9125090968674737, 0.005158237711805383,
      )
      push_orbit_b(
        pts, 0.12993354476500668, 0.9829723027072533, 0.004106777028169394,
      )
      push_orbit_c(
        pts, 0.34577021976112826, 0.9383192181375916, 0.005051846064614809,
      )
      push_orbit_d(
        pts, 0.15904171053835295, 0.525118572443642, 0.8360360154824589, 0.0055302489162330935,
      )
    }
    _ =>
      raise @numeric.InvalidInput(
        "lebedev_grid: unsupported order \{order}; supported orders are 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194",
      )
  }
  pts
}

///|
fn get_lebedev_soa(order : Int) -> LebedevSoa raise @numeric.NumericError {
  let slot = lebedev_slot(order)
  if slot < 0 {
    raise @numeric.InvalidInput(
      "lebedev_grid: unsupported order \{order}; supported orders are 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194",
    )
  }
  match lebedev_soa_cache.unsafe_get(slot) {
    Some(soa) => soa
    None => {
      let pts = build_lebedev_points(order)
      let n = pts.length()
      let xs = FixedArray::make(n, 0.0)
      let ys = FixedArray::make(n, 0.0)
      let zs = FixedArray::make(n, 0.0)
      let ws = FixedArray::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        let p = pts.unsafe_get(i)
        xs.unsafe_set(i, p.x)
        ys.unsafe_set(i, p.y)
        zs.unsafe_set(i, p.z)
        ws.unsafe_set(i, p.weight)
      }
      let soa : LebedevSoa = { xs, ys, zs, ws }
      lebedev_soa_cache.unsafe_set(slot, Some(soa))
      soa
    }
  }
}

///|
/// Returns an exact octahedral-symmetric Lebedev spherical quadrature grid on the unit sphere `S^2`.
///
/// Supported point counts `order` (with exact spherical harmonic degree `L`):
/// - `6` (L=3), `14` (L=5), `26` (L=7), `38` (L=9), `50` (L=11), `74` (L=13),
///   `86` (L=15), `110` (L=17), `146` (L=19), `170` (L=21), `194` (L=23).
///
/// Weights sum to `4 * pi` so `sum(p.weight * f(p.x, p.y, p.z)) = int_{S^2} f dOmega`.
pub fn lebedev_grid(
  order : Int,
) -> Array[LebedevPoint] raise @numeric.NumericError {
  let soa = get_lebedev_soa(order)
  let n = soa.xs.length()
  Array::makei(n, fn(i) {
    {
      x: soa.xs.unsafe_get(i),
      y: soa.ys.unsafe_get(i),
      z: soa.zs.unsafe_get(i),
      weight: soa.ws.unsafe_get(i),
    }
  })
}

///|
/// Integrates a scalar function `f(x, y, z)` over the unit sphere `S^2` using a Lebedev grid
/// of the specified `order` (default `110`, exact up to spherical harmonic degree `L = 17`).
pub fn integrate_sphere_lebedev(
  f : (Double, Double, Double) -> Double,
  order? : Int = 110,
) -> Double raise @numeric.NumericError {
  let soa = get_lebedev_soa(order)
  let xs = soa.xs
  let ys = soa.ys
  let zs = soa.zs
  let ws = soa.ws
  let n = xs.length()
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += ws.unsafe_get(i) *
      f(xs.unsafe_get(i), ys.unsafe_get(i), zs.unsafe_get(i))
  }
  sum
}
