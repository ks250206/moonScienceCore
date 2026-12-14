///|
/// Numerical quadrature: Composite Simpson's rule, arbitrary-order Gauss-Legendre,
/// adaptive 15-point Gauss-Kronrod (G7-K15, QUADPACK core), and 2D tensor quadrature.

///|
/// Diagnostic result of adaptive numerical quadrature.
#derive(Debug)
pub struct QuadResult {
  value : Double
  abs_error : Double
  n_eval : Int
  n_subdivisions : Int
  converged : Bool
}

///|
/// Composite Simpson's rule on sampled data `(y, x)` (supports arbitrary uniform or non-uniform grids).
pub fn simpson(
  y : Array[Double],
  x : Array[Double],
) -> Double raise @numeric.NumericError {
  let n = y.length()
  if n != x.length() {
    raise @numeric.InvalidDimension("simpson: y and x length mismatch")
  }
  if n < 2 {
    return 0.0
  }
  if n == 2 {
    return 0.5 * (y[0] + y[1]) * (x[1] - x[0])
  }
  let mut sum = 0.0
  let mut i = 0
  while i + 2 < n {
    let h0 = x[i + 1] - x[i]
    let h1 = x[i + 2] - x[i + 1]
    let hsum = h0 + h1
    let hprod = h0 * h1
    let h0_div_h1 = h0 / h1
    sum += (hsum / 6.0) *
      (
        (2.0 - 1.0 / h0_div_h1) * y[i] +
        (hsum * hsum / hprod) * y[i + 1] +
        (2.0 - h0_div_h1) * y[i + 2]
      )
    i += 2
  }
  // If even number of samples (odd number of intervals), add last interval via 2nd-order quadratic rule
  if n % 2 == 0 {
    let h0 = x[n - 2] - x[n - 3]
    let h1 = x[n - 1] - x[n - 2]
    let a = (2.0 * h1 * h1 + 3.0 * h0 * h1) / (6.0 * (h0 + h1))
    let b = (h1 * h1 + 3.0 * h0 * h1) / (6.0 * h0)
    let c = (h1 * h1 * h1) / (6.0 * h0 * (h0 + h1))
    sum += a * y[n - 1] + b * y[n - 2] - c * y[n - 3]
  }
  sum
}

///|
/// Composite Simpson's rule on a function `f` over `[a, b]` with `n` even subintervals.
pub fn simpson_fn(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  n_in : Int,
) -> Double raise @numeric.NumericError {
  if n_in < 2 {
    raise @numeric.InvalidInput("simpson_fn: n must be >= 2")
  }
  let n = if n_in % 2 == 0 { n_in } else { n_in + 1 }
  let h = (b - a) / n.to_double()
  let mut sum = f(a) + f(b)
  for i = 1; i < n; i = i + 1 {
    let w = if i % 2 == 1 { 4.0 } else { 2.0 }
    sum += w * f(a + i.to_double() * h)
  }
  sum * h / 3.0
}

///|
/// Computes n-point Gauss-Legendre nodes and weights on `[-1, 1]` to machine precision
/// via Newton refinement on Legendre polynomials `P_n(x)`.
pub fn gauss_legendre_nodes(
  n : Int,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  if n < 1 {
    raise @numeric.InvalidInput("gauss_legendre_nodes: n must be >= 1")
  }
  let xs = Array::make(n, 0.0)
  let ws = Array::make(n, 0.0)
  let m = (n + 1) / 2
  let nf = n.to_double()
  for i = 0; i < m; i = i + 1 {
    // Asymptotic initial guess for i-th root
    let mut z = @math.cos(@numeric.PI * (i.to_double() + 0.75) / (nf + 0.5))
    for _it = 0; _it < 20; _it = _it + 1 {
      let pn = @special.legendre_p(n, z)
      let pnm1 = @special.legendre_p(n - 1, z)
      let dp = nf * (z * pn - pnm1) / (z * z - 1.0)
      let dz = pn / dp
      z -= dz
      if dz.abs() <= 1.0e-15 {
        break
      }
    }
    let pn = @special.legendre_p(n, z)
    let pnm1 = @special.legendre_p(n - 1, z)
    let dp = nf * (z * pn - pnm1) / (z * z - 1.0)
    let w = 2.0 / ((1.0 - z * z) * dp * dp)
    xs[i] = -z
    xs[n - 1 - i] = z
    ws[i] = w
    ws[n - 1 - i] = w
  }
  (xs, ws)
}

///|
/// Fixed-order n-point Gauss-Legendre quadrature on `[a, b]`.
pub fn gauss_legendre(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  n? : Int = 16,
) -> Double raise @numeric.NumericError {
  let (nodes, weights) = gauss_legendre_nodes(n)
  let mid = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let mut sum = 0.0
  for i = 0; i < n; i = i + 1 {
    sum += weights[i] * f(mid + half * nodes[i])
  }
  half * sum
}

///|
/// 15-point Gauss-Kronrod (G7-K15) abscissae and weights on `[0, 1]` (symmetric around 0).
let gk15_xgk : FixedArray[Double] = [
  0.991455371120812639206854697526329,
  0.949107912342758524526189684047851,
  0.864864423359769072789712788640926,
  0.741531185599394439863864773280788,
  0.586087235467691130294144838258730,
  0.405845151377397166906606412076961,
  0.207784955007898467600689403773245,
  0.0,
]

let gk15_wgk : FixedArray[Double] = [
  0.022935322010529224963732008058970,
  0.063092092629978553290700663189204,
  0.104790010322250183839876322541518,
  0.140653259715525918745189590510238,
  0.169004726639267902826583426598550,
  0.190350578064785409913256402421014,
  0.204432940075298892414161999234649,
  0.209482141084727828012999174891714,
]

let gk15_wg : FixedArray[Double] = [
  0.129484966168869693270611432679082,
  0.279705391489276667901467771423780,
  0.381830050505118944950369775488975,
  0.417959183673469387755102040816327,
]

///|
/// Evaluates the 15-point Gauss-Kronrod rule on `[a, b]`, returning `(k15_est, abs_err)`.
fn gk15_panel(f : (Double) -> Double, a : Double, b : Double) -> (Double, Double) {
  let center = 0.5 * (a + b)
  let half = 0.5 * (b - a)
  let f_center = f(center)
  let mut res_g = gk15_wg[3] * f_center
  let mut res_k = gk15_wgk[7] * f_center
  for j = 0; j < 7; j = j + 1 {
    let dx = half * gk15_xgk[j]
    let fsum = f(center - dx) + f(center + dx)
    res_k += gk15_wgk[j] * fsum
    if j % 2 == 1 {
      res_g += gk15_wg[j / 2] * fsum
    }
  }
  let val = res_k * half
  let err = ((res_k - res_g) * half).abs()
  (val, err)
}

///|
/// Adaptive 15-point Gauss-Kronrod quadrature (`quad`) on `[a, b]`.
/// Subdivides the interval with largest local error until `err <= max(epsabs, epsrel * |I|)`.
pub fn quad(
  f : (Double) -> Double,
  a : Double,
  b : Double,
  epsabs? : Double = 1.0e-10,
  epsrel? : Double = 1.0e-10,
  max_subdivisions? : Int = 200,
) -> QuadResult {
  if a == b {
    return { value: 0.0, abs_error: 0.0, n_eval: 0, n_subdivisions: 0, converged: true }
  }
  let (v0, e0) = gk15_panel(f, a, b)
  let segs : Array[(Double, Double, Double, Double)] = [(a, b, v0, e0)]
  let mut total_val = v0
  let mut total_err = e0
  let mut n_eval = 15
  let mut n_sub = 1
  while n_sub < max_subdivisions {
    let tol = @cmp.maximum(epsabs, epsrel * total_val.abs())
    if total_err <= tol {
      return {
        value: total_val,
        abs_error: total_err,
        n_eval,
        n_subdivisions: n_sub,
        converged: true,
      }
    }
    // Find segment with largest error
    let mut worst = 0
    for i = 1; i < segs.length(); i = i + 1 {
      if segs[i].3 > segs[worst].3 {
        worst = i
      }
    }
    let (sa, sb, sv, se) = segs[worst]
    if (sb - sa).abs() <= 1.0e-14 * @cmp.maximum(1.0, sa.abs() + sb.abs()) {
      break
    }
    let mid = 0.5 * (sa + sb)
    let (v1, e1) = gk15_panel(f, sa, mid)
    let (v2, e2) = gk15_panel(f, mid, sb)
    n_eval += 30
    total_val = total_val - sv + v1 + v2
    total_err = total_err - se + e1 + e2
    segs[worst] = (sa, mid, v1, e1)
    segs.push((mid, sb, v2, e2))
    n_sub += 1
  }
  let tol = @cmp.maximum(epsabs, epsrel * total_val.abs())
  {
    value: total_val,
    abs_error: total_err,
    n_eval,
    n_subdivisions: n_sub,
    converged: total_err <= tol,
  }
}

///|
/// 2D Gauss-Legendre tensor quadrature of `f(x, y)` over `[ax, bx] x [ay, by]`.
pub fn dblquad(
  f : (Double, Double) -> Double,
  ax : Double,
  bx : Double,
  ay : Double,
  by : Double,
  n? : Int = 12,
) -> Double raise @numeric.NumericError {
  let (nodes, weights) = gauss_legendre_nodes(n)
  let mx = 0.5 * (ax + bx)
  let hx = 0.5 * (bx - ax)
  let my = 0.5 * (ay + by)
  let hy = 0.5 * (by - ay)
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    let x = mx + hx * nodes[i]
    let mut inner = 0.0
    for j = 0; j < n; j = j + 1 {
      let y = my + hy * nodes[j]
      inner += weights[j] * f(x, y)
    }
    total += weights[i] * inner
  }
  hx * hy * total
}
