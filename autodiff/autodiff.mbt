///|
/// Automatic differentiation:
/// - Forward-mode Dual numbers (`Dual`) for exact derivatives, gradients, Jacobians, and Hessians
/// - Reverse-mode Wengert Tape (`Tape`, `Var`) for O(1)-pass gradients of high-dimensional scalar objectives.

///|
/// Dual number `val + der * epsilon` (`epsilon^2 = 0`) for exact forward-mode AD.
#derive(Eq, Debug)
pub(all) struct Dual {
  val : Double
  der : Double
}

///|
pub fn Dual::new(val : Double, der : Double) -> Dual {
  { val, der }
}

///|
pub fn Dual::const_val(val : Double) -> Dual {
  { val, der: 0.0 }
}

///|
pub fn Dual::var_val(val : Double) -> Dual {
  { val, der: 1.0 }
}

///|
pub impl Add for Dual with fn add(self, other) {
  { val: self.val + other.val, der: self.der + other.der }
}

///|
pub impl Sub for Dual with fn sub(self, other) {
  { val: self.val - other.val, der: self.der - other.der }
}

///|
pub impl Neg for Dual with fn neg(self) {
  { val: -self.val, der: -self.der }
}

///|
pub impl Mul for Dual with fn mul(self, other) {
  {
    val: self.val * other.val,
    der: self.der * other.val + self.val * other.der,
  }
}

///|
pub impl Div for Dual with fn div(self, other) {
  {
    val: self.val / other.val,
    der: (self.der * other.val - self.val * other.der) / (other.val * other.val),
  }
}

///|
pub fn Dual::scale(self : Dual, s : Double) -> Dual {
  { val: self.val * s, der: self.der * s }
}

///|
pub fn Dual::sqrt(self : Dual) -> Dual {
  let s = self.val.sqrt()
  { val: s, der: self.der / (2.0 * s) }
}

///|
pub fn Dual::exp(self : Dual) -> Dual {
  let e = @math.exp(self.val)
  { val: e, der: e * self.der }
}

///|
pub fn Dual::ln(self : Dual) -> Dual {
  { val: @math.ln(self.val), der: self.der / self.val }
}

///|
pub fn Dual::pow_const(self : Dual, p : Double) -> Dual {
  let v = @math.pow(self.val, p)
  let d = if p == 0.0 {
    0.0
  } else {
    p * @math.pow(self.val, p - 1.0) * self.der
  }
  { val: v, der: d }
}

///|
pub fn Dual::sin(self : Dual) -> Dual {
  { val: @math.sin(self.val), der: @math.cos(self.val) * self.der }
}

///|
pub fn Dual::cos(self : Dual) -> Dual {
  { val: @math.cos(self.val), der: -@math.sin(self.val) * self.der }
}

///|
pub fn Dual::tan(self : Dual) -> Dual {
  let c = @math.cos(self.val)
  { val: @math.tan(self.val), der: self.der / (c * c) }
}

///|
pub fn Dual::tanh(self : Dual) -> Dual {
  let th = @math.tanh(self.val)
  { val: th, der: (1.0 - th * th) * self.der }
}

///|
/// Forward-mode exact scalar derivative returning `(f(x), f'(x))`.
pub fn forward_diff(f : (Dual) -> Dual, x : Double) -> (Double, Double) {
  let d = f(Dual::var_val(x))
  (d.val, d.der)
}

///|
/// Forward-mode exact gradient of `f : R^n -> R` returning `(f(x), grad(x))`.
pub fn forward_gradient(
  f : (Array[Dual]) -> Dual,
  x : Array[Double],
) -> (Double, Array[Double]) {
  let n = x.length()
  let grad = Array::make(n, 0.0)
  let inputs = Array::makei(n, fn(j) { Dual::const_val(x[j]) })
  let mut val = 0.0
  for i = 0; i < n; i = i + 1 {
    inputs.unsafe_set(i, Dual::var_val(x.unsafe_get(i)))
    let res = f(inputs)
    inputs.unsafe_set(i, Dual::const_val(x.unsafe_get(i)))
    if i == 0 {
      val = res.val
    }
    grad.unsafe_set(i, res.der)
  }
  (val, grad)
}

///|
/// Forward-mode exact Jacobian of `f : R^n -> R^m` returning `(f(x), J)`.
pub fn forward_jacobian(
  f : (Array[Dual]) -> Array[Dual],
  x : Array[Double],
) -> (Array[Double], @matrix.Matrix) raise @numeric.NumericError {
  let n = x.length()
  let inputs = Array::makei(n, fn(j) { Dual::const_val(x[j]) })
  if n > 0 {
    inputs.unsafe_set(0, Dual::var_val(x.unsafe_get(0)))
  }
  let col0 = f(inputs)
  if n > 0 {
    inputs.unsafe_set(0, Dual::const_val(x.unsafe_get(0)))
  }
  let m = col0.length()
  let fval = Array::makei(m, fn(i) { col0[i].val })
  let jac = @matrix.Matrix::zeros(m, n)
  if n > 0 {
    for i = 0; i < m; i = i + 1 {
      jac.unsafe_set(i, 0, col0.unsafe_get(i).der)
    }
    for j = 1; j < n; j = j + 1 {
      inputs.unsafe_set(j, Dual::var_val(x.unsafe_get(j)))
      let col = f(inputs)
      inputs.unsafe_set(j, Dual::const_val(x.unsafe_get(j)))
      for i = 0; i < m; i = i + 1 {
        jac.unsafe_set(i, j, col.unsafe_get(i).der)
      }
    }
  }
  (fval, jac)
}

///|
/// Hessian matrix `H[i, j] = d^2 f / (dx_i dx_j)` via central difference of exact AD gradient,
/// exploiting Hessian symmetry (`i >= j`) and mutating a single `Array[Dual]` seed in-place.
pub fn hessian(
  f : (Array[Dual]) -> Dual,
  x : Array[Double],
  rel_step? : Double = @numeric.SQRT_EPS,
) -> @matrix.Matrix raise @numeric.NumericError {
  let n = x.length()
  let hmat = @matrix.Matrix::zeros(n, n)
  if n == 0 {
    return hmat
  }
  let inputs = Array::makei(n, fn(k) { Dual::const_val(x[k]) })
  let gp = FixedArray::make(n, 0.0)
  for j = 0; j < n; j = j + 1 {
    let xj = x.unsafe_get(j)
    let step = rel_step * (if xj.abs() > 1.0 { xj.abs() } else { 1.0 })
    let inv2h = 0.5 / step
    // Diagonal entry H[j, j]
    inputs.unsafe_set(j, Dual::var_val(xj + step))
    let gp_jj = f(inputs).der
    inputs.unsafe_set(j, Dual::var_val(xj - step))
    let gm_jj = f(inputs).der
    hmat.unsafe_set(j, j, (gp_jj - gm_jj) * inv2h)
    // Lower-triangle entries H[i, j] = H[j, i] for i > j
    if j + 1 < n {
      inputs.unsafe_set(j, Dual::const_val(xj + step))
      for i = j + 1; i < n; i = i + 1 {
        let xi = x.unsafe_get(i)
        inputs.unsafe_set(i, Dual::var_val(xi))
        gp.unsafe_set(i, f(inputs).der)
        inputs.unsafe_set(i, Dual::const_val(xi))
      }
      inputs.unsafe_set(j, Dual::const_val(xj - step))
      for i = j + 1; i < n; i = i + 1 {
        let xi = x.unsafe_get(i)
        inputs.unsafe_set(i, Dual::var_val(xi))
        let gm_ij = f(inputs).der
        inputs.unsafe_set(i, Dual::const_val(xi))
        let hij = (gp.unsafe_get(i) - gm_ij) * inv2h
        hmat.unsafe_set(i, j, hij)
        hmat.unsafe_set(j, i, hij)
      }
    }
    inputs.unsafe_set(j, Dual::const_val(xj))
  }
  hmat
}

///|
priv struct TapeNode {
  p0 : Int
  p1 : Int
  w0 : Double
  w1 : Double
}

///|
/// Reverse-mode AD Wengert tape recording elementary operations for O(1)-pass adjoints.
pub struct Tape {
  priv nodes : Array[TapeNode]
}

///|
/// Tracked variable handle on a reverse-mode `Tape`.
#derive(Eq, Debug)
pub struct Var {
  id : Int
  val : Double
}

///|
pub fn Tape::new() -> Tape {
  { nodes: [] }
}

///|
pub fn Tape::variable(self : Tape, val : Double) -> Var {
  let id = self.nodes.length()
  self.nodes.push({ p0: -1, p1: -1, w0: 0.0, w1: 0.0 })
  { id, val }
}

///|
fn Tape::push_unary(self : Tape, a : Var, val : Double, da : Double) -> Var {
  let id = self.nodes.length()
  self.nodes.push({ p0: a.id, p1: -1, w0: da, w1: 0.0 })
  { id, val }
}

///|
fn Tape::push_binary(
  self : Tape,
  a : Var,
  b : Var,
  val : Double,
  da : Double,
  db : Double,
) -> Var {
  let id = self.nodes.length()
  self.nodes.push({ p0: a.id, p1: b.id, w0: da, w1: db })
  { id, val }
}

///|
pub fn Tape::add(self : Tape, a : Var, b : Var) -> Var {
  self.push_binary(a, b, a.val + b.val, 1.0, 1.0)
}

///|
pub fn Tape::sub(self : Tape, a : Var, b : Var) -> Var {
  self.push_binary(a, b, a.val - b.val, 1.0, -1.0)
}

///|
pub fn Tape::mul(self : Tape, a : Var, b : Var) -> Var {
  self.push_binary(a, b, a.val * b.val, b.val, a.val)
}

///|
pub fn Tape::div(self : Tape, a : Var, b : Var) -> Var {
  let inv = 1.0 / b.val
  self.push_binary(a, b, a.val * inv, inv, -a.val * inv * inv)
}

///|
pub fn Tape::scale(self : Tape, a : Var, c : Double) -> Var {
  self.push_unary(a, a.val * c, c)
}

///|
pub fn Tape::add_const(self : Tape, a : Var, c : Double) -> Var {
  self.push_unary(a, a.val + c, 1.0)
}

///|
pub fn Tape::exp(self : Tape, a : Var) -> Var {
  let e = @math.exp(a.val)
  self.push_unary(a, e, e)
}

///|
pub fn Tape::ln(self : Tape, a : Var) -> Var {
  self.push_unary(a, @math.ln(a.val), 1.0 / a.val)
}

///|
pub fn Tape::sqrt(self : Tape, a : Var) -> Var {
  let s = a.val.sqrt()
  self.push_unary(a, s, 0.5 / s)
}

///|
pub fn Tape::sin(self : Tape, a : Var) -> Var {
  self.push_unary(a, @math.sin(a.val), @math.cos(a.val))
}

///|
pub fn Tape::cos(self : Tape, a : Var) -> Var {
  self.push_unary(a, @math.cos(a.val), -@math.sin(a.val))
}

///|
pub fn Tape::pow_const(self : Tape, a : Var, p : Double) -> Var {
  let v = @math.pow(a.val, p)
  let d = if p == 0.0 { 0.0 } else { p * @math.pow(a.val, p - 1.0) }
  self.push_unary(a, v, d)
}

///|
/// Reverse-mode backpropagation pass from scalar `output`, returning adjoint array indexed by `Var.id`.
pub fn Tape::backward(self : Tape, output : Var) -> Array[Double] {
  let n = self.nodes.length()
  let adj = Array::make(n, 0.0)
  adj[output.id] = 1.0
  for i = output.id; i >= 0; i = i - 1 {
    let g = adj[i]
    if g != 0.0 {
      let node = self.nodes[i]
      if node.p0 >= 0 {
        adj[node.p0] += g * node.w0
      }
      if node.p1 >= 0 {
        adj[node.p1] += g * node.w1
      }
    }
  }
  adj
}

///|
/// Computes `(f(x), grad(x))` in a single reverse-mode pass.
pub fn reverse_gradient(
  f : (Tape, Array[Var]) -> Var,
  x : Array[Double],
) -> (Double, Array[Double]) {
  let tape = Tape::new()
  let vars = Array::makei(x.length(), fn(i) { tape.variable(x[i]) })
  let out = f(tape, vars)
  let adj = tape.backward(out)
  (out.val, Array::makei(x.length(), fn(i) { adj[vars[i].id] }))
}
