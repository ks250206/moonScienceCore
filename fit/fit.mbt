///|
/// Unified lmfit-inspired scientific curve fitting engine:
/// - Parameter management with bounds, fixing, sharing, and algebraic constraint expressions (`expr`)
/// - Composable model algebra (`gaussian_model() + lorentzian_model() + linear_model()`)
/// - Real, multi-dataset, complex-valued (EIS), and generic residual fitting
/// - Full statistical diagnostics: covariance, correlation, standard errors, chi^2, reduced chi^2,
///   R^2, RMSE, AIC, BIC, Student-t confidence intervals, and residual bootstrap uncertainty.

///|
/// A single model parameter with optional bounds, characteristic scale, fixed flag, and constraint expression.
#derive(Debug)
pub struct Parameter {
  name : String
  value : Double
  min : Double?
  max : Double?
  scale : Double?
  vary : Bool
  expr : String?
}

///|
pub fn Parameter::new(
  name : String,
  value : Double,
  min? : Double,
  max? : Double,
  scale? : Double,
  vary? : Bool = true,
  expr? : String,
) -> Parameter {
  // Constrained expression parameters are derived, not independently varied
  let is_vary = match expr {
    Some(_) => false
    None => vary
  }
  { name, value, min, max, scale, vary: is_vary, expr }
}

///|
/// Ordered collection of named `Parameter`s supporting bounds, scaling, fixing, sharing, and `expr` tying.
#derive(Debug)
pub struct Parameters {
  order : Array[String]
  items : Map[String, Parameter]
}

///|
pub fn Parameters::new() -> Parameters {
  { order: [], items: Map([]) }
}

///|
/// Adds or replaces a parameter in the collection.
pub fn Parameters::add(
  self : Parameters,
  name : String,
  value : Double,
  min? : Double,
  max? : Double,
  scale? : Double,
  vary? : Bool = true,
  expr? : String,
) -> Unit {
  if !self.items.contains(name) {
    self.order.push(name)
  }
  self.items[name] = Parameter::new(name, value, min?, max?, scale?, vary~, expr?)
}

///|
pub fn Parameters::get(self : Parameters, name : String) -> Parameter? {
  self.items.get(name)
}

///|
/// Returns the ordered list of free (varied) parameter names.
pub fn Parameters::free_names(self : Parameters) -> Array[String] {
  let out : Array[String] = []
  for name in self.order {
    match self.items.get(name) {
      Some(p) => if p.vary && p.expr is None { out.push(name) }
      None => ()
    }
  }
  out
}

///|
/// Collects the ordered names of expression-constrained parameters once.
fn Parameters::expr_names(self : Parameters) -> Array[String] {
  let out : Array[String] = []
  for name in self.order {
    match self.items.get(name) {
      Some(p) =>
        match p.expr {
          Some(_) => out.push(name)
          None => ()
        }
      None => ()
    }
  }
  out
}

///|
/// Initializes a reusable parameter environment map with all baseline parameter values.
fn Parameters::init_env(self : Parameters) -> Map[String, Double] {
  let env : Map[String, Double] = Map([])
  for name in self.order {
    match self.items.get(name) {
      Some(p) => env[name] = p.value
      None => ()
    }
  }
  env
}

///|
/// Zero-allocation parameter resolution into a pre-initialized reusable `env` map.
fn Parameters::resolve_into(
  self : Parameters,
  free_names : Array[String],
  x : Array[Double],
  env : Map[String, Double],
  expr_names : Array[String],
) -> Unit raise @numeric.NumericError {
  for i = 0; i < free_names.length(); i = i + 1 {
    env[free_names.unsafe_get(i)] = x.unsafe_get(i)
  }
  if expr_names.is_empty() {
    return
  }
  let max_passes = expr_names.length() + 1
  for _pass = 0; _pass < max_passes; _pass = _pass + 1 {
    let mut changed = false
    for name in expr_names {
      match self.items.get(name) {
        Some(p) =>
          match p.expr {
            Some(ex) => {
              let mut v = eval_expr(ex, env)
              match p.min {
                Some(lo) => if v < lo { v = lo }
                None => ()
              }
              match p.max {
                Some(hi) => if v > hi { v = hi }
                None => ()
              }
              match env.get(name) {
                Some(prev) =>
                  if (prev - v).abs() > 1.0e-15 {
                    changed = true
                  }
                None => changed = true
              }
              env[name] = v
            }
            None => ()
          }
        None => ()
      }
    }
    if !changed {
      break
    }
  }
}

///|
/// Evaluates all parameters (including `expr`-constrained ones) from a free-parameter vector `x`.
pub fn Parameters::resolve(
  self : Parameters,
  free_names : Array[String],
  x : Array[Double],
) -> Map[String, Double] raise @numeric.NumericError {
  let env = self.init_env()
  let expr_names = self.expr_names()
  self.resolve_into(free_names, x, env, expr_names)
  env
}

///|
/// Composable parametric 1D model supporting `+` and `*` model algebra, zero-allocation
/// `eval_into`, individual component inspection, and internal analytic/component-sparse Jacobians.
pub struct Model {
  name : String
  param_names : Array[String]
  eval_fn : (Array[Double], Map[String, Double]) -> Array[Double] raise @numeric.NumericError
  eval_into_fn : (Array[Double], Map[String, Double], Array[Double], Bool) -> Unit raise @numeric.NumericError
  components : Array[(String, (Array[Double], Map[String, Double]) -> Array[Double] raise @numeric.NumericError)]
  priv analytic_jac_fn : ((Array[Double], Map[String, Double], Map[String, Int], FixedArray[Double], Int, Array[Double]?) -> Unit raise @numeric.NumericError)?
  priv add_parts : Array[Model]?
}

///|
pub fn Model::eval(
  self : Model,
  x : Array[Double],
  values : Map[String, Double],
) -> Array[Double] raise @numeric.NumericError {
  (self.eval_fn)(x, values)
}

///|
/// Evaluates the model into a caller-supplied buffer `out` (`out.length() == x.length()`).
/// When `accumulate=true`, adds the model values into `out` in-place; otherwise overwrites `out`.
pub fn Model::eval_into(
  self : Model,
  x : Array[Double],
  values : Map[String, Double],
  out : Array[Double],
  accumulate? : Bool = false,
) -> Unit raise @numeric.NumericError {
  if out.length() != x.length() {
    raise @numeric.InvalidDimension("Model::eval_into: output length mismatch")
  }
  (self.eval_into_fn)(x, values, out, accumulate)
}

///|
/// Evaluates each additive component separately (e.g. separated XPS/XRD peaks & background).
pub fn Model::eval_components(
  self : Model,
  x : Array[Double],
  values : Map[String, Double],
) -> Map[String, Array[Double]] raise @numeric.NumericError {
  let out : Map[String, Array[Double]] = Map([])
  for comp in self.components {
    let (cname, cfn) = comp
    out[cname] = cfn(x, values)
  }
  out
}

///|
fn merge_unique(a : Array[String], b : Array[String]) -> Array[String] {
  let out = a.copy()
  for name in b {
    let mut exists = false
    for s in out {
      if s == name {
        exists = true
        break
      }
    }
    if !exists {
      out.push(name)
    }
  }
  out
}

///|
/// Additive model composition `m1 + m2` preserving individual component evaluators,
/// zero-allocation in-place accumulation via `eval_into`, and analytic/component-sparse Jacobians.
pub impl Add for Model with fn add(self, other) {
  let f1_into = self.eval_into_fn
  let f2_into = other.eval_into_fn
  let comps = self.components.copy()
  for c in other.components {
    comps.push(c)
  }
  let parts : Array[Model] = []
  match self.add_parts {
    Some(ps) => for p in ps { parts.push(p) }
    None => parts.push(self)
  }
  match other.add_parts {
    Some(ps) => for p in ps { parts.push(p) }
    None => parts.push(other)
  }
  let analytic_jac_fn = match (self.analytic_jac_fn, other.analytic_jac_fn) {
    (Some(j1), Some(j2)) =>
      Some(fn(
        x : Array[Double],
        vals : Map[String, Double],
        col_map : Map[String, Int],
        jraw : FixedArray[Double],
        n_vary : Int,
        weights : Array[Double]?,
      ) -> Unit raise @numeric.NumericError {
        j1(x, vals, col_map, jraw, n_vary, weights)
        j2(x, vals, col_map, jraw, n_vary, weights)
      })
    _ => None
  }
  let eval_into_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
    out : Array[Double],
    acc : Bool,
  ) -> Unit raise @numeric.NumericError {
    f1_into(x, vals, out, acc)
    f2_into(x, vals, out, true)
  }
  {
    name: "\{self.name} + \{other.name}",
    param_names: merge_unique(self.param_names, other.param_names),
    eval_fn: (x, vals) => {
      let out = Array::make(x.length(), 0.0)
      eval_into_fn(x, vals, out, false)
      out
    },
    eval_into_fn,
    components: comps,
    analytic_jac_fn,
    add_parts: Some(parts),
  }
}

///|
/// Multiplicative model composition `m1 * m2`.
pub impl Mul for Model with fn mul(self, other) {
  let f1_into = self.eval_into_fn
  let f2_into = other.eval_into_fn
  let combined_name = "(\{self.name} * \{other.name})"
  let eval_into_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
    out : Array[Double],
    acc : Bool,
  ) -> Unit raise @numeric.NumericError {
    let n = x.length()
    let y1 = Array::make(n, 0.0)
    let y2 = Array::make(n, 0.0)
    f1_into(x, vals, y1, false)
    f2_into(x, vals, y2, false)
    if acc {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, out.unsafe_get(i) + y1.unsafe_get(i) * y2.unsafe_get(i))
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, y1.unsafe_get(i) * y2.unsafe_get(i))
      }
    }
  }
  let eval_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let out = Array::make(x.length(), 0.0)
    eval_into_fn(x, vals, out, false)
    out
  }
  {
    name: combined_name,
    param_names: merge_unique(self.param_names, other.param_names),
    eval_fn,
    eval_into_fn,
    components: [(combined_name, eval_fn)],
    analytic_jac_fn: None,
    add_parts: None,
  }
}

///|
fn require_param(
  vals : Map[String, Double],
  name : String,
) -> Double raise @numeric.NumericError {
  match vals.get(name) {
    Some(v) => v
    None => raise @numeric.InvalidInput("Model::eval: missing parameter '\{name}'")
  }
}

///|
/// Internal helper creating a zero-allocation `Model` from an `eval_into_fn`.
fn fast_model(
  name : String,
  param_names : Array[String],
  eval_into_fn : (Array[Double], Map[String, Double], Array[Double], Bool) -> Unit raise @numeric.NumericError,
) -> Model {
  let eval_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let out = Array::make(x.length(), 0.0)
    eval_into_fn(x, vals, out, false)
    out
  }
  {
    name,
    param_names,
    eval_fn,
    eval_into_fn,
    components: [(name, eval_fn)],
    analytic_jac_fn: None,
    add_parts: None,
  }
}

///|
/// Internal helper creating a zero-allocation `Model` with an analytic Jacobian accumulator.
fn fast_model_analytic(
  name : String,
  param_names : Array[String],
  eval_into_fn : (Array[Double], Map[String, Double], Array[Double], Bool) -> Unit raise @numeric.NumericError,
  analytic_jac_fn : (Array[Double], Map[String, Double], Map[String, Int], FixedArray[Double], Int, Array[Double]?) -> Unit raise @numeric.NumericError,
) -> Model {
  let eval_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let out = Array::make(x.length(), 0.0)
    eval_into_fn(x, vals, out, false)
    out
  }
  {
    name,
    param_names,
    eval_fn,
    eval_into_fn,
    components: [(name, eval_fn)],
    analytic_jac_fn: Some(analytic_jac_fn),
    add_parts: None,
  }
}

///|
/// Creates a user-defined custom model.
pub fn custom_model(
  name : String,
  param_names : Array[String],
  eval_fn : (Array[Double], Map[String, Double]) -> Array[Double] raise @numeric.NumericError,
) -> Model {
  let eval_into_fn = fn(
    x : Array[Double],
    vals : Map[String, Double],
    out : Array[Double],
    acc : Bool,
  ) -> Unit raise @numeric.NumericError {
    let res = eval_fn(x, vals)
    let n = x.length()
    if acc {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, out.unsafe_get(i) + res.unsafe_get(i))
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, res.unsafe_get(i))
      }
    }
  }
  {
    name,
    param_names,
    eval_fn,
    eval_into_fn,
    components: [(name, eval_fn)],
    analytic_jac_fn: None,
    add_parts: None,
  }
}

///|
/// Constant model: `f(x) = c`.
pub fn constant_model(prefix? : String = "") -> Model {
  let p_c = "\{prefix}c"
  let cname = if prefix == "" { "constant" } else { "\{prefix}constant" }
  fast_model_analytic(
    cname,
    [p_c],
    (x, vals, out, acc) => {
      let c = require_param(vals, p_c)
      let n = x.length()
      if acc {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, out.unsafe_get(i) + c)
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, c)
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let _ = require_param(vals, p_c)
      match col_map.get(p_c) {
        Some(col) => {
          let n = x.length()
          match weights {
            Some(w) =>
              for i = 0; i < n; i = i + 1 {
                let idx = i * n_vary + col
                jraw.unsafe_set(idx, jraw.unsafe_get(idx) + w.unsafe_get(i))
              }
            None =>
              for i = 0; i < n; i = i + 1 {
                let idx = i * n_vary + col
                jraw.unsafe_set(idx, jraw.unsafe_get(idx) + 1.0)
              }
          }
        }
        None => ()
      }
    },
  )
}

///|
/// Linear model: `f(x) = slope * x + intercept`.
pub fn linear_model(prefix? : String = "") -> Model {
  let p_s = "\{prefix}slope"
  let p_i = "\{prefix}intercept"
  let cname = if prefix == "" { "linear" } else { "\{prefix}linear" }
  fast_model_analytic(
    cname,
    [p_s, p_i],
    (x, vals, out, acc) => {
      let slope = require_param(vals, p_s)
      let intercept = require_param(vals, p_i)
      let n = x.length()
      if acc {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, out.unsafe_get(i) + slope * x.unsafe_get(i) + intercept)
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, slope * x.unsafe_get(i) + intercept)
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let _ = require_param(vals, p_s)
      let _ = require_param(vals, p_i)
      let cs = col_map.get(p_s).unwrap_or(-1)
      let ci = col_map.get(p_i).unwrap_or(-1)
      if cs < 0 && ci < 0 {
        return
      }
      let n = x.length()
      match weights {
        Some(w) =>
          for i = 0; i < n; i = i + 1 {
            let wi = w.unsafe_get(i)
            let row = i * n_vary
            if cs >= 0 {
              jraw.unsafe_set(row + cs, jraw.unsafe_get(row + cs) + wi * x.unsafe_get(i))
            }
            if ci >= 0 {
              jraw.unsafe_set(row + ci, jraw.unsafe_get(row + ci) + wi)
            }
          }
        None =>
          for i = 0; i < n; i = i + 1 {
            let row = i * n_vary
            if cs >= 0 {
              jraw.unsafe_set(row + cs, jraw.unsafe_get(row + cs) + x.unsafe_get(i))
            }
            if ci >= 0 {
              jraw.unsafe_set(row + ci, jraw.unsafe_get(row + ci) + 1.0)
            }
          }
      }
    },
  )
}

///|
/// Polynomial model of given `degree`: `f(x) = c0 + c1*x + ... + c{d}*x^d`.
pub fn polynomial_model(degree : Int, prefix? : String = "") -> Model {
  let names = Array::makei(degree + 1, fn(k) { "\{prefix}c\{k}" })
  let cname = if prefix == "" { "poly" } else { "\{prefix}poly" }
  fast_model_analytic(
    cname,
    names,
    (x, vals, out, acc) => {
      let coeffs = FixedArray::make(degree + 1, 0.0)
      for k = 0; k <= degree; k = k + 1 {
        coeffs.unsafe_set(k, require_param(vals, names.unsafe_get(k)))
      }
      let n = x.length()
      if acc {
        for i = 0; i < n; i = i + 1 {
          let xi = x.unsafe_get(i)
          let mut h = 0.0
          for k = degree; k >= 0; k = k - 1 {
            h = h * xi + coeffs.unsafe_get(k)
          }
          out.unsafe_set(i, out.unsafe_get(i) + h)
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          let xi = x.unsafe_get(i)
          let mut h = 0.0
          for k = degree; k >= 0; k = k - 1 {
            h = h * xi + coeffs.unsafe_get(k)
          }
          out.unsafe_set(i, h)
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let cols = FixedArray::make(degree + 1, -1)
      let mut any = false
      for k = 0; k <= degree; k = k + 1 {
        let nm = names.unsafe_get(k)
        let _ = require_param(vals, nm)
        let c = col_map.get(nm).unwrap_or(-1)
        cols.unsafe_set(k, c)
        if c >= 0 {
          any = true
        }
      }
      if !any {
        return
      }
      let n = x.length()
      match weights {
        Some(w) =>
          for i = 0; i < n; i = i + 1 {
            let xi = x.unsafe_get(i)
            let row = i * n_vary
            let mut pw = w.unsafe_get(i)
            for k = 0; k <= degree; k = k + 1 {
              let ck = cols.unsafe_get(k)
              if ck >= 0 {
                jraw.unsafe_set(row + ck, jraw.unsafe_get(row + ck) + pw)
              }
              pw *= xi
            }
          }
        None =>
          for i = 0; i < n; i = i + 1 {
            let xi = x.unsafe_get(i)
            let row = i * n_vary
            let mut pw = 1.0
            for k = 0; k <= degree; k = k + 1 {
              let ck = cols.unsafe_get(k)
              if ck >= 0 {
                jraw.unsafe_set(row + ck, jraw.unsafe_get(row + ck) + pw)
              }
              pw *= xi
            }
          }
      }
    },
  )
}

///|
/// Normalized Gaussian peak model (`amplitude`, `center`, `sigma`).
pub fn gaussian_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_s = "\{prefix}sigma"
  let cname = if prefix == "" { "gaussian" } else { "\{prefix}gaussian" }
  fast_model_analytic(
    cname,
    [p_a, p_c, p_s],
    (x, vals, out, acc) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let s = require_param(vals, p_s)
      let n = x.length()
      if s <= 0.0 {
        if !acc {
          for i = 0; i < n; i = i + 1 {
            out.unsafe_set(i, 0.0)
          }
        }
        return
      }
      let norm = a / (s * @numeric.SQRT_2 * @numeric.SQRT_PI)
      let inv_2s2 = -0.5 / (s * s)
      if acc {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          out.unsafe_set(i, out.unsafe_get(i) + norm * @math.exp(d * d * inv_2s2))
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          out.unsafe_set(i, norm * @math.exp(d * d * inv_2s2))
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let s = require_param(vals, p_s)
      if s <= 0.0 {
        return
      }
      let ca = col_map.get(p_a).unwrap_or(-1)
      let cc = col_map.get(p_c).unwrap_or(-1)
      let cs = col_map.get(p_s).unwrap_or(-1)
      if ca < 0 && cc < 0 && cs < 0 {
        return
      }
      let inv_s = 1.0 / s
      let inv_s2 = inv_s * inv_s
      let inv_2s2 = -0.5 * inv_s2
      let inv_norm_unit = inv_s / (@numeric.SQRT_2 * @numeric.SQRT_PI)
      let n = x.length()
      match weights {
        Some(w) =>
          for i = 0; i < n; i = i + 1 {
            let d = x.unsafe_get(i) - c
            let d2 = d * d
            let g0 = inv_norm_unit * @math.exp(d2 * inv_2s2)
            let wi = w.unsafe_get(i)
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + wi * g0)
            }
            if cc >= 0 || cs >= 0 {
              let wg = wi * a * g0
              if cc >= 0 {
                jraw.unsafe_set(
                  row + cc,
                  jraw.unsafe_get(row + cc) + wg * d * inv_s2,
                )
              }
              if cs >= 0 {
                jraw.unsafe_set(
                  row + cs,
                  jraw.unsafe_get(row + cs) + wg * (d2 * inv_s2 - 1.0) * inv_s,
                )
              }
            }
          }
        None =>
          for i = 0; i < n; i = i + 1 {
            let d = x.unsafe_get(i) - c
            let d2 = d * d
            let g0 = inv_norm_unit * @math.exp(d2 * inv_2s2)
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + g0)
            }
            if cc >= 0 || cs >= 0 {
              let ag = a * g0
              if cc >= 0 {
                jraw.unsafe_set(
                  row + cc,
                  jraw.unsafe_get(row + cc) + ag * d * inv_s2,
                )
              }
              if cs >= 0 {
                jraw.unsafe_set(
                  row + cs,
                  jraw.unsafe_get(row + cs) + ag * (d2 * inv_s2 - 1.0) * inv_s,
                )
              }
            }
          }
      }
    },
  )
}

///|
/// Normalized Lorentzian peak model (`amplitude`, `center`, `gamma`).
pub fn lorentzian_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_g = "\{prefix}gamma"
  let cname = if prefix == "" { "lorentzian" } else { "\{prefix}lorentzian" }
  fast_model_analytic(
    cname,
    [p_a, p_c, p_g],
    (x, vals, out, acc) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let g = require_param(vals, p_g)
      let n = x.length()
      if g <= 0.0 {
        if !acc {
          for i = 0; i < n; i = i + 1 {
            out.unsafe_set(i, 0.0)
          }
        }
        return
      }
      let norm = a * g / @numeric.PI
      let g2 = g * g
      if acc {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          out.unsafe_set(i, out.unsafe_get(i) + norm / (d * d + g2))
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          out.unsafe_set(i, norm / (d * d + g2))
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let g = require_param(vals, p_g)
      if g <= 0.0 {
        return
      }
      let ca = col_map.get(p_a).unwrap_or(-1)
      let cc = col_map.get(p_c).unwrap_or(-1)
      let cg = col_map.get(p_g).unwrap_or(-1)
      if ca < 0 && cc < 0 && cg < 0 {
        return
      }
      let g2 = g * g
      let inv_pi = 1.0 / @numeric.PI
      let g_pi = g * inv_pi
      let a_pi = a * inv_pi
      let two_ag_pi = 2.0 * a * g_pi
      let n = x.length()
      match weights {
        Some(w) =>
          for i = 0; i < n; i = i + 1 {
            let d = x.unsafe_get(i) - c
            let d2 = d * d
            let inv_den = 1.0 / (d2 + g2)
            let inv_den2 = inv_den * inv_den
            let wi = w.unsafe_get(i)
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + wi * g_pi * inv_den)
            }
            if cc >= 0 {
              jraw.unsafe_set(
                row + cc,
                jraw.unsafe_get(row + cc) + wi * two_ag_pi * d * inv_den2,
              )
            }
            if cg >= 0 {
              jraw.unsafe_set(
                row + cg,
                jraw.unsafe_get(row + cg) + wi * a_pi * (d2 - g2) * inv_den2,
              )
            }
          }
        None =>
          for i = 0; i < n; i = i + 1 {
            let d = x.unsafe_get(i) - c
            let d2 = d * d
            let inv_den = 1.0 / (d2 + g2)
            let inv_den2 = inv_den * inv_den
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + g_pi * inv_den)
            }
            if cc >= 0 {
              jraw.unsafe_set(
                row + cc,
                jraw.unsafe_get(row + cc) + two_ag_pi * d * inv_den2,
              )
            }
            if cg >= 0 {
              jraw.unsafe_set(
                row + cg,
                jraw.unsafe_get(row + cg) + a_pi * (d2 - g2) * inv_den2,
              )
            }
          }
      }
    },
  )
}

///|
/// Exact Voigt peak model (`amplitude`, `center`, `sigma`, `gamma`).
pub fn voigt_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_s = "\{prefix}sigma"
  let p_g = "\{prefix}gamma"
  let cname = if prefix == "" { "voigt" } else { "\{prefix}voigt" }
  fast_model(cname, [p_a, p_c, p_s, p_g], (x, vals, out, acc) => {
    let a = require_param(vals, p_a)
    let c = require_param(vals, p_c)
    let s = require_param(vals, p_s)
    let g = require_param(vals, p_g)
    let n = x.length()
    if acc {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, out.unsafe_get(i) + @signal.voigt(x.unsafe_get(i), a, c, s, g))
      }
    } else {
      for i = 0; i < n; i = i + 1 {
        out.unsafe_set(i, @signal.voigt(x.unsafe_get(i), a, c, s, g))
      }
    }
  })
}

///|
/// Pseudo-Voigt peak model (`amplitude`, `center`, `sigma`, `fraction`).
pub fn pseudo_voigt_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_c = "\{prefix}center"
  let p_s = "\{prefix}sigma"
  let p_f = "\{prefix}fraction"
  let cname = if prefix == "" { "pseudo_voigt" } else { "\{prefix}pseudo_voigt" }
  let sqrt_2ln2 = (2.0 * @numeric.LN_2).sqrt()
  fast_model_analytic(
    cname,
    [p_a, p_c, p_s, p_f],
    (x, vals, out, acc) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let s = require_param(vals, p_s)
      let f = require_param(vals, p_f)
      let n = x.length()
      if s <= 0.0 {
        if !acc {
          for i = 0; i < n; i = i + 1 {
            out.unsafe_set(i, 0.0)
          }
        }
        return
      }
      let sg = s / sqrt_2ln2
      let norm_g = (1.0 - f) * a / (sg * @numeric.SQRT_2 * @numeric.SQRT_PI)
      let inv_2sg2 = -0.5 / (sg * sg)
      let norm_l = f * a * s / @numeric.PI
      let s2 = s * s
      if acc {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          let d2 = d * d
          out.unsafe_set(
            i,
            out.unsafe_get(i) + norm_g * @math.exp(d2 * inv_2sg2) + norm_l / (d2 + s2),
          )
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          let d = x.unsafe_get(i) - c
          let d2 = d * d
          out.unsafe_set(i, norm_g * @math.exp(d2 * inv_2sg2) + norm_l / (d2 + s2))
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let a = require_param(vals, p_a)
      let c = require_param(vals, p_c)
      let s = require_param(vals, p_s)
      let f = require_param(vals, p_f)
      if s <= 0.0 {
        return
      }
      let ca = col_map.get(p_a).unwrap_or(-1)
      let cc = col_map.get(p_c).unwrap_or(-1)
      let cs = col_map.get(p_s).unwrap_or(-1)
      let cf = col_map.get(p_f).unwrap_or(-1)
      if ca < 0 && cc < 0 && cs < 0 && cf < 0 {
        return
      }
      let sg = s / sqrt_2ln2
      let inv_s = 1.0 / s
      let inv_sg2 = 1.0 / (sg * sg)
      let inv_2sg2 = -0.5 * inv_sg2
      let inv_g_unit = 1.0 / (sg * @numeric.SQRT_2 * @numeric.SQRT_PI)
      let inv_pi = 1.0 / @numeric.PI
      let s_pi = s * inv_pi
      let s2 = s * s
      let omf = 1.0 - f
      let n = x.length()
      for i = 0; i < n; i = i + 1 {
        let d = x.unsafe_get(i) - c
        let d2 = d * d
        let g0 = inv_g_unit * @math.exp(d2 * inv_2sg2)
        let inv_den = 1.0 / (d2 + s2)
        let l0 = s_pi * inv_den
        let wi = match weights {
          Some(w) => w.unsafe_get(i)
          None => 1.0
        }
        let row = i * n_vary
        if ca >= 0 {
          jraw.unsafe_set(
            row + ca,
            jraw.unsafe_get(row + ca) + wi * (omf * g0 + f * l0),
          )
        }
        if cc >= 0 {
          let dg_dc = a * g0 * d * inv_sg2
          let dl_dc = 2.0 * a * l0 * d * inv_den
          jraw.unsafe_set(
            row + cc,
            jraw.unsafe_get(row + cc) + wi * (omf * dg_dc + f * dl_dc),
          )
        }
        if cs >= 0 {
          let dg_ds = a * g0 * (d2 * inv_sg2 - 1.0) * inv_s
          let dl_ds = a * inv_pi * (d2 - s2) * inv_den * inv_den
          jraw.unsafe_set(
            row + cs,
            jraw.unsafe_get(row + cs) + wi * (omf * dg_ds + f * dl_ds),
          )
        }
        if cf >= 0 {
          jraw.unsafe_set(
            row + cf,
            jraw.unsafe_get(row + cf) + wi * a * (l0 - g0),
          )
        }
      }
    },
  )
}

///|
/// Exponential decay model: `f(x) = amplitude * exp(-x / decay)`.
pub fn exponential_model(prefix? : String = "") -> Model {
  let p_a = "\{prefix}amplitude"
  let p_d = "\{prefix}decay"
  let cname = if prefix == "" { "exponential" } else { "\{prefix}exponential" }
  fast_model_analytic(
    cname,
    [p_a, p_d],
    (x, vals, out, acc) => {
      let a = require_param(vals, p_a)
      let d = require_param(vals, p_d)
      let inv_d = -1.0 / d
      let n = x.length()
      if acc {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, out.unsafe_get(i) + a * @math.exp(x.unsafe_get(i) * inv_d))
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, a * @math.exp(x.unsafe_get(i) * inv_d))
        }
      }
    },
    (x, vals, col_map, jraw, n_vary, weights) => {
      let a = require_param(vals, p_a)
      let d = require_param(vals, p_d)
      let ca = col_map.get(p_a).unwrap_or(-1)
      let cd = col_map.get(p_d).unwrap_or(-1)
      if ca < 0 && cd < 0 {
        return
      }
      let inv_d = -1.0 / d
      let a_inv_d2 = a / (d * d)
      let n = x.length()
      match weights {
        Some(w) =>
          for i = 0; i < n; i = i + 1 {
            let xi = x.unsafe_get(i)
            let e = @math.exp(xi * inv_d)
            let wi = w.unsafe_get(i)
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + wi * e)
            }
            if cd >= 0 {
              jraw.unsafe_set(
                row + cd,
                jraw.unsafe_get(row + cd) + wi * a_inv_d2 * xi * e,
              )
            }
          }
        None =>
          for i = 0; i < n; i = i + 1 {
            let xi = x.unsafe_get(i)
            let e = @math.exp(xi * inv_d)
            let row = i * n_vary
            if ca >= 0 {
              jraw.unsafe_set(row + ca, jraw.unsafe_get(row + ca) + e)
            }
            if cd >= 0 {
              jraw.unsafe_set(
                row + cd,
                jraw.unsafe_get(row + cd) + a_inv_d2 * xi * e,
              )
            }
          }
      }
    },
  )
}

///|
/// Optimization method selection for `fit`.
#derive(Eq, Debug)
pub(all) enum FitMethod {
  LevenbergMarquardt
  TrustRegion
  NelderMead
  Bfgs
}

///|
/// Complete fit diagnostics, best parameters, uncertainties, goodness-of-fit, and covariance/correlation.
#derive(Debug)
pub struct FitResult {
  best_values : Map[String, Double]
  std_errors : Map[String, Double]
  free_names : Array[String]
  covariance : @matrix.Matrix?
  correlation : @matrix.Matrix?
  residuals : Array[Double]
  chi_sq : Double
  reduced_chi_sq : Double
  r_squared : Double
  rmse : Double
  aic : Double
  bic : Double
  n_data : Int
  n_vary : Int
  dof : Int
  n_iter : Int
  n_fev : Int
  converged : Bool
}

///|
/// Computes parameter covariance `reduced_chi_sq * (J^T J)^{-1}` directly from the SVD
/// of the column-equilibrated Jacobian `J_eq = J * diag(1 / ||J_{:,j}||_2)`.
/// Never forms `J^T J` (avoiding condition-number squaring), and returns `None` when
/// unconverged, underdetermined (`n_data <= n_vary`), or rank-deficient (`s_min <= rcond * s_max`).
fn compute_cov_from_jacobian(
  jac : @matrix.Matrix,
  reduced_chi_sq : Double,
  n_data : Int,
  n_vary : Int,
  converged : Bool,
  rcond? : Double = 1.0e-12,
) -> @matrix.Matrix? {
  if !converged || n_data <= n_vary || n_vary <= 0 || jac.rows() != n_data ||
    jac.cols() != n_vary {
    return None
  }
  let j_raw = jac.raw_data()
  let col_norms = FixedArray::make(n_vary, 0.0)
  for col = 0; col < n_vary; col = col + 1 {
    let mut csq = 0.0
    for i = 0; i < n_data; i = i + 1 {
      let v = j_raw.unsafe_get(i * n_vary + col)
      if !@numeric.is_finite(v) {
        return None
      }
      csq += v * v
    }
    let cn = csq.sqrt()
    if cn <= 0.0 || !@numeric.is_finite(cn) {
      return None
    }
    col_norms.unsafe_set(col, cn)
  }
  try {
    let j_eq = @matrix.Matrix::zeros(n_data, n_vary)
    let eq_raw = j_eq.raw_data()
    for col = 0; col < n_vary; col = col + 1 {
      let inv_cn = 1.0 / col_norms.unsafe_get(col)
      for i = 0; i < n_data; i = i + 1 {
        eq_raw.unsafe_set(
          i * n_vary + col,
          j_raw.unsafe_get(i * n_vary + col) * inv_cn,
        )
      }
    }
    let svd_target = if n_data > 2 * n_vary {
      // Thin in-place Householder QR: J_eq = Q * R (n_vary x n_vary), preserving singular values & V^T
      for k = 0; k < n_vary; k = k + 1 {
        let x0 = eq_raw.unsafe_get(k * n_vary + k)
        let mut tail_sq = 0.0
        for i = k + 1; i < n_data; i = i + 1 {
          let v = eq_raw.unsafe_get(i * n_vary + k)
          tail_sq += v * v
        }
        if tail_sq == 0.0 {
          continue
        }
        let norm_x = (x0 * x0 + tail_sq).sqrt()
        let r_diag = if x0 >= 0.0 { -norm_x } else { norm_x }
        let u0 = x0 - r_diag
        let beta = 2.0 / (u0 * u0 + tail_sq)
        eq_raw.unsafe_set(k * n_vary + k, r_diag)
        for j = k + 1; j < n_vary; j = j + 1 {
          let mut dot = u0 * eq_raw.unsafe_get(k * n_vary + j)
          for i = k + 1; i < n_data; i = i + 1 {
            dot += eq_raw.unsafe_get(i * n_vary + k) * eq_raw.unsafe_get(i * n_vary + j)
          }
          let tau = beta * dot
          eq_raw.unsafe_set(k * n_vary + j, eq_raw.unsafe_get(k * n_vary + j) - tau * u0)
          for i = k + 1; i < n_data; i = i + 1 {
            let idx = i * n_vary + j
            eq_raw.unsafe_set(idx, eq_raw.unsafe_get(idx) - tau * eq_raw.unsafe_get(i * n_vary + k))
          }
        }
      }
      let r_mat = @matrix.Matrix::zeros(n_vary, n_vary)
      let r_raw = r_mat.raw_data()
      for i = 0; i < n_vary; i = i + 1 {
        let roff = i * n_vary
        for j = i; j < n_vary; j = j + 1 {
          r_raw.unsafe_set(roff + j, eq_raw.unsafe_get(roff + j))
        }
      }
      r_mat
    } else {
      j_eq
    }
    let svd = @linalg.svd(svd_target)
    let s = svd.s
    let vt = svd.vt
    if s.length() < n_vary || s[0] <= 0.0 || !@numeric.is_finite(s[0]) {
      return None
    }
    if s[n_vary - 1] <= rcond * s[0] {
      return None
    }
    let inv_s2 = FixedArray::make(n_vary, 0.0)
    for r = 0; r < n_vary; r = r + 1 {
      let inv_sr = 1.0 / s[r]
      inv_s2.unsafe_set(r, inv_sr * inv_sr)
    }
    let cov = @matrix.Matrix::zeros(n_vary, n_vary)
    for i = 0; i < n_vary; i = i + 1 {
      let inv_ci = 1.0 / col_norms.unsafe_get(i)
      for j = i; j < n_vary; j = j + 1 {
        let mut sum = 0.0
        for r = 0; r < n_vary; r = r + 1 {
          sum += vt.unsafe_get(r, i) * vt.unsafe_get(r, j) * inv_s2.unsafe_get(r)
        }
        let val = reduced_chi_sq * sum * inv_ci / col_norms.unsafe_get(j)
        if !@numeric.is_finite(val) {
          return None
        }
        cov.unsafe_set(i, j, val)
        cov.unsafe_set(j, i, val)
      }
    }
    Some(cov)
  } catch {
    _ => None
  }
}

///|
/// Evaluates `0.5 * sum_i rho(r_i^2)` matching `@optimize.LossFunction` definitions.
fn scalar_robust_cost(
  residuals : Array[Double],
  loss : @optimize.LossFunction,
) -> Double {
  let mut acc = 0.0
  match loss {
    Linear =>
      for r in residuals {
        acc += r * r
      }
    SoftL1(f_scale) => {
      let c2 = f_scale * f_scale
      for r in residuals {
        acc += 2.0 * c2 * ((1.0 + (r * r) / c2).sqrt() - 1.0)
      }
    }
    Huber(delta) => {
      let d2 = delta * delta
      for r in residuals {
        let r2 = r * r
        acc += if r2 <= d2 { r2 } else { 2.0 * delta * r.abs() - d2 }
      }
    }
    Cauchy(f_scale) => {
      let c2 = f_scale * f_scale
      for r in residuals {
        acc += c2 * @math.ln_1p((r * r) / c2)
      }
    }
    Arctan(f_scale) => {
      let c2 = f_scale * f_scale
      for r in residuals {
        acc += c2 * @math.atan((r * r) / c2)
      }
    }
  }
  0.5 * acc
}

///|
/// Internal residual fitting core supporting optional custom/in-place Jacobian override
/// and reusing a single parameter environment `Map` across all optimizer evaluations.
fn fit_residuals_core(
  residual_fn : (Map[String, Double]) -> Array[Double] raise @numeric.NumericError,
  params : Parameters,
  solver : FitMethod,
  loss : @optimize.LossFunction,
  max_iter : Int,
  ftol : Double,
  xtol : Double,
  gtol : Double,
  y_ref : Array[Double]?,
  r2_weights : Array[Double]?,
  jac_override : ((Array[Double]) -> @matrix.Matrix)?,
) -> FitResult raise @numeric.NumericError {
  let free_names = params.free_names()
  let n_vary = free_names.length()
  if n_vary == 0 {
    // All parameters fixed: evaluate once and report statistics
    let vals = params.resolve([], [])
    let r = residual_fn(vals)
    let n_data = r.length()
    let mut chi_sq = 0.0
    for ri in r {
      chi_sq += ri * ri
    }
    let rmse = if n_data > 0 { (chi_sq / n_data.to_double()).sqrt() } else { 0.0 }
    return {
      best_values: vals,
      std_errors: Map([]),
      free_names: [],
      covariance: None,
      correlation: None,
      residuals: r,
      chi_sq,
      reduced_chi_sq: if n_data > 0 { chi_sq / n_data.to_double() } else { 0.0 },
      r_squared: 0.0,
      rmse,
      aic: 0.0,
      bic: 0.0,
      n_data,
      n_vary: 0,
      dof: n_data,
      n_iter: 0,
      n_fev: 1,
      converged: true,
    }
  }
  let x0 = Array::make(n_vary, 0.0)
  let lowers : Array[Double?] = []
  let uppers : Array[Double?] = []
  let scales = Array::make(n_vary, 1.0)
  let mut has_custom_scale = false
  for i = 0; i < n_vary; i = i + 1 {
    match params.get(free_names[i]) {
      Some(p) => {
        x0[i] = p.value
        lowers.push(p.min)
        uppers.push(p.max)
        match p.scale {
          Some(s) => {
            scales[i] = s
            has_custom_scale = true
          }
          None => scales[i] = @cmp.maximum(1.0, p.value.abs())
        }
      }
      None => raise @numeric.InvalidInput("fit_residuals: internal parameter lookup failed")
    }
  }
  let x_scale : Array[Double]? = if has_custom_scale { Some(scales) } else { None }
  let bounds = @optimize.Bounds::new(lowers, uppers)
  // Pre-compile all parameter constraint expressions and initialize reusable env map once
  let env = params.init_env()
  let resolver = CompiledResolver::new(params, free_names)
  resolver.resolve_into_env(x0, env)
  let init_r = residual_fn(env)
  let n_data = init_r.length()
  let wrapped_res = fn(x : Array[Double]) -> Array[Double] {
    try {
      resolver.resolve_into_env(x, env)
      residual_fn(env)
    } catch {
      _ => Array::make(n_data, 1.0e12)
    }
  }
  let (best_x, final_r, final_jac, n_iter, n_fev, converged) = match solver {
    LevenbergMarquardt => {
      let res = match jac_override {
        Some(jf) =>
          @optimize.levenberg_marquardt(
            wrapped_res,
            x0,
            jac=jf,
            bounds~,
            x_scale?,
            loss~,
            ftol~,
            xtol~,
            gtol~,
            max_iter~,
          )
        None =>
          @optimize.levenberg_marquardt(
            wrapped_res,
            x0,
            bounds~,
            x_scale?,
            loss~,
            ftol~,
            xtol~,
            gtol~,
            max_iter~,
          )
      }
      (res.x, res.residuals, res.jacobian, res.n_iter, res.n_fev, res.converged)
    }
    TrustRegion => {
      let res = match jac_override {
        Some(jf) =>
          @optimize.trust_region_reflective(
            wrapped_res,
            x0,
            jac=jf,
            bounds~,
            x_scale?,
            loss~,
            ftol~,
            xtol~,
            gtol~,
            max_iter~,
          )
        None =>
          @optimize.trust_region_reflective(
            wrapped_res,
            x0,
            bounds~,
            x_scale?,
            loss~,
            ftol~,
            xtol~,
            gtol~,
            max_iter~,
          )
      }
      (res.x, res.residuals, res.jacobian, res.n_iter, res.n_fev, res.converged)
    }
    NelderMead => {
      let obj = fn(x : Array[Double]) -> Double {
        for j = 0; j < n_vary; j = j + 1 {
          match lowers[j] {
            Some(lo) => if x[j] < lo { return 1.0e300 }
            None => ()
          }
          match uppers[j] {
            Some(hi) => if x[j] > hi { return 1.0e300 }
            None => ()
          }
        }
        scalar_robust_cost(wrapped_res(x), loss)
      }
      let res = @optimize.nelder_mead(obj, x0, tol=ftol, max_iter~)
      let r = wrapped_res(res.x)
      let j = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(wrapped_res, res.x))
      (res.x, r, j, res.n_iter, res.n_fev, res.converged)
    }
    Bfgs => {
      let obj = fn(x : Array[Double]) -> Double {
        scalar_robust_cost(wrapped_res(x), loss)
      }
      let res = @optimize.l_bfgs_b(obj, x0, bounds, gtol~, max_iter~)
      let r = wrapped_res(res.x)
      let j = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(wrapped_res, res.x))
      (res.x, r, j, res.n_iter, res.n_fev, res.converged)
    }
  }
  let best_values = params.resolve(free_names, best_x)
  let mut chi_sq = 0.0
  for ri in final_r {
    chi_sq += ri * ri
  }
  let dof = @cmp.maximum(1, n_data - n_vary)
  let reduced_chi_sq = chi_sq / dof.to_double()
  let rmse = if n_data > 0 { (chi_sq / n_data.to_double()).sqrt() } else { 0.0 }
  // R^2 if reference y is available (use unweighted residual sum of squares when weights were applied)
  let r_squared = match y_ref {
    Some(y) => {
      let mut y_mean = 0.0
      for yi in y {
        y_mean += yi
      }
      y_mean /= @cmp.maximum(1, y.length()).to_double()
      let mut ss_tot = 0.0
      for yi in y {
        let d = yi - y_mean
        ss_tot += d * d
      }
      let ss_res = match r2_weights {
        Some(w) => {
          let mut s = 0.0
          let m_len = @cmp.minimum(final_r.length(), w.length())
          for i = 0; i < m_len; i = i + 1 {
            let wi = w.unsafe_get(i)
            let raw_r = if wi.abs() > 1.0e-30 {
              final_r.unsafe_get(i) / wi
            } else {
              0.0
            }
            s += raw_r * raw_r
          }
          s
        }
        None => chi_sq
      }
      if ss_tot > 1.0e-30 { 1.0 - ss_res / ss_tot } else { 1.0 }
    }
    None => 0.0
  }
  // AIC and BIC (lmfit Gaussian likelihood convention)
  let nf = @cmp.maximum(1, n_data).to_double()
  let kf = n_vary.to_double()
  let ln_mse = @math.ln(@cmp.maximum(1.0e-300, chi_sq / nf))
  let aic = nf * ln_mse + 2.0 * kf
  let bic = nf * ln_mse + kf * @math.ln(nf)

  // Parameter covariance: cov = reduced_chi_sq * (J^T J)^{-1} via column-equilibrated SVD of J
  let (cov_opt, corr_opt, std_errors) = match
    compute_cov_from_jacobian(final_jac, reduced_chi_sq, n_data, n_vary, converged) {
    Some(cov) =>
      try {
        let se_map : Map[String, Double] = Map([])
        let corr = @matrix.Matrix::zeros(n_vary, n_vary)
        for i = 0; i < n_vary; i = i + 1 {
          let var_i = @cmp.maximum(0.0, cov.unsafe_get(i, i))
          se_map[free_names[i]] = var_i.sqrt()
        }
        for i = 0; i < n_vary; i = i + 1 {
          let si = se_map[free_names[i]]
          for j = 0; j < n_vary; j = j + 1 {
            let sj = se_map[free_names[j]]
            let cij = if si > 0.0 && sj > 0.0 {
              @numeric.clamp(cov.unsafe_get(i, j) / (si * sj), -1.0, 1.0)
            } else if i == j {
              1.0
            } else {
              0.0
            }
            corr.unsafe_set(i, j, cij)
          }
        }
        // Propagate uncertainty to expression-constrained parameters via linear error propagation:
        // var(g) = grad_g^T * cov * grad_g
        for name in params.order {
          match params.get(name) {
            Some(p) =>
              match p.expr {
                Some(_) => {
                  let g_expr = Array::make(n_vary, 0.0)
                  let xp = best_x.copy()
                  for j = 0; j < n_vary; j = j + 1 {
                    let sc = if best_x[j].abs() > 0.0 { best_x[j].abs() } else { 1.0 }
                    let h = @cmp.maximum(@numeric.SQRT_EPS * sc, 1.0e-300)
                    xp[j] = best_x[j] + h
                    let vp = params.resolve(free_names, xp).get(name).unwrap_or(0.0)
                    xp[j] = best_x[j] - h
                    let vm = params.resolve(free_names, xp).get(name).unwrap_or(0.0)
                    xp[j] = best_x[j]
                    g_expr[j] = (vp - vm) / (2.0 * h)
                  }
                  let cov_g = cov.mat_vec(g_expr)
                  let mut var_e = 0.0
                  for j = 0; j < n_vary; j = j + 1 {
                    var_e += g_expr[j] * cov_g[j]
                  }
                  se_map[name] = @cmp.maximum(0.0, var_e).sqrt()
                }
                None =>
                  if !p.vary {
                    se_map[name] = 0.0
                  }
              }
            None => ()
          }
        }
        (Some(cov), Some(corr), se_map)
      } catch {
        _ => (None, None, Map([]))
      }
    None => (None, None, Map([]))
  }
  {
    best_values,
    std_errors,
    free_names,
    covariance: cov_opt,
    correlation: corr_opt,
    residuals: final_r,
    chi_sq,
    reduced_chi_sq,
    r_squared,
    rmse,
    aic,
    bic,
    n_data,
    n_vary,
    dof,
    n_iter,
    n_fev,
    converged,
  }
}

///|
/// Generic residual-based fitting engine supporting arbitrary residual functions (real, multi-dataset,
/// complex EIS, XRD Rietveld, XRR) with full parameter bounds/scaling/fixing/expressions, optional
/// residual amplitude weights `w_i` (`r_weighted[i] = w_i * r[i]`), and covariance analysis.
pub fn fit_residuals(
  residual_fn : (Map[String, Double]) -> Array[Double] raise @numeric.NumericError,
  params : Parameters,
  weights? : Array[Double],
  solver? : FitMethod = FitMethod::LevenbergMarquardt,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
  y_ref? : Array[Double],
) -> FitResult raise @numeric.NumericError {
  let effective_res = match weights {
    Some(w) =>
      fn(vals : Map[String, Double]) -> Array[Double] raise @numeric.NumericError {
        let raw = residual_fn(vals)
        if raw.length() != w.length() {
          raise @numeric.InvalidDimension(
            "fit_residuals: residual length (\{raw.length()}) != weights length (\{w.length()})",
          )
        }
        Array::makei(raw.length(), fn(i) { w.unsafe_get(i) * raw.unsafe_get(i) })
      }
    None => residual_fn
  }
  fit_residuals_core(
    effective_res,
    params,
    solver,
    loss,
    max_iter,
    ftol,
    xtol,
    gtol,
    y_ref,
    weights,
    None,
  )
}

///|
/// Fits a composable `Model` to 1D real data `(x, y)` with optional point weights `w`
/// (minimizing `sum (w_i * (model(x_i) - y_i))^2`).
/// Uses zero-allocation `Model::eval_into`, reusable parameter maps, and scratch-buffer
/// finite-difference Jacobians for high throughput.
pub fn fit(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  weights? : Array[Double],
  solver? : FitMethod = FitMethod::LevenbergMarquardt,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> FitResult raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n == 0 {
    raise @numeric.InvalidDimension("fit: x and y must have equal non-zero length")
  }
  match weights {
    Some(w) =>
      if w.length() != n {
        raise @numeric.InvalidDimension("fit: weights length mismatch")
      }
    None => ()
  }
  let res_fn = fn(
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let out = Array::make(n, 0.0)
    model.eval_into(x, vals, out)
    match weights {
      Some(w) =>
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, w.unsafe_get(i) * (out.unsafe_get(i) - y.unsafe_get(i)))
        }
      None =>
        for i = 0; i < n; i = i + 1 {
          out.unsafe_set(i, out.unsafe_get(i) - y.unsafe_get(i))
        }
    }
    out
  }
  let free_names = params.free_names()
  let n_vary = free_names.length()
  let jac_override : ((Array[Double]) -> @matrix.Matrix)? = if n_vary > 0 {
    let j_env = params.init_env()
    let j_resolver = CompiledResolver::new(params, free_names)
    let has_exprs = j_resolver.expr_slots.length() > 0
    let col_map : Map[String, Int] = Map([])
    for c = 0; c < n_vary; c = c + 1 {
      col_map[free_names[c]] = c
    }
    let lo_bnds : Array[Double?] = Array::makei(n_vary, fn(c) {
      match params.get(free_names[c]) {
        Some(p) => p.min
        None => None
      }
    })
    let hi_bnds : Array[Double?] = Array::makei(n_vary, fn(c) {
      match params.get(free_names[c]) {
        Some(p) => p.max
        None => None
      }
    })
    let param_scales : Array[Double?] = Array::makei(n_vary, fn(c) {
      match params.get(free_names[c]) {
        Some(p) => p.scale
        None => None
      }
    })
    let compute_fd_step = fn(col : Int, xj : Double) -> Double {
      let sc = match param_scales[col] {
        Some(s) =>
          if @numeric.is_finite(s) && s.abs() > 0.0 {
            s.abs()
          } else if xj.abs() > 0.0 {
            xj.abs()
          } else {
            1.0
          }
        None => if xj.abs() > 0.0 { xj.abs() } else { 1.0 }
      }
      let h_mag = @cmp.maximum(@numeric.SQRT_EPS * sc, 1.0e-300)
      let hi_ok = match hi_bnds[col] {
        Some(hi) => xj + h_mag <= hi
        None => true
      }
      let lo_ok = match lo_bnds[col] {
        Some(lo) => xj - h_mag >= lo
        None => true
      }
      if hi_ok {
        h_mag
      } else if lo_ok {
        -h_mag
      } else {
        let room_hi = match hi_bnds[col] {
          Some(hi) => hi - xj
          None => h_mag
        }
        let room_lo = match lo_bnds[col] {
          Some(lo) => xj - lo
          None => h_mag
        }
        let min_room = @cmp.maximum(1.0e-15 * sc, 1.0e-300)
        if room_hi >= room_lo && room_hi > min_room {
          0.5 * room_hi
        } else if room_lo > min_room {
          -0.5 * room_lo
        } else {
          0.0
        }
      }
    }
    // Fast path 1: Full exact analytic Jacobian when all parts are analytic and no expr constraints
    match (has_exprs, model.analytic_jac_fn) {
      (false, Some(ajf)) =>
        Some(fn(pv : Array[Double]) -> @matrix.Matrix {
          try {
            j_resolver.resolve_into_env(pv, j_env)
            let jmat = @matrix.Matrix::zeros(n, n_vary)
            ajf(x, j_env, col_map, jmat.raw_data(), n_vary, weights)
            jmat
          } catch {
            _ =>
              @matrix.Matrix::new(n, n_vary, Array::make(n * n_vary, 0.0 / 0.0)) catch {
                _ => abort("unreachable")
              }
          }
        })
      _ => {
        // Fast path 2: Component-sparse / hybrid analytic + FD Jacobian for additive models
        let parts : Array[Model] = match model.add_parts {
          Some(ps) => ps
          None => [model]
        }
        // Precompute which free columns each part directly depends on (when !has_exprs)
        let part_cols : Array[Array[Int]] = Array::makei(parts.length(), fn(pi) {
          let cols : Array[Int] = []
          for pn in parts[pi].param_names {
            match col_map.get(pn) {
              Some(c) => cols.push(c)
              None => ()
            }
          }
          cols
        })
        let buf0 = Array::make(n, 0.0)
        let bufp = Array::make(n, 0.0)
        let x_work = Array::make(n_vary, 0.0)
        if !has_exprs && parts.length() > 1 {
          Some(fn(pv : Array[Double]) -> @matrix.Matrix {
            try {
              for j = 0; j < n_vary; j = j + 1 {
                x_work.unsafe_set(j, pv.unsafe_get(j))
              }
              j_resolver.resolve_into_env(x_work, j_env)
              let jmat = @matrix.Matrix::zeros(n, n_vary)
              let jraw = jmat.raw_data()
              for pi = 0; pi < parts.length(); pi = pi + 1 {
                let part = parts[pi]
                let pcols = part_cols[pi]
                if pcols.is_empty() {
                  continue
                }
                match part.analytic_jac_fn {
                  Some(ajf) => ajf(x, j_env, col_map, jraw, n_vary, weights)
                  None => {
                    part.eval_into(x, j_env, buf0)
                    for col in pcols {
                      let xj = pv.unsafe_get(col)
                      let h = compute_fd_step(col, xj)
                      if h == 0.0 {
                        continue
                      }
                      j_env[free_names.unsafe_get(col)] = xj + h
                      part.eval_into(x, j_env, bufp)
                      j_env[free_names.unsafe_get(col)] = xj
                      let inv_h = 1.0 / h
                      match weights {
                        Some(w) =>
                          for i = 0; i < n; i = i + 1 {
                            let idx = i * n_vary + col
                            jraw.unsafe_set(
                              idx,
                              jraw.unsafe_get(idx) +
                              w.unsafe_get(i) *
                              (bufp.unsafe_get(i) - buf0.unsafe_get(i)) *
                              inv_h,
                            )
                          }
                        None =>
                          for i = 0; i < n; i = i + 1 {
                            let idx = i * n_vary + col
                            jraw.unsafe_set(
                              idx,
                              jraw.unsafe_get(idx) +
                              (bufp.unsafe_get(i) - buf0.unsafe_get(i)) * inv_h,
                            )
                          }
                      }
                    }
                  }
                }
              }
              jmat
            } catch {
              _ =>
                @matrix.Matrix::new(n, n_vary, Array::make(n * n_vary, 0.0 / 0.0)) catch {
                  _ => abort("unreachable")
                }
            }
          })
        } else {
          // General FD path using pre-compiled CompiledResolver (zero expr parsing allocations)
          Some(fn(pv : Array[Double]) -> @matrix.Matrix {
            try {
              for j = 0; j < n_vary; j = j + 1 {
                x_work.unsafe_set(j, pv.unsafe_get(j))
              }
              j_resolver.resolve_into_env(x_work, j_env)
              model.eval_into(x, j_env, buf0)
              let jmat = @matrix.Matrix::zeros(n, n_vary)
              let jraw = jmat.raw_data()
              for col = 0; col < n_vary; col = col + 1 {
                let xj = pv.unsafe_get(col)
                let h = compute_fd_step(col, xj)
                if h == 0.0 {
                  continue
                }
                x_work.unsafe_set(col, xj + h)
                j_resolver.resolve_into_env(x_work, j_env)
                model.eval_into(x, j_env, bufp)
                x_work.unsafe_set(col, xj)
                let inv_h = 1.0 / h
                match weights {
                  Some(w) =>
                    for i = 0; i < n; i = i + 1 {
                      jraw.unsafe_set(
                        i * n_vary + col,
                        w.unsafe_get(i) * (bufp.unsafe_get(i) - buf0.unsafe_get(i)) * inv_h,
                      )
                    }
                  None =>
                    for i = 0; i < n; i = i + 1 {
                      jraw.unsafe_set(
                        i * n_vary + col,
                        (bufp.unsafe_get(i) - buf0.unsafe_get(i)) * inv_h,
                      )
                    }
                }
              }
              jmat
            } catch {
              _ =>
                @matrix.Matrix::new(n, n_vary, Array::make(n * n_vary, 0.0 / 0.0)) catch {
                  _ => abort("unreachable")
                }
            }
          })
        }
      }
    }
  } else {
    None
  }
  fit_residuals_core(
    res_fn,
    params,
    solver,
    loss,
    max_iter,
    ftol,
    xtol,
    gtol,
    Some(y),
    weights,
    jac_override,
  )
}

///|
/// A single dataset entry for simultaneous multi-dataset fitting.
pub struct Dataset {
  model : Model
  x : Array[Double]
  y : Array[Double]
  weights : Array[Double]?
}

///|
pub fn Dataset::new(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  weights? : Array[Double],
) -> Dataset {
  { model, x, y, weights }
}

///|
/// Simultaneous multi-dataset fitting sharing a single `Parameters` object (with optional tying/expressions).
pub fn fit_multi(
  datasets : Array[Dataset],
  params : Parameters,
  solver? : FitMethod = FitMethod::LevenbergMarquardt,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> FitResult raise @numeric.NumericError {
  if datasets.is_empty() {
    raise @numeric.InvalidInput("fit_multi: empty dataset list")
  }
  let y_all : Array[Double] = []
  for ds in datasets {
    if ds.x.length() != ds.y.length() {
      raise @numeric.InvalidDimension("fit_multi: x/y length mismatch in dataset")
    }
    for yi in ds.y {
      y_all.push(yi)
    }
  }
  let res_fn = fn(
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let all_r : Array[Double] = []
    for ds in datasets {
      let pred = ds.model.eval(ds.x, vals)
      match ds.weights {
        Some(w) =>
          for i = 0; i < ds.x.length(); i = i + 1 {
            all_r.push(w[i] * (pred[i] - ds.y[i]))
          }
        None =>
          for i = 0; i < ds.x.length(); i = i + 1 {
            all_r.push(pred[i] - ds.y[i])
          }
      }
    }
    all_r
  }
  fit_residuals(
    res_fn,
    params,
    solver~,
    loss~,
    ftol~,
    xtol~,
    gtol~,
    max_iter~,
    y_ref=y_all,
  )
}

///|
/// Complex-valued residual fitting (e.g. EIS complex impedance spectra `Z(omega) = Z' + i*Z''`).
/// Minimizes `sum w_i^2 * |model(x_i) - y_i|^2` by stacking real and imaginary residuals.
pub fn fit_complex(
  model_fn : (Array[Double], Map[String, Double]) -> Array[@complex.Complex] raise @numeric.NumericError,
  x : Array[Double],
  y : Array[@complex.Complex],
  params : Parameters,
  weights? : Array[Double],
  solver? : FitMethod = FitMethod::LevenbergMarquardt,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> FitResult raise @numeric.NumericError {
  let n = x.length()
  if n != y.length() || n == 0 {
    raise @numeric.InvalidDimension("fit_complex: x and y length mismatch")
  }
  let res_fn = fn(
    vals : Map[String, Double],
  ) -> Array[Double] raise @numeric.NumericError {
    let pred = model_fn(x, vals)
    let out = Array::make(2 * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let w = match weights {
        Some(ws) => ws[i]
        None => 1.0
      }
      out[2 * i] = w * (pred[i].re - y[i].re)
      out[2 * i + 1] = w * (pred[i].im - y[i].im)
    }
    out
  }
  fit_residuals(res_fn, params, solver~, loss~, ftol~, xtol~, gtol~, max_iter~)
}

///|
/// Two-sided Student-t critical value `t_{alpha/2, dof}` via bisection on regularized incomplete beta.
fn student_t_quantile(prob : Double, dof : Int) -> Double raise @numeric.NumericError {
  // P(|T| <= t) = 1 - I_{dof/(dof + t^2)}(dof/2, 1/2) = prob
  let target = 1.0 - prob
  let a = 0.5 * dof.to_double()
  let mut lo = 0.0
  let mut hi = 2.0
  while @special.betainc(a, 0.5, dof.to_double() / (dof.to_double() + hi * hi)) > target {
    hi *= 2.0
    if hi > 1.0e6 {
      break
    }
  }
  for _iter = 0; _iter < 60; _iter = _iter + 1 {
    let mid = 0.5 * (lo + hi)
    let p = @special.betainc(
      a,
      0.5,
      dof.to_double() / (dof.to_double() + mid * mid),
    )
    if p > target {
      lo = mid
    } else {
      hi = mid
    }
  }
  0.5 * (lo + hi)
}

///|
/// Computes asymptotic Student-t confidence intervals `(low, high)` at confidence `level` (default 0.95).
pub fn confidence_intervals(
  result : FitResult,
  level? : Double = 0.95,
) -> Map[String, (Double, Double)] raise @numeric.NumericError {
  if level <= 0.0 || level >= 1.0 {
    raise @numeric.OutOfRange("confidence_intervals: level must be in (0, 1)")
  }
  let t_crit = student_t_quantile(level, @cmp.maximum(1, result.dof))
  let out : Map[String, (Double, Double)] = Map([])
  for name, val in result.best_values {
    let se = result.std_errors.get(name).unwrap_or(0.0)
    let half = t_crit * se
    out[name] = (val - half, val + half)
  }
  out
}

///|
/// Empirical bootstrap statistics for a fitted parameter.
#derive(Debug)
pub struct BootstrapStats {
  mean : Double
  std_dev : Double
  ci_low : Double
  ci_high : Double
}

///|
/// Residual bootstrap uncertainty estimation with deterministic seed (Xorshift64*).
/// Resamples residuals around the fitted curve `n_samples` times and reports mean, std, and 95% CI.
pub fn bootstrap_uncertainty(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  n_samples? : Int = 100,
  seed? : UInt64 = 42UL,
  weights? : Array[Double],
) -> Map[String, BootstrapStats] raise @numeric.NumericError {
  if n_samples < 5 {
    raise @numeric.InvalidInput("bootstrap_uncertainty: n_samples must be >= 5")
  }
  let base = fit(model, x, y, params, weights?)
  let y_hat = model.eval(x, base.best_values)
  let n = x.length()
  let raw_res = Array::makei(n, fn(i) { y[i] - y_hat[i] })
  // Seed parameters at best fit for fast bootstrap refitting
  let warm = Parameters::new()
  for name in params.order {
    match params.get(name) {
      Some(p) => {
        let init_v = base.best_values.get(name).unwrap_or(p.value)
        warm.add(name, init_v, min?=p.min, max?=p.max, vary=p.vary, expr?=p.expr)
      }
      None => ()
    }
  }
  let samples : Map[String, Array[Double]] = Map([])
  for name in params.order {
    samples[name] = []
  }
  let mut state = if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }
  for _s = 0; _s < n_samples; _s = _s + 1 {
    let y_boot = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      // Xorshift64* PRNG
      state = state ^ (state >> 12)
      state = state ^ (state << 25)
      state = state ^ (state >> 27)
      let rnd = (state * 0x2545F4914F6CDD1DUL) % n.to_uint64()
      y_boot[i] = y_hat[i] + raw_res[rnd.to_int()]
    }
    let boot_res = fit(model, x, y_boot, warm, weights?)
    for name in params.order {
      match (samples.get(name), boot_res.best_values.get(name)) {
        (Some(arr), Some(v)) => arr.push(v)
        _ => ()
      }
    }
  }
  let out : Map[String, BootstrapStats] = Map([])
  for name, arr in samples {
    let m = arr.length()
    if m == 0 {
      continue
    }
    // Sort copy for empirical 2.5% and 97.5% quantiles
    let sorted = arr.copy()
    sorted.sort()
    let mean = @numeric.neumaier_sum(sorted) / m.to_double()
    let mut var_acc = 0.0
    for v in sorted {
      let d = v - mean
      var_acc += d * d
    }
    let std_dev = (var_acc / @cmp.maximum(1, m - 1).to_double()).sqrt()
    let lo_idx = @cmp.maximum(0, (0.025 * (m - 1).to_double()).to_int())
    let hi_idx = @cmp.minimum(m - 1, (0.975 * (m - 1).to_double()).to_int())
    out[name] = {
      mean,
      std_dev,
      ci_low: sorted[lo_idx],
      ci_high: sorted[hi_idx],
    }
  }
  out
}

///|
/// Result of Metropolis-Hastings MCMC posterior sampling for fitted parameters.
#derive(Debug)
pub struct McmcResult {
  stats : Map[String, BootstrapStats]
  acceptance_rate : Double
  n_samples : Int
}

///|
/// Metropolis-Hastings MCMC posterior uncertainty estimation for a `Model`.
/// Starts at the MAP/LM optimum with Gaussian likelihood `N(model(x), sigma^2)` and
/// Cholesky-preconditioned multivariate proposal derived from the fit covariance matrix.
pub fn mcmc_uncertainty(
  model : Model,
  x : Array[Double],
  y : Array[Double],
  params : Parameters,
  n_steps? : Int = 2000,
  burn_in? : Int = 500,
  sigma_obs? : Double,
  proposal_scale? : Double = 1.0,
  seed? : UInt64 = 42UL,
) -> McmcResult raise @numeric.NumericError {
  if n_steps <= burn_in {
    raise @numeric.InvalidInput("mcmc_uncertainty: n_steps must exceed burn_in")
  }
  let base = fit(model, x, y, params)
  let free_names = base.free_names
  let k = free_names.length()
  if k == 0 {
    return { stats: Map([]), acceptance_rate: 1.0, n_samples: 0 }
  }
  let sigma = match sigma_obs {
    Some(s) =>
      if s <= 0.0 {
        raise @numeric.OutOfRange("mcmc_uncertainty: sigma_obs must be > 0")
      } else {
        s
      }
    None => @cmp.maximum(1.0e-6, base.reduced_chi_sq.sqrt())
  }
  let inv_2sig2 = 0.5 / (sigma * sigma)
  // Build lower-triangular proposal factor L from scaled covariance (or diagonal std errors)
  let step_scale = proposal_scale * 2.38 / k.to_double().sqrt()
  let l_prop = match base.covariance {
    Some(cov) => {
      let reg = cov.copy()
      for i = 0; i < k; i = i + 1 {
        let v = reg.unsafe_get(i, i)
        reg.unsafe_set(i, i, @cmp.maximum(v, 1.0e-12) * 1.0001)
      }
      try {
        @linalg.cholesky(reg).l.scale(step_scale)
      } catch {
        _ => {
          let diag = Array::makei(k, fn(i) {
            step_scale * @cmp.maximum(1.0e-6, base.std_errors.get(free_names[i]).unwrap_or(1.0e-3))
          })
          @matrix.Matrix::diag(diag)
        }
      }
    }
    None => {
      let diag = Array::makei(k, fn(i) {
        step_scale * @cmp.maximum(1.0e-6, base.std_errors.get(free_names[i]).unwrap_or(1.0e-3))
      })
      @matrix.Matrix::diag(diag)
    }
  }
  // Pre-extract bounds and reusable buffers for zero-allocation MCMC proposals
  let has_lo = FixedArray::make(k, false)
  let lo_val = FixedArray::make(k, 0.0)
  let has_hi = FixedArray::make(k, false)
  let hi_val = FixedArray::make(k, 0.0)
  for i = 0; i < k; i = i + 1 {
    match params.get(free_names[i]) {
      Some(p) => {
        match p.min {
          Some(lo) => {
            has_lo[i] = true
            lo_val[i] = lo
          }
          None => ()
        }
        match p.max {
          Some(hi) => {
            has_hi[i] = true
            hi_val[i] = hi
          }
          None => ()
        }
      }
      None => ()
    }
  }
  let mcmc_env = params.init_env()
  let resolver = CompiledResolver::new(params, free_names)
  let n_pts = x.length()
  let pred_buf = Array::make(n_pts, 0.0)
  let log_post = fn(vec : Array[Double]) -> Double? {
    for i = 0; i < k; i = i + 1 {
      let vi = vec.unsafe_get(i)
      if has_lo.unsafe_get(i) && vi < lo_val.unsafe_get(i) {
        return None
      }
      if has_hi.unsafe_get(i) && vi > hi_val.unsafe_get(i) {
        return None
      }
    }
    try {
      resolver.resolve_into_env(vec, mcmc_env)
      model.eval_into(x, mcmc_env, pred_buf)
      let mut ss = 0.0
      for i = 0; i < n_pts; i = i + 1 {
        let d = pred_buf.unsafe_get(i) - y.unsafe_get(i)
        ss += d * d
      }
      Some(-ss * inv_2sig2)
    } catch {
      _ => None
    }
  }
  let mut curr = Array::makei(k, fn(i) { base.best_values[free_names[i]] })
  let mut cand = Array::make(k, 0.0)
  let z_buf = FixedArray::make(k, 0.0)
  let l_raw = l_prop.raw_data()
  let mut curr_lp = match log_post(curr) {
    Some(v) => v
    None => -1.0e30
  }
  let rng = @random.Rng::new(seed)
  let kept = n_steps - burn_in
  let n_all = params.order.length()
  let trace_arrs : Array[Array[Double]] = Array::makei(n_all, fn(_) {
    Array(capacity=kept)
  })
  let mut accepted = 0
  for step = 0; step < n_steps; step = step + 1 {
    for i = 0; i < k; i = i + 1 {
      z_buf.unsafe_set(i, rng.normal())
    }
    for i = 0; i < k; i = i + 1 {
      let row = i * k
      let mut delta_i = 0.0
      for j = 0; j <= i; j = j + 1 {
        delta_i += l_raw.unsafe_get(row + j) * z_buf.unsafe_get(j)
      }
      cand[i] = curr[i] + delta_i
    }
    match log_post(cand) {
      Some(cand_lp) => {
        let log_alpha = cand_lp - curr_lp
        if log_alpha >= 0.0 || @math.ln(@cmp.maximum(1.0e-300, rng.uniform())) < log_alpha {
          let tmp = curr
          curr = cand
          cand = tmp
          curr_lp = cand_lp
          accepted += 1
        }
      }
      None => ()
    }
    if step >= burn_in {
      resolver.resolve_slots(curr)
      for s = 0; s < n_all; s = s + 1 {
        trace_arrs[s].push(resolver.slots.unsafe_get(s))
      }
    }
  }
  let stats : Map[String, BootstrapStats] = Map([])
  for s = 0; s < n_all; s = s + 1 {
    let arr = trace_arrs[s]
    if arr.is_empty() {
      continue
    }
    arr.sort()
    let m = arr.length()
    let mean = @numeric.neumaier_sum(arr) / m.to_double()
    let mut va = 0.0
    for v in arr {
      va += (v - mean) * (v - mean)
    }
    let std_dev = (va / @cmp.maximum(1, m - 1).to_double()).sqrt()
    let lo_idx = @cmp.maximum(0, (0.025 * (m - 1).to_double()).to_int())
    let hi_idx = @cmp.minimum(m - 1, (0.975 * (m - 1).to_double()).to_int())
    stats[resolver.slot_names[s]] = {
      mean,
      std_dev,
      ci_low: arr[lo_idx],
      ci_high: arr[hi_idx],
    }
  }
  {
    stats,
    acceptance_rate: accepted.to_double() / n_steps.to_double(),
    n_samples: kept,
  }
}

///|
/// High-throughput positional-parameter nonlinear least-squares result (no `Map` overhead).
#derive(Debug)
pub struct ArrayFitResult {
  values : Array[Double]
  std_errors : Array[Double]
  covariance : @matrix.Matrix?
  residuals : Array[Double]
  chi_sq : Double
  reduced_chi_sq : Double
  n_iter : Int
  n_fev : Int
  converged : Bool
}

///|
/// High-throughput positional-array residual fitting engine with bounds, parameter scaling,
/// fixed-parameter elimination, optional residual amplitude weights (`r_w[i] = w[i] * r[i]`),
/// and full covariance/standard-error expansion (fixed entries get `0.0` error/covariance).
pub fn fit_array(
  params : Array[Parameter],
  residual_fn : (Array[Double]) -> Array[Double],
  weights? : Array[Double],
  solver? : FitMethod = FitMethod::LevenbergMarquardt,
  loss? : @optimize.LossFunction = @optimize.LossFunction::Linear,
  ftol? : Double = 1.0e-10,
  xtol? : Double = 1.0e-10,
  gtol? : Double = 1.0e-10,
  max_iter? : Int = 500,
) -> ArrayFitResult raise @numeric.NumericError {
  let n_total = params.length()
  let free_idx : Array[Int] = []
  let base = Array::makei(n_total, fn(i) { params[i].value })
  for i = 0; i < n_total; i = i + 1 {
    if params[i].vary {
      free_idx.push(i)
    }
  }
  let n_vary = free_idx.length()
  // Validate initial residual length and weights length before any unsafe_get
  let r0_raw = residual_fn(base.copy())
  let m0 = r0_raw.length()
  if m0 == 0 {
    raise @numeric.InvalidInput("fit_array: empty residual vector")
  }
  match weights {
    Some(w) => {
      if w.length() != m0 {
        raise @numeric.InvalidDimension(
          "fit_array: weights length (\{w.length()}) does not match residual length (\{m0})",
        )
      }
      for wi in w {
        if !@numeric.is_finite(wi) {
          raise @numeric.InvalidInput("fit_array: weights contain NaN or Inf")
        }
      }
    }
    None => ()
  }
  let apply_weights = fn(raw : Array[Double]) -> Array[Double] {
    match weights {
      Some(w) => {
        let m = raw.length()
        if m != w.length() {
          return []
        }
        Array::makei(m, fn(i) { w.unsafe_get(i) * raw.unsafe_get(i) })
      }
      None => raw
    }
  }
  if n_vary == 0 {
    let r = apply_weights(r0_raw)
    let mut chi_sq = 0.0
    for ri in r {
      chi_sq += ri * ri
    }
    let dof = @cmp.maximum(1, r.length())
    return {
      values: base,
      std_errors: Array::make(n_total, 0.0),
      covariance: None,
      residuals: r,
      chi_sq,
      reduced_chi_sq: chi_sq / dof.to_double(),
      n_iter: 0,
      n_fev: 1,
      converged: true,
    }
  }
  let x0 = Array::make(n_vary, 0.0)
  let lowers : Array[Double?] = []
  let uppers : Array[Double?] = []
  let scales = Array::make(n_vary, 1.0)
  let mut has_scale = false
  for j = 0; j < n_vary; j = j + 1 {
    let p = params[free_idx[j]]
    x0[j] = p.value
    lowers.push(p.min)
    uppers.push(p.max)
    match p.scale {
      Some(s) => {
        scales[j] = s
        has_scale = true
      }
      None => scales[j] = if p.value.abs() > 0.0 { p.value.abs() } else { 1.0 }
    }
  }
  let x_scale : Array[Double]? = if has_scale { Some(scales) } else { None }
  let bounds = @optimize.Bounds::new(lowers, uppers)
  let work_full = base.copy()
  let wrapped = fn(sub : Array[Double]) -> Array[Double] {
    for j = 0; j < n_vary; j = j + 1 {
      work_full.unsafe_set(free_idx.unsafe_get(j), sub.unsafe_get(j))
    }
    apply_weights(residual_fn(work_full))
  }
  let (opt_x, opt_residuals, opt_jacobian, opt_n_iter, opt_n_fev, opt_converged) = match
    solver {
    TrustRegion => {
      let res = @optimize.trust_region_reflective(
        wrapped,
        x0,
        bounds~,
        x_scale?,
        loss~,
        ftol~,
        xtol~,
        gtol~,
        max_iter~,
      )
      (res.x, res.residuals, res.jacobian, res.n_iter, res.n_fev, res.converged)
    }
    LevenbergMarquardt => {
      let res = @optimize.levenberg_marquardt(
        wrapped,
        x0,
        bounds~,
        x_scale?,
        loss~,
        ftol~,
        xtol~,
        gtol~,
        max_iter~,
      )
      (res.x, res.residuals, res.jacobian, res.n_iter, res.n_fev, res.converged)
    }
    NelderMead => {
      let obj = fn(sub : Array[Double]) -> Double {
        for j = 0; j < n_vary; j = j + 1 {
          match lowers[j] {
            Some(lo) => if sub[j] < lo { return 1.0e300 }
            None => ()
          }
          match uppers[j] {
            Some(hi) => if sub[j] > hi { return 1.0e300 }
            None => ()
          }
        }
        scalar_robust_cost(wrapped(sub), loss)
      }
      let res = @optimize.nelder_mead(obj, x0, tol=ftol, max_iter~)
      let r = wrapped(res.x)
      let j = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(wrapped, res.x))
      (res.x, r, j, res.n_iter, res.n_fev, res.converged)
    }
    Bfgs => {
      let obj = fn(sub : Array[Double]) -> Double {
        scalar_robust_cost(wrapped(sub), loss)
      }
      let res = @optimize.l_bfgs_b(obj, x0, bounds, gtol~, max_iter~)
      let r = wrapped(res.x)
      let j = @matrix.Matrix::from_rows(@numeric.numerical_jacobian(wrapped, res.x))
      (res.x, r, j, res.n_iter, res.n_fev, res.converged)
    }
  }
  let final_values = base.copy()
  for j = 0; j < n_vary; j = j + 1 {
    final_values[free_idx[j]] = opt_x[j]
  }
  let mut chi_sq = 0.0
  for ri in opt_residuals {
    chi_sq += ri * ri
  }
  let n_data = opt_residuals.length()
  let dof = @cmp.maximum(1, n_data - n_vary)
  let reduced_chi_sq = chi_sq / dof.to_double()
  let std_errors = Array::make(n_total, 0.0)
  let cov_opt : @matrix.Matrix? = match
    compute_cov_from_jacobian(
      opt_jacobian,
      reduced_chi_sq,
      n_data,
      n_vary,
      opt_converged,
    ) {
    Some(sub_cov) =>
      try {
        let full_cov = @matrix.Matrix::zeros(n_total, n_total)
        for j = 0; j < n_vary; j = j + 1 {
          let fj = free_idx[j]
          let vj = @cmp.maximum(0.0, sub_cov.unsafe_get(j, j))
          std_errors[fj] = vj.sqrt()
          for k = 0; k < n_vary; k = k + 1 {
            full_cov.unsafe_set(fj, free_idx[k], sub_cov.unsafe_get(j, k))
          }
        }
        Some(full_cov)
      } catch {
        _ => None
      }
    None => None
  }
  {
    values: final_values,
    std_errors,
    covariance: cov_opt,
    residuals: opt_residuals,
    chi_sq,
    reduced_chi_sq,
    n_iter: opt_n_iter,
    n_fev: opt_n_fev,
    converged: opt_converged,
  }
}
