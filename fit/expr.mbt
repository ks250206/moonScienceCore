///|
/// Lightweight recursive-descent arithmetic expression evaluator for parameter constraints
/// (e.g. `"2.0 * a + b"`, `"p1_amplitude * 0.5"`, `"sqrt(sigma1^2 + 0.1)"`).

///|
priv enum ExprToken {
  Num(Double)
  Ident(String)
  Plus
  Minus
  Star
  Slash
  Caret
  LParen
  RParen
}

///|
fn is_digit(c : Char) -> Bool {
  c >= '0' && c <= '9'
}

///|
fn is_ident_start(c : Char) -> Bool {
  (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

///|
fn is_ident_cont(c : Char) -> Bool {
  is_ident_start(c) || is_digit(c)
}

///|
fn tokenize_expr(src : String) -> Array[ExprToken] raise @numeric.NumericError {
  let chars = src.to_array()
  let n = chars.length()
  let tokens : Array[ExprToken] = []
  let mut i = 0
  while i < n {
    let c = chars[i]
    if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
      i += 1
    } else if c == '+' {
      tokens.push(ExprToken::Plus)
      i += 1
    } else if c == '-' {
      tokens.push(ExprToken::Minus)
      i += 1
    } else if c == '*' {
      tokens.push(ExprToken::Star)
      i += 1
    } else if c == '/' {
      tokens.push(ExprToken::Slash)
      i += 1
    } else if c == '^' {
      tokens.push(ExprToken::Caret)
      i += 1
    } else if c == '(' {
      tokens.push(ExprToken::LParen)
      i += 1
    } else if c == ')' {
      tokens.push(ExprToken::RParen)
      i += 1
    } else if is_digit(c) || c == '.' {
      let start = i
      while i < n && (is_digit(chars[i]) || chars[i] == '.') {
        i += 1
      }
      if i < n && (chars[i] == 'e' || chars[i] == 'E') {
        i += 1
        if i < n && (chars[i] == '+' || chars[i] == '-') {
          i += 1
        }
        while i < n && is_digit(chars[i]) {
          i += 1
        }
      }
      let buf = StringBuilder()
      for k = start; k < i; k = k + 1 {
        buf.write_char(chars[k])
      }
      let s = buf.to_string()
      let val = @string.parse_double(s) catch {
        _ => raise @numeric.InvalidInput("expr: invalid number '\{s}'")
      }
      tokens.push(ExprToken::Num(val))
    } else if is_ident_start(c) {
      let start = i
      while i < n && is_ident_cont(chars[i]) {
        i += 1
      }
      let buf = StringBuilder()
      for k = start; k < i; k = k + 1 {
        buf.write_char(chars[k])
      }
      tokens.push(ExprToken::Ident(buf.to_string()))
    } else {
      raise @numeric.InvalidInput("expr: unexpected character '\{c}'")
    }
  }
  tokens
}

///|
priv struct ExprParser {
  tokens : Array[ExprToken]
  mut pos : Int
  env : Map[String, Double]
}

///|
fn ExprParser::peek(self : ExprParser) -> ExprToken? {
  if self.pos < self.tokens.length() {
    Some(self.tokens[self.pos])
  } else {
    None
  }
}

///|
fn ExprParser::parse_add(self : ExprParser) -> Double raise @numeric.NumericError {
  let mut left = self.parse_mul()
  while true {
    match self.peek() {
      Some(Plus) => {
        self.pos += 1
        left += self.parse_mul()
      }
      Some(Minus) => {
        self.pos += 1
        left -= self.parse_mul()
      }
      _ => break
    }
  }
  left
}

///|
fn ExprParser::parse_mul(self : ExprParser) -> Double raise @numeric.NumericError {
  let mut left = self.parse_pow()
  while true {
    match self.peek() {
      Some(Star) => {
        self.pos += 1
        left *= self.parse_pow()
      }
      Some(Slash) => {
        self.pos += 1
        let right = self.parse_pow()
        left /= right
      }
      _ => break
    }
  }
  left
}

///|
fn ExprParser::parse_pow(self : ExprParser) -> Double raise @numeric.NumericError {
  let base = self.parse_unary()
  match self.peek() {
    Some(Caret) => {
      self.pos += 1
      let exp = self.parse_pow()
      @math.pow(base, exp)
    }
    _ => base
  }
}

///|
fn ExprParser::parse_unary(self : ExprParser) -> Double raise @numeric.NumericError {
  match self.peek() {
    Some(Plus) => {
      self.pos += 1
      self.parse_unary()
    }
    Some(Minus) => {
      self.pos += 1
      -self.parse_unary()
    }
    _ => self.parse_primary()
  }
}

///|
fn ExprParser::parse_primary(
  self : ExprParser,
) -> Double raise @numeric.NumericError {
  match self.peek() {
    Some(Num(v)) => {
      self.pos += 1
      v
    }
    Some(LParen) => {
      self.pos += 1
      let v = self.parse_add()
      match self.peek() {
        Some(RParen) => {
          self.pos += 1
          v
        }
        _ => raise @numeric.InvalidInput("expr: missing closing ')'")
      }
    }
    Some(Ident(name)) => {
      self.pos += 1
      match self.peek() {
        Some(LParen) => {
          self.pos += 1
          let arg = self.parse_add()
          match self.peek() {
            Some(RParen) => self.pos += 1
            _ => raise @numeric.InvalidInput("expr: missing ')' after function call")
          }
          match name {
            "sqrt" => arg.sqrt()
            "exp" => @math.exp(arg)
            "ln" | "log" => @math.ln(arg)
            "abs" => arg.abs()
            "sin" => @math.sin(arg)
            "cos" => @math.cos(arg)
            "tan" => @math.tan(arg)
            _ => raise @numeric.InvalidInput("expr: unknown function '\{name}'")
          }
        }
        _ =>
          match name {
            "pi" | "PI" => @numeric.PI
            "e" | "E" => @numeric.E
            _ =>
              match self.env.get(name) {
                Some(v) => v
                None =>
                  raise @numeric.InvalidInput(
                    "expr: unknown parameter '\{name}'",
                  )
              }
          }
      }
    }
    _ => raise @numeric.InvalidInput("expr: unexpected end of expression")
  }
}

///|
/// Evaluates an algebraic parameter constraint expression given current parameter values.
pub fn eval_expr(
  expr : String,
  env : Map[String, Double],
) -> Double raise @numeric.NumericError {
  let tokens = tokenize_expr(expr)
  if tokens.is_empty() {
    raise @numeric.InvalidInput("eval_expr: empty expression")
  }
  let parser : ExprParser = { tokens, pos: 0, env }
  let val = parser.parse_add()
  if parser.pos != tokens.length() {
    raise @numeric.InvalidInput("eval_expr: trailing tokens in '\{expr}'")
  }
  val
}

///|
/// Bytecode instructions for pre-compiled parameter constraint expressions.
priv enum ExprOp {
  PushConst(Double)
  PushSlot(Int)
  Add
  Sub
  Mul
  Div
  Pow
  Neg
  Sqrt
  Exp
  Ln
  Abs
  Sin
  Cos
  Tan
}

///|
priv struct CompiledExpr {
  ops : FixedArray[ExprOp]
  deps : Array[Int]
  max_stack : Int
}

///|
priv struct ExprCompiler {
  tokens : Array[ExprToken]
  mut pos : Int
  name_to_slot : Map[String, Int]
  ops : Array[ExprOp]
  deps : Array[Int]
  mut cur_stack : Int
  mut max_stack : Int
}

///|
fn ExprCompiler::peek(self : ExprCompiler) -> ExprToken? {
  if self.pos < self.tokens.length() {
    Some(self.tokens[self.pos])
  } else {
    None
  }
}

///|
fn ExprCompiler::emit(self : ExprCompiler, op : ExprOp, delta : Int) -> Unit {
  self.ops.push(op)
  self.cur_stack += delta
  if self.cur_stack > self.max_stack {
    self.max_stack = self.cur_stack
  }
}

///|
fn ExprCompiler::compile_add(self : ExprCompiler) -> Unit raise @numeric.NumericError {
  self.compile_mul()
  while true {
    match self.peek() {
      Some(Plus) => {
        self.pos += 1
        self.compile_mul()
        self.emit(ExprOp::Add, -1)
      }
      Some(Minus) => {
        self.pos += 1
        self.compile_mul()
        self.emit(ExprOp::Sub, -1)
      }
      _ => break
    }
  }
}

///|
fn ExprCompiler::compile_mul(self : ExprCompiler) -> Unit raise @numeric.NumericError {
  self.compile_pow()
  while true {
    match self.peek() {
      Some(Star) => {
        self.pos += 1
        self.compile_pow()
        self.emit(ExprOp::Mul, -1)
      }
      Some(Slash) => {
        self.pos += 1
        self.compile_pow()
        self.emit(ExprOp::Div, -1)
      }
      _ => break
    }
  }
}

///|
fn ExprCompiler::compile_pow(self : ExprCompiler) -> Unit raise @numeric.NumericError {
  self.compile_unary()
  match self.peek() {
    Some(Caret) => {
      self.pos += 1
      self.compile_pow()
      self.emit(ExprOp::Pow, -1)
    }
    _ => ()
  }
}

///|
fn ExprCompiler::compile_unary(self : ExprCompiler) -> Unit raise @numeric.NumericError {
  match self.peek() {
    Some(Plus) => {
      self.pos += 1
      self.compile_unary()
    }
    Some(Minus) => {
      self.pos += 1
      self.compile_unary()
      self.emit(ExprOp::Neg, 0)
    }
    _ => self.compile_primary()
  }
}

///|
fn ExprCompiler::compile_primary(
  self : ExprCompiler,
) -> Unit raise @numeric.NumericError {
  match self.peek() {
    Some(Num(v)) => {
      self.pos += 1
      self.emit(ExprOp::PushConst(v), 1)
    }
    Some(LParen) => {
      self.pos += 1
      self.compile_add()
      match self.peek() {
        Some(RParen) => self.pos += 1
        _ => raise @numeric.InvalidInput("expr: missing closing ')'")
      }
    }
    Some(Ident(name)) => {
      self.pos += 1
      match self.peek() {
        Some(LParen) => {
          self.pos += 1
          self.compile_add()
          match self.peek() {
            Some(RParen) => self.pos += 1
            _ => raise @numeric.InvalidInput("expr: missing ')' after function call")
          }
          let op = match name {
            "sqrt" => ExprOp::Sqrt
            "exp" => ExprOp::Exp
            "ln" | "log" => ExprOp::Ln
            "abs" => ExprOp::Abs
            "sin" => ExprOp::Sin
            "cos" => ExprOp::Cos
            "tan" => ExprOp::Tan
            _ => raise @numeric.InvalidInput("expr: unknown function '\{name}'")
          }
          self.emit(op, 0)
        }
        _ =>
          match name {
            "pi" | "PI" => self.emit(ExprOp::PushConst(@numeric.PI), 1)
            "e" | "E" => self.emit(ExprOp::PushConst(@numeric.E), 1)
            _ =>
              match self.name_to_slot.get(name) {
                Some(slot) => {
                  self.deps.push(slot)
                  self.emit(ExprOp::PushSlot(slot), 1)
                }
                None =>
                  raise @numeric.InvalidInput(
                    "expr: unknown parameter '\{name}'",
                  )
              }
          }
      }
    }
    _ => raise @numeric.InvalidInput("expr: unexpected end of expression")
  }
}

///|
fn compile_expr(
  expr : String,
  name_to_slot : Map[String, Int],
) -> CompiledExpr raise @numeric.NumericError {
  let tokens = tokenize_expr(expr)
  if tokens.is_empty() {
    raise @numeric.InvalidInput("eval_expr: empty expression")
  }
  let compiler : ExprCompiler = {
    tokens,
    pos: 0,
    name_to_slot,
    ops: [],
    deps: [],
    cur_stack: 0,
    max_stack: 1,
  }
  compiler.compile_add()
  if compiler.pos != tokens.length() {
    raise @numeric.InvalidInput("eval_expr: trailing tokens in '\{expr}'")
  }
  let ops = FixedArray::makei(compiler.ops.length(), fn(i) { compiler.ops[i] })
  { ops, deps: compiler.deps, max_stack: compiler.max_stack }
}

///|
fn CompiledExpr::eval(
  self : CompiledExpr,
  slots : FixedArray[Double],
  stack : FixedArray[Double],
) -> Double {
  let mut sp = 0
  let n = self.ops.length()
  for i = 0; i < n; i = i + 1 {
    match self.ops.unsafe_get(i) {
      PushConst(v) => {
        stack.unsafe_set(sp, v)
        sp += 1
      }
      PushSlot(idx) => {
        stack.unsafe_set(sp, slots.unsafe_get(idx))
        sp += 1
      }
      Add => {
        sp -= 1
        stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1) + stack.unsafe_get(sp))
      }
      Sub => {
        sp -= 1
        stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1) - stack.unsafe_get(sp))
      }
      Mul => {
        sp -= 1
        stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1) * stack.unsafe_get(sp))
      }
      Div => {
        sp -= 1
        stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1) / stack.unsafe_get(sp))
      }
      Pow => {
        sp -= 1
        stack.unsafe_set(
          sp - 1,
          @math.pow(stack.unsafe_get(sp - 1), stack.unsafe_get(sp)),
        )
      }
      Neg => stack.unsafe_set(sp - 1, -stack.unsafe_get(sp - 1))
      Sqrt => stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1).sqrt())
      Exp => stack.unsafe_set(sp - 1, @math.exp(stack.unsafe_get(sp - 1)))
      Ln => stack.unsafe_set(sp - 1, @math.ln(stack.unsafe_get(sp - 1)))
      Abs => stack.unsafe_set(sp - 1, stack.unsafe_get(sp - 1).abs())
      Sin => stack.unsafe_set(sp - 1, @math.sin(stack.unsafe_get(sp - 1)))
      Cos => stack.unsafe_set(sp - 1, @math.cos(stack.unsafe_get(sp - 1)))
      Tan => stack.unsafe_set(sp - 1, @math.tan(stack.unsafe_get(sp - 1)))
    }
  }
  stack.unsafe_get(0)
}

///|
/// Pre-compiled parameter resolver compiling all `expr` constraints once into RPN bytecode
/// with topological ordering so `resolve_into_env` runs in a single pass with zero allocations.
priv struct CompiledResolver {
  slot_names : Array[String]
  free_slots : FixedArray[Int]
  expr_slots : FixedArray[Int]
  expr_code : FixedArray[CompiledExpr]
  expr_has_min : FixedArray[Bool]
  expr_min : FixedArray[Double]
  expr_has_max : FixedArray[Bool]
  expr_max : FixedArray[Double]
  is_dag : Bool
  slots : FixedArray[Double]
  stack : FixedArray[Double]
}

///|
fn CompiledResolver::new(
  params : Parameters,
  free_names : Array[String],
) -> CompiledResolver raise @numeric.NumericError {
  let n_all = params.order.length()
  let slot_names = params.order.copy()
  let name_to_slot : Map[String, Int] = Map([])
  let slots = FixedArray::make(n_all, 0.0)
  for i = 0; i < n_all; i = i + 1 {
    let nm = slot_names[i]
    name_to_slot[nm] = i
    match params.items.get(nm) {
      Some(p) => slots.unsafe_set(i, p.value)
      None => ()
    }
  }
  let n_free = free_names.length()
  let free_slots = FixedArray::make(n_free, 0)
  for j = 0; j < n_free; j = j + 1 {
    free_slots.unsafe_set(j, name_to_slot.get(free_names[j]).unwrap_or(0))
  }
  // Compile all expr parameters
  let raw_slots : Array[Int] = []
  let raw_code : Array[CompiledExpr] = []
  let mut max_stack = 4
  for i = 0; i < n_all; i = i + 1 {
    match params.items.get(slot_names[i]) {
      Some(p) =>
        match p.expr {
          Some(ex) => {
            let ce = compile_expr(ex, name_to_slot)
            if ce.max_stack > max_stack {
              max_stack = ce.max_stack
            }
            raw_slots.push(i)
            raw_code.push(ce)
          }
          None => ()
        }
      None => ()
    }
  }
  let n_expr = raw_slots.length()
  // Topological sort (Kahn's algorithm) over expr parameters
  let slot_to_expr = FixedArray::make(n_all, -1)
  for e = 0; e < n_expr; e = e + 1 {
    slot_to_expr.unsafe_set(raw_slots[e], e)
  }
  let indeg = FixedArray::make(n_expr, 0)
  let adj : Array[Array[Int]] = Array::makei(n_expr, fn(_) { [] })
  for e = 0; e < n_expr; e = e + 1 {
    for dep_slot in raw_code[e].deps {
      let dep_e = slot_to_expr.unsafe_get(dep_slot)
      if dep_e >= 0 {
        adj[dep_e].push(e)
        indeg.unsafe_set(e, indeg.unsafe_get(e) + 1)
      }
    }
  }
  let topo : Array[Int] = []
  let queue : Array[Int] = []
  for e = 0; e < n_expr; e = e + 1 {
    if indeg.unsafe_get(e) == 0 {
      queue.push(e)
    }
  }
  let mut qh = 0
  while qh < queue.length() {
    let u = queue[qh]
    qh += 1
    topo.push(u)
    for v in adj[u] {
      let nd = indeg.unsafe_get(v) - 1
      indeg.unsafe_set(v, nd)
      if nd == 0 {
        queue.push(v)
      }
    }
  }
  let is_dag = topo.length() == n_expr
  let order = if is_dag {
    topo
  } else {
    Array::makei(n_expr, fn(i) { i })
  }
  let expr_slots = FixedArray::make(n_expr, 0)
  let expr_has_min = FixedArray::make(n_expr, false)
  let expr_min = FixedArray::make(n_expr, 0.0)
  let expr_has_max = FixedArray::make(n_expr, false)
  let expr_max = FixedArray::make(n_expr, 0.0)
  let expr_code_arr : Array[CompiledExpr] = []
  for idx = 0; idx < n_expr; idx = idx + 1 {
    let e = order[idx]
    let sl = raw_slots[e]
    expr_slots.unsafe_set(idx, sl)
    expr_code_arr.push(raw_code[e])
    match params.items.get(slot_names[sl]) {
      Some(p) => {
        match p.min {
          Some(lo) => {
            expr_has_min.unsafe_set(idx, true)
            expr_min.unsafe_set(idx, lo)
          }
          None => ()
        }
        match p.max {
          Some(hi) => {
            expr_has_max.unsafe_set(idx, true)
            expr_max.unsafe_set(idx, hi)
          }
          None => ()
        }
      }
      None => ()
    }
  }
  let dummy : CompiledExpr = { ops: [], deps: [], max_stack: 1 }
  let expr_code = FixedArray::makei(n_expr, fn(i) {
    if i < expr_code_arr.length() { expr_code_arr[i] } else { dummy }
  })
  {
    slot_names,
    free_slots,
    expr_slots,
    expr_code,
    expr_has_min,
    expr_min,
    expr_has_max,
    expr_max,
    is_dag,
    slots,
    stack: FixedArray::make(max_stack + 2, 0.0),
  }
}

///|
fn CompiledResolver::resolve_slots(
  self : CompiledResolver,
  x : Array[Double],
) -> Unit {
  let nf = self.free_slots.length()
  for j = 0; j < nf; j = j + 1 {
    self.slots.unsafe_set(self.free_slots.unsafe_get(j), x.unsafe_get(j))
  }
  let ne = self.expr_slots.length()
  if ne == 0 {
    return
  }
  if self.is_dag {
    for e = 0; e < ne; e = e + 1 {
      let mut v = self.expr_code.unsafe_get(e).eval(self.slots, self.stack)
      if self.expr_has_min.unsafe_get(e) && v < self.expr_min.unsafe_get(e) {
        v = self.expr_min.unsafe_get(e)
      }
      if self.expr_has_max.unsafe_get(e) && v > self.expr_max.unsafe_get(e) {
        v = self.expr_max.unsafe_get(e)
      }
      self.slots.unsafe_set(self.expr_slots.unsafe_get(e), v)
    }
  } else {
    let max_passes = ne + 1
    for _pass = 0; _pass < max_passes; _pass = _pass + 1 {
      let mut changed = false
      for e = 0; e < ne; e = e + 1 {
        let mut v = self.expr_code.unsafe_get(e).eval(self.slots, self.stack)
        if self.expr_has_min.unsafe_get(e) && v < self.expr_min.unsafe_get(e) {
          v = self.expr_min.unsafe_get(e)
        }
        if self.expr_has_max.unsafe_get(e) && v > self.expr_max.unsafe_get(e) {
          v = self.expr_max.unsafe_get(e)
        }
        let sl = self.expr_slots.unsafe_get(e)
        if (self.slots.unsafe_get(sl) - v).abs() > 1.0e-15 {
          changed = true
        }
        self.slots.unsafe_set(sl, v)
      }
      if !changed {
        break
      }
    }
  }
}

///|
fn CompiledResolver::resolve_into_env(
  self : CompiledResolver,
  x : Array[Double],
  env : Map[String, Double],
) -> Unit {
  self.resolve_slots(x)
  let nf = self.free_slots.length()
  for j = 0; j < nf; j = j + 1 {
    let sl = self.free_slots.unsafe_get(j)
    env[self.slot_names.unsafe_get(sl)] = self.slots.unsafe_get(sl)
  }
  let ne = self.expr_slots.length()
  for e = 0; e < ne; e = e + 1 {
    let sl = self.expr_slots.unsafe_get(e)
    env[self.slot_names.unsafe_get(sl)] = self.slots.unsafe_get(sl)
  }
}
