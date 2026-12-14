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
