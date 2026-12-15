///|
/// Scientific CSV / TSV matrix and tabular data parser & formatter.
/// Single-pass index scanner handling custom delimiters, RFC-4180 quoting, comment lines (`#`),
/// blank lines, skip_rows, optional headers, and NaN/Inf values with minimal allocations.

///|
/// Parsed tabular dataset with optional column headers and numeric `Matrix` body.
#derive(Debug)
pub struct CsvTable {
  headers : Array[String]
  data : @matrix.Matrix
}

///|
let pow10_exact : FixedArray[Double] = [
  1.0e0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11,
  1.0e12, 1.0e13, 1.0e14, 1.0e15, 1.0e16, 1.0e17, 1.0e18, 1.0e19, 1.0e20, 1.0e21,
  1.0e22,
]

///|
fn is_csv_ws(cu : Int32, delim_cu : Int32) -> Bool {
  cu != delim_cu && (cu == 32 || cu == 9 || cu == 13) // ' ', '\t', '\r'
}

///|
fn is_line_ws(cu : Int32) -> Bool {
  cu == 32 || cu == 9 || cu == 13 // ' ', '\t', '\r'
}

///|
fn parse_sci_double_range(
  text : String,
  start : Int32,
  end : Int32,
) -> Double raise @numeric.NumericError {
  if start >= end {
    raise @numeric.InvalidInput("parse_csv: failed to parse float ''")
  }
  let mut i = start
  let mut neg = false
  let c0 = text.code_unit_at(i).to_int()
  if c0 == 45 { // '-'
    neg = true
    i += 1
  } else if c0 == 43 { // '+'
    i += 1
  }
  if i >= end {
    let tok = text.unsafe_substring(start~, end~)
    raise @numeric.InvalidInput("parse_csv: failed to parse float '\{tok}'")
  }
  let c1 = text.code_unit_at(i).to_int()
  // Fast check for NaN / Inf tokens
  if c1 == 110 || c1 == 78 || c1 == 105 || c1 == 73 {
    let tok = text.unsafe_substring(start~, end~)
    if tok == "nan" || tok == "NaN" || tok == "NAN" {
      return 0.0 / 0.0
    }
    if tok == "inf" ||
      tok == "Inf" ||
      tok == "INF" ||
      tok == "+inf" ||
      tok == "+Inf" ||
      tok == "+INF" {
      return 1.0 / 0.0
    }
    if tok == "-inf" || tok == "-Inf" || tok == "-INF" {
      return -1.0 / 0.0
    }
    raise @numeric.InvalidInput("parse_csv: failed to parse float '\{tok}'")
  }
  // Exact single-rounding IEEE-754 fast path for <= 15 significant digits and |exp| <= 22
  let mut mant : Int64 = 0L
  let mut sig_digits = 0
  let mut any_digit = false
  let mut frac_digits = 0
  let mut overflow_fast = false
  while i < end {
    let cu = text.code_unit_at(i).to_int()
    if cu >= 48 && cu <= 57 {
      any_digit = true
      let d = cu - 48
      if sig_digits > 0 || d != 0 {
        if sig_digits < 15 {
          mant = mant * 10L + d.to_int64()
          sig_digits += 1
        } else {
          overflow_fast = true
          break
        }
      }
      i += 1
    } else {
      break
    }
  }
  if !overflow_fast && i < end && text.code_unit_at(i).to_int() == 46 { // '.'
    i += 1
    while i < end {
      let cu = text.code_unit_at(i).to_int()
      if cu >= 48 && cu <= 57 {
        any_digit = true
        let d = cu - 48
        if sig_digits > 0 || d != 0 {
          if sig_digits < 15 {
            mant = mant * 10L + d.to_int64()
            sig_digits += 1
            frac_digits += 1
          } else {
            overflow_fast = true
            break
          }
        } else {
          frac_digits += 1
        }
        i += 1
      } else {
        break
      }
    }
  }
  if !overflow_fast && any_digit {
    let mut exp_val = -frac_digits
    let mut valid = true
    if i < end {
      let ce = text.code_unit_at(i).to_int()
      if ce == 101 || ce == 69 { // 'e' or 'E'
        i += 1
        let mut exp_neg = false
        if i < end {
          let cs = text.code_unit_at(i).to_int()
          if cs == 45 {
            exp_neg = true
            i += 1
          } else if cs == 43 {
            i += 1
          }
        }
        let mut exp_digits = 0
        let mut exp_num = 0
        while i < end {
          let cu = text.code_unit_at(i).to_int()
          if cu >= 48 && cu <= 57 {
            if exp_num < 10000 {
              exp_num = exp_num * 10 + (cu - 48)
            }
            exp_digits += 1
            i += 1
          } else {
            valid = false
            break
          }
        }
        if exp_digits == 0 {
          valid = false
        } else {
          exp_val += if exp_neg { -exp_num } else { exp_num }
        }
      } else {
        valid = false
      }
    }
    if valid && i == end {
      if mant == 0L {
        return if neg { -0.0 } else { 0.0 }
      }
      if exp_val == 0 {
        let v = mant.to_double()
        return if neg { -v } else { v }
      } else if exp_val > 0 && exp_val <= 22 {
        let v = mant.to_double() * pow10_exact.unsafe_get(exp_val)
        return if neg { -v } else { v }
      } else if exp_val < 0 && exp_val >= -22 {
        let v = mant.to_double() / pow10_exact.unsafe_get(-exp_val)
        return if neg { -v } else { v }
      }
    }
  }
  // Fallback to exact stdlib double parser for high-precision or extreme exponents
  let tok = text.unsafe_substring(start~, end~)
  @string.parse_double(tok) catch {
    _ =>
      raise @numeric.InvalidInput("parse_csv: failed to parse float '\{tok}'")
  }
}

///|
/// Scans one cell starting at `pos` up to `line_end` (exclusive).
/// Returns `(cell_start, cell_end, next_pos, has_more, needs_unescape)` where:
/// - `cell_start..cell_end` is the trimmed unquoted content (or raw interior if quoted)
/// - `has_more` is true iff a delimiter was consumed so another cell follows on this line.
fn scan_csv_cell(
  text : String,
  pos : Int32,
  line_end : Int32,
  delim_cu : Int32,
) -> (Int32, Int32, Int32, Bool, Bool) {
  let mut i = pos
  while i < line_end && is_csv_ws(text.code_unit_at(i).to_int(), delim_cu) {
    i += 1
  }
  if i < line_end && text.code_unit_at(i).to_int() == 34 { // '"' RFC-4180 quoted cell
    i += 1
    let content_start = i
    let mut content_end = i
    let mut has_escaped = false
    while i < line_end {
      let cu = text.code_unit_at(i).to_int()
      if cu == 34 {
        if i + 1 < line_end && text.code_unit_at(i + 1).to_int() == 34 {
          has_escaped = true
          i += 2
          continue
        }
        content_end = i
        i += 1
        break
      }
      i += 1
    }
    // Skip trailing whitespace after closing quote until delimiter or line_end
    while i < line_end && text.code_unit_at(i).to_int() != delim_cu {
      i += 1
    }
    let has_more = i < line_end && text.code_unit_at(i).to_int() == delim_cu
    let next_pos = if has_more { i + 1 } else { line_end }
    // Trim whitespace inside quoted cell only if unescaped? Keep exact interior for headers,
    // trim whitespace for numbers in caller.
    return (content_start, content_end, next_pos, has_more, has_escaped)
  }
  let start = i
  while i < line_end && text.code_unit_at(i).to_int() != delim_cu {
    i += 1
  }
  let mut end = i
  while end > start && is_csv_ws(text.code_unit_at(end - 1).to_int(), delim_cu) {
    end -= 1
  }
  let has_more = i < line_end && text.code_unit_at(i).to_int() == delim_cu
  let next_pos = if has_more { i + 1 } else { line_end }
  (start, end, next_pos, has_more, false)
}

///|
fn extract_cell_string(
  text : String,
  start : Int32,
  end : Int32,
  needs_unescape : Bool,
) -> String {
  if !needs_unescape {
    return text.unsafe_substring(start~, end~)
  }
  let buf = StringBuilder()
  let mut i = start
  while i < end {
    let cu = text.code_unit_at(i).to_int()
    if cu == 34 && i + 1 < end && text.code_unit_at(i + 1).to_int() == 34 {
      buf.write_char('"')
      i += 2
    } else {
      buf.write_char(cu.unsafe_to_char())
      i += 1
    }
  }
  buf.to_string()
}

///|
/// Finds the end of the current logical CSV line, checking blank/comment lines before
/// tracking quotes and only entering quoted mode when `"` opens a cell.
fn next_line_bounds(
  text : String,
  pos : Int32,
  len : Int32,
  delim_cu : Int32,
  comment_cu : Int32,
) -> (Int32, Int32) {
  // Check whether this raw line is blank or starts with `comment_cu` (no quote tracking!)
  let mut k = pos
  while k < len {
    let cu = text.code_unit_at(k).to_int()
    if cu == 10 {
      return (k, k + 1)
    }
    if !is_line_ws(cu) {
      if cu == comment_cu {
        let mut e = k + 1
        while e < len && text.code_unit_at(e).to_int() != 10 {
          e += 1
        }
        return (e, if e < len { e + 1 } else { len })
      }
      break
    }
    k += 1
  }
  if k >= len {
    return (len, len)
  }
  let mut i = pos
  let mut in_quotes = false
  let mut at_cell_start = true
  while i < len {
    let cu = text.code_unit_at(i).to_int()
    if in_quotes {
      if cu == 34 {
        if i + 1 < len && text.code_unit_at(i + 1).to_int() == 34 {
          i += 2
          continue
        }
        in_quotes = false
      }
    } else if cu == 10 {
      return (i, i + 1)
    } else if cu == delim_cu {
      at_cell_start = true
    } else if cu == 34 && at_cell_start {
      in_quotes = true
      at_cell_start = false
    } else if !is_line_ws(cu) {
      at_cell_start = false
    }
    i += 1
  }
  (len, len)
}

///|
/// Parses delimited numeric text (CSV/TSV) into a `@matrix.Matrix`, skipping blank lines,
/// comment lines starting with `comment`, and the first `skip_rows` non-comment lines.
pub fn parse_csv_matrix(
  text : String,
  delimiter~ : Char = ',',
  skip_rows~ : Int32 = 0,
  comment~ : Char = '#',
) -> @matrix.Matrix raise @numeric.NumericError {
  let len = text.length()
  let delim_cu = delimiter.to_int()
  let comment_cu = comment.to_int()
  let flat : Array[Double] = []
  let mut n_rows = 0
  let mut n_cols = -1
  let mut skipped = 0
  let mut pos = 0
  while pos < len {
    let (raw_end, next_pos) = next_line_bounds(
      text, pos, len, delim_cu, comment_cu,
    )
    let mut ls = pos
    let mut le = raw_end
    while ls < le && is_line_ws(text.code_unit_at(ls).to_int()) {
      ls += 1
    }
    while le > ls && is_line_ws(text.code_unit_at(le - 1).to_int()) {
      le -= 1
    }
    pos = next_pos
    if ls >= le {
      continue
    }
    if text.code_unit_at(ls).to_int() == comment_cu {
      continue
    }
    if skipped < skip_rows {
      skipped += 1
      continue
    }
    let mut cur = ls
    let mut row_cols = 0
    while true {
      let (cs, ce, nxt, has_more, _) = scan_csv_cell(text, cur, le, delim_cu)
      // Trim whitespace inside quoted numeric cell if any
      let mut ns = cs
      let mut ne = ce
      while ns < ne && is_line_ws(text.code_unit_at(ns).to_int()) {
        ns += 1
      }
      while ne > ns && is_line_ws(text.code_unit_at(ne - 1).to_int()) {
        ne -= 1
      }
      flat.push(parse_sci_double_range(text, ns, ne))
      row_cols += 1
      cur = nxt
      if !has_more {
        break
      }
    }
    if n_cols == -1 {
      n_cols = row_cols
    } else if row_cols != n_cols {
      raise @numeric.InvalidDimension(
        "parse_csv_matrix: inconsistent column count (\{row_cols} vs \{n_cols})",
      )
    }
    n_rows += 1
  }
  if n_rows == 0 {
    raise @numeric.InvalidInput("parse_csv_matrix: no numeric rows found")
  }
  @matrix.Matrix::new(n_rows, n_cols, flat)
}

///|
/// Parses a CSV/TSV file whose first non-comment, non-empty line contains column headers.
pub fn parse_csv_table(
  text : String,
  delimiter~ : Char = ',',
  comment~ : Char = '#',
) -> CsvTable raise @numeric.NumericError {
  let len = text.length()
  let delim_cu = delimiter.to_int()
  let comment_cu = comment.to_int()
  let headers : Array[String] = []
  let mut found_header = false
  let flat : Array[Double] = []
  let mut n_rows = 0
  let mut n_cols = 0
  let mut pos = 0
  while pos < len {
    let (raw_end, next_pos) = next_line_bounds(
      text, pos, len, delim_cu, comment_cu,
    )
    let mut ls = pos
    let mut le = raw_end
    while ls < le && is_line_ws(text.code_unit_at(ls).to_int()) {
      ls += 1
    }
    while le > ls && is_line_ws(text.code_unit_at(le - 1).to_int()) {
      le -= 1
    }
    pos = next_pos
    if ls >= le {
      continue
    }
    if text.code_unit_at(ls).to_int() == comment_cu {
      continue
    }
    if !found_header {
      let mut cur = ls
      while true {
        let (cs, ce, nxt, has_more, needs_unesc) = scan_csv_cell(
          text, cur, le, delim_cu,
        )
        headers.push(extract_cell_string(text, cs, ce, needs_unesc))
        cur = nxt
        if !has_more {
          break
        }
      }
      n_cols = headers.length()
      found_header = true
      continue
    }
    let mut cur = ls
    let mut row_cols = 0
    while true {
      let (cs, ce, nxt, has_more, _) = scan_csv_cell(text, cur, le, delim_cu)
      let mut ns = cs
      let mut ne = ce
      while ns < ne && is_line_ws(text.code_unit_at(ns).to_int()) {
        ns += 1
      }
      while ne > ns && is_line_ws(text.code_unit_at(ne - 1).to_int()) {
        ne -= 1
      }
      flat.push(parse_sci_double_range(text, ns, ne))
      row_cols += 1
      cur = nxt
      if !has_more {
        break
      }
    }
    if row_cols != n_cols {
      raise @numeric.InvalidDimension(
        "parse_csv_table: row length does not match header count",
      )
    }
    n_rows += 1
  }
  if !found_header || n_rows == 0 {
    raise @numeric.InvalidInput("parse_csv_table: missing header or data rows")
  }
  { headers, data: @matrix.Matrix::new(n_rows, n_cols, flat), }
}

///|
/// Formats a `@matrix.Matrix` as CSV/TSV text with optional header row.
pub fn format_csv_matrix(
  m : @matrix.Matrix,
  delimiter~ : String = ",",
  headers? : Array[String],
) -> String raise @numeric.NumericError {
  let r = m.rows()
  let c = m.cols()
  let buf = StringBuilder()
  match headers {
    Some(h) => {
      if h.length() != c {
        raise @numeric.InvalidDimension(
          "format_csv_matrix: header count mismatch",
        )
      }
      for j = 0; j < c; j = j + 1 {
        if j > 0 {
          buf.write_string(delimiter)
        }
        buf.write_string(h[j])
      }
      buf.write_char('\n')
    }
    None => ()
  }
  for i = 0; i < r; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      if j > 0 {
        buf.write_string(delimiter)
      }
      buf.write_string(m.unsafe_get(i, j).to_string())
    }
    buf.write_char('\n')
  }
  buf.to_string()
}
