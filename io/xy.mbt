///|
/// Flexible scientific XY and multi-column ASCII data parsers.
/// Handles mixed line endings (`\r\n`, `\n`, `\r`), comma/semicolon/tab/whitespace
/// delimiters, comment lines (`#`, `!`, `;`, `//`), blank lines, and non-numeric headers,
/// while preserving exact file row order and rejecting non-finite (`NaN`/`Inf`) values.
///
/// Format notes:
/// - Delimiters: explicit `,` or `;` delimiters preserve empty interior cells (while
///   ignoring a single trailing delimiter at end of line). When neither `,` nor `;` is
///   present, consecutive whitespace/tab runs collapse into a single delimiter — empty
///   TSV fields (`\t\t`) are NOT preserved as empty columns (use `parse_csv_matrix` or
///   `parse_csv_table` with `delimiter='\t'` if strict empty-cell preservation is needed).
/// - Number syntax: standard IEEE-754 decimal notation with `.` decimal point and
///   optional `e`/`E` exponent. Fortran `D`/`d` exponents and European decimal commas
///   (e.g. `1,23`) are not supported.

///|
fn is_xy_ws(cu : Int32) -> Bool {
  cu == 32 || cu == 9 || cu == 11 || cu == 12 // ' ', '\t', '\v', '\f'
}

///|
/// Returns `(line_end, next_pos)` for the next line starting at `pos`,
/// handling `\r\n`, `\n`, and `\r` line endings.
fn next_xy_line_bounds(
  text : String,
  pos : Int32,
  len : Int32,
) -> (Int32, Int32) {
  let mut i = pos
  while i < len {
    let cu = text.code_unit_at(i).to_int()
    if cu == 10 { // '\n'
      return (i, i + 1)
    }
    if cu == 13 { // '\r'
      let nxt = if i + 1 < len && text.code_unit_at(i + 1).to_int() == 10 {
        i + 2
      } else {
        i + 1
      }
      return (i, nxt)
    }
    i += 1
  }
  (len, len)
}

///|
/// Checks whether a trimmed non-empty line `[ls, le)` starts with a comment prefix
/// (`#`, `!`, `;`, or `//`).
fn is_xy_comment_line(text : String, ls : Int32, le : Int32) -> Bool {
  let c0 = text.code_unit_at(ls).to_int()
  if c0 == 35 || c0 == 33 || c0 == 59 { // '#', '!', ';'
    return true
  }
  if c0 == 47 && ls + 1 < le && text.code_unit_at(ls + 1).to_int() == 47 { // "//"
    return true
  }
  false
}

///|
/// Detects whether a trimmed line uses an explicit delimiter (`,` or `;`) outside
/// of field-opening double quotes, or whitespace (`0`).
fn detect_xy_delimiter(text : String, ls : Int32, le : Int32) -> Int32 {
  let mut comma_count = 0
  let mut semi_count = 0
  let mut in_quotes = false
  let mut at_field_start = true
  let mut i = ls
  while i < le {
    let cu = text.code_unit_at(i).to_int()
    if in_quotes {
      if cu == 34 { // '"'
        if i + 1 < le && text.code_unit_at(i + 1).to_int() == 34 {
          i += 2
          continue
        }
        in_quotes = false
      }
    } else if cu == 44 { // ','
      comma_count += 1
      at_field_start = true
    } else if cu == 59 { // ';'
      semi_count += 1
      at_field_start = true
    } else if cu == 34 && at_field_start { // '"'
      in_quotes = true
      at_field_start = false
    } else if !is_xy_ws(cu) {
      at_field_start = false
    }
    i += 1
  }
  if comma_count == 0 && semi_count == 0 {
    0
  } else if comma_count >= semi_count {
    44
  } else {
    59
  }
}

///|
/// Splits a trimmed non-empty line `[ls, le)` into field ranges `[starts[k], ends[k])`.
/// Reuses `starts` and `ends` buffers to avoid per-line allocations.
fn split_xy_line(
  text : String,
  ls : Int32,
  le : Int32,
  starts : Array[Int32],
  ends : Array[Int32],
) -> Unit {
  starts.clear()
  ends.clear()
  let delim = detect_xy_delimiter(text, ls, le)
  if delim == 0 {
    // Arbitrary whitespace delimiter (consecutive spaces/tabs treated as one)
    let mut i = ls
    while i < le {
      while i < le && is_xy_ws(text.code_unit_at(i).to_int()) {
        i += 1
      }
      if i >= le {
        break
      }
      let start = i
      while i < le && !is_xy_ws(text.code_unit_at(i).to_int()) {
        i += 1
      }
      starts.push(start)
      ends.push(i)
    }
    return
  }
  // Explicit delimiter (',' or ';') with trimmed whitespace and optional quoting
  let mut i = ls
  while true {
    while i < le && is_xy_ws(text.code_unit_at(i).to_int()) {
      i += 1
    }
    if i < le && text.code_unit_at(i).to_int() == 34 { // '"'
      i += 1
      let start = i
      let mut field_end = le
      while i < le {
        let cu = text.code_unit_at(i).to_int()
        if cu == 34 {
          if i + 1 < le && text.code_unit_at(i + 1).to_int() == 34 {
            i += 2
            continue
          }
          field_end = i
          i += 1
          break
        }
        i += 1
      }
      while i < le && text.code_unit_at(i).to_int() != delim {
        i += 1
      }
      let mut fs = start
      let mut fe = field_end
      while fs < fe && is_xy_ws(text.code_unit_at(fs).to_int()) {
        fs += 1
      }
      while fe > fs && is_xy_ws(text.code_unit_at(fe - 1).to_int()) {
        fe -= 1
      }
      starts.push(fs)
      ends.push(fe)
    } else {
      let start = i
      while i < le && text.code_unit_at(i).to_int() != delim {
        i += 1
      }
      let mut fe = i
      while fe > start && is_xy_ws(text.code_unit_at(fe - 1).to_int()) {
        fe -= 1
      }
      starts.push(start)
      ends.push(fe)
    }
    if i < le && text.code_unit_at(i).to_int() == delim {
      i += 1
      if i >= le {
        // Ignore a single trailing delimiter at end of line (e.g. "1.0, 2.0,")
        break
      }
    } else {
      break
    }
  }
}

///|
/// Attempts to parse `text[start..end)` as a finite `Double`.
/// Returns `None` for empty strings, non-numeric tokens, `NaN`, and `±Inf`.
fn try_parse_finite_double_range(
  text : String,
  start : Int32,
  end : Int32,
) -> Double? {
  let mut s = start
  let mut e = end
  // Strip optional matching double quotes (e.g. whitespace-delimited quoted numbers)
  if e - s >= 2 &&
    text.code_unit_at(s).to_int() == 34 &&
    text.code_unit_at(e - 1).to_int() == 34 {
    s += 1
    e -= 1
    while s < e && is_xy_ws(text.code_unit_at(s).to_int()) {
      s += 1
    }
    while e > s && is_xy_ws(text.code_unit_at(e - 1).to_int()) {
      e -= 1
    }
  }
  if s >= e {
    return None
  }
  // Fast non-numeric / NaN / Inf rejection before invoking the float parser
  let mut check = s
  let c0 = text.code_unit_at(check).to_int()
  if c0 == 45 || c0 == 43 { // '-' or '+'
    check += 1
    if check >= e {
      return None
    }
  }
  let c1 = text.code_unit_at(check).to_int()
  if !((c1 >= 48 && c1 <= 57) || c1 == 46) { // not '0'..'9' or '.'
    return None
  }
  let v = parse_sci_double_range(text, s, e) catch { _ => return None }
  if @numeric.is_finite(v) {
    Some(v)
  } else {
    None
  }
}

///|
/// Parses two numeric columns `(x, y)` from flexible scientific ASCII text
/// (CSV, TSV, semicolon-separated, or whitespace-delimited).
///
/// Automatically skips blank lines, comment lines starting with `#`, `!`, `;`, or `//`,
/// and non-numeric header lines (any row where `x_col` or `y_col` is missing or does not
/// parse as a finite `Double`). Preserves exact file row order without sorting.
///
/// Format caveats:
/// - When neither `,` nor `;` appears on a line, consecutive whitespace/tabs collapse
///   into a single delimiter (empty TSV fields are not preserved; use `parse_csv_matrix`
///   with `delimiter='\t'` for strict TSV empty-cell handling).
/// - Numeric-only metadata lines (e.g. a leading dimension header `"2 3"`) that contain
///   valid finite numbers at both `x_col` and `y_col` are accepted as rows; strip them or
///   use `parse_numeric_columns` when numeric metadata lines have a different column count.
/// - Numbers must use standard IEEE decimal notation with `.` and optional `e`/`E`
///   exponents (Fortran `D` exponents and European decimal commas are not supported).
///
/// Raises `@numeric.InvalidInput` if `x_col < 0`, `y_col < 0`, or no valid numeric rows
/// are found.
pub fn parse_xy_columns(
  text : String,
  x_col~ : Int32 = 0,
  y_col~ : Int32 = 1,
) -> (Array[Double], Array[Double]) raise @numeric.NumericError {
  if x_col < 0 || y_col < 0 {
    raise @numeric.InvalidInput(
      "parse_xy_columns: column indices must be non-negative (x_col=\{x_col}, y_col=\{y_col})",
    )
  }
  let len = text.length()
  let mut pos = if len > 0 && text.code_unit_at(0).to_int() == 0xFEFF {
    1
  } else {
    0
  }
  let req_cols = if x_col >= y_col { x_col + 1 } else { y_col + 1 }
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  let starts : Array[Int32] = []
  let ends : Array[Int32] = []
  while pos < len {
    let (raw_end, next_pos) = next_xy_line_bounds(text, pos, len)
    let mut ls = pos
    let mut le = raw_end
    while ls < le && is_xy_ws(text.code_unit_at(ls).to_int()) {
      ls += 1
    }
    while le > ls && is_xy_ws(text.code_unit_at(le - 1).to_int()) {
      le -= 1
    }
    pos = next_pos
    if ls >= le || is_xy_comment_line(text, ls, le) {
      continue
    }
    split_xy_line(text, ls, le, starts, ends)
    if starts.length() < req_cols {
      continue
    }
    match
      (
        try_parse_finite_double_range(text, starts[x_col], ends[x_col]),
        try_parse_finite_double_range(text, starts[y_col], ends[y_col]),
      ) {
      (Some(xv), Some(yv)) => {
        xs.push(xv)
        ys.push(yv)
      }
      _ => ()
    }
  }
  if xs.length() == 0 {
    raise @numeric.InvalidInput("parse_xy_columns: no valid numeric rows found")
  }
  (xs, ys)
}

///|
/// Parses multi-column numeric ASCII data into column-major arrays (`result[col][row]`).
///
/// Automatically skips blank lines, comment lines starting with `#`, `!`, `;`, or `//`,
/// and non-numeric header/footer lines. Parses all candidate rows where every field is a
/// finite `Double` and the column count is at least `min_cols`, selects the **modal
/// (most frequent)** column count `best_k` (breaking ties by larger `best_k`, then
/// earliest occurrence), and emits all rows of length `best_k` in exact file order.
///
/// Format caveats:
/// - Leading or trailing numeric-only metadata rows with a different column count (such
///   as a dimension header `"2 3"` preceding 3-column data) are automatically excluded by
///   modal column-count selection.
/// - When neither `,` nor `;` appears on a line, consecutive whitespace/tabs collapse
///   into a single delimiter (empty TSV fields are not preserved; use `parse_csv_matrix`
///   with `delimiter='\t'` for strict TSV empty-cell handling).
/// - Numbers must use standard IEEE decimal notation with `.` and optional `e`/`E`
///   exponents (Fortran `D` exponents and European decimal commas are not supported).
///
/// Raises `@numeric.InvalidInput` if `min_cols < 1` or fewer than 1 numeric row is found.
pub fn parse_numeric_columns(
  text : String,
  min_cols~ : Int32 = 2,
) -> Array[Array[Double]] raise @numeric.NumericError {
  if min_cols < 1 {
    raise @numeric.InvalidInput(
      "parse_numeric_columns: min_cols must be >= 1 (got \{min_cols})",
    )
  }
  let len = text.length()
  let mut pos = if len > 0 && text.code_unit_at(0).to_int() == 0xFEFF {
    1
  } else {
    0
  }
  let rows : Array[Array[Double]] = []
  let col_counts : Array[Int32] = []
  let col_freqs : Array[Int32] = []
  let starts : Array[Int32] = []
  let ends : Array[Int32] = []
  let row_vals : Array[Double] = []
  while pos < len {
    let (raw_end, next_pos) = next_xy_line_bounds(text, pos, len)
    let mut ls = pos
    let mut le = raw_end
    while ls < le && is_xy_ws(text.code_unit_at(ls).to_int()) {
      ls += 1
    }
    while le > ls && is_xy_ws(text.code_unit_at(le - 1).to_int()) {
      le -= 1
    }
    pos = next_pos
    if ls >= le || is_xy_comment_line(text, ls, le) {
      continue
    }
    split_xy_line(text, ls, le, starts, ends)
    let count = starts.length()
    if count < min_cols {
      continue
    }
    row_vals.clear()
    let mut all_valid = true
    for j = 0; j < count; j = j + 1 {
      match try_parse_finite_double_range(text, starts[j], ends[j]) {
        Some(v) => row_vals.push(v)
        None => {
          all_valid = false
          break
        }
      }
    }
    if !all_valid {
      continue
    }
    rows.push(row_vals.copy())
    let mut found = false
    for idx = 0; idx < col_counts.length(); idx = idx + 1 {
      if col_counts[idx] == count {
        col_freqs[idx] = col_freqs[idx] + 1
        found = true
        break
      }
    }
    if !found {
      col_counts.push(count)
      col_freqs.push(1)
    }
  }
  if rows.length() == 0 {
    raise @numeric.InvalidInput(
      "parse_numeric_columns: no valid numeric rows found",
    )
  }
  let mut best_k = col_counts[0]
  let mut best_freq = col_freqs[0]
  for idx = 1; idx < col_counts.length(); idx = idx + 1 {
    let k = col_counts[idx]
    let freq = col_freqs[idx]
    if freq > best_freq || (freq == best_freq && k > best_k) {
      best_k = k
      best_freq = freq
    }
  }
  let cols : Array[Array[Double]] = Array::makei(best_k, fn(_) {
    Array(capacity=best_freq)
  })
  for i = 0; i < rows.length(); i = i + 1 {
    let row = rows[i]
    if row.length() == best_k {
      for j = 0; j < best_k; j = j + 1 {
        cols[j].push(row[j])
      }
    }
  }
  cols
}
