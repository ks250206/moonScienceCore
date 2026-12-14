///|
/// Scientific CSV / TSV matrix and tabular data parser & formatter.
/// Handles custom delimiters, comment lines (`#`), blank lines, optional headers, and NaN/Inf values.

///|
/// Parsed tabular dataset with optional column headers and numeric `Matrix` body.
#derive(Debug)
pub struct CsvTable {
  headers : Array[String]
  data : @matrix.Matrix
}

///|
fn split_line(line : String, delim : Char) -> Array[String] {
  let out : Array[String] = []
  let buf = StringBuilder()
  for ch in line {
    if ch == delim {
      out.push(buf.to_string().trim().to_owned())
      buf.reset()
    } else if ch != '\r' {
      buf.write_char(ch)
    }
  }
  out.push(buf.to_string().trim().to_owned())
  out
}

///|
fn split_lines(text : String) -> Array[String] {
  let out : Array[String] = []
  let buf = StringBuilder()
  for ch in text {
    if ch == '\n' {
      out.push(buf.to_string())
      buf.reset()
    } else if ch != '\r' {
      buf.write_char(ch)
    }
  }
  let last = buf.to_string()
  if !last.is_empty() {
    out.push(last)
  }
  out
}

///|
fn parse_sci_double(token : String) -> Double raise @numeric.NumericError {
  if token == "nan" || token == "NaN" || token == "NAN" {
    return 0.0 / 0.0
  }
  if token == "inf" || token == "Inf" || token == "INF" || token == "+inf" {
    return 1.0 / 0.0
  }
  if token == "-inf" || token == "-Inf" || token == "-INF" {
    return -1.0 / 0.0
  }
  @string.parse_double(token) catch {
    _ => raise @numeric.InvalidInput("parse_csv: failed to parse float '\{token}'")
  }
}

///|
/// Parses delimited numeric text (CSV/TSV) into a `@matrix.Matrix`, skipping blank lines,
/// comment lines starting with `comment`, and the first `skip_rows` non-comment lines.
pub fn parse_csv_matrix(
  text : String,
  delimiter? : Char = ',',
  skip_rows? : Int = 0,
  comment? : Char = '#',
) -> @matrix.Matrix raise @numeric.NumericError {
  let lines = split_lines(text)
  let rows : Array[Array[Double]] = []
  let mut skipped = 0
  let mut n_cols = -1
  for raw in lines {
    let trimmed = raw.trim().to_owned()
    if trimmed.is_empty() {
      continue
    }
    let chars = trimmed.to_array()
    if chars[0] == comment {
      continue
    }
    if skipped < skip_rows {
      skipped += 1
      continue
    }
    let toks = split_line(trimmed, delimiter)
    if n_cols == -1 {
      n_cols = toks.length()
    } else if toks.length() != n_cols {
      raise @numeric.InvalidDimension(
        "parse_csv_matrix: inconsistent column count (\{toks.length()} vs \{n_cols})",
      )
    }
    let row = Array::make(n_cols, 0.0)
    for j = 0; j < n_cols; j = j + 1 {
      row[j] = parse_sci_double(toks[j])
    }
    rows.push(row)
  }
  if rows.is_empty() {
    raise @numeric.InvalidInput("parse_csv_matrix: no numeric rows found")
  }
  @matrix.Matrix::from_rows(rows)
}

///|
/// Parses a CSV/TSV file whose first non-comment, non-empty line contains column headers.
pub fn parse_csv_table(
  text : String,
  delimiter? : Char = ',',
  comment? : Char = '#',
) -> CsvTable raise @numeric.NumericError {
  let lines = split_lines(text)
  let mut headers : Array[String] = []
  let mut found_header = false
  let rows : Array[Array[Double]] = []
  for raw in lines {
    let trimmed = raw.trim().to_owned()
    if trimmed.is_empty() {
      continue
    }
    let chars = trimmed.to_array()
    if chars[0] == comment {
      continue
    }
    let toks = split_line(trimmed, delimiter)
    if !found_header {
      headers = toks
      found_header = true
      continue
    }
    if toks.length() != headers.length() {
      raise @numeric.InvalidDimension("parse_csv_table: row length does not match header count")
    }
    let row = Array::make(toks.length(), 0.0)
    for j = 0; j < toks.length(); j = j + 1 {
      row[j] = parse_sci_double(toks[j])
    }
    rows.push(row)
  }
  if !found_header || rows.is_empty() {
    raise @numeric.InvalidInput("parse_csv_table: missing header or data rows")
  }
  { headers, data: @matrix.Matrix::from_rows(rows) }
}

///|
/// Formats a `@matrix.Matrix` as CSV/TSV text with optional header row.
pub fn format_csv_matrix(
  m : @matrix.Matrix,
  delimiter? : String = ",",
  headers? : Array[String],
) -> String raise @numeric.NumericError {
  let r = m.rows()
  let c = m.cols()
  let buf = StringBuilder()
  match headers {
    Some(h) => {
      if h.length() != c {
        raise @numeric.InvalidDimension("format_csv_matrix: header count mismatch")
      }
      for j = 0; j < c; j = j + 1 {
        if j > 0 { buf.write_string(delimiter) }
        buf.write_string(h[j])
      }
      buf.write_char('\n')
    }
    None => ()
  }
  for i = 0; i < r; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      if j > 0 { buf.write_string(delimiter) }
      buf.write_string(m.unsafe_get(i, j).to_string())
    }
    buf.write_char('\n')
  }
  buf.to_string()
}
