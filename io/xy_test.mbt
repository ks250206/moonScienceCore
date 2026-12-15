///|
fn is_invalid_input(err : @numeric.NumericError) -> Bool {
  match err {
    @numeric.InvalidInput(_) => true
    _ => false
  }
}

///|
test "parse_xy_columns: CSV, TSV, semicolon, and multi-space delimiters" {
  // 1. Comma-separated (CSV) with spaces around fields and trailing comma
  let csv = "x, y\n1.0, 2.5\n 2.0 ,  4.5 \n3.0, 6.5,\n"
  let (x1, y1) = @io.parse_xy_columns(csv)
  assert_eq(x1, [1.0, 2.0, 3.0])
  assert_eq(y1, [2.5, 4.5, 6.5])

  // 2. Tab-separated (TSV)
  let tsv = "two_theta\tintensity\n20.0\t125.5\n20.5\t340.25\n21.0\t98.0\n"
  let (x2, y2) = @io.parse_xy_columns(tsv)
  assert_eq(x2, [20.0, 20.5, 21.0])
  assert_eq(y2, [125.5, 340.25, 98.0])

  // 3. Semicolon-separated
  let semi = "time;voltage\n0.0;1.25\n0.5;2.5\n1.0;-0.75\n"
  let (x3, y3) = @io.parse_xy_columns(semi)
  assert_eq(x3, [0.0, 0.5, 1.0])
  assert_eq(y3, [1.25, 2.5, -0.75])

  // 4. Multi-space and mixed space/tab whitespace delimiters
  let ws = "  wavenumber    absorbance  \n  400.0    0.125\n  800.0\t  \t0.375  \n  1200.0   0.625\n"
  let (x4, y4) = @io.parse_xy_columns(ws)
  assert_eq(x4, [400.0, 800.0, 1200.0])
  assert_eq(y4, [0.125, 0.375, 0.625])
}

///|
test "parse_xy_columns: comments (#, !, ;, //), headers, CRLF/CR, scientific notation, BOM" {
  let crlf = "\u{FEFF}# hash comment\r\n  ! bang comment\r\n; semicolon comment\r\n// slash comment\r\n\r\n   \r\nFrequency (Hz), Amplitude (V)\r\n1.5e-4, -2.3E+5\r\n+.5, -.25e2\r\n1.2345678901234567e-30, 9.876543210987654e+30\r\n"
  let (xs, ys) = @io.parse_xy_columns(crlf)
  assert_eq(xs.length(), 3)
  assert_eq(ys.length(), 3)
  assert_true((xs[0] - 1.5e-4).abs() < 1.0e-19)
  assert_true((ys[0] - -2.3e5).abs() < 1.0e-9)
  assert_true((xs[1] - 0.5).abs() < 1.0e-15)
  assert_true((ys[1] - -25.0).abs() < 1.0e-14)
  assert_true((xs[2] - 1.2345678901234567e-30).abs() < 1.0e-44)
  assert_true((ys[2] - 9.876543210987654e+30).abs() < 1.0e17)

  // Classic CR-only (\r) line endings and quoted numeric fields
  let cr_only = "# header\r\"10.0\", \"20.5\"\r\"30.0\", \"40.5\""
  let (x_cr, y_cr) = @io.parse_xy_columns(cr_only)
  assert_eq(x_cr, [10.0, 30.0])
  assert_eq(y_cr, [20.5, 40.5])
}

///|
test "parse_xy_columns: non-default x_col/y_col and preserves unsorted/descending order" {
  // 3-column instrument file selecting columns 0 and 2 (ignoring middle column)
  let inst = "# Instrument export\n# col0=wavenumber, col1=label, col2=transmittance\n4000.0, sample_a, 0.92\n3500.0, sample_b, 0.85\n1000.0, sample_c, 0.41\n2500.0, sample_d, 0.77\n"
  let (x, y) = @io.parse_xy_columns(inst, x_col=0, y_col=2)
  // Order must be preserved verbatim (descending / unsorted, NEVER sorted)
  assert_eq(x, [4000.0, 3500.0, 1000.0, 2500.0])
  assert_eq(y, [0.92, 0.85, 0.41, 0.77])

  // Reversed column selection (x_col > y_col) and CSV with empty middle cell
  let csv_gap = "10.0,,100.0\n5.0,,50.0\n20.0,,200.0\n"
  let (xr, yr) = @io.parse_xy_columns(csv_gap, x_col=2, y_col=0)
  assert_eq(xr, [100.0, 50.0, 200.0])
  assert_eq(yr, [10.0, 5.0, 20.0])

  // Mixed rows with NaN/Inf are skipped cleanly while finite rows are preserved in order
  let with_nan = "3.0, 30.0\nNaN, 10.0\n1.0, Inf\n2.0, -Inf\n1.0, 10.0\n"
  let (xf, yf) = @io.parse_xy_columns(with_nan)
  assert_eq(xf, [3.0, 1.0])
  assert_eq(yf, [30.0, 10.0])
}

///|
test "parse_xy_columns: rejects empty, header-only, NaN/Inf, and negative indices with InvalidInput" {
  let bad_inputs : Array[String] = [
    "", "   \n\t\r\n  ", "# only comments\n! another\n; semi\n// slash\n", "x, y\nfoo, bar\n",
    "NaN, 1.0\n2.0, nan\n", "Inf, 1.0\n2.0, -inf\n+INF, 3.0\n", "1e500, 1.0\n1.0, -1e500\n",
  ]
  for text in bad_inputs {
    let ok = try {
      ignore(@io.parse_xy_columns(text))
      false
    } catch {
      err => is_invalid_input(err)
    }
    assert_true(ok)
  }

  // Negative x_col
  let neg_x = try {
    ignore(@io.parse_xy_columns("1.0, 2.0\n", x_col=-1, y_col=1))
    false
  } catch {
    err => is_invalid_input(err)
  }
  assert_true(neg_x)

  // Negative y_col
  let neg_y = try {
    ignore(@io.parse_xy_columns("1.0, 2.0\n", x_col=0, y_col=-2))
    false
  } catch {
    err => is_invalid_input(err)
  }
  assert_true(neg_y)

  // Column index out of range for all rows
  let oob_col = try {
    ignore(@io.parse_xy_columns("1.0, 2.0\n3.0, 4.0\n", x_col=0, y_col=5))
    false
  } catch {
    err => is_invalid_input(err)
  }
  assert_true(oob_col)
}

///|
test "parse_numeric_columns: multi-column column-major parsing across delimiters and order preservation" {
  // 3-column whitespace-delimited with comments, headers, blank lines, and descending order
  let text = "# Raman multi-channel\r\n! laser = 532 nm\r\n; metadata\r\n// end header\r\nshift  ch1  ch2\r\n\r\n1500.0   10.5   1.5e-2\r\n1200.0   20.25  -2.3E+1\r\n1350.0   15.0   0.0\r\n"
  let cols = @io.parse_numeric_columns(text)
  assert_eq(cols.length(), 3)
  assert_eq(cols[0], [1500.0, 1200.0, 1350.0])
  assert_eq(cols[1], [10.5, 20.25, 15.0])
  assert_true((cols[2][0] - 1.5e-2).abs() < 1.0e-16)
  assert_true((cols[2][1] - -23.0).abs() < 1.0e-14)
  assert_eq(cols[2][2], 0.0)

  // Semicolon-separated with min_cols=3 skipping 1-col and 2-col metadata lines
  let semi = "2026\n1.0; 2.0\n10.0; 20.0; 30.0\n40.0; 50.0; 60.0\n"
  let scols = @io.parse_numeric_columns(semi, min_cols=3)
  assert_eq(scols.length(), 3)
  assert_eq(scols[0], [10.0, 40.0])
  assert_eq(scols[1], [20.0, 50.0])
  assert_eq(scols[2], [30.0, 60.0])

  // Single-column data with min_cols=1
  let one_col = "# 1D trace\n3.5\n1.25\n2.75\n"
  let c1 = @io.parse_numeric_columns(one_col, min_cols=1)
  assert_eq(c1.length(), 1)
  assert_eq(c1[0], [3.5, 1.25, 2.75])
}

///|
test "parse_numeric_columns: modal column count skips numeric-only metadata rows" {
  // Leading 2-column numeric metadata line ("2 3") followed by three 3-column data rows
  let with_meta = "2 3\n1 2 3\n4 5 6\n7 8 9"
  let cols = @io.parse_numeric_columns(with_meta)
  assert_eq(cols.length(), 3)
  assert_eq(cols[0], [1.0, 4.0, 7.0])
  assert_eq(cols[1], [2.0, 5.0, 8.0])
  assert_eq(cols[2], [3.0, 6.0, 9.0])

  // Tie-breaking: equal frequency chooses larger column count
  let tied = "2 3\n1 2 3\n"
  let tcols = @io.parse_numeric_columns(tied)
  assert_eq(tcols.length(), 3)
  assert_eq(tcols[0], [1.0])
  assert_eq(tcols[1], [2.0])
  assert_eq(tcols[2], [3.0])

  // Trailing numeric metadata line is also ignored
  let trailing = "1 2 3\n4 5 6\n99 100\n"
  let fcols = @io.parse_numeric_columns(trailing)
  assert_eq(fcols.length(), 3)
  assert_eq(fcols[0], [1.0, 4.0])
  assert_eq(fcols[1], [2.0, 5.0])
  assert_eq(fcols[2], [3.0, 6.0])
}

///|
test "parse_numeric_columns: rejects invalid min_cols, empty, header-only, and NaN/Inf" {
  // min_cols < 1
  for bad_min in [0, -1, -5] {
    let rejected = try {
      ignore(@io.parse_numeric_columns("1.0, 2.0\n", min_cols=bad_min))
      false
    } catch {
      err => is_invalid_input(err)
    }
    assert_true(rejected)
  }

  // Empty, header-only, NaN/Inf, insufficient columns
  let bad_inputs : Array[String] = [
    "", "# comment only\n// another\n", "a, b, c\nx, y, z\n", "1.0, NaN\nInf, 2.0\n1.0, 2.0, -Inf\n",
    "1.0\n2.0\n3.0\n",
  ]
  for text in bad_inputs {
    let rejected = try {
      ignore(@io.parse_numeric_columns(text))
      false
    } catch {
      err => is_invalid_input(err)
    }
    assert_true(rejected)
  }
}
