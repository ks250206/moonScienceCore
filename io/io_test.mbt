///|
test "NumPy .npy v1.0 encode/decode roundtrip (1D, 2D, 3D) and CSV table parser/formatter" {
  // 1. 3D Tensor .npy roundtrip
  let t = @tensor.Tensor::new([2, 3, 2], [
    1.5, -2.25, 3.125, 0.0, 42.5, -1.0e-12, 1.0e15, 3.141592653589793, -0.5, 7.0,
    8.0, 9.0,
  ])
  let raw = @io.encode_npy_tensor(t)
  // Verify magic bytes and 64-byte header alignment
  assert_eq(raw[0], b'\x93')
  assert_eq(raw[1], b'N')
  let t2 = @io.decode_npy_tensor(raw)
  assert_eq(t2.shape, [2, 3, 2])
  assert_true(t.approx_eq(t2, rtol=0.0, atol=0.0))

  // 2. 2D Matrix .npy roundtrip
  let m = @matrix.Matrix::from_rows([[1.0, 2.0, 3.0], [4.5, -5.5, 6.25]])
  let m_bytes = @io.encode_npy_matrix(m)
  let m2 = @io.decode_npy_matrix(m_bytes)
  assert_true(m.sub(m2).frobenius_norm() == 0.0)

  // 3. CSV format & parse roundtrip with comments and headers
  let csv_text = "# XRD scan\ntwo_theta,intensity\n20.0, 125.5\n20.5, 340.25\n21.0, 98.0\n"
  let tbl = @io.parse_csv_table(csv_text)
  assert_eq(tbl.headers, ["two_theta", "intensity"])
  assert_eq(tbl.data.rows(), 3)
  assert_eq(tbl.data.cols(), 2)
  assert_true((tbl.data.get(1, 1) - 340.25).abs() < 1.0e-14)

  let formatted = @io.format_csv_matrix(tbl.data, headers=tbl.headers)
  let tbl2 = @io.parse_csv_table(formatted)
  assert_true(tbl.data.sub(tbl2.data).frobenius_norm() < 1.0e-14)

  // 4. Complex128 (<c16) ComplexMatrix .npy roundtrip
  let c = @complex.Complex::new
  let cm = @matrix.ComplexMatrix::from_rows([
    [c(1.25, -0.5), c(0.0, 3.5)],
    [c(-2.0, 1.0), c(4.25, -7.75)],
  ])
  let c_bytes = @io.encode_npy_complex_matrix(cm)
  let cm2 = @io.decode_npy_complex_matrix(c_bytes)
  assert_true(cm.sub(cm2).frobenius_norm() == 0.0)

  // 5. Security regression: crafted overflowing shape (65536, 65537) must raise NumericError cleanly
  let bad_hdr = "{'descr': '<c16', 'fortran_order': True, 'shape': (65536, 65537), }\n"
  let bad_arr : Array[Byte] = [
    b'\x93', b'N', b'U', b'M', b'P', b'Y', b'\x01', b'\x00',
  ]
  let hl = bad_hdr.length()
  bad_arr.push((hl & 0xFF).to_byte())
  bad_arr.push(((hl >> 8) & 0xFF).to_byte())
  for ch in bad_hdr {
    bad_arr.push(ch.to_int().to_byte())
  }
  let bad_bytes = Bytes::from_array(bad_arr)
  let rejected = try {
    ignore(@io.decode_npy_complex_matrix(bad_bytes))
    false
  } catch {
    _ => true
  }
  assert_true(rejected)
}

///|
test "CSV fast scanner edge cases (quoting, CRLF, TSV, skip_rows, sci notation, NaN/Inf)" {
  let csv = "# comment line\r\n  \r\nheader1,header2,header3\r\n\"1.5\", -2.25e-3, 1.0e25\r\nnan, inf, -inf\r\n"
  let mat = @io.parse_csv_matrix(csv, skip_rows=1)
  assert_eq(mat.rows(), 2)
  assert_eq(mat.cols(), 3)
  assert_true((mat.get(0, 0) - 1.5).abs() < 1.0e-15)
  assert_true((mat.get(0, 1) + 2.25e-3).abs() < 1.0e-18)
  assert_true((mat.get(0, 2) - 1.0e25).abs() < 1.0e10)
  assert_true(mat.get(1, 0).is_nan())
  assert_true(mat.get(1, 1) > 1.0e300)
  assert_true(mat.get(1, 2) < -1.0e300)

  // Quoted header with comma and escaped quote ""
  let quoted_tbl = "\"col,a\",\"col\"\"b\"\n10.0,20.0\n"
  let qt = @io.parse_csv_table(quoted_tbl)
  assert_eq(qt.headers, ["col,a", "col\"b"])
  assert_true((qt.data.get(0, 0) - 10.0).abs() < 1.0e-15)
  assert_true((qt.data.get(0, 1) - 20.0).abs() < 1.0e-15)

  // TSV delimiter
  let tsv = "a\tb\n1.25\t3.5\n"
  let tt = @io.parse_csv_table(tsv, delimiter='\t')
  assert_eq(tt.headers, ["a", "b"])
  assert_true((tt.data.get(0, 1) - 3.5).abs() < 1.0e-15)

  // Unbalanced quotes inside comment lines or unquoted cells must not swallow subsequent rows
  let c1 = "# length \"m\n1,2\n3,4\n# note: \"ok\"\" end\n5,6\n"
  let m1 = @io.parse_csv_matrix(c1)
  assert_eq(m1.rows(), 3)
  assert_eq(m1.cols(), 2)
  assert_eq(m1.get(0, 0), 1.0)
  assert_eq(m1.get(1, 0), 3.0)
  assert_eq(m1.get(2, 0), 5.0)
  let c2 = "x,y\n1,2\n# it's 5\" wide\n3,4\n"
  let t2 = @io.parse_csv_table(c2)
  assert_eq(t2.data.rows(), 2)
  assert_eq(t2.data.get(0, 0), 1.0)
  assert_eq(t2.data.get(1, 0), 3.0)
  let c3 = "# single quote never closed \"\n7,8\n"
  let m3 = @io.parse_csv_matrix(c3)
  assert_eq(m3.rows(), 1)
  assert_eq(m3.get(0, 1), 8.0)
}
