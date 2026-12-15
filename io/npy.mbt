///|
/// Pure MoonBit NumPy `.npy` (v1.0 / v2.0) binary format encoder and decoder.
/// 100% byte-compatible with `numpy.save` / `numpy.load` across all targets (Wasm, JS, Native)
/// with zero C/Python FFI dependencies!
/// Supports encoding `<f8` (IEEE-754 little-endian float64) and decoding `<f8`, `>f8`, `<f4`, `>f4`
/// in both C-order and Fortran-order.

///|
fn write_u64_le(buf : FixedArray[Byte], off : Int32, v : UInt64) -> Unit {
  buf.unsafe_set(off, v.to_byte())
  buf.unsafe_set(off + 1, (v >> 8).to_byte())
  buf.unsafe_set(off + 2, (v >> 16).to_byte())
  buf.unsafe_set(off + 3, (v >> 24).to_byte())
  buf.unsafe_set(off + 4, (v >> 32).to_byte())
  buf.unsafe_set(off + 5, (v >> 40).to_byte())
  buf.unsafe_set(off + 6, (v >> 48).to_byte())
  buf.unsafe_set(off + 7, (v >> 56).to_byte())
}

///|
fn read_u64_le(data : Bytes, off : Int32) -> UInt64 {
  data.unsafe_get(off).to_uint64() |
  (data.unsafe_get(off + 1).to_uint64() << 8) |
  (data.unsafe_get(off + 2).to_uint64() << 16) |
  (data.unsafe_get(off + 3).to_uint64() << 24) |
  (data.unsafe_get(off + 4).to_uint64() << 32) |
  (data.unsafe_get(off + 5).to_uint64() << 40) |
  (data.unsafe_get(off + 6).to_uint64() << 48) |
  (data.unsafe_get(off + 7).to_uint64() << 56)
}

///|
fn read_u64_be(data : Bytes, off : Int32) -> UInt64 {
  (data.unsafe_get(off).to_uint64() << 56) |
  (data.unsafe_get(off + 1).to_uint64() << 48) |
  (data.unsafe_get(off + 2).to_uint64() << 40) |
  (data.unsafe_get(off + 3).to_uint64() << 32) |
  (data.unsafe_get(off + 4).to_uint64() << 24) |
  (data.unsafe_get(off + 5).to_uint64() << 16) |
  (data.unsafe_get(off + 6).to_uint64() << 8) |
  data.unsafe_get(off + 7).to_uint64()
}

///|
fn read_u32_le(data : Bytes, off : Int32) -> UInt32 {
  data.unsafe_get(off).to_uint() |
  (data.unsafe_get(off + 1).to_uint() << 8) |
  (data.unsafe_get(off + 2).to_uint() << 16) |
  (data.unsafe_get(off + 3).to_uint() << 24)
}

///|
fn read_u32_be(data : Bytes, off : Int32) -> UInt32 {
  (data.unsafe_get(off).to_uint() << 24) |
  (data.unsafe_get(off + 1).to_uint() << 16) |
  (data.unsafe_get(off + 2).to_uint() << 8) |
  data.unsafe_get(off + 3).to_uint()
}

///|
fn format_shape_tuple(shape : Array[Int32]) -> String {
  let buf = StringBuilder()
  buf.write_char('(')
  let n = shape.length()
  for i = 0; i < n; i = i + 1 {
    buf.write_string(shape[i].to_string())
    if n == 1 {
      buf.write_char(',')
    } else if i + 1 < n {
      buf.write_string(", ")
    }
  }
  buf.write_char(')')
  buf.to_string()
}

///|
fn write_npy_header(
  buf : FixedArray[Byte],
  header_base : String,
  use_v2 : Bool,
  header_len : Int32,
  pad_spaces : Int32,
) -> Int32 {
  buf.unsafe_set(0, b'\x93')
  buf.unsafe_set(1, b'N')
  buf.unsafe_set(2, b'U')
  buf.unsafe_set(3, b'M')
  buf.unsafe_set(4, b'P')
  buf.unsafe_set(5, b'Y')
  let mut pos = 6
  if use_v2 {
    buf.unsafe_set(6, b'\x02')
    buf.unsafe_set(7, b'\x00')
    let hl = header_len.reinterpret_as_uint()
    buf.unsafe_set(8, (hl & 0xFFU).to_byte())
    buf.unsafe_set(9, ((hl >> 8) & 0xFFU).to_byte())
    buf.unsafe_set(10, ((hl >> 16) & 0xFFU).to_byte())
    buf.unsafe_set(11, ((hl >> 24) & 0xFFU).to_byte())
    pos = 12
  } else {
    buf.unsafe_set(6, b'\x01')
    buf.unsafe_set(7, b'\x00')
    buf.unsafe_set(8, (header_len & 0xFF).to_byte())
    buf.unsafe_set(9, ((header_len >> 8) & 0xFF).to_byte())
    pos = 10
  }
  let hb_len = header_base.length()
  for i = 0; i < hb_len; i = i + 1 {
    buf.unsafe_set(pos, header_base.code_unit_at(i).to_int().to_byte())
    pos += 1
  }
  for _p = 0; _p < pad_spaces; _p = _p + 1 {
    buf.unsafe_set(pos, b' ')
    pos += 1
  }
  buf.unsafe_set(pos, b'\n')
  pos + 1
}

///|
fn encode_npy_f64_raw(shape : Array[Int32], src : FixedArray[Double]) -> Bytes {
  let shape_str = format_shape_tuple(shape)
  let header_base = "{'descr': '<f8', 'fortran_order': False, 'shape': \{shape_str}, }"
  let base_bytes = header_base.length() + 1
  let use_v2 = base_bytes > 65000
  let preamble_len = if use_v2 { 12 } else { 10 }
  let total_header = (preamble_len + base_bytes + 63) / 64 * 64
  let header_len = total_header - preamble_len
  let pad_spaces = header_len - base_bytes
  let n = src.length()
  let buf = FixedArray::make(total_header + n * 8, b'\x00')
  let mut off = write_npy_header(
    buf, header_base, use_v2, header_len, pad_spaces,
  )
  for i = 0; i < n; i = i + 1 {
    write_u64_le(buf, off, src.unsafe_get(i).reinterpret_as_uint64())
    off += 8
  }
  buf.unsafe_reinterpret_as_bytes()
}

///|
/// Encodes a `@tensor.Tensor` into NumPy `.npy` v1.0 (or v2.0 for huge headers) binary bytes
/// with dtype `<f8` (little-endian IEEE-754 float64) and C-contiguous layout.
pub fn encode_npy_tensor(t : @tensor.Tensor) -> Bytes {
  encode_npy_f64_raw(t.shape, t.data)
}

///|
/// Encodes a 2D `@matrix.Matrix` directly into NumPy `.npy` binary bytes (`dtype='<f8'`).
pub fn encode_npy_matrix(m : @matrix.Matrix) -> Bytes {
  encode_npy_f64_raw([m.rows(), m.cols()], m.raw_data())
}

///|
fn find_substring(haystack : String, needle : String) -> Int32? {
  let hl = haystack.length()
  let nl = needle.length()
  if nl == 0 || nl > hl {
    return None
  }
  let n0 = needle.code_unit_at(0)
  for i = 0; i <= hl - nl; i = i + 1 {
    if haystack.code_unit_at(i) == n0 {
      let mut ok = true
      for j = 1; j < nl; j = j + 1 {
        if haystack.code_unit_at(i + j) != needle.code_unit_at(j) {
          ok = false
          break
        }
      }
      if ok {
        return Some(i)
      }
    }
  }
  None
}

///|
fn parse_npy_header(
  header : String,
) -> (String, Bool, Array[Int32]) raise @numeric.NumericError {
  let hlen = header.length()
  let descr_pos = match find_substring(header, "'descr'") {
    Some(p) => p
    None =>
      match find_substring(header, "\"descr\"") {
        Some(p) => p
        None =>
          raise @numeric.InvalidInput("decode_npy: missing 'descr' in header")
      }
  }
  let mut i = descr_pos + 7
  while i < hlen && header.code_unit_at(i) != 39 && header.code_unit_at(i) != 34 {
    i += 1
  }
  if i >= hlen {
    raise @numeric.InvalidInput("decode_npy: malformed 'descr'")
  }
  let quote = header.code_unit_at(i)
  i += 1
  let d_start = i
  while i < hlen && header.code_unit_at(i) != quote {
    i += 1
  }
  let descr = header.unsafe_substring(start=d_start, end=i)

  let fortran_order = match find_substring(header, "True") {
    Some(_) => true
    None => false
  }

  let shape_pos = match find_substring(header, "'shape'") {
    Some(p) => p
    None =>
      match find_substring(header, "\"shape\"") {
        Some(p) => p
        None =>
          raise @numeric.InvalidInput("decode_npy: missing 'shape' in header")
      }
  }
  let mut j = shape_pos
  while j < hlen && header.code_unit_at(j) != 40 { // '('
    j += 1
  }
  if j >= hlen {
    raise @numeric.InvalidInput("decode_npy: malformed 'shape'")
  }
  j += 1
  let shape : Array[Int32] = []
  let mut num = 0
  let mut has_num = false
  while j < hlen && header.code_unit_at(j) != 41 { // ')'
    let cu = header.code_unit_at(j).to_int()
    if cu >= 48 && cu <= 57 {
      if num > 214748364 {
        raise @numeric.InvalidInput("decode_npy: invalid shape integer")
      }
      num = num * 10 + (cu - 48)
      has_num = true
    } else if cu == 44 { // ','
      if has_num {
        shape.push(num)
        num = 0
        has_num = false
      }
    }
    j += 1
  }
  if has_num {
    shape.push(num)
  }
  if shape.is_empty() {
    shape.push(1)
  }
  (descr, fortran_order, shape)
}

///|
/// Decodes NumPy `.npy` (v1.0 / v2.0 / v3.0) binary bytes into a `@tensor.Tensor`.
/// Supports `<f8`, `=f8`, `f8`, `>f8` (float64) and `<f4`, `=f4`, `f4`, `>f4` (float32),
/// handling both C-order and Fortran-order arrays.
pub fn decode_npy_tensor(
  data : Bytes,
) -> @tensor.Tensor raise @numeric.NumericError {
  if data.length() < 10 {
    raise @numeric.InvalidInput("decode_npy: input too short")
  }
  if data[0] != b'\x93' ||
    data[1] != b'N' ||
    data[2] != b'U' ||
    data[3] != b'M' ||
    data[4] != b'P' ||
    data[5] != b'Y' {
    raise @numeric.InvalidInput("decode_npy: invalid magic header")
  }
  let major = data[6].to_int()
  let (header_len, data_offset) = if major == 1 {
    let hl = data[8].to_int() | (data[9].to_int() << 8)
    (hl, 10 + hl)
  } else if major == 2 || major == 3 {
    if data.length() < 12 {
      raise @numeric.InvalidInput("decode_npy: truncated v2 header")
    }
    let hl_u = read_u32_le(data, 8)
    if hl_u > 16777216U {
      raise @numeric.InvalidInput(
        "decode_npy: header length exceeds 16 MiB limit",
      )
    }
    let hl = hl_u.reinterpret_as_int()
    (hl, 12 + hl)
  } else {
    raise @numeric.InvalidInput(
      "decode_npy: unsupported .npy format version \{major}",
    )
  }
  if header_len < 0 || data_offset < 0 || data_offset > data.length() {
    raise @numeric.InvalidInput("decode_npy: header extends past EOF")
  }
  let hdr_start = data_offset - header_len
  let h_buf = StringBuilder()
  for i = hdr_start; i < data_offset; i = i + 1 {
    h_buf.write_char(data.unsafe_get(i).to_int().unsafe_to_char())
  }
  let (descr, fortran_order, shape) = parse_npy_header(h_buf.to_string())
  let mut total64 : Int64 = 1L
  for d in shape {
    if d < 0 {
      raise @numeric.InvalidDimension("decode_npy: negative dimension in shape")
    }
    total64 = total64 * d.to_int64()
    if total64 > 268435456L {
      raise @numeric.InvalidDimension(
        "decode_npy: array element count exceeds safe limit",
      )
    }
  }
  let total = total64.to_int()
  let (elem_size, kind) = if descr == "<f8" || descr == "=f8" || descr == "f8" {
    (8, 0) // le f64
  } else if descr == ">f8" {
    (8, 1) // be f64
  } else if descr == "<f4" || descr == "=f4" || descr == "f4" {
    (4, 2) // le f32
  } else if descr == ">f4" {
    (4, 3) // be f32
  } else if descr == "<i4" || descr == "=i4" || descr == "i4" {
    (4, 4) // le i32
  } else if descr == ">i4" {
    (4, 5) // be i32
  } else if descr == "<i8" || descr == "=i8" || descr == "i8" {
    (8, 6) // le i64
  } else if descr == ">i8" {
    (8, 7) // be i64
  } else if descr == "<u4" || descr == "=u4" || descr == "u4" {
    (4, 8) // le u32
  } else if descr == "<u8" || descr == "=u8" || descr == "u8" {
    (8, 9) // le u64
  } else if descr == "|u1" || descr == "<u1" || descr == "u1" {
    (1, 10) // u8
  } else {
    raise @numeric.InvalidInput(
      "decode_npy: unsupported dtype '\{descr}' (supported: f8, f4, i4, i8, u4, u8, u1)",
    )
  }
  let needed64 = data_offset.to_int64() + total64 * elem_size.to_int64()
  if needed64 > data.length().to_int64() {
    raise @numeric.InvalidInput("decode_npy: truncated payload")
  }
  let raw = Array::make(total, 0.0)
  // Hoist dtype dispatch outside the element decode loop
  match kind {
    0 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(idx, read_u64_le(data, off).reinterpret_as_double())
        off += 8
      }
    }
    1 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(idx, read_u64_be(data, off).reinterpret_as_double())
        off += 8
      }
    }
    2 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          Float::reinterpret_from_uint(read_u32_le(data, off)).to_double(),
        )
        off += 4
      }
    }
    3 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          Float::reinterpret_from_uint(read_u32_be(data, off)).to_double(),
        )
        off += 4
      }
    }
    4 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          read_u32_le(data, off).reinterpret_as_int().to_double(),
        )
        off += 4
      }
    }
    5 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          read_u32_be(data, off).reinterpret_as_int().to_double(),
        )
        off += 4
      }
    }
    6 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          read_u64_le(data, off).reinterpret_as_int64().to_double(),
        )
        off += 8
      }
    }
    7 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(
          idx,
          read_u64_be(data, off).reinterpret_as_int64().to_double(),
        )
        off += 8
      }
    }
    8 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(idx, read_u32_le(data, off).to_double())
        off += 4
      }
    }
    9 => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(idx, read_u64_le(data, off).to_double())
        off += 8
      }
    }
    _ => {
      let mut off = data_offset
      for idx = 0; idx < total; idx = idx + 1 {
        raw.unsafe_set(idx, data.unsafe_get(off).to_int().to_double())
        off += 1
      }
    }
  }
  if !fortran_order || shape.length() <= 1 {
    return @tensor.Tensor::new(shape, raw)
  }
  // Convert Fortran (column-major) order to C (row-major) order
  let ndim = shape.length()
  let c_strides = FixedArray::make(ndim, 1)
  for d = ndim - 2; d >= 0; d = d - 1 {
    c_strides.unsafe_set(d, c_strides.unsafe_get(d + 1) * shape[d + 1])
  }
  let c_data = Array::make(total, 0.0)
  let coords = FixedArray::make(ndim, 0)
  for f_idx = 0; f_idx < total; f_idx = f_idx + 1 {
    let mut c_idx = 0
    for d = 0; d < ndim; d = d + 1 {
      c_idx += coords.unsafe_get(d) * c_strides.unsafe_get(d)
    }
    c_data.unsafe_set(c_idx, raw.unsafe_get(f_idx))
    for d = 0; d < ndim; d = d + 1 {
      let nxt = coords.unsafe_get(d) + 1
      if nxt < shape[d] {
        coords.unsafe_set(d, nxt)
        break
      }
      coords.unsafe_set(d, 0)
    }
  }
  @tensor.Tensor::new(shape, c_data)
}

///|
/// Decodes a 2D NumPy `.npy` file directly into a `@matrix.Matrix`.
pub fn decode_npy_matrix(
  data : Bytes,
) -> @matrix.Matrix raise @numeric.NumericError {
  let t = decode_npy_tensor(data)
  t.to_matrix()
}

///|
/// Encodes a `@matrix.ComplexMatrix` into NumPy `.npy` v1.0/v2.0 binary bytes with dtype `<c16`
/// (interleaved IEEE-754 little-endian `[re, im]` float64 pairs, byte-compatible with `numpy.load`).
pub fn encode_npy_complex_matrix(m : @matrix.ComplexMatrix) -> Bytes {
  let r = m.rows()
  let c = m.cols()
  let shape_str = format_shape_tuple([r, c])
  let header_base = "{'descr': '<c16', 'fortran_order': False, 'shape': \{shape_str}, }"
  let base_bytes = header_base.length() + 1
  let use_v2 = base_bytes > 65000
  let preamble_len = if use_v2 { 12 } else { 10 }
  let total_header = (preamble_len + base_bytes + 63) / 64 * 64
  let header_len = total_header - preamble_len
  let pad_spaces = header_len - base_bytes
  let n = r * c
  let buf = FixedArray::make(total_header + n * 16, b'\x00')
  let mut off = write_npy_header(
    buf, header_base, use_v2, header_len, pad_spaces,
  )
  let re_arr = m.re
  let im_arr = m.im
  for i = 0; i < n; i = i + 1 {
    write_u64_le(buf, off, re_arr.unsafe_get(i).reinterpret_as_uint64())
    write_u64_le(buf, off + 8, im_arr.unsafe_get(i).reinterpret_as_uint64())
    off += 16
  }
  buf.unsafe_reinterpret_as_bytes()
}

///|
/// Decodes a 2D complex NumPy `.npy` file (`<c16`, `>c16`, `<c8`, `>c8`, or real promoted)
/// into a `@matrix.ComplexMatrix`.
pub fn decode_npy_complex_matrix(
  data : Bytes,
) -> @matrix.ComplexMatrix raise @numeric.NumericError {
  if data.length() < 10 {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: input too short")
  }
  if data[0] != b'\x93' ||
    data[1] != b'N' ||
    data[2] != b'U' ||
    data[3] != b'M' ||
    data[4] != b'P' ||
    data[5] != b'Y' {
    raise @numeric.InvalidInput(
      "decode_npy_complex_matrix: invalid magic header",
    )
  }
  let major = data[6].to_int()
  let (header_len, data_offset) = if major == 1 {
    let hl = data[8].to_int() | (data[9].to_int() << 8)
    (hl, 10 + hl)
  } else if major == 2 || major == 3 {
    if data.length() < 12 {
      raise @numeric.InvalidInput(
        "decode_npy_complex_matrix: truncated v2 header",
      )
    }
    let hl_u = read_u32_le(data, 8)
    if hl_u > 16777216U {
      raise @numeric.InvalidInput(
        "decode_npy_complex_matrix: header exceeds 16 MiB limit",
      )
    }
    let hl = hl_u.reinterpret_as_int()
    (hl, 12 + hl)
  } else {
    raise @numeric.InvalidInput(
      "decode_npy_complex_matrix: unsupported version \{major}",
    )
  }
  if header_len < 0 || data_offset < 0 || data_offset > data.length() {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: truncated header")
  }
  let hdr_start = data_offset - header_len
  let h_buf = StringBuilder()
  for i = hdr_start; i < data_offset; i = i + 1 {
    h_buf.write_char(data.unsafe_get(i).to_int().unsafe_to_char())
  }
  let (descr, fortran_order, shape) = parse_npy_header(h_buf.to_string())
  if descr != "<c16" &&
    descr != "=c16" &&
    descr != "c16" &&
    descr != ">c16" &&
    descr != "<c8" &&
    descr != "=c8" &&
    descr != "c8" &&
    descr != ">c8" {
    return @matrix.ComplexMatrix::from_real(decode_npy_matrix(data))
  }
  if shape.length() != 2 {
    raise @numeric.InvalidDimension(
      "decode_npy_complex_matrix: expected 2D array",
    )
  }
  let nr = shape[0]
  let nc = shape[1]
  if nr <= 0 || nc <= 0 {
    raise @numeric.InvalidDimension(
      "decode_npy_complex_matrix: non-positive matrix dimensions",
    )
  }
  let total64 = nr.to_int64() * nc.to_int64()
  if total64 > 268435456L {
    raise @numeric.InvalidDimension(
      "decode_npy_complex_matrix: element count exceeds safe limit",
    )
  }
  let total = total64.to_int()
  let is_c8 = descr == "<c8" ||
    descr == "=c8" ||
    descr == "c8" ||
    descr == ">c8"
  let is_be = descr == ">c16" || descr == ">c8"
  let elem_size = if is_c8 { 8 } else { 16 }
  let needed64 = data_offset.to_int64() + total64 * elem_size.to_int64()
  if needed64 > data.length().to_int64() {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: truncated payload")
  }
  let out = @matrix.ComplexMatrix::zeros(nr, nc)
  let out_re = out.re
  let out_im = out.im
  let ckind = (if is_c8 { 2 } else { 0 }) | (if is_be { 1 } else { 0 })
  if !fortran_order {
    match ckind {
      0 => {
        let mut off = data_offset
        for idx = 0; idx < total; idx = idx + 1 {
          out_re.unsafe_set(idx, read_u64_le(data, off).reinterpret_as_double())
          out_im.unsafe_set(
            idx,
            read_u64_le(data, off + 8).reinterpret_as_double(),
          )
          off += 16
        }
      }
      1 => {
        let mut off = data_offset
        for idx = 0; idx < total; idx = idx + 1 {
          out_re.unsafe_set(idx, read_u64_be(data, off).reinterpret_as_double())
          out_im.unsafe_set(
            idx,
            read_u64_be(data, off + 8).reinterpret_as_double(),
          )
          off += 16
        }
      }
      2 => {
        let mut off = data_offset
        for idx = 0; idx < total; idx = idx + 1 {
          out_re.unsafe_set(
            idx,
            Float::reinterpret_from_uint(read_u32_le(data, off)).to_double(),
          )
          out_im.unsafe_set(
            idx,
            Float::reinterpret_from_uint(read_u32_le(data, off + 4)).to_double(),
          )
          off += 8
        }
      }
      _ => {
        let mut off = data_offset
        for idx = 0; idx < total; idx = idx + 1 {
          out_re.unsafe_set(
            idx,
            Float::reinterpret_from_uint(read_u32_be(data, off)).to_double(),
          )
          out_im.unsafe_set(
            idx,
            Float::reinterpret_from_uint(read_u32_be(data, off + 4)).to_double(),
          )
          off += 8
        }
      }
    }
  } else {
    let mut off = data_offset
    for col = 0; col < nc; col = col + 1 {
      for row = 0; row < nr; row = row + 1 {
        let dst = row * nc + col
        match ckind {
          0 => {
            out_re.unsafe_set(
              dst,
              read_u64_le(data, off).reinterpret_as_double(),
            )
            out_im.unsafe_set(
              dst,
              read_u64_le(data, off + 8).reinterpret_as_double(),
            )
            off += 16
          }
          1 => {
            out_re.unsafe_set(
              dst,
              read_u64_be(data, off).reinterpret_as_double(),
            )
            out_im.unsafe_set(
              dst,
              read_u64_be(data, off + 8).reinterpret_as_double(),
            )
            off += 16
          }
          2 => {
            out_re.unsafe_set(
              dst,
              Float::reinterpret_from_uint(read_u32_le(data, off)).to_double(),
            )
            out_im.unsafe_set(
              dst,
              Float::reinterpret_from_uint(read_u32_le(data, off + 4)).to_double(),
            )
            off += 8
          }
          _ => {
            out_re.unsafe_set(
              dst,
              Float::reinterpret_from_uint(read_u32_be(data, off)).to_double(),
            )
            out_im.unsafe_set(
              dst,
              Float::reinterpret_from_uint(read_u32_be(data, off + 4)).to_double(),
            )
            off += 8
          }
        }
      }
    }
  }
  out
}
