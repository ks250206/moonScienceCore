///|
/// Pure MoonBit NumPy `.npy` (v1.0 / v2.0) binary format encoder and decoder.
/// 100% byte-compatible with `numpy.save` / `numpy.load` across all targets (Wasm, JS, Native)
/// with zero C/Python FFI dependencies!
/// Supports encoding `<f8` (IEEE-754 little-endian float64) and decoding `<f8`, `>f8`, `<f4`, `>f4`
/// in both C-order and Fortran-order.

///|
fn push_u64_le(buf : Array[Byte], v : UInt64) -> Unit {
  buf.push((v & 0xFFUL).to_byte())
  buf.push(((v >> 8) & 0xFFUL).to_byte())
  buf.push(((v >> 16) & 0xFFUL).to_byte())
  buf.push(((v >> 24) & 0xFFUL).to_byte())
  buf.push(((v >> 32) & 0xFFUL).to_byte())
  buf.push(((v >> 40) & 0xFFUL).to_byte())
  buf.push(((v >> 48) & 0xFFUL).to_byte())
  buf.push(((v >> 56) & 0xFFUL).to_byte())
}

///|
fn read_u64_le(data : Bytes, off : Int) -> UInt64 {
  data[off].to_uint64() |
  (data[off + 1].to_uint64() << 8) |
  (data[off + 2].to_uint64() << 16) |
  (data[off + 3].to_uint64() << 24) |
  (data[off + 4].to_uint64() << 32) |
  (data[off + 5].to_uint64() << 40) |
  (data[off + 6].to_uint64() << 48) |
  (data[off + 7].to_uint64() << 56)
}

///|
fn read_u64_be(data : Bytes, off : Int) -> UInt64 {
  (data[off].to_uint64() << 56) |
  (data[off + 1].to_uint64() << 48) |
  (data[off + 2].to_uint64() << 40) |
  (data[off + 3].to_uint64() << 32) |
  (data[off + 4].to_uint64() << 24) |
  (data[off + 5].to_uint64() << 16) |
  (data[off + 6].to_uint64() << 8) |
  data[off + 7].to_uint64()
}

///|
fn read_u32_le(data : Bytes, off : Int) -> UInt {
  data[off].to_uint() |
  (data[off + 1].to_uint() << 8) |
  (data[off + 2].to_uint() << 16) |
  (data[off + 3].to_uint() << 24)
}

///|
fn read_u32_be(data : Bytes, off : Int) -> UInt {
  (data[off].to_uint() << 24) |
  (data[off + 1].to_uint() << 16) |
  (data[off + 2].to_uint() << 8) |
  data[off + 3].to_uint()
}

///|
fn format_shape_tuple(shape : Array[Int]) -> String {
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
/// Encodes a `@tensor.Tensor` into NumPy `.npy` v1.0 (or v2.0 for huge headers) binary bytes
/// with dtype `<f8` (little-endian IEEE-754 float64) and C-contiguous layout.
pub fn encode_npy_tensor(t : @tensor.Tensor) -> Bytes {
  let shape_str = format_shape_tuple(t.shape)
  let header_base = "{'descr': '<f8', 'fortran_order': False, 'shape': \{shape_str}, }"
  // Determine v1.0 (10-byte preamble) vs v2.0 (12-byte preamble), padded to 64-byte boundary
  let base_bytes = header_base.length() + 1 // +1 for trailing '\n'
  let use_v2 = base_bytes > 65000
  let preamble_len = if use_v2 { 12 } else { 10 }
  let total_header = ((preamble_len + base_bytes + 63) / 64) * 64
  let header_len = total_header - preamble_len
  let pad_spaces = header_len - base_bytes

  let out : Array[Byte] = []
  // Magic: \x93NUMPY
  out.push(b'\x93')
  out.push(b'N')
  out.push(b'U')
  out.push(b'M')
  out.push(b'P')
  out.push(b'Y')
  if use_v2 {
    out.push(b'\x02')
    out.push(b'\x00')
    let hl = header_len.reinterpret_as_uint()
    out.push((hl & 0xFFU).to_byte())
    out.push(((hl >> 8) & 0xFFU).to_byte())
    out.push(((hl >> 16) & 0xFFU).to_byte())
    out.push(((hl >> 24) & 0xFFU).to_byte())
  } else {
    out.push(b'\x01')
    out.push(b'\x00')
    out.push((header_len & 0xFF).to_byte())
    out.push(((header_len >> 8) & 0xFF).to_byte())
  }
  for c in header_base {
    out.push(c.to_int().to_byte())
  }
  for _p = 0; _p < pad_spaces; _p = _p + 1 {
    out.push(b' ')
  }
  out.push(b'\n')
  // Payload: raw little-endian float64
  let n = t.data.length()
  for i = 0; i < n; i = i + 1 {
    push_u64_le(out, t.data.unsafe_get(i).reinterpret_as_uint64())
  }
  Bytes::from_array(out)
}

///|
/// Encodes a 2D `@matrix.Matrix` directly into NumPy `.npy` binary bytes (`dtype='<f8'`).
pub fn encode_npy_matrix(m : @matrix.Matrix) -> Bytes {
  encode_npy_tensor(@tensor.Tensor::from_matrix(m))
}

///|
fn find_substring(haystack : String, needle : String) -> Int? {
  let h_chars = haystack.to_array()
  let n_chars = needle.to_array()
  let hl = h_chars.length()
  let nl = n_chars.length()
  if nl == 0 || nl > hl {
    return None
  }
  for i = 0; i <= hl - nl; i = i + 1 {
    let mut ok = true
    for j = 0; j < nl; j = j + 1 {
      if h_chars[i + j] != n_chars[j] {
        ok = false
        break
      }
    }
    if ok {
      return Some(i)
    }
  }
  None
}

///|
fn parse_npy_header(
  header : String,
) -> (String, Bool, Array[Int]) raise @numeric.NumericError {
  // Extract descr string
  let h_chars = header.to_array()
  let descr_pos = match find_substring(header, "'descr'") {
    Some(p) => p
    None =>
      match find_substring(header, "\"descr\"") {
        Some(p) => p
        None => raise @numeric.InvalidInput("decode_npy: missing 'descr' in header")
      }
  }
  let mut i = descr_pos + 7
  while i < h_chars.length() && h_chars[i] != '\'' && h_chars[i] != '"' {
    i += 1
  }
  if i >= h_chars.length() {
    raise @numeric.InvalidInput("decode_npy: malformed 'descr'")
  }
  let quote = h_chars[i]
  i += 1
  let d_buf = StringBuilder()
  while i < h_chars.length() && h_chars[i] != quote {
    d_buf.write_char(h_chars[i])
    i += 1
  }
  let descr = d_buf.to_string()

  // Extract fortran_order
  let fortran_order = match find_substring(header, "True") {
    Some(_) => true
    None => false
  }

  // Extract shape tuple (...)
  let shape_pos = match find_substring(header, "'shape'") {
    Some(p) => p
    None =>
      match find_substring(header, "\"shape\"") {
        Some(p) => p
        None => raise @numeric.InvalidInput("decode_npy: missing 'shape' in header")
      }
  }
  let mut j = shape_pos
  while j < h_chars.length() && h_chars[j] != '(' {
    j += 1
  }
  if j >= h_chars.length() {
    raise @numeric.InvalidInput("decode_npy: malformed 'shape'")
  }
  j += 1
  let shape : Array[Int] = []
  let num_buf = StringBuilder()
  while j < h_chars.length() && h_chars[j] != ')' {
    let ch = h_chars[j]
    if ch >= '0' && ch <= '9' {
      num_buf.write_char(ch)
    } else if ch == ',' {
      let s = num_buf.to_string()
      if !s.is_empty() {
        let v = @string.parse_int(s) catch {
          _ => raise @numeric.InvalidInput("decode_npy: invalid shape integer")
        }
        shape.push(v)
        num_buf.reset()
      }
    }
    j += 1
  }
  let tail = num_buf.to_string()
  if !tail.is_empty() {
    let v = @string.parse_int(tail) catch {
      _ => raise @numeric.InvalidInput("decode_npy: invalid shape integer")
    }
    shape.push(v)
  }
  if shape.is_empty() {
    // 0-D scalar array -> represent as 1-element 1D tensor [1]
    shape.push(1)
  }
  (descr, fortran_order, shape)
}

///|
/// Decodes NumPy `.npy` (v1.0 / v2.0 / v3.0) binary bytes into a `@tensor.Tensor`.
/// Supports `<f8`, `=f8`, `f8`, `>f8` (float64) and `<f4`, `=f4`, `f4`, `>f4` (float32),
/// handling both C-order and Fortran-order arrays.
pub fn decode_npy_tensor(data : Bytes) -> @tensor.Tensor raise @numeric.NumericError {
  if data.length() < 10 {
    raise @numeric.InvalidInput("decode_npy: input too short")
  }
  if data[0] != b'\x93' || data[1] != b'N' || data[2] != b'U' ||
    data[3] != b'M' || data[4] != b'P' || data[5] != b'Y' {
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
      raise @numeric.InvalidInput("decode_npy: header length exceeds 16 MiB limit")
    }
    let hl = hl_u.reinterpret_as_int()
    (hl, 12 + hl)
  } else {
    raise @numeric.InvalidInput("decode_npy: unsupported .npy format version \{major}")
  }
  if header_len < 0 || data_offset < 0 || data_offset > data.length() {
    raise @numeric.InvalidInput("decode_npy: header extends past EOF")
  }
  let hdr_start = data_offset - header_len
  let h_buf = StringBuilder()
  for i = hdr_start; i < data_offset; i = i + 1 {
    h_buf.write_char(data[i].to_int().unsafe_to_char())
  }
  let (descr, fortran_order, shape) = parse_npy_header(h_buf.to_string())
  let mut total64 : Int64 = 1L
  for d in shape {
    if d < 0 {
      raise @numeric.InvalidDimension("decode_npy: negative dimension in shape")
    }
    total64 = total64 * d.to_int64()
    if total64 > 268435456L {
      raise @numeric.InvalidDimension("decode_npy: array element count exceeds safe limit")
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
  for idx = 0; idx < total; idx = idx + 1 {
    let off = data_offset + idx * elem_size
    raw[idx] = match kind {
      0 => read_u64_le(data, off).reinterpret_as_double()
      1 => read_u64_be(data, off).reinterpret_as_double()
      2 => Float::reinterpret_from_uint(read_u32_le(data, off)).to_double()
      3 => Float::reinterpret_from_uint(read_u32_be(data, off)).to_double()
      4 => read_u32_le(data, off).reinterpret_as_int().to_double()
      5 => read_u32_be(data, off).reinterpret_as_int().to_double()
      6 => read_u64_le(data, off).reinterpret_as_int64().to_double()
      7 => read_u64_be(data, off).reinterpret_as_int64().to_double()
      8 => read_u32_le(data, off).to_double()
      9 => read_u64_le(data, off).to_double()
      _ => data[off].to_int().to_double()
    }
  }
  if !fortran_order || shape.length() <= 1 {
    return @tensor.Tensor::new(shape, raw)
  }
  // Convert Fortran (column-major) order to C (row-major) order
  let ndim = shape.length()
  let c_strides = Array::make(ndim, 1)
  for d = ndim - 2; d >= 0; d = d - 1 {
    c_strides[d] = c_strides[d + 1] * shape[d + 1]
  }
  let c_data = Array::make(total, 0.0)
  let coords = Array::make(ndim, 0)
  for f_idx = 0; f_idx < total; f_idx = f_idx + 1 {
    let mut c_idx = 0
    for d = 0; d < ndim; d = d + 1 {
      c_idx += coords[d] * c_strides[d]
    }
    c_data[c_idx] = raw[f_idx]
    // Increment Fortran coordinates (dimension 0 fastest)
    for d = 0; d < ndim; d = d + 1 {
      coords[d] = coords[d] + 1
      if coords[d] < shape[d] {
        break
      }
      coords[d] = 0
    }
  }
  @tensor.Tensor::new(shape, c_data)
}

///|
/// Decodes a 2D NumPy `.npy` file directly into a `@matrix.Matrix`.
pub fn decode_npy_matrix(data : Bytes) -> @matrix.Matrix raise @numeric.NumericError {
  let t = decode_npy_tensor(data)
  t.to_matrix()
}

///|
/// Encodes a `@matrix.ComplexMatrix` into NumPy `.npy` v1.0/v2.0 binary bytes with dtype `<c16`
/// (interleaved IEEE-754 little-endian `[re, im]` float64 pairs, byte-compatible with `numpy.load`).
pub fn encode_npy_complex_matrix(m : @matrix.ComplexMatrix) -> Bytes {
  let shape_str = format_shape_tuple([m.rows(), m.cols()])
  let header_base = "{'descr': '<c16', 'fortran_order': False, 'shape': \{shape_str}, }"
  let base_bytes = header_base.length() + 1
  let use_v2 = base_bytes > 65000
  let preamble_len = if use_v2 { 12 } else { 10 }
  let total_header = ((preamble_len + base_bytes + 63) / 64) * 64
  let header_len = total_header - preamble_len
  let pad_spaces = header_len - base_bytes

  let out : Array[Byte] = []
  out.push(b'\x93')
  out.push(b'N')
  out.push(b'U')
  out.push(b'M')
  out.push(b'P')
  out.push(b'Y')
  if use_v2 {
    out.push(b'\x02')
    out.push(b'\x00')
    let hl = header_len.reinterpret_as_uint()
    out.push((hl & 0xFFU).to_byte())
    out.push(((hl >> 8) & 0xFFU).to_byte())
    out.push(((hl >> 16) & 0xFFU).to_byte())
    out.push(((hl >> 24) & 0xFFU).to_byte())
  } else {
    out.push(b'\x01')
    out.push(b'\x00')
    out.push((header_len & 0xFF).to_byte())
    out.push(((header_len >> 8) & 0xFF).to_byte())
  }
  for c in header_base {
    out.push(c.to_int().to_byte())
  }
  for _p = 0; _p < pad_spaces; _p = _p + 1 {
    out.push(b' ')
  }
  out.push(b'\n')
  let r = m.rows()
  let c = m.cols()
  for i = 0; i < r; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      push_u64_le(out, m.unsafe_get_re(i, j).reinterpret_as_uint64())
      push_u64_le(out, m.unsafe_get_im(i, j).reinterpret_as_uint64())
    }
  }
  Bytes::from_array(out)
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
  if data[0] != b'\x93' || data[1] != b'N' || data[2] != b'U' ||
    data[3] != b'M' || data[4] != b'P' || data[5] != b'Y' {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: invalid magic header")
  }
  let major = data[6].to_int()
  let (header_len, data_offset) = if major == 1 {
    let hl = data[8].to_int() | (data[9].to_int() << 8)
    (hl, 10 + hl)
  } else if major == 2 || major == 3 {
    if data.length() < 12 {
      raise @numeric.InvalidInput("decode_npy_complex_matrix: truncated v2 header")
    }
    let hl_u = read_u32_le(data, 8)
    if hl_u > 16777216U {
      raise @numeric.InvalidInput("decode_npy_complex_matrix: header exceeds 16 MiB limit")
    }
    let hl = hl_u.reinterpret_as_int()
    (hl, 12 + hl)
  } else {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: unsupported version \{major}")
  }
  if header_len < 0 || data_offset < 0 || data_offset > data.length() {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: truncated header")
  }
  let hdr_start = data_offset - header_len
  let h_buf = StringBuilder()
  for i = hdr_start; i < data_offset; i = i + 1 {
    h_buf.write_char(data[i].to_int().unsafe_to_char())
  }
  let (descr, fortran_order, shape) = parse_npy_header(h_buf.to_string())
  if descr != "<c16" && descr != "=c16" && descr != "c16" && descr != ">c16" &&
    descr != "<c8" && descr != "=c8" && descr != "c8" && descr != ">c8" {
    // Fallback: decode as real matrix and promote to ComplexMatrix
    return @matrix.ComplexMatrix::from_real(decode_npy_matrix(data))
  }
  if shape.length() != 2 {
    raise @numeric.InvalidDimension("decode_npy_complex_matrix: expected 2D array")
  }
  let nr = shape[0]
  let nc = shape[1]
  if nr <= 0 || nc <= 0 {
    raise @numeric.InvalidDimension("decode_npy_complex_matrix: non-positive matrix dimensions")
  }
  let total64 = nr.to_int64() * nc.to_int64()
  if total64 > 268435456L {
    raise @numeric.InvalidDimension("decode_npy_complex_matrix: element count exceeds safe limit")
  }
  let total = total64.to_int()
  let is_c8 = descr == "<c8" || descr == "=c8" || descr == "c8" || descr == ">c8"
  let is_be = descr == ">c16" || descr == ">c8"
  let elem_size = if is_c8 { 8 } else { 16 }
  let needed64 = data_offset.to_int64() + total64 * elem_size.to_int64()
  if needed64 > data.length().to_int64() {
    raise @numeric.InvalidInput("decode_npy_complex_matrix: truncated payload")
  }
  let out = @matrix.ComplexMatrix::zeros(nr, nc)
  for idx = 0; idx < total; idx = idx + 1 {
    let off = data_offset + idx * elem_size
    let (re, im) = if is_c8 {
      let r_bits = if is_be { read_u32_be(data, off) } else { read_u32_le(data, off) }
      let i_bits = if is_be { read_u32_be(data, off + 4) } else { read_u32_le(data, off + 4) }
      (Float::reinterpret_from_uint(r_bits).to_double(), Float::reinterpret_from_uint(i_bits).to_double())
    } else {
      let r_bits = if is_be { read_u64_be(data, off) } else { read_u64_le(data, off) }
      let i_bits = if is_be { read_u64_be(data, off + 8) } else { read_u64_le(data, off + 8) }
      (r_bits.reinterpret_as_double(), i_bits.reinterpret_as_double())
    }
    let (row, col) = if fortran_order { (idx % nr, idx / nr) } else { (idx / nc, idx % nc) }
    out.set(row, col, @complex.Complex::new(re, im))
  }
  out
}
