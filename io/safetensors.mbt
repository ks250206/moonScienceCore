///|
/// Pure MoonBit HuggingFace SafeTensors (`.safetensors`) binary encoder and decoder.
/// Strictly follows the official SafeTensors specification:
/// - 8-byte little-endian `uint64` header length `N` (padded with spaces to 8-byte alignment)
/// - `N`-byte UTF-8 JSON header mapping tensor names to `{"dtype","shape","data_offsets"}`
///   plus optional `"__metadata__"` string map
/// - Raw contiguous little-endian tensor payloads covering `[0, total_bytes]` with no gaps/overlaps

///|
/// Supported SafeTensors element data types (covers all standard HuggingFace SafeTensors dtypes).
#derive(Eq, Debug)
pub(all) enum SafeTensorDtype {
  F64
  F32
  F16
  BF16
  I64
  I32
  I16
  I8
  U16
  U8
  BOOL
}

///|
pub impl Show for SafeTensorDtype with output(self, logger) {
  match self {
    F64 => logger.write_string("F64")
    F32 => logger.write_string("F32")
    F16 => logger.write_string("F16")
    BF16 => logger.write_string("BF16")
    I64 => logger.write_string("I64")
    I32 => logger.write_string("I32")
    I16 => logger.write_string("I16")
    I8 => logger.write_string("I8")
    U16 => logger.write_string("U16")
    U8 => logger.write_string("U8")
    BOOL => logger.write_string("BOOL")
  }
}

///|
fn dtype_name(d : SafeTensorDtype) -> String {
  match d {
    F64 => "F64"
    F32 => "F32"
    F16 => "F16"
    BF16 => "BF16"
    I64 => "I64"
    I32 => "I32"
    I16 => "I16"
    I8 => "I8"
    U16 => "U16"
    U8 => "U8"
    BOOL => "BOOL"
  }
}

///|
fn dtype_byte_size(d : SafeTensorDtype) -> Int {
  match d {
    F64 | I64 => 8
    F32 | I32 => 4
    F16 | BF16 | I16 | U16 => 2
    I8 | U8 | BOOL => 1
  }
}

///|
fn parse_dtype_name(s : String) -> SafeTensorDtype raise @numeric.NumericError {
  match s {
    "F64" => F64
    "F32" => F32
    "F16" => F16
    "BF16" => BF16
    "I64" => I64
    "I32" => I32
    "I16" => I16
    "I8" => I8
    "U16" => U16
    "U8" => U8
    "BOOL" => BOOL
    _ =>
      raise @numeric.InvalidInput(
        "decode_safetensors: unsupported dtype '\{s}'",
      )
  }
}

///|
/// A single named tensor stored in a SafeTensors file.
#derive(Debug)
pub(all) struct SafeTensorEntry {
  name : String
  dtype : SafeTensorDtype
  shape : Array[Int]
  data : Bytes
}

///|
/// A decoded SafeTensors file containing tensor entries and optional string metadata.
#derive(Debug)
pub struct SafeTensorsFile {
  tensors : Array[SafeTensorEntry]
  metadata : Array[(String, String)]
}

///|
fn write_u32_le_buf(buf : FixedArray[Byte], off : Int, v : UInt) -> Unit {
  buf.unsafe_set(off, v.to_byte())
  buf.unsafe_set(off + 1, (v >> 8).to_byte())
  buf.unsafe_set(off + 2, (v >> 16).to_byte())
  buf.unsafe_set(off + 3, (v >> 24).to_byte())
}

///|
fn checked_tensor_numel(
  shape : Array[Int],
  ctx : String,
) -> Int64 raise @numeric.NumericError {
  for d in shape {
    if d < 0 {
      raise @numeric.InvalidDimension("\{ctx}: negative shape dimension \{d}")
    }
  }
  for d in shape {
    if d == 0 {
      return 0L
    }
  }
  let mut total : Int64 = 1L
  for d in shape {
    let d64 = d.to_int64()
    if total > 268435456L / d64 {
      raise @numeric.InvalidDimension(
        "\{ctx}: tensor element count exceeds safe limit",
      )
    }
    total = total * d64
  }
  total
}

///|
/// Constructs a `F64` `SafeTensorEntry` from little-endian IEEE-754 `Double` values.
pub fn SafeTensorEntry::from_f64(
  name : String,
  shape : Array[Int],
  values : Array[Double],
) -> SafeTensorEntry raise @numeric.NumericError {
  let numel = checked_tensor_numel(shape, "SafeTensorEntry::from_f64")
  if values.length().to_int64() != numel {
    raise @numeric.InvalidDimension(
      "SafeTensorEntry::from_f64: values length \{values.length()} does not match shape product \{numel}",
    )
  }
  let n = values.length()
  let buf = FixedArray::make(n * 8, b'\x00')
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    write_u64_le(buf, off, values[i].reinterpret_as_uint64())
    off += 8
  }
  { name, dtype: F64, shape: shape.copy(), data: buf.unsafe_reinterpret_as_bytes() }
}

///|
/// Constructs a `F32` `SafeTensorEntry` from little-endian IEEE-754 `Float` values.
pub fn SafeTensorEntry::from_f32(
  name : String,
  shape : Array[Int],
  values : Array[Float],
) -> SafeTensorEntry raise @numeric.NumericError {
  let numel = checked_tensor_numel(shape, "SafeTensorEntry::from_f32")
  if values.length().to_int64() != numel {
    raise @numeric.InvalidDimension(
      "SafeTensorEntry::from_f32: values length \{values.length()} does not match shape product \{numel}",
    )
  }
  let n = values.length()
  let buf = FixedArray::make(n * 4, b'\x00')
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    write_u32_le_buf(buf, off, values[i].reinterpret_as_uint())
    off += 4
  }
  { name, dtype: F32, shape: shape.copy(), data: buf.unsafe_reinterpret_as_bytes() }
}

///|
/// Constructs an `I32` `SafeTensorEntry` from little-endian 32-bit signed integers.
pub fn SafeTensorEntry::from_i32(
  name : String,
  shape : Array[Int],
  values : Array[Int],
) -> SafeTensorEntry raise @numeric.NumericError {
  let numel = checked_tensor_numel(shape, "SafeTensorEntry::from_i32")
  if values.length().to_int64() != numel {
    raise @numeric.InvalidDimension(
      "SafeTensorEntry::from_i32: values length \{values.length()} does not match shape product \{numel}",
    )
  }
  let n = values.length()
  let buf = FixedArray::make(n * 4, b'\x00')
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    write_u32_le_buf(buf, off, values[i].reinterpret_as_uint())
    off += 4
  }
  { name, dtype: I32, shape: shape.copy(), data: buf.unsafe_reinterpret_as_bytes() }
}

///|
/// Constructs an `I64` `SafeTensorEntry` from little-endian 64-bit signed integers.
pub fn SafeTensorEntry::from_i64(
  name : String,
  shape : Array[Int],
  values : Array[Int64],
) -> SafeTensorEntry raise @numeric.NumericError {
  let numel = checked_tensor_numel(shape, "SafeTensorEntry::from_i64")
  if values.length().to_int64() != numel {
    raise @numeric.InvalidDimension(
      "SafeTensorEntry::from_i64: values length \{values.length()} does not match shape product \{numel}",
    )
  }
  let n = values.length()
  let buf = FixedArray::make(n * 8, b'\x00')
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    write_u64_le(buf, off, values[i].reinterpret_as_uint64())
    off += 8
  }
  { name, dtype: I64, shape: shape.copy(), data: buf.unsafe_reinterpret_as_bytes() }
}

///|
/// Constructs a `U8` `SafeTensorEntry` from raw unsigned bytes.
pub fn SafeTensorEntry::from_u8(
  name : String,
  shape : Array[Int],
  values : Array[Byte],
) -> SafeTensorEntry raise @numeric.NumericError {
  let numel = checked_tensor_numel(shape, "SafeTensorEntry::from_u8")
  if values.length().to_int64() != numel {
    raise @numeric.InvalidDimension(
      "SafeTensorEntry::from_u8: values length \{values.length()} does not match shape product \{numel}",
    )
  }
  { name, dtype: U8, shape: shape.copy(), data: Bytes::from_array(values) }
}

///|
/// Decodes an `F64` `SafeTensorEntry`'s raw bytes into `Array[Double]`.
pub fn SafeTensorEntry::to_f64(
  self : SafeTensorEntry,
) -> Array[Double] raise @numeric.NumericError {
  if self.dtype != F64 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_f64: expected dtype F64, got \{dtype_name(self.dtype)}",
    )
  }
  if self.data.length() % 8 != 0 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_f64: byte length \{self.data.length()} is not a multiple of 8",
    )
  }
  let n = self.data.length() / 8
  let out = Array::make(n, 0.0)
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, read_u64_le(self.data, off).reinterpret_as_double())
    off += 8
  }
  out
}

///|
/// Decodes an `F32` `SafeTensorEntry`'s raw bytes into `Array[Float]`.
pub fn SafeTensorEntry::to_f32(
  self : SafeTensorEntry,
) -> Array[Float] raise @numeric.NumericError {
  if self.dtype != F32 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_f32: expected dtype F32, got \{dtype_name(self.dtype)}",
    )
  }
  if self.data.length() % 4 != 0 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_f32: byte length \{self.data.length()} is not a multiple of 4",
    )
  }
  let n = self.data.length() / 4
  let out = Array::make(n, Float::from_int(0))
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, Float::reinterpret_from_uint(read_u32_le(self.data, off)))
    off += 4
  }
  out
}

///|
/// Decodes an `I32` `SafeTensorEntry`'s raw bytes into `Array[Int]`.
pub fn SafeTensorEntry::to_i32(
  self : SafeTensorEntry,
) -> Array[Int] raise @numeric.NumericError {
  if self.dtype != I32 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_i32: expected dtype I32, got \{dtype_name(self.dtype)}",
    )
  }
  if self.data.length() % 4 != 0 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_i32: byte length \{self.data.length()} is not a multiple of 4",
    )
  }
  let n = self.data.length() / 4
  let out = Array::make(n, 0)
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, read_u32_le(self.data, off).reinterpret_as_int())
    off += 4
  }
  out
}

///|
/// Decodes an `I64` `SafeTensorEntry`'s raw bytes into `Array[Int64]`.
pub fn SafeTensorEntry::to_i64(
  self : SafeTensorEntry,
) -> Array[Int64] raise @numeric.NumericError {
  if self.dtype != I64 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_i64: expected dtype I64, got \{dtype_name(self.dtype)}",
    )
  }
  if self.data.length() % 8 != 0 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_i64: byte length \{self.data.length()} is not a multiple of 8",
    )
  }
  let n = self.data.length() / 8
  let out = Array::make(n, 0L)
  let mut off = 0
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, read_u64_le(self.data, off).reinterpret_as_int64())
    off += 8
  }
  out
}

///|
/// Decodes a `U8` `SafeTensorEntry`'s raw bytes into `Array[Byte]`.
pub fn SafeTensorEntry::to_u8(
  self : SafeTensorEntry,
) -> Array[Byte] raise @numeric.NumericError {
  if self.dtype != U8 {
    raise @numeric.InvalidInput(
      "SafeTensorEntry::to_u8: expected dtype U8, got \{dtype_name(self.dtype)}",
    )
  }
  let n = self.data.length()
  Array::makei(n, fn(i) { self.data.unsafe_get(i) })
}

///|
fn io_string_to_utf8(s : String) -> Array[Byte] {
  let out : Array[Byte] = []
  for ch in s {
    let cp = ch.to_int()
    if cp <= 0x7F {
      out.push(cp.to_byte())
    } else if cp <= 0x7FF {
      out.push((0xC0 | (cp >> 6)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp <= 0xFFFF {
      out.push((0xE0 | (cp >> 12)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      out.push((0xF0 | (cp >> 18)).to_byte())
      out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  out
}

///|
fn io_utf8_to_string(
  data : Bytes,
  start : Int,
  end : Int,
  ctx : String,
) -> String raise @numeric.NumericError {
  let buf = StringBuilder()
  let mut i = start
  while i < end {
    let b0 = data.unsafe_get(i).to_int()
    if b0 < 0x80 {
      buf.write_char(b0.unsafe_to_char())
      i += 1
    } else if (b0 & 0xE0) == 0xC0 {
      if i + 1 >= end {
        raise @numeric.InvalidInput("\{ctx}: truncated 2-byte UTF-8 sequence")
      }
      let b1 = data.unsafe_get(i + 1).to_int()
      if (b1 & 0xC0) != 0x80 {
        raise @numeric.InvalidInput("\{ctx}: invalid UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
      if cp < 0x80 {
        raise @numeric.InvalidInput("\{ctx}: overlong UTF-8 sequence")
      }
      buf.write_char(cp.unsafe_to_char())
      i += 2
    } else if (b0 & 0xF0) == 0xE0 {
      if i + 2 >= end {
        raise @numeric.InvalidInput("\{ctx}: truncated 3-byte UTF-8 sequence")
      }
      let b1 = data.unsafe_get(i + 1).to_int()
      let b2 = data.unsafe_get(i + 2).to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
        raise @numeric.InvalidInput("\{ctx}: invalid UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
      if cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) {
        raise @numeric.InvalidInput("\{ctx}: invalid 3-byte UTF-8 code point")
      }
      buf.write_char(cp.unsafe_to_char())
      i += 3
    } else if (b0 & 0xF8) == 0xF0 {
      if i + 3 >= end {
        raise @numeric.InvalidInput("\{ctx}: truncated 4-byte UTF-8 sequence")
      }
      let b1 = data.unsafe_get(i + 1).to_int()
      let b2 = data.unsafe_get(i + 2).to_int()
      let b3 = data.unsafe_get(i + 3).to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
        raise @numeric.InvalidInput("\{ctx}: invalid UTF-8 continuation byte")
      }
      let cp = ((b0 & 0x07) << 18) |
        ((b1 & 0x3F) << 12) |
        ((b2 & 0x3F) << 6) |
        (b3 & 0x3F)
      if cp < 0x10000 || cp > 0x10FFFF {
        raise @numeric.InvalidInput("\{ctx}: invalid 4-byte UTF-8 code point")
      }
      buf.write_char(cp.unsafe_to_char())
      i += 4
    } else {
      raise @numeric.InvalidInput("\{ctx}: invalid UTF-8 lead byte")
    }
  }
  buf.to_string()
}

///|
fn write_hex_digit(buf : StringBuilder, d : Int) -> Unit {
  let code = if d < 10 { 48 + d } else { 87 + d } // '0'-'9', 'a'-'f'
  buf.write_char(code.unsafe_to_char())
}

///|
fn write_json_escaped_string(buf : StringBuilder, s : String) -> Unit {
  buf.write_char('"')
  for ch in s {
    let cp = ch.to_int()
    if cp == 34 {
      buf.write_string("\\\"")
    } else if cp == 92 {
      buf.write_string("\\\\")
    } else if cp == 8 {
      buf.write_string("\\b")
    } else if cp == 12 {
      buf.write_string("\\f")
    } else if cp == 10 {
      buf.write_string("\\n")
    } else if cp == 13 {
      buf.write_string("\\r")
    } else if cp == 9 {
      buf.write_string("\\t")
    } else if cp < 0x20 {
      buf.write_string("\\u00")
      write_hex_digit(buf, (cp >> 4) & 0xF)
      write_hex_digit(buf, cp & 0xF)
    } else {
      buf.write_char(ch)
    }
  }
  buf.write_char('"')
}

///|
/// Encodes tensors and optional string metadata into the official HuggingFace
/// SafeTensors binary format (`uint64` LE header length + 8-byte aligned UTF-8 JSON header
/// + contiguous raw little-endian tensor payloads).
pub fn encode_safetensors(
  tensors : Array[SafeTensorEntry],
  metadata? : Array[(String, String)] = [],
) -> Bytes raise @numeric.NumericError {
  let seen_names : Map[String, Bool] = Map([])
  let mut total_data64 : Int64 = 0L
  let starts : Array[Int64] = []
  let ends : Array[Int64] = []
  for t in tensors {
    if t.name == "__metadata__" {
      raise @numeric.InvalidInput(
        "encode_safetensors: tensor name '__metadata__' is reserved",
      )
    }
    if seen_names.contains(t.name) {
      raise @numeric.InvalidInput(
        "encode_safetensors: duplicate tensor name '\{t.name}'",
      )
    }
    seen_names.set(t.name, true)
    let numel = checked_tensor_numel(t.shape, "encode_safetensors")
    let expected_bytes = numel * dtype_byte_size(t.dtype).to_int64()
    if t.data.length().to_int64() != expected_bytes {
      raise @numeric.InvalidDimension(
        "encode_safetensors: tensor '\{t.name}' byte length \{t.data.length()} does not match shape*dtype (\{expected_bytes})",
      )
    }
    let st = total_data64
    let en = st + expected_bytes
    if en > 1073741824L {
      raise @numeric.InvalidDimension(
        "encode_safetensors: total tensor payload exceeds 1 GiB limit",
      )
    }
    starts.push(st)
    ends.push(en)
    total_data64 = en
  }
  let hdr = StringBuilder()
  hdr.write_char('{')
  let mut need_comma = false
  if metadata.length() > 0 {
    let seen_meta : Map[String, Bool] = Map([])
    hdr.write_string("\"__metadata__\":{")
    for i = 0; i < metadata.length(); i = i + 1 {
      let (mk, mv) = metadata[i]
      if seen_meta.contains(mk) {
        raise @numeric.InvalidInput(
          "encode_safetensors: duplicate metadata key '\{mk}'",
        )
      }
      seen_meta.set(mk, true)
      if i > 0 {
        hdr.write_char(',')
      }
      write_json_escaped_string(hdr, mk)
      hdr.write_char(':')
      write_json_escaped_string(hdr, mv)
    }
    hdr.write_char('}')
    need_comma = true
  }
  for i = 0; i < tensors.length(); i = i + 1 {
    let t = tensors[i]
    if need_comma {
      hdr.write_char(',')
    }
    need_comma = true
    write_json_escaped_string(hdr, t.name)
    hdr.write_string(":{\"dtype\":\"")
    hdr.write_string(dtype_name(t.dtype))
    hdr.write_string("\",\"shape\":[")
    for j = 0; j < t.shape.length(); j = j + 1 {
      if j > 0 {
        hdr.write_char(',')
      }
      hdr.write_string(t.shape[j].to_string())
    }
    hdr.write_string("],\"data_offsets\":[")
    hdr.write_string(starts[i].to_string())
    hdr.write_char(',')
    hdr.write_string(ends[i].to_string())
    hdr.write_string("]}")
  }
  hdr.write_char('}')
  let hdr_utf8 = io_string_to_utf8(hdr.to_string())
  // Pad header with trailing ASCII spaces (0x20) to 8-byte alignment per official SafeTensors convention
  let rem = hdr_utf8.length() % 8
  let pad = if rem == 0 { 0 } else { 8 - rem }
  let hdr_len = hdr_utf8.length() + pad
  let total_len = 8 + hdr_len + total_data64.to_int()
  let out = FixedArray::make(total_len, b'\x00')
  write_u64_le(out, 0, hdr_len.to_uint64())
  let mut off = 8
  for b in hdr_utf8 {
    out.unsafe_set(off, b)
    off += 1
  }
  for _p = 0; _p < pad; _p = _p + 1 {
    out.unsafe_set(off, b' ')
    off += 1
  }
  for t in tensors {
    let dlen = t.data.length()
    for i = 0; i < dlen; i = i + 1 {
      out.unsafe_set(off, t.data.unsafe_get(i))
      off += 1
    }
  }
  out.unsafe_reinterpret_as_bytes()
}

///|
priv struct StJsonParser {
  s : String
  len : Int
  mut pos : Int
}

///|
fn StJsonParser::skip_ws(self : StJsonParser) -> Unit {
  while self.pos < self.len {
    let cu = self.s.code_unit_at(self.pos).to_int()
    if cu == 32 || cu == 9 || cu == 10 || cu == 13 {
      self.pos += 1
    } else {
      break
    }
  }
}

///|
fn StJsonParser::expect_char(
  self : StJsonParser,
  expected : Int,
) -> Unit raise @numeric.NumericError {
  self.skip_ws()
  if self.pos >= self.len || self.s.code_unit_at(self.pos).to_int() != expected {
    raise @numeric.InvalidInput(
      "decode_safetensors: unexpected token in JSON header at position \{self.pos}",
    )
  }
  self.pos += 1
}

///|
fn StJsonParser::parse_hex4(
  self : StJsonParser,
) -> Int raise @numeric.NumericError {
  if self.pos + 4 > self.len {
    raise @numeric.InvalidInput(
      "decode_safetensors: truncated \\uXXXX escape in JSON header",
    )
  }
  let mut val = 0
  for _k = 0; _k < 4; _k = _k + 1 {
    let cu = self.s.code_unit_at(self.pos).to_int()
    self.pos += 1
    let d = if cu >= 48 && cu <= 57 {
      cu - 48
    } else if cu >= 65 && cu <= 70 {
      cu - 55
    } else if cu >= 97 && cu <= 102 {
      cu - 87
    } else {
      raise @numeric.InvalidInput(
        "decode_safetensors: invalid hex digit in \\uXXXX escape",
      )
    }
    val = (val << 4) | d
  }
  val
}

///|
fn StJsonParser::parse_string(
  self : StJsonParser,
) -> String raise @numeric.NumericError {
  self.expect_char(34) // '"'
  let buf = StringBuilder()
  while self.pos < self.len {
    let cu = self.s.code_unit_at(self.pos).to_int()
    self.pos += 1
    if cu == 34 {
      return buf.to_string()
    }
    if cu < 0x20 {
      raise @numeric.InvalidInput(
        "decode_safetensors: unescaped control character in JSON string",
      )
    }
    if cu == 92 { // '\\'
      if self.pos >= self.len {
        raise @numeric.InvalidInput(
          "decode_safetensors: truncated escape sequence in JSON string",
        )
      }
      let esc = self.s.code_unit_at(self.pos).to_int()
      self.pos += 1
      if esc == 34 {
        buf.write_char('"')
      } else if esc == 92 {
        buf.write_char('\\')
      } else if esc == 47 {
        buf.write_char('/')
      } else if esc == 98 {
        buf.write_char('\u{08}')
      } else if esc == 102 {
        buf.write_char('\u{0c}')
      } else if esc == 110 {
        buf.write_char('\n')
      } else if esc == 114 {
        buf.write_char('\r')
      } else if esc == 116 {
        buf.write_char('\t')
      } else if esc == 117 { // 'u'
        let u1 = self.parse_hex4()
        if u1 >= 0xD800 && u1 <= 0xDBFF {
          // High surrogate: must be followed by \uXXXX low surrogate
          if self.pos + 2 > self.len ||
            self.s.code_unit_at(self.pos).to_int() != 92 ||
            self.s.code_unit_at(self.pos + 1).to_int() != 117 {
            raise @numeric.InvalidInput(
              "decode_safetensors: unpaired high surrogate in JSON string",
            )
          }
          self.pos += 2
          let u2 = self.parse_hex4()
          if u2 < 0xDC00 || u2 > 0xDFFF {
            raise @numeric.InvalidInput(
              "decode_safetensors: invalid low surrogate in JSON string",
            )
          }
          let cp = 0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00)
          buf.write_char(cp.unsafe_to_char())
        } else if u1 >= 0xDC00 && u1 <= 0xDFFF {
          raise @numeric.InvalidInput(
            "decode_safetensors: unpaired low surrogate in JSON string",
          )
        } else {
          buf.write_char(u1.unsafe_to_char())
        }
      } else {
        raise @numeric.InvalidInput(
          "decode_safetensors: invalid JSON escape sequence",
        )
      }
    } else if cu >= 0xD800 && cu <= 0xDBFF {
      // UTF-16 surrogate pair in decoded UTF-8 string
      if self.pos >= self.len {
        raise @numeric.InvalidInput(
          "decode_safetensors: malformed surrogate pair in header string",
        )
      }
      let lo = self.s.code_unit_at(self.pos).to_int()
      self.pos += 1
      let cp = 0x10000 + ((cu - 0xD800) << 10) + (lo - 0xDC00)
      buf.write_char(cp.unsafe_to_char())
    } else {
      buf.write_char(cu.unsafe_to_char())
    }
  }
  raise @numeric.InvalidInput(
    "decode_safetensors: unterminated string in JSON header",
  )
}

///|
fn StJsonParser::parse_nonneg_int64(
  self : StJsonParser,
) -> Int64 raise @numeric.NumericError {
  self.skip_ws()
  if self.pos >= self.len {
    raise @numeric.InvalidInput(
      "decode_safetensors: expected integer in JSON header",
    )
  }
  let c0 = self.s.code_unit_at(self.pos).to_int()
  if c0 < 48 || c0 > 57 {
    raise @numeric.InvalidInput(
      "decode_safetensors: expected non-negative integer in JSON header",
    )
  }
  if c0 == 48 {
    self.pos += 1
    if self.pos < self.len {
      let c1 = self.s.code_unit_at(self.pos).to_int()
      if c1 >= 48 && c1 <= 57 {
        raise @numeric.InvalidInput(
          "decode_safetensors: leading zeros not allowed in JSON integer",
        )
      }
    }
    return 0L
  }
  let mut val : Int64 = 0L
  while self.pos < self.len {
    let cu = self.s.code_unit_at(self.pos).to_int()
    if cu < 48 || cu > 57 {
      break
    }
    let d = (cu - 48).to_int64()
    if val > (9223372036854775807L - d) / 10L {
      raise @numeric.InvalidInput(
        "decode_safetensors: integer overflow in JSON header",
      )
    }
    val = val * 10L + d
    self.pos += 1
  }
  val
}

///|
fn StJsonParser::parse_int_array(
  self : StJsonParser,
) -> Array[Int] raise @numeric.NumericError {
  self.expect_char(91) // '['
  self.skip_ws()
  let out : Array[Int] = []
  if self.pos < self.len && self.s.code_unit_at(self.pos).to_int() == 93 {
    self.pos += 1
    return out
  }
  while true {
    let v = self.parse_nonneg_int64()
    if v > 2147483647L {
      raise @numeric.InvalidDimension(
        "decode_safetensors: shape dimension exceeds Int32 range",
      )
    }
    out.push(v.to_int())
    self.skip_ws()
    if self.pos >= self.len {
      raise @numeric.InvalidInput(
        "decode_safetensors: unterminated shape array in JSON header",
      )
    }
    let sep = self.s.code_unit_at(self.pos).to_int()
    if sep == 44 { // ','
      self.pos += 1
    } else if sep == 93 { // ']'
      self.pos += 1
      return out
    } else {
      raise @numeric.InvalidInput(
        "decode_safetensors: expected ',' or ']' in shape array",
      )
    }
  }
  out
}

///|
fn StJsonParser::parse_offsets(
  self : StJsonParser,
) -> (Int64, Int64) raise @numeric.NumericError {
  self.expect_char(91) // '['
  let start = self.parse_nonneg_int64()
  self.expect_char(44) // ','
  let end = self.parse_nonneg_int64()
  self.expect_char(93) // ']'
  (start, end)
}

///|
fn StJsonParser::parse_metadata_object(
  self : StJsonParser,
) -> Array[(String, String)] raise @numeric.NumericError {
  self.expect_char(123) // '{'
  self.skip_ws()
  let out : Array[(String, String)] = []
  let seen : Map[String, Bool] = Map([])
  if self.pos < self.len && self.s.code_unit_at(self.pos).to_int() == 125 {
    self.pos += 1
    return out
  }
  while true {
    let k = self.parse_string()
    if seen.contains(k) {
      raise @numeric.InvalidInput(
        "decode_safetensors: duplicate metadata key '\{k}'",
      )
    }
    seen.set(k, true)
    self.expect_char(58) // ':'
    let v = self.parse_string()
    out.push((k, v))
    self.skip_ws()
    if self.pos >= self.len {
      raise @numeric.InvalidInput(
        "decode_safetensors: unterminated __metadata__ object",
      )
    }
    let sep = self.s.code_unit_at(self.pos).to_int()
    if sep == 44 {
      self.pos += 1
    } else if sep == 125 {
      self.pos += 1
      return out
    } else {
      raise @numeric.InvalidInput(
        "decode_safetensors: expected ',' or '}' in __metadata__",
      )
    }
  }
  out
}

///|
fn StJsonParser::parse_tensor_descriptor(
  self : StJsonParser,
) -> (SafeTensorDtype, Array[Int], Int64, Int64) raise @numeric.NumericError {
  self.expect_char(123) // '{'
  self.skip_ws()
  let mut dtype_opt : SafeTensorDtype? = None
  let mut shape_opt : Array[Int]? = None
  let mut off_opt : (Int64, Int64)? = None
  if self.pos < self.len && self.s.code_unit_at(self.pos).to_int() == 125 {
    raise @numeric.InvalidInput(
      "decode_safetensors: empty tensor descriptor object",
    )
  }
  while true {
    let field = self.parse_string()
    self.expect_char(58) // ':'
    if field == "dtype" {
      match dtype_opt {
        Some(_) =>
          raise @numeric.InvalidInput(
            "decode_safetensors: duplicate 'dtype' field",
          )
        None => dtype_opt = Some(parse_dtype_name(self.parse_string()))
      }
    } else if field == "shape" {
      match shape_opt {
        Some(_) =>
          raise @numeric.InvalidInput(
            "decode_safetensors: duplicate 'shape' field",
          )
        None => shape_opt = Some(self.parse_int_array())
      }
    } else if field == "data_offsets" {
      match off_opt {
        Some(_) =>
          raise @numeric.InvalidInput(
            "decode_safetensors: duplicate 'data_offsets' field",
          )
        None => off_opt = Some(self.parse_offsets())
      }
    } else {
      raise @numeric.InvalidInput(
        "decode_safetensors: unexpected field '\{field}' in tensor descriptor",
      )
    }
    self.skip_ws()
    if self.pos >= self.len {
      raise @numeric.InvalidInput(
        "decode_safetensors: unterminated tensor descriptor object",
      )
    }
    let sep = self.s.code_unit_at(self.pos).to_int()
    if sep == 44 {
      self.pos += 1
    } else if sep == 125 {
      self.pos += 1
      break
    } else {
      raise @numeric.InvalidInput(
        "decode_safetensors: expected ',' or '}' in tensor descriptor",
      )
    }
  }
  let dtype = match dtype_opt {
    Some(d) => d
    None =>
      raise @numeric.InvalidInput(
        "decode_safetensors: missing 'dtype' in tensor descriptor",
      )
  }
  let shape = match shape_opt {
    Some(sh) => sh
    None =>
      raise @numeric.InvalidInput(
        "decode_safetensors: missing 'shape' in tensor descriptor",
      )
  }
  let (start, end) = match off_opt {
    Some(o) => o
    None =>
      raise @numeric.InvalidInput(
        "decode_safetensors: missing 'data_offsets' in tensor descriptor",
      )
  }
  (dtype, shape, start, end)
}

///|
/// Decodes a HuggingFace SafeTensors binary buffer into a `SafeTensorsFile`.
/// Strictly validates header size bounds, UTF-8 / JSON syntax, tensor shape & dtype byte
/// lengths, and contiguous non-overlapping `data_offsets` covering the entire payload.
pub fn decode_safetensors(
  bytes : Bytes,
) -> SafeTensorsFile raise @numeric.NumericError {
  let total_len = bytes.length()
  if total_len < 8 {
    raise @numeric.InvalidInput("decode_safetensors: input shorter than 8 bytes")
  }
  let hdr_len_u64 = read_u64_le(bytes, 0)
  // Per official SafeTensors spec, headers > 100 MB are rejected
  if hdr_len_u64 == 0UL || hdr_len_u64 > 100000000UL {
    raise @numeric.InvalidInput(
      "decode_safetensors: invalid header length \{hdr_len_u64}",
    )
  }
  let hdr_len = hdr_len_u64.to_int()
  let data_base64 = 8L + hdr_len.to_int64()
  if data_base64 > total_len.to_int64() {
    raise @numeric.InvalidInput(
      "decode_safetensors: header extends past end of buffer",
    )
  }
  let data_base = data_base64.to_int()
  let data_len64 = (total_len - data_base).to_int64()
  let hdr_str = io_utf8_to_string(bytes, 8, data_base, "decode_safetensors")
  let p : StJsonParser = { s: hdr_str, len: hdr_str.length(), pos: 0 }
  p.expect_char(123) // '{'
  p.skip_ws()
  let mut metadata : Array[(String, String)] = []
  let mut has_meta = false
  let seen_names : Map[String, Bool] = Map([])
  let parsed_specs : Array[(String, SafeTensorDtype, Array[Int], Int64, Int64)] = []
  if p.pos < p.len && p.s.code_unit_at(p.pos).to_int() == 125 {
    p.pos += 1
  } else {
    while true {
      let key = p.parse_string()
      p.expect_char(58) // ':'
      if key == "__metadata__" {
        if has_meta {
          raise @numeric.InvalidInput(
            "decode_safetensors: duplicate '__metadata__' key",
          )
        }
        has_meta = true
        metadata = p.parse_metadata_object()
      } else {
        if seen_names.contains(key) {
          raise @numeric.InvalidInput(
            "decode_safetensors: duplicate tensor name '\{key}'",
          )
        }
        seen_names.set(key, true)
        let (dtype, shape, start, end) = p.parse_tensor_descriptor()
        parsed_specs.push((key, dtype, shape, start, end))
      }
      p.skip_ws()
      if p.pos >= p.len {
        raise @numeric.InvalidInput(
          "decode_safetensors: unterminated top-level JSON object",
        )
      }
      let sep = p.s.code_unit_at(p.pos).to_int()
      if sep == 44 {
        p.pos += 1
      } else if sep == 125 {
        p.pos += 1
        break
      } else {
        raise @numeric.InvalidInput(
          "decode_safetensors: expected ',' or '}' in top-level JSON object",
        )
      }
    }
  }
  p.skip_ws()
  if p.pos != p.len {
    raise @numeric.InvalidInput(
      "decode_safetensors: trailing non-whitespace bytes after JSON header",
    )
  }
  // Validate each tensor's offset bounds and dtype*shape byte length, and collect intervals
  let intervals : Array[(Int64, Int64)] = []
  for spec in parsed_specs {
    let (name, dtype, shape, start, end) = spec
    if start < 0L || end < start || end > data_len64 {
      raise @numeric.BoundsError(
        "decode_safetensors: out-of-bounds data_offsets [\{start}, \{end}] for tensor '\{name}'",
      )
    }
    let numel = checked_tensor_numel(shape, "decode_safetensors")
    let expected_bytes = numel * dtype_byte_size(dtype).to_int64()
    if end - start != expected_bytes {
      raise @numeric.InvalidDimension(
        "decode_safetensors: tensor '\{name}' offset span \{end - start} does not match shape*dtype (\{expected_bytes})",
      )
    }
    intervals.push((start, end))
  }
  // Sort intervals by (start, end) and enforce contiguous, non-overlapping coverage of [0, data_len64]
  intervals.sort_by(fn(a, b) {
    if a.0 < b.0 {
      -1
    } else if a.0 > b.0 {
      1
    } else if a.1 < b.1 {
      -1
    } else if a.1 > b.1 {
      1
    } else {
      0
    }
  })
  let mut cursor : Int64 = 0L
  for iv in intervals {
    let (s, e) = iv
    if s < cursor {
      raise @numeric.InvalidInput(
        "decode_safetensors: overlapping tensor data_offsets detected",
      )
    }
    if s > cursor {
      raise @numeric.InvalidInput(
        "decode_safetensors: gap in tensor data_offsets between \{cursor} and \{s}",
      )
    }
    cursor = e
  }
  if cursor != data_len64 {
    raise @numeric.InvalidInput(
      "decode_safetensors: tensor data_offsets end at \{cursor}, expected payload length \{data_len64}",
    )
  }
  // Slice out each tensor's payload bytes preserving header order
  let tensors : Array[SafeTensorEntry] = []
  for spec in parsed_specs {
    let (name, dtype, shape, start, end) = spec
    let seg_len = (end - start).to_int()
    let seg_buf = FixedArray::make(seg_len, b'\x00')
    let src_off = data_base + start.to_int()
    for i = 0; i < seg_len; i = i + 1 {
      seg_buf.unsafe_set(i, bytes.unsafe_get(src_off + i))
    }
    tensors.push({
      name,
      dtype,
      shape,
      data: seg_buf.unsafe_reinterpret_as_bytes(),
    })
  }
  { tensors, metadata }
}
