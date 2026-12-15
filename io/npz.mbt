///|
/// Pure MoonBit NumPy `.npz` archive encoder and decoder (ZIP Store method 0 + IEEE 802.3 CRC-32).
/// 100% byte-compatible with Python `numpy.savez` / `numpy.load` across all targets
/// (wasm-gc, wasm, js, native) with zero external dependencies.

///|
fn build_crc32_table() -> FixedArray[UInt] {
  let tbl = FixedArray::make(256, 0U)
  for i = 0; i < 256; i = i + 1 {
    let mut c = i.reinterpret_as_uint()
    for _bit = 0; _bit < 8; _bit = _bit + 1 {
      if (c & 1U) != 0U {
        c = (c >> 1) ^ 0xEDB88320U
      } else {
        c = c >> 1
      }
    }
    tbl.unsafe_set(i, c)
  }
  tbl
}

///|
let crc32_table : FixedArray[UInt] = build_crc32_table()

///|
/// Computes the standard IEEE 802.3 CRC-32 checksum (polynomial `0xEDB88320`).
pub fn crc32(data : Bytes) -> UInt {
  let mut crc = 0xFFFFFFFFU
  let n = data.length()
  for i = 0; i < n; i = i + 1 {
    let idx = ((crc ^ data.unsafe_get(i).to_uint()) & 0xFFU).reinterpret_as_int()
    crc = (crc >> 8) ^ crc32_table.unsafe_get(idx)
  }
  crc ^ 0xFFFFFFFFU
}

///|
fn write_u16_le_buf(buf : FixedArray[Byte], off : Int, v : Int) -> Unit {
  buf.unsafe_set(off, (v & 0xFF).to_byte())
  buf.unsafe_set(off + 1, ((v >> 8) & 0xFF).to_byte())
}

///|
fn read_u16_le(data : Bytes, off : Int) -> Int {
  data.unsafe_get(off).to_int() | (data.unsafe_get(off + 1).to_int() << 8)
}

///|
fn has_npy_suffix(name : String) -> Bool {
  let n = name.length()
  n >= 4 &&
  name.code_unit_at(n - 4).to_int() == 46 && // '.'
  name.code_unit_at(n - 3).to_int() == 110 && // 'n'
  name.code_unit_at(n - 2).to_int() == 112 && // 'p'
  name.code_unit_at(n - 1).to_int() == 121 // 'y'
}

///|
fn strip_npy_suffix(name : String) -> String {
  if has_npy_suffix(name) {
    name.unsafe_substring(start=0, end=name.length() - 4)
  } else {
    name
  }
}

///|
fn bytes_has_non_ascii(arr : Array[Byte]) -> Bool {
  for b in arr {
    if b.to_int() >= 0x80 {
      return true
    }
  }
  false
}

///|
/// Encodes an array of `(name, @tensor.Tensor)` pairs into an uncompressed NumPy `.npz`
/// ZIP archive (method 0 / STORE, IEEE 802.3 CRC-32), readable natively by `numpy.load()`.
/// Each entry name automatically gets a `.npy` extension if not already present.
pub fn encode_npz(
  entries : Array[(String, @tensor.Tensor)],
) -> Bytes raise @numeric.NumericError {
  let n = entries.length()
  if n > 65535 {
    raise @numeric.InvalidInput(
      "encode_npz: archive entry count \{n} exceeds standard ZIP limit 65535",
    )
  }
  let seen : Map[String, Bool] = Map([])
  let names_utf8 : Array[Array[Byte]] = []
  let payloads : Array[Bytes] = []
  let crcs : Array[UInt] = []
  let flags : Array[Int] = []
  let local_offsets : Array[Int] = []
  let mut cursor64 : Int64 = 0L
  let mut cd_size64 : Int64 = 0L
  for i = 0; i < n; i = i + 1 {
    let (raw_name, tensor) = entries[i]
    if raw_name.length() == 0 {
      raise @numeric.InvalidInput("encode_npz: entry name must be non-empty")
    }
    let full_name = if has_npy_suffix(raw_name) {
      raw_name
    } else {
      raw_name + ".npy"
    }
    if seen.contains(full_name) {
      raise @numeric.InvalidInput(
        "encode_npz: duplicate entry name '\{full_name}'",
      )
    }
    seen.set(full_name, true)
    let name_bytes = io_string_to_utf8(full_name)
    if name_bytes.length() > 65535 {
      raise @numeric.InvalidInput(
        "encode_npz: entry filename exceeds 65535 bytes",
      )
    }
    let payload = encode_npy_tensor(tensor)
    let c = crc32(payload)
    let flg = if bytes_has_non_ascii(name_bytes) { 0x0800 } else { 0x0000 }
    local_offsets.push(cursor64.to_int())
    names_utf8.push(name_bytes)
    payloads.push(payload)
    crcs.push(c)
    flags.push(flg)
    cursor64 += 30L + name_bytes.length().to_int64() + payload.length().to_int64()
    cd_size64 += 46L + name_bytes.length().to_int64()
    if cursor64 + cd_size64 + 22L > 1073741824L {
      raise @numeric.InvalidDimension(
        "encode_npz: archive size exceeds 1 GiB limit",
      )
    }
  }
  let cd_offset = cursor64.to_int()
  let cd_size = cd_size64.to_int()
  let total_size = cd_offset + cd_size + 22
  let buf = FixedArray::make(total_size, b'\x00')
  let mut off = 0
  // 1. Write Local File Headers + stored .npy payloads
  for i = 0; i < n; i = i + 1 {
    let name_bytes = names_utf8[i]
    let payload = payloads[i]
    let plen = payload.length()
    let plen_u = plen.reinterpret_as_uint()
    let nlen = name_bytes.length()
    // Local file header signature 0x04034b50
    write_u32_le_buf(buf, off, 0x04034b50U)
    // Version needed to extract (2.0 = 20)
    write_u16_le_buf(buf, off + 4, 20)
    // General purpose bit flag
    write_u16_le_buf(buf, off + 6, flags[i])
    // Compression method (0 = STORE)
    write_u16_le_buf(buf, off + 8, 0)
    // Last mod time (0) & DOS date (1980-01-01 = 0x0021)
    write_u16_le_buf(buf, off + 10, 0)
    write_u16_le_buf(buf, off + 12, 0x0021)
    // CRC-32
    write_u32_le_buf(buf, off + 14, crcs[i])
    // Compressed size & uncompressed size
    write_u32_le_buf(buf, off + 18, plen_u)
    write_u32_le_buf(buf, off + 22, plen_u)
    // Filename length & extra field length
    write_u16_le_buf(buf, off + 26, nlen)
    write_u16_le_buf(buf, off + 28, 0)
    off += 30
    for j = 0; j < nlen; j = j + 1 {
      buf.unsafe_set(off, name_bytes[j])
      off += 1
    }
    for j = 0; j < plen; j = j + 1 {
      buf.unsafe_set(off, payload.unsafe_get(j))
      off += 1
    }
  }
  // 2. Write Central Directory Headers
  for i = 0; i < n; i = i + 1 {
    let name_bytes = names_utf8[i]
    let plen_u = payloads[i].length().reinterpret_as_uint()
    let nlen = name_bytes.length()
    // Central directory header signature 0x02014b50
    write_u32_le_buf(buf, off, 0x02014b50U)
    // Version made by (20) & version needed (20)
    write_u16_le_buf(buf, off + 4, 20)
    write_u16_le_buf(buf, off + 6, 20)
    // General purpose bit flag
    write_u16_le_buf(buf, off + 8, flags[i])
    // Compression method (0 = STORE)
    write_u16_le_buf(buf, off + 10, 0)
    // Mod time & date
    write_u16_le_buf(buf, off + 12, 0)
    write_u16_le_buf(buf, off + 14, 0x0021)
    // CRC-32
    write_u32_le_buf(buf, off + 16, crcs[i])
    // Compressed & uncompressed size
    write_u32_le_buf(buf, off + 20, plen_u)
    write_u32_le_buf(buf, off + 24, plen_u)
    // Filename length, extra length, comment length
    write_u16_le_buf(buf, off + 28, nlen)
    write_u16_le_buf(buf, off + 30, 0)
    write_u16_le_buf(buf, off + 32, 0)
    // Disk number start, internal attrs, external attrs
    write_u16_le_buf(buf, off + 34, 0)
    write_u16_le_buf(buf, off + 36, 0)
    write_u32_le_buf(buf, off + 38, 0U)
    // Relative offset of local header
    write_u32_le_buf(buf, off + 42, local_offsets[i].reinterpret_as_uint())
    off += 46
    for j = 0; j < nlen; j = j + 1 {
      buf.unsafe_set(off, name_bytes[j])
      off += 1
    }
  }
  // 3. Write End of Central Directory (EOCD) record (22 bytes)
  write_u32_le_buf(buf, off, 0x06054b50U)
  write_u16_le_buf(buf, off + 4, 0) // disk number
  write_u16_le_buf(buf, off + 6, 0) // cd start disk
  write_u16_le_buf(buf, off + 8, n) // entries on disk
  write_u16_le_buf(buf, off + 10, n) // total entries
  write_u32_le_buf(buf, off + 12, cd_size.reinterpret_as_uint())
  write_u32_le_buf(buf, off + 16, cd_offset.reinterpret_as_uint())
  write_u16_le_buf(buf, off + 20, 0) // comment length
  buf.unsafe_reinterpret_as_bytes()
}

///|
/// Decodes an uncompressed NumPy `.npz` ZIP archive (method 0 / STORE) into
/// `(name, @tensor.Tensor)` pairs, validating EOCD, Central Directory, Local File Headers,
/// and IEEE 802.3 CRC-32 checksums. Trailing `.npy` suffixes are stripped from returned names.
pub fn decode_npz(
  bytes : Bytes,
) -> Array[(String, @tensor.Tensor)] raise @numeric.NumericError {
  let total_len = bytes.length()
  if total_len < 22 {
    raise @numeric.InvalidInput("decode_npz: input shorter than 22-byte ZIP EOCD")
  }
  // Locate End of Central Directory (0x06054b50) scanning backwards up to 65535-byte comment
  let min_eocd = if total_len - 22 - 65535 > 0 {
    total_len - 22 - 65535
  } else {
    0
  }
  let mut eocd_pos = -1
  for p = total_len - 22; p >= min_eocd; p = p - 1 {
    if read_u32_le(bytes, p) == 0x06054b50U {
      let comment_len = read_u16_le(bytes, p + 20)
      if p + 22 + comment_len == total_len {
        eocd_pos = p
        break
      }
    }
  }
  if eocd_pos < 0 {
    raise @numeric.InvalidInput(
      "decode_npz: ZIP End of Central Directory signature not found",
    )
  }
  let disk_num = read_u16_le(bytes, eocd_pos + 4)
  let cd_disk = read_u16_le(bytes, eocd_pos + 6)
  if disk_num != 0 || cd_disk != 0 {
    raise @numeric.InvalidInput(
      "decode_npz: multi-disk ZIP archives are not supported",
    )
  }
  let num_entries = read_u16_le(bytes, eocd_pos + 10)
  let cd_size64 = read_u32_le(bytes, eocd_pos + 12).to_int64()
  let cd_offset64 = read_u32_le(bytes, eocd_pos + 16).to_int64()
  if cd_offset64 + cd_size64 > eocd_pos.to_int64() {
    raise @numeric.InvalidInput(
      "decode_npz: central directory extends past EOCD",
    )
  }
  let cd_end = (cd_offset64 + cd_size64).to_int()
  let mut cd_pos = cd_offset64.to_int()
  let out : Array[(String, @tensor.Tensor)] = []
  for _idx = 0; _idx < num_entries; _idx = _idx + 1 {
    if cd_pos + 46 > cd_end {
      raise @numeric.InvalidInput(
        "decode_npz: truncated Central Directory header",
      )
    }
    if read_u32_le(bytes, cd_pos) != 0x02014b50U {
      raise @numeric.InvalidInput(
        "decode_npz: invalid Central Directory signature",
      )
    }
    let comp_method = read_u16_le(bytes, cd_pos + 10)
    if comp_method != 0 {
      raise @numeric.InvalidInput(
        "decode_npz: unsupported ZIP compression method \{comp_method} (only STORE method 0 is supported)",
      )
    }
    let expected_crc = read_u32_le(bytes, cd_pos + 16)
    let comp_size64 = read_u32_le(bytes, cd_pos + 20).to_int64()
    let uncomp_size64 = read_u32_le(bytes, cd_pos + 24).to_int64()
    if comp_size64 != uncomp_size64 {
      raise @numeric.InvalidInput(
        "decode_npz: compressed and uncompressed sizes differ for stored entry",
      )
    }
    let name_len = read_u16_le(bytes, cd_pos + 28)
    let extra_len = read_u16_le(bytes, cd_pos + 30)
    let comment_len = read_u16_le(bytes, cd_pos + 32)
    let local_off64 = read_u32_le(bytes, cd_pos + 42).to_int64()
    let cd_next = cd_pos + 46 + name_len + extra_len + comment_len
    if cd_next > cd_end {
      raise @numeric.InvalidInput(
        "decode_npz: Central Directory entry extends past directory end",
      )
    }
    let raw_name = io_utf8_to_string(
      bytes,
      cd_pos + 46,
      cd_pos + 46 + name_len,
      "decode_npz",
    )
    cd_pos = cd_next
    // Validate Local File Header and extract payload
    if local_off64 + 30L > eocd_pos.to_int64() {
      raise @numeric.InvalidInput("decode_npz: local file header out of bounds")
    }
    let lh_off = local_off64.to_int()
    if read_u32_le(bytes, lh_off) != 0x04034b50U {
      raise @numeric.InvalidInput("decode_npz: invalid local file header signature")
    }
    let lh_method = read_u16_le(bytes, lh_off + 8)
    if lh_method != 0 {
      raise @numeric.InvalidInput(
        "decode_npz: local header compression method \{lh_method} != 0",
      )
    }
    let lh_name_len = read_u16_le(bytes, lh_off + 26)
    let lh_extra_len = read_u16_le(bytes, lh_off + 28)
    let data_start64 = local_off64 + 30L + lh_name_len.to_int64() + lh_extra_len.to_int64()
    let data_end64 = data_start64 + comp_size64
    if data_end64 > eocd_pos.to_int64() {
      raise @numeric.InvalidInput("decode_npz: entry payload extends past EOCD")
    }
    let data_start = data_start64.to_int()
    let data_len = comp_size64.to_int()
    let entry_buf = FixedArray::make(data_len, b'\x00')
    for i = 0; i < data_len; i = i + 1 {
      entry_buf.unsafe_set(i, bytes.unsafe_get(data_start + i))
    }
    let entry_bytes = entry_buf.unsafe_reinterpret_as_bytes()
    let actual_crc = crc32(entry_bytes)
    if actual_crc != expected_crc {
      raise @numeric.InvalidInput(
        "decode_npz: CRC-32 mismatch for entry '\{raw_name}'",
      )
    }
    let arr = decode_npy_tensor(entry_bytes)
    out.push((strip_npy_suffix(raw_name), arr))
  }
  out
}

///|
/// Convenience wrapper encoding `(name, @matrix.Matrix)` pairs into a `.npz` archive.
pub fn encode_npz_matrices(
  entries : Array[(String, @matrix.Matrix)],
) -> Bytes raise @numeric.NumericError {
  let tensors = entries.map(fn(pair) {
    (pair.0, @tensor.Tensor::from_matrix(pair.1))
  })
  encode_npz(tensors)
}

///|
/// Convenience wrapper decoding a `.npz` archive of 2D arrays into `(name, @matrix.Matrix)` pairs.
pub fn decode_npz_matrices(
  bytes : Bytes,
) -> Array[(String, @matrix.Matrix)] raise @numeric.NumericError {
  let tensors = decode_npz(bytes)
  let out : Array[(String, @matrix.Matrix)] = []
  for pair in tensors {
    out.push((pair.0, pair.1.to_matrix()))
  }
  out
}
