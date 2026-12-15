///|
fn make_raw_safetensors(header_json : String, payload : Array[Byte]) -> Bytes {
  let hdr_bytes : Array[Byte] = []
  for ch in header_json {
    let cp = ch.to_int()
    if cp <= 0x7F {
      hdr_bytes.push(cp.to_byte())
    }
  }
  let n = hdr_bytes.length()
  let out : Array[Byte] = []
  let n64 = n.to_uint64()
  for shift in [0, 8, 16, 24, 32, 40, 48, 56] {
    out.push((n64 >> shift).to_byte())
  }
  for b in hdr_bytes {
    out.push(b)
  }
  for b in payload {
    out.push(b)
  }
  Bytes::from_array(out)
}

///|
test "io::safetensors roundtrip across F64, F32, I32, I64, U8, scalar, empty, metadata, and escaped/UTF-8 names" {
  let f64_vals = [1.5, -2.25, 0.0, 3.141592653589793, 1.0e-300, -1.0e200]
  let f32_vals : Array[Float] = [
    Float::from_double(1.25),
    Float::from_double(-0.5),
    Float::from_double(42.0),
    Float::from_double(0.0),
  ]
  let i32_vals = [-2147483648, -1, 0, 123456, 2147483647]
  let i64_vals = [-9223372036854775808L, -42L, 0L, 9223372036854775807L]
  let u8_vals : Array[Byte] = [b'\x00', b'\x01', b'\x7F', b'\x80', b'\xFF']

  let t_f64 = @io.SafeTensorEntry::from_f64("layer.\"0\"\\w", [2, 3], f64_vals)
  let t_f32 = @io.SafeTensorEntry::from_f32("bias\t\nα", [4], f32_vals)
  let t_i32 = @io.SafeTensorEntry::from_i32("ids_日本語", [5], i32_vals)
  let t_i64 = @io.SafeTensorEntry::from_i64("offsets_🚀", [2, 2], i64_vals)
  let t_u8 = @io.SafeTensorEntry::from_u8("mask", [5], u8_vals)
  let t_scalar = @io.SafeTensorEntry::from_f64("scalar", [], [99.5])
  let t_empty = @io.SafeTensorEntry::from_f32("empty_tensor", [0, 3], [])

  let meta : Array[(String, String)] = [
    ("format", "pt"),
    ("desc", "line1\nline2\t\"quoted\"\\slash\u{01}"),
    ("author", "科学🚀"),
  ]
  let raw = @io.encode_safetensors(
    [t_f64, t_f32, t_i32, t_i64, t_u8, t_scalar, t_empty],
    metadata=meta,
  )
  // Verify 8-byte header alignment (little-endian uint64 header length)
  let hdr_len = raw[0].to_int() |
    (raw[1].to_int() << 8) |
    (raw[2].to_int() << 16) |
    (raw[3].to_int() << 24)
  assert_eq(hdr_len % 8, 0)

  let decoded = @io.decode_safetensors(raw)
  assert_eq(decoded.metadata, meta)
  assert_eq(decoded.tensors.length(), 7)

  assert_eq(decoded.tensors[0].name, "layer.\"0\"\\w")
  assert_eq(decoded.tensors[0].dtype, @io.SafeTensorDtype::F64)
  assert_eq(decoded.tensors[0].shape, [2, 3])
  assert_eq(decoded.tensors[0].to_f64(), f64_vals)

  assert_eq(decoded.tensors[1].name, "bias\t\nα")
  assert_eq(decoded.tensors[1].dtype, @io.SafeTensorDtype::F32)
  assert_eq(decoded.tensors[1].shape, [4])
  assert_eq(decoded.tensors[1].to_f32(), f32_vals)

  assert_eq(decoded.tensors[2].name, "ids_日本語")
  assert_eq(decoded.tensors[2].dtype, @io.SafeTensorDtype::I32)
  assert_eq(decoded.tensors[2].to_i32(), i32_vals)

  assert_eq(decoded.tensors[3].name, "offsets_🚀")
  assert_eq(decoded.tensors[3].dtype, @io.SafeTensorDtype::I64)
  assert_eq(decoded.tensors[3].shape, [2, 2])
  assert_eq(decoded.tensors[3].to_i64(), i64_vals)

  assert_eq(decoded.tensors[4].name, "mask")
  assert_eq(decoded.tensors[4].dtype, @io.SafeTensorDtype::U8)
  assert_eq(decoded.tensors[4].to_u8(), u8_vals)

  assert_eq(decoded.tensors[5].name, "scalar")
  assert_eq(decoded.tensors[5].shape, [])
  assert_eq(decoded.tensors[5].to_f64(), [99.5])

  assert_eq(decoded.tensors[6].name, "empty_tensor")
  assert_eq(decoded.tensors[6].shape, [0, 3])
  assert_eq(decoded.tensors[6].to_f32().length(), 0)

  // Verify Show impl on SafeTensorDtype
  assert_eq(Show::to_string(@io.SafeTensorDtype::F64), "F64")
  assert_eq(Show::to_string(@io.SafeTensorDtype::F32), "F32")
  assert_eq(Show::to_string(@io.SafeTensorDtype::I32), "I32")
  assert_eq(Show::to_string(@io.SafeTensorDtype::I64), "I64")
  assert_eq(Show::to_string(@io.SafeTensorDtype::U8), "U8")

  // Verify JSON \uXXXX + UTF-16 surrogate pair escape decoding and non-canonical field order
  let escaped_hdr = "{\"\\uD83D\\uDE80_\\u0041\":{\"data_offsets\":[0,2],\"shape\":[2],\"dtype\":\"U8\"}}  "
  let escaped_raw = make_raw_safetensors(escaped_hdr, [b'\x0A', b'\x0B'])
  let escaped_dec = @io.decode_safetensors(escaped_raw)
  assert_eq(escaped_dec.tensors.length(), 1)
  assert_eq(escaped_dec.tensors[0].name, "🚀_A")
  assert_eq(escaped_dec.tensors[0].to_u8(), [b'\x0A', b'\x0B'])
}

///|
test "io::safetensors rejects malformed headers, overlapping/gap/oob offsets, and invalid metadata" {
  let expect_err : (Bytes) -> Unit raise = fn(buf : Bytes) raise {
    let failed = try {
      ignore(@io.decode_safetensors(buf))
      false
    } catch {
      _ => true
    }
    assert_true(failed)
  }

  // 1. Input shorter than 8 bytes
  expect_err(Bytes::from_array([b'\x01', b'\x02', b'\x03']))

  // 2. Zero header length
  expect_err(Bytes::from_array([b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00']))

  // 3. Header length extends past EOF
  expect_err(Bytes::from_array([b'\xFF', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'\x00', b'{', b'}']))

  // 4. Overlapping offsets [0, 4] and [2, 6]
  let overlap = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]}}",
    [b'\x00', b'\x01', b'\x02', b'\x03', b'\x04', b'\x05'],
  )
  expect_err(overlap)

  // 5. Gap in offsets [0, 2] and [3, 5]
  let gap = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[3,5]}}",
    [b'\x00', b'\x01', b'\x02', b'\x03', b'\x04'],
  )
  expect_err(gap)

  // 6. Out-of-bounds offsets [0, 10] with only 4 bytes payload
  let oob = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"U8\",\"shape\":[10],\"data_offsets\":[0,10]}}",
    [b'\x00', b'\x01', b'\x02', b'\x03'],
  )
  expect_err(oob)

  // 7. Trailing unreferenced bytes in payload
  let trailing = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}",
    [b'\x00', b'\x01', b'\x02'],
  )
  expect_err(trailing)

  // 8. Offset span does not match shape * dtype
  let span_mismatch = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}",
    [b'\x00', b'\x01', b'\x02', b'\x03'],
  )
  expect_err(span_mismatch)

  // 9. Valid BF16/F16 HuggingFace checkpoint dtypes decode cleanly, unknown dtype rejected
  let bf16_buf = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}",
    [b'\x00', b'\x3F', b'\x80', b'\x3F'],
  )
  let bf16_dec = @io.decode_safetensors(bf16_buf)
  assert_eq(bf16_dec.tensors.length(), 1)
  assert_eq(bf16_dec.tensors[0].dtype, @io.SafeTensorDtype::BF16)
  assert_eq(bf16_dec.tensors[0].data.length(), 4)

  let bad_dtype = make_raw_safetensors(
    "{\"a\":{\"dtype\":\"F128\",\"shape\":[2],\"data_offsets\":[0,32]}}",
    Array::make(32, b'\x00'),
  )
  expect_err(bad_dtype)

  // 10. Duplicate tensor name on encode and reserved __metadata__ name
  let t1 = @io.SafeTensorEntry::from_u8("dup", [2], [b'\x01', b'\x02'])
  let dup_err = try {
    ignore(@io.encode_safetensors([t1, t1]))
    false
  } catch {
    _ => true
  }
  assert_true(dup_err)

  let t_reserved = @io.SafeTensorEntry::from_u8("__metadata__", [1], [b'\x00'])
  let res_err = try {
    ignore(@io.encode_safetensors([t_reserved]))
    false
  } catch {
    _ => true
  }
  assert_true(res_err)

  // 11. Wrong dtype converter raises error
  let wrong_conv = try {
    ignore(t1.to_f64())
    false
  } catch {
    _ => true
  }
  assert_true(wrong_conv)
}

///|
test "io::crc32 standard vector and NumPy .npz ZIP archive roundtrip and corruption detection" {
  // IEEE 802.3 CRC-32 standard check value: CRC32("123456789") == 0xCBF43926
  let vec = Bytes::from_array([
    b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9',
  ])
  assert_eq(@io.crc32(vec), 0xCBF43926U)
  assert_eq(@io.crc32(Bytes::from_array([])), 0U)

  // Multi-array .npz roundtrip (1D, 2D, 3D tensors; with and without .npy suffix)
  let t1 = @tensor.Tensor::new([4], [1.0, -2.5, 3.25, 0.0])
  let t2 = @tensor.Tensor::new([2, 3], [10.0, 20.0, 30.0, -40.5, 50.25, 60.0])
  let t3 = @tensor.Tensor::new([2, 2, 2], [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
  ])
  let npz_bytes = @io.encode_npz([
    ("weights", t1),
    ("spectra.npy", t2),
    ("volume_α", t3),
  ])
  // Verify ZIP Local File Header signature PK\x03\x04
  assert_eq(npz_bytes[0], b'P')
  assert_eq(npz_bytes[1], b'K')
  assert_eq(npz_bytes[2], b'\x03')
  assert_eq(npz_bytes[3], b'\x04')

  let decoded = @io.decode_npz(npz_bytes)
  assert_eq(decoded.length(), 3)
  assert_eq(decoded[0].0, "weights")
  assert_true(decoded[0].1.approx_eq(t1, rtol=0.0, atol=0.0))
  assert_eq(decoded[1].0, "spectra") // trailing .npy stripped
  assert_true(decoded[1].1.approx_eq(t2, rtol=0.0, atol=0.0))
  assert_eq(decoded[2].0, "volume_α")
  assert_true(decoded[2].1.approx_eq(t3, rtol=0.0, atol=0.0))

  // Convenience Matrix .npz roundtrip
  let m1 = @matrix.Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]])
  let m2 = @matrix.Matrix::from_rows([[5.5, -6.5, 7.5]])
  let m_npz = @io.encode_npz_matrices([("a", m1), ("b", m2)])
  let m_dec = @io.decode_npz_matrices(m_npz)
  assert_eq(m_dec.length(), 2)
  assert_eq(m_dec[0].0, "a")
  assert_true(m_dec[0].1.sub(m1).frobenius_norm() == 0.0)
  assert_eq(m_dec[1].0, "b")
  assert_true(m_dec[1].1.sub(m2).frobenius_norm() == 0.0)

  // Empty .npz archive roundtrip
  let empty_npz = @io.encode_npz([])
  assert_eq(empty_npz.length(), 22)
  assert_eq(@io.decode_npz(empty_npz).length(), 0)

  // Bit-flip corruption inside stored .npy payload must trigger CRC-32 failure
  let corrupted = Array::makei(npz_bytes.length(), fn(i) { npz_bytes[i] })
  // Flip a byte inside the first .npy payload (after 30-byte header + 11-byte "weights.npy")
  corrupted[45] = (corrupted[45].to_int() ^ 0xFF).to_byte()
  let crc_failed = try {
    ignore(@io.decode_npz(Bytes::from_array(corrupted)))
    false
  } catch {
    _ => true
  }
  assert_true(crc_failed)

  // Duplicate effective entry names ("x" and "x.npy") rejected on encode
  let dup_npz = try {
    ignore(@io.encode_npz([("x", t1), ("x.npy", t1)]))
    false
  } catch {
    _ => true
  }
  assert_true(dup_npz)

  // Truncated / non-ZIP bytes rejected cleanly
  let bad_zip = try {
    ignore(@io.decode_npz(Bytes::from_array([b'n', b'o', b't', b' ', b'z', b'i', b'p'])))
    false
  } catch {
    _ => true
  }
  assert_true(bad_zip)
}
