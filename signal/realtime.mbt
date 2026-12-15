///|
/// Real-time & experimental signal processing:
/// - Numerically stable Second-Order Sections (SOS) IIR filters (`SosSection`, `SosFilter`,
///   `butterworth_sos`, `sosfilt`, `sosfiltfilt`)
/// - Digital Lock-In Amplifier for quadrature I/Q demodulation (`LockInAmplifier`,
///   `lock_in_demodulate`)
/// - Batch & streaming Hampel median/MAD outlier rejection (`hampel_filter`, `HampelFilter`)
/// - Exact 2D DCT-II Poisson least-squares phase unwrapping (`unwrap_phase_2d`)

///|
/// Normalized Second-Order Section (biquad) transfer function coefficients (`a0 = 1`):
/// `H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)`.
#derive(Eq, Debug)
pub(all) struct SosSection {
  b0 : Double
  b1 : Double
  b2 : Double
  a1 : Double
  a2 : Double
}

///|
/// Creates a normalized `SosSection` with `a0 = 1`.
pub fn SosSection::new(
  b0 : Double,
  b1 : Double,
  b2 : Double,
  a1 : Double,
  a2 : Double,
) -> SosSection {
  { b0, b1, b2, a1, a2 }
}

///|
/// Frequency-selectivity type for IIR filter design.
#derive(Eq, Debug)
pub(all) enum FilterKind {
  LowPass
  HighPass
  BandPass
  BandStop
}

///|
/// Streaming Second-Order Sections (SOS) IIR filter in Direct Form II Transposed.
/// `step(x)` executes in O(S) time with zero heap allocations.
pub struct SosFilter {
  sections : Array[SosSection]
  b0 : FixedArray[Double]
  b1 : FixedArray[Double]
  b2 : FixedArray[Double]
  a1 : FixedArray[Double]
  a2 : FixedArray[Double]
  z1 : FixedArray[Double]
  z2 : FixedArray[Double]
  n_sections : Int
}

///|
/// Constructs a streaming `SosFilter` initialized with zero delay states.
pub fn SosFilter::new(sections : Array[SosSection]) -> SosFilter {
  let n = sections.length()
  let b0 = FixedArray::makei(n, fn(i) { sections.unsafe_get(i).b0 })
  let b1 = FixedArray::makei(n, fn(i) { sections.unsafe_get(i).b1 })
  let b2 = FixedArray::makei(n, fn(i) { sections.unsafe_get(i).b2 })
  let a1 = FixedArray::makei(n, fn(i) { sections.unsafe_get(i).a1 })
  let a2 = FixedArray::makei(n, fn(i) { sections.unsafe_get(i).a2 })
  let z1 = FixedArray::make(n, 0.0)
  let z2 = FixedArray::make(n, 0.0)
  {
    sections: sections.copy(),
    b0,
    b1,
    b2,
    a1,
    a2,
    z1,
    z2,
    n_sections: n,
  }
}

///|
/// Processes a single sample `x` through the cascaded SOS sections in O(S) with zero allocations.
pub fn SosFilter::step(self : SosFilter, x : Double) -> Double {
  let mut y = x
  let n = self.n_sections
  for s = 0; s < n; s = s + 1 {
    let b0 = self.b0.unsafe_get(s)
    let b1 = self.b1.unsafe_get(s)
    let b2 = self.b2.unsafe_get(s)
    let a1 = self.a1.unsafe_get(s)
    let a2 = self.a2.unsafe_get(s)
    let z1 = self.z1.unsafe_get(s)
    let z2 = self.z2.unsafe_get(s)
    let out = b0 * y + z1
    self.z1.unsafe_set(s, b1 * y - a1 * out + z2)
    self.z2.unsafe_set(s, b2 * y - a2 * out)
    y = out
  }
  y
}

///|
/// Resets all internal delay states (`z1`, `z2`) to zero.
pub fn SosFilter::reset(self : SosFilter) -> Unit {
  for s = 0; s < self.n_sections; s = s + 1 {
    self.z1.unsafe_set(s, 0.0)
    self.z2.unsafe_set(s, 0.0)
  }
}

///|
/// Internal zero-allocation section-outer in-place SOS filter on `buf`.
/// Internal zero-allocation SOS cascade helper for 1..4 sections keeping all biquad
/// coefficients and states in scalar registers (sample-outer for maximum CPU ILP across
/// cascaded sections and single memory pass).
fn sos_pass_range(
  src : Array[Double],
  dst : Array[Double],
  i0 : Int,
  i1 : Int,
  reverse : Bool,
  b0_arr : FixedArray[Double],
  b1_arr : FixedArray[Double],
  b2_arr : FixedArray[Double],
  a1_arr : FixedArray[Double],
  a2_arr : FixedArray[Double],
  z1_arr : FixedArray[Double],
  z2_arr : FixedArray[Double],
  s0 : Int,
  count : Int,
) -> Unit {
  if count == 4 {
    let b00 = b0_arr.unsafe_get(s0)
    let b10 = b1_arr.unsafe_get(s0)
    let b20 = b2_arr.unsafe_get(s0)
    let a10 = a1_arr.unsafe_get(s0)
    let a20 = a2_arr.unsafe_get(s0)
    let mut z10 = z1_arr.unsafe_get(s0)
    let mut z20 = z2_arr.unsafe_get(s0)
    let b01 = b0_arr.unsafe_get(s0 + 1)
    let b11 = b1_arr.unsafe_get(s0 + 1)
    let b21 = b2_arr.unsafe_get(s0 + 1)
    let a11 = a1_arr.unsafe_get(s0 + 1)
    let a21 = a2_arr.unsafe_get(s0 + 1)
    let mut z11 = z1_arr.unsafe_get(s0 + 1)
    let mut z21 = z2_arr.unsafe_get(s0 + 1)
    let b02 = b0_arr.unsafe_get(s0 + 2)
    let b12 = b1_arr.unsafe_get(s0 + 2)
    let b22 = b2_arr.unsafe_get(s0 + 2)
    let a12 = a1_arr.unsafe_get(s0 + 2)
    let a22 = a2_arr.unsafe_get(s0 + 2)
    let mut z12 = z1_arr.unsafe_get(s0 + 2)
    let mut z22 = z2_arr.unsafe_get(s0 + 2)
    let b03 = b0_arr.unsafe_get(s0 + 3)
    let b13 = b1_arr.unsafe_get(s0 + 3)
    let b23 = b2_arr.unsafe_get(s0 + 3)
    let a13 = a1_arr.unsafe_get(s0 + 3)
    let a23 = a2_arr.unsafe_get(s0 + 3)
    let mut z13 = z1_arr.unsafe_get(s0 + 3)
    let mut z23 = z2_arr.unsafe_get(s0 + 3)
    if !reverse {
      for i = i0; i < i1; i = i + 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        let y2 = b02 * y1 + z12
        z12 = b12 * y1 - a12 * y2 + z22
        z22 = b22 * y1 - a22 * y2
        let y3 = b03 * y2 + z13
        z13 = b13 * y2 - a13 * y3 + z23
        z23 = b23 * y2 - a23 * y3
        dst.unsafe_set(i, y3)
      }
    } else {
      for i = i1 - 1; i >= i0; i = i - 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        let y2 = b02 * y1 + z12
        z12 = b12 * y1 - a12 * y2 + z22
        z22 = b22 * y1 - a22 * y2
        let y3 = b03 * y2 + z13
        z13 = b13 * y2 - a13 * y3 + z23
        z23 = b23 * y2 - a23 * y3
        dst.unsafe_set(i, y3)
      }
    }
    z1_arr.unsafe_set(s0, z10)
    z2_arr.unsafe_set(s0, z20)
    z1_arr.unsafe_set(s0 + 1, z11)
    z2_arr.unsafe_set(s0 + 1, z21)
    z1_arr.unsafe_set(s0 + 2, z12)
    z2_arr.unsafe_set(s0 + 2, z22)
    z1_arr.unsafe_set(s0 + 3, z13)
    z2_arr.unsafe_set(s0 + 3, z23)
  } else if count == 3 {
    let b00 = b0_arr.unsafe_get(s0)
    let b10 = b1_arr.unsafe_get(s0)
    let b20 = b2_arr.unsafe_get(s0)
    let a10 = a1_arr.unsafe_get(s0)
    let a20 = a2_arr.unsafe_get(s0)
    let mut z10 = z1_arr.unsafe_get(s0)
    let mut z20 = z2_arr.unsafe_get(s0)
    let b01 = b0_arr.unsafe_get(s0 + 1)
    let b11 = b1_arr.unsafe_get(s0 + 1)
    let b21 = b2_arr.unsafe_get(s0 + 1)
    let a11 = a1_arr.unsafe_get(s0 + 1)
    let a21 = a2_arr.unsafe_get(s0 + 1)
    let mut z11 = z1_arr.unsafe_get(s0 + 1)
    let mut z21 = z2_arr.unsafe_get(s0 + 1)
    let b02 = b0_arr.unsafe_get(s0 + 2)
    let b12 = b1_arr.unsafe_get(s0 + 2)
    let b22 = b2_arr.unsafe_get(s0 + 2)
    let a12 = a1_arr.unsafe_get(s0 + 2)
    let a22 = a2_arr.unsafe_get(s0 + 2)
    let mut z12 = z1_arr.unsafe_get(s0 + 2)
    let mut z22 = z2_arr.unsafe_get(s0 + 2)
    if !reverse {
      for i = i0; i < i1; i = i + 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        let y2 = b02 * y1 + z12
        z12 = b12 * y1 - a12 * y2 + z22
        z22 = b22 * y1 - a22 * y2
        dst.unsafe_set(i, y2)
      }
    } else {
      for i = i1 - 1; i >= i0; i = i - 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        let y2 = b02 * y1 + z12
        z12 = b12 * y1 - a12 * y2 + z22
        z22 = b22 * y1 - a22 * y2
        dst.unsafe_set(i, y2)
      }
    }
    z1_arr.unsafe_set(s0, z10)
    z2_arr.unsafe_set(s0, z20)
    z1_arr.unsafe_set(s0 + 1, z11)
    z2_arr.unsafe_set(s0 + 1, z21)
    z1_arr.unsafe_set(s0 + 2, z12)
    z2_arr.unsafe_set(s0 + 2, z22)
  } else if count == 2 {
    let b00 = b0_arr.unsafe_get(s0)
    let b10 = b1_arr.unsafe_get(s0)
    let b20 = b2_arr.unsafe_get(s0)
    let a10 = a1_arr.unsafe_get(s0)
    let a20 = a2_arr.unsafe_get(s0)
    let mut z10 = z1_arr.unsafe_get(s0)
    let mut z20 = z2_arr.unsafe_get(s0)
    let b01 = b0_arr.unsafe_get(s0 + 1)
    let b11 = b1_arr.unsafe_get(s0 + 1)
    let b21 = b2_arr.unsafe_get(s0 + 1)
    let a11 = a1_arr.unsafe_get(s0 + 1)
    let a21 = a2_arr.unsafe_get(s0 + 1)
    let mut z11 = z1_arr.unsafe_get(s0 + 1)
    let mut z21 = z2_arr.unsafe_get(s0 + 1)
    if !reverse {
      for i = i0; i < i1; i = i + 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        dst.unsafe_set(i, y1)
      }
    } else {
      for i = i1 - 1; i >= i0; i = i - 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        let y1 = b01 * y0 + z11
        z11 = b11 * y0 - a11 * y1 + z21
        z21 = b21 * y0 - a21 * y1
        dst.unsafe_set(i, y1)
      }
    }
    z1_arr.unsafe_set(s0, z10)
    z2_arr.unsafe_set(s0, z20)
    z1_arr.unsafe_set(s0 + 1, z11)
    z2_arr.unsafe_set(s0 + 1, z21)
  } else {
    let b00 = b0_arr.unsafe_get(s0)
    let b10 = b1_arr.unsafe_get(s0)
    let b20 = b2_arr.unsafe_get(s0)
    let a10 = a1_arr.unsafe_get(s0)
    let a20 = a2_arr.unsafe_get(s0)
    let mut z10 = z1_arr.unsafe_get(s0)
    let mut z20 = z2_arr.unsafe_get(s0)
    if !reverse {
      for i = i0; i < i1; i = i + 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        dst.unsafe_set(i, y0)
      }
    } else {
      for i = i1 - 1; i >= i0; i = i - 1 {
        let x0 = src.unsafe_get(i)
        let y0 = b00 * x0 + z10
        z10 = b10 * x0 - a10 * y0 + z20
        z20 = b20 * x0 - a20 * y0
        dst.unsafe_set(i, y0)
      }
    }
    z1_arr.unsafe_set(s0, z10)
    z2_arr.unsafe_set(s0, z20)
  }
}

///|
/// Internal zero-allocation in-place SOS filter on `buf` using register-unrolled
/// 4-section sample-outer cascades (tiled by 256 samples for >4 sections).
fn SosFilter::filter_slice_in_place(
  self : SosFilter,
  buf : Array[Double],
  reverse : Bool,
) -> Unit {
  let len = buf.length()
  let n_sec = self.n_sections
  if len == 0 || n_sec == 0 {
    return
  }
  if n_sec <= 4 {
    sos_pass_range(
      buf, buf, 0, len, reverse,
      self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
      0, n_sec,
    )
    return
  }
  let block = 256
  if !reverse {
    let mut i0 = 0
    while i0 < len {
      let i1 = if i0 + block < len { i0 + block } else { len }
      let mut s = 0
      while s < n_sec {
        let cnt = if s + 4 <= n_sec { 4 } else { n_sec - s }
        sos_pass_range(
          buf, buf, i0, i1, false,
          self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
          s, cnt,
        )
        s += cnt
      }
      i0 = i1
    }
  } else {
    let mut i1 = len
    while i1 > 0 {
      let i0 = if i1 - block > 0 { i1 - block } else { 0 }
      let mut s = 0
      while s < n_sec {
        let cnt = if s + 4 <= n_sec { 4 } else { n_sec - s }
        sos_pass_range(
          buf, buf, i0, i1, true,
          self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
          s, cnt,
        )
        s += cnt
      }
      i1 = i0
    }
  }
}

///|
/// Filters an array of samples sequentially, updating and preserving internal delay states.
/// Uses register-unrolled 4-section sample-outer cascades reading directly from `xs`.
pub fn SosFilter::filter_array(
  self : SosFilter,
  xs : Array[Double],
) -> Array[Double] {
  let len = xs.length()
  let n_sec = self.n_sections
  if len == 0 || n_sec == 0 {
    return xs.copy()
  }
  let out = Array::make(len, 0.0)
  if n_sec <= 4 {
    sos_pass_range(
      xs, out, 0, len, false,
      self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
      0, n_sec,
    )
    return out
  }
  let block = 256
  let mut i0 = 0
  while i0 < len {
    let i1 = if i0 + block < len { i0 + block } else { len }
    let cnt0 = if 4 <= n_sec { 4 } else { n_sec }
    sos_pass_range(
      xs, out, i0, i1, false,
      self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
      0, cnt0,
    )
    let mut s = cnt0
    while s < n_sec {
      let cnt = if s + 4 <= n_sec { 4 } else { n_sec - s }
      sos_pass_range(
        out, out, i0, i1, false,
        self.b0, self.b1, self.b2, self.a1, self.a2, self.z1, self.z2,
        s, cnt,
      )
      s += cnt
    }
    i0 = i1
  }
  out
}

///|
/// Internal helper: bilinear transform `z = (2 + s) / (2 - s)`.
fn bilinear_pole(s : @complex.Complex) -> @complex.Complex {
  let two = @complex.Complex::from_real(2.0)
  (two + s) / (two - s)
}

///|
/// Internal helper: sort SOS sections by ascending pole radius (`a2` ascending for complex pairs,
/// real sections first) to maximize numerical dynamic range in high-order cascades.
fn sort_sos_by_radius(
  sections : Array[SosSection],
  radii : Array[Double],
) -> Array[SosSection] {
  let n = sections.length()
  let idx = Array::makei(n, fn(i) { i })
  for i = 1; i < n; i = i + 1 {
    let key = idx[i]
    let kr = radii[key]
    let mut j = i - 1
    while j >= 0 && radii[idx[j]] > kr {
      idx[j + 1] = idx[j]
      j -= 1
    }
    idx[j + 1] = key
  }
  Array::makei(n, fn(i) { sections[idx[i]] })
}

///|
/// Designs a digital Butterworth IIR filter directly as cascaded Second-Order Sections (SOS)
/// via exact analog prototype poles and per-section bilinear transform.
///
/// Numerically stable even at high orders (`order >= 12`).
/// - `cutoff`: critical frequency in Hz (`0 < cutoff < fs / 2`), or lower band edge for `BandPass`/`BandStop`.
/// - `fs`: sampling frequency in Hz (`fs > 0`).
/// - `kind`: `LowPass` (default), `HighPass`, `BandPass`, or `BandStop`.
/// - `high_cutoff`: upper band edge in Hz for `BandPass`/`BandStop` (`cutoff < high_cutoff < fs / 2`).
pub fn butterworth_sos(
  order : Int,
  cutoff : Double,
  fs : Double,
  kind? : FilterKind = LowPass,
  high_cutoff? : Double = 0.0,
) -> Array[SosSection] raise @numeric.NumericError {
  if order < 1 {
    raise @numeric.InvalidInput("butterworth_sos: order must be >= 1")
  }
  if fs <= 0.0 || !@numeric.is_finite(fs) {
    raise @numeric.InvalidInput("butterworth_sos: fs must be finite and > 0")
  }
  let nyq = 0.5 * fs
  let sections : Array[SosSection] = []
  let radii : Array[Double] = []
  let n_pairs = order / 2
  let is_odd = (order & 1) == 1
  match kind {
    LowPass => {
      if cutoff <= 0.0 || cutoff >= nyq || !@numeric.is_finite(cutoff) {
        raise @numeric.OutOfRange(
          "butterworth_sos: cutoff must be strictly in (0, fs/2)",
        )
      }
      let wc = 2.0 * @math.tan(@numeric.PI * cutoff / fs)
      for k = 0; k < n_pairs; k = k + 1 {
        let theta = @numeric.PI * (2 * k + order + 1).to_double() /
          (2 * order).to_double()
        let sk = @complex.Complex::new(
          wc * @math.cos(theta),
          wc * @math.sin(theta),
        )
        let zk = bilinear_pole(sk)
        let a1 = -2.0 * zk.re
        let a2 = zk.norm_sq()
        let g = (1.0 + a1 + a2) * 0.25
        sections.push({ b0: g, b1: 2.0 * g, b2: g, a1, a2 })
        radii.push(zk.norm())
      }
      if is_odd {
        let zr = (2.0 - wc) / (2.0 + wc)
        let a1 = -zr
        let g = (1.0 + a1) * 0.5
        sections.push({ b0: g, b1: g, b2: 0.0, a1, a2: 0.0 })
        radii.push(zr.abs())
      }
    }
    HighPass => {
      if cutoff <= 0.0 || cutoff >= nyq || !@numeric.is_finite(cutoff) {
        raise @numeric.OutOfRange(
          "butterworth_sos: cutoff must be strictly in (0, fs/2)",
        )
      }
      let wc = 2.0 * @math.tan(@numeric.PI * cutoff / fs)
      for k = 0; k < n_pairs; k = k + 1 {
        let theta = @numeric.PI * (2 * k + order + 1).to_double() /
          (2 * order).to_double()
        let pk = @complex.Complex::new(@math.cos(theta), @math.sin(theta))
        let sk = @complex.Complex::from_real(wc) / pk
        let zk = bilinear_pole(sk)
        let a1 = -2.0 * zk.re
        let a2 = zk.norm_sq()
        let g = (1.0 - a1 + a2) * 0.25
        sections.push({ b0: g, b1: -2.0 * g, b2: g, a1, a2 })
        radii.push(zk.norm())
      }
      if is_odd {
        let zr = (2.0 - wc) / (2.0 + wc)
        let a1 = -zr
        let g = (1.0 - a1) * 0.5
        sections.push({ b0: g, b1: -g, b2: 0.0, a1, a2: 0.0 })
        radii.push(zr.abs())
      }
    }
    BandPass => {
      if cutoff <= 0.0 ||
        high_cutoff <= cutoff ||
        high_cutoff >= nyq ||
        !@numeric.is_finite(cutoff) ||
        !@numeric.is_finite(high_cutoff) {
        raise @numeric.OutOfRange(
          "butterworth_sos: BandPass requires 0 < cutoff < high_cutoff < fs/2",
        )
      }
      let w1 = 2.0 * @math.tan(@numeric.PI * cutoff / fs)
      let w2 = 2.0 * @math.tan(@numeric.PI * high_cutoff / fs)
      let bw = w2 - w1
      let w0_sq = w1 * w2
      let w0 = w0_sq.sqrt()
      let omega0 = 2.0 * @math.atan(0.5 * w0)
      let zinv1 = @complex.Complex::new(@math.cos(omega0), -@math.sin(omega0))
      let zinv2 = zinv1 * zinv1
      let num_at_w0 = (@complex.Complex::one() - zinv2).norm()
      let four_w0_sq = @complex.Complex::from_real(4.0 * w0_sq)
      let add_bp_pair = fn(z : @complex.Complex) -> Unit {
        let a1 = -2.0 * z.re
        let a2 = z.norm_sq()
        let den_at_w0 = (
          @complex.Complex::one() +
          zinv1.scale(a1) +
          zinv2.scale(a2)
        ).norm()
        let g = den_at_w0 / num_at_w0
        sections.push({ b0: g, b1: 0.0, b2: -g, a1, a2 })
        radii.push(z.norm())
      }
      for k = 0; k < n_pairs; k = k + 1 {
        let theta = @numeric.PI * (2 * k + order + 1).to_double() /
          (2 * order).to_double()
        let pk = @complex.Complex::new(@math.cos(theta), @math.sin(theta))
        let b_term = pk.scale(bw)
        let disc = (b_term * b_term - four_w0_sq).sqrt()
        let sp = (b_term + disc).scale(0.5)
        let sm = (b_term - disc).scale(0.5)
        add_bp_pair(bilinear_pole(sp))
        add_bp_pair(bilinear_pole(sm))
      }
      if is_odd {
        let disc_real = bw * bw - 4.0 * w0_sq
        let (a1, a2, rad) = if disc_real < 0.0 {
          let sr = @complex.Complex::new(-0.5 * bw, 0.5 * (-disc_real).sqrt())
          let zr = bilinear_pole(sr)
          (-2.0 * zr.re, zr.norm_sq(), zr.norm())
        } else {
          let sq = disc_real.sqrt()
          let s1 = 0.5 * (-bw + sq)
          let s2 = 0.5 * (-bw - sq)
          let z1 = (2.0 + s1) / (2.0 - s1)
          let z2 = (2.0 + s2) / (2.0 - s2)
          (-(z1 + z2), z1 * z2, @cmp.maximum(z1.abs(), z2.abs()))
        }
        let den_at_w0 = (
          @complex.Complex::one() +
          zinv1.scale(a1) +
          zinv2.scale(a2)
        ).norm()
        let g = den_at_w0 / num_at_w0
        sections.push({ b0: g, b1: 0.0, b2: -g, a1, a2 })
        radii.push(rad)
      }
    }
    BandStop => {
      if cutoff <= 0.0 ||
        high_cutoff <= cutoff ||
        high_cutoff >= nyq ||
        !@numeric.is_finite(cutoff) ||
        !@numeric.is_finite(high_cutoff) {
        raise @numeric.OutOfRange(
          "butterworth_sos: BandStop requires 0 < cutoff < high_cutoff < fs/2",
        )
      }
      let w1 = 2.0 * @math.tan(@numeric.PI * cutoff / fs)
      let w2 = 2.0 * @math.tan(@numeric.PI * high_cutoff / fs)
      let bw = w2 - w1
      let w0_sq = w1 * w2
      let cos_w0 = (4.0 - w0_sq) / (4.0 + w0_sq)
      let num_dc = 2.0 * (1.0 - cos_w0)
      let four_w0_sq = @complex.Complex::from_real(4.0 * w0_sq)
      let add_bs_pair = fn(z : @complex.Complex) -> Unit {
        let a1 = -2.0 * z.re
        let a2 = z.norm_sq()
        let g = (1.0 + a1 + a2) / num_dc
        sections.push({ b0: g, b1: -2.0 * g * cos_w0, b2: g, a1, a2 })
        radii.push(z.norm())
      }
      for k = 0; k < n_pairs; k = k + 1 {
        let theta = @numeric.PI * (2 * k + order + 1).to_double() /
          (2 * order).to_double()
        let pk = @complex.Complex::new(@math.cos(theta), @math.sin(theta))
        let b_term = @complex.Complex::from_real(bw) / pk
        let disc = (b_term * b_term - four_w0_sq).sqrt()
        let sp = (b_term + disc).scale(0.5)
        let sm = (b_term - disc).scale(0.5)
        add_bs_pair(bilinear_pole(sp))
        add_bs_pair(bilinear_pole(sm))
      }
      if is_odd {
        let disc_real = bw * bw - 4.0 * w0_sq
        let (a1, a2, rad) = if disc_real < 0.0 {
          let sr = @complex.Complex::new(-0.5 * bw, 0.5 * (-disc_real).sqrt())
          let zr = bilinear_pole(sr)
          (-2.0 * zr.re, zr.norm_sq(), zr.norm())
        } else {
          let sq = disc_real.sqrt()
          let s1 = 0.5 * (-bw + sq)
          let s2 = 0.5 * (-bw - sq)
          let z1 = (2.0 + s1) / (2.0 - s1)
          let z2 = (2.0 + s2) / (2.0 - s2)
          (-(z1 + z2), z1 * z2, @cmp.maximum(z1.abs(), z2.abs()))
        }
        let g = (1.0 + a1 + a2) / num_dc
        sections.push({ b0: g, b1: -2.0 * g * cos_w0, b2: g, a1, a2 })
        radii.push(rad)
      }
    }
  }
  sort_sos_by_radius(sections, radii)
}

///|
/// Batch causal filtering through cascaded Second-Order Sections.
pub fn sosfilt(sections : Array[SosSection], xs : Array[Double]) -> Array[Double] {
  let flt = SosFilter::new(sections)
  flt.filter_array(xs)
}

///|
/// Computes steady-state step initial conditions `(zi1, zi2)` for cascaded SOS sections
/// (matches `scipy.signal.sosfilt_zi` for unit-step input `x[n] == 1`).
fn compute_sos_zi(
  sections : Array[SosSection],
) -> (FixedArray[Double], FixedArray[Double]) {
  let s_len = sections.length()
  let zi1 = FixedArray::make(s_len, 0.0)
  let zi2 = FixedArray::make(s_len, 0.0)
  let mut c_in = 1.0
  for s = 0; s < s_len; s = s + 1 {
    let sec = sections[s]
    let denom = 1.0 + sec.a1 + sec.a2
    if denom.abs() > 1.0e-12 {
      let y_ss = c_in * (sec.b0 + sec.b1 + sec.b2) / denom
      zi1.unsafe_set(s, y_ss - sec.b0 * c_in)
      zi2.unsafe_set(s, sec.b2 * c_in - sec.a2 * y_ss)
      c_in = y_ss
    } else {
      zi1.unsafe_set(s, 0.0)
      zi2.unsafe_set(s, 0.0)
      c_in = 0.0
    }
  }
  (zi1, zi2)
}

///|
/// Zero-phase forward-backward SOS IIR filtering with odd-symmetric reflection padding
/// and steady-state edge initialization (matches `scipy.signal.sosfiltfilt`).
pub fn sosfiltfilt(
  sections : Array[SosSection],
  xs : Array[Double],
) -> Array[Double] raise @numeric.NumericError {
  if sections.is_empty() {
    return xs.copy()
  }
  let n = xs.length()
  if n == 0 {
    return []
  }
  for sec in sections {
    if !@numeric.is_finite(sec.b0) ||
      !@numeric.is_finite(sec.b1) ||
      !@numeric.is_finite(sec.b2) ||
      !@numeric.is_finite(sec.a1) ||
      !@numeric.is_finite(sec.a2) {
      raise @numeric.InvalidInput("sosfiltfilt: non-finite SOS coefficient")
    }
  }
  let s_len = sections.length()
  // Exact SciPy ntaps rule: account for trailing zero b2/a2 in odd-order sections
  let mut zeros_b2 = 0
  let mut zeros_a2 = 0
  for sec in sections {
    if sec.b2 == 0.0 {
      zeros_b2 += 1
    }
    if sec.a2 == 0.0 {
      zeros_a2 += 1
    }
  }
  let ntaps = 2 * s_len + 1 - @cmp.minimum(zeros_b2, zeros_a2)
  let padlen = 3 * ntaps
  if n <= padlen {
    raise @numeric.InvalidInput(
      "sosfiltfilt: input length (\{n}) must be greater than padlen (\{padlen})",
    )
  }
  let total = n + 2 * padlen
  let padded = Array::make(total, 0.0)
  let x_first = xs.unsafe_get(0)
  let x_last = xs.unsafe_get(n - 1)
  for i = 0; i < padlen; i = i + 1 {
    padded.unsafe_set(i, 2.0 * x_first - xs.unsafe_get(padlen - i))
  }
  for i = 0; i < n; i = i + 1 {
    padded.unsafe_set(padlen + i, xs.unsafe_get(i))
  }
  for i = 0; i < padlen; i = i + 1 {
    padded.unsafe_set(padlen + n + i, 2.0 * x_last - xs.unsafe_get(n - 2 - i))
  }
  let (zi1, zi2) = compute_sos_zi(sections)
  let flt = SosFilter::new(sections)
  // Forward pass in-place initialized at padded[0]
  let x0 = padded.unsafe_get(0)
  for s = 0; s < s_len; s = s + 1 {
    flt.z1.unsafe_set(s, zi1.unsafe_get(s) * x0)
    flt.z2.unsafe_set(s, zi2.unsafe_get(s) * x0)
  }
  flt.filter_slice_in_place(padded, false)
  // Backward pass in-place initialized at padded[total - 1]
  let y_last = padded.unsafe_get(total - 1)
  for s = 0; s < s_len; s = s + 1 {
    flt.z1.unsafe_set(s, zi1.unsafe_get(s) * y_last)
    flt.z2.unsafe_set(s, zi2.unsafe_get(s) * y_last)
  }
  flt.filter_slice_in_place(padded, true)
  Array::makei(n, fn(i) { padded.unsafe_get(padlen + i) })
}

///|
/// Single-sample output of a digital quadrature lock-in amplifier.
#derive(Eq, Debug)
pub(all) struct LockInSample {
  i_ch : Double
  q_ch : Double
  amplitude : Double
  phase : Double
}

///|
/// Streaming digital dual-phase (quadrature I/Q) lock-in amplifier.
/// Mixes input `x[n]` with `2*cos(2*pi*f_ref*n/fs)` and `-2*sin(2*pi*f_ref*n/fs)`,
/// then filters both channels through matched Butterworth SOS low-pass filters.
/// For `x[n] = A * cos(2*pi*f_ref*n/fs + phi)`, steady-state output is:
/// `i_ch = A*cos(phi)`, `q_ch = A*sin(phi)`, `amplitude = A`, `phase = phi`.
pub struct LockInAmplifier {
  cycles_per_sample : Double
  lpf_i : SosFilter
  lpf_q : SosFilter
  mut phase_cycles : Double
  priv dc : Double
  priv ds : Double
  priv mut cos_osc : Double
  priv mut sin_osc : Double
  priv mut step_count : Int
  priv mut last_phase_cycles : Double
}

///|
/// Constructs a streaming `LockInAmplifier`.
pub fn LockInAmplifier::new(
  ref_freq : Double,
  fs : Double,
  lpf_cutoff : Double,
  lpf_order? : Int = 4,
) -> LockInAmplifier raise @numeric.NumericError {
  if fs <= 0.0 || !@numeric.is_finite(fs) {
    raise @numeric.InvalidInput("LockInAmplifier::new: fs must be > 0")
  }
  if ref_freq <= 0.0 || ref_freq >= 0.5 * fs || !@numeric.is_finite(ref_freq) {
    raise @numeric.OutOfRange(
      "LockInAmplifier::new: ref_freq must be strictly in (0, fs/2)",
    )
  }
  let sos = butterworth_sos(lpf_order, lpf_cutoff, fs, kind=LowPass)
  let cps = ref_freq / fs
  let dtheta = @numeric.TAU * cps
  {
    cycles_per_sample: cps,
    lpf_i: SosFilter::new(sos),
    lpf_q: SosFilter::new(sos),
    phase_cycles: 0.0,
    dc: @math.cos(dtheta),
    ds: @math.sin(dtheta),
    cos_osc: 1.0,
    sin_osc: 0.0,
    step_count: 0,
    last_phase_cycles: 0.0,
  }
}

///|
/// Processes one input sample `x` and returns the demodulated `(i_ch, q_ch, amplitude, phase)`.
/// Uses a quadrature recurrence oscillator periodically resynced to the wrapped fractional
/// phase accumulator in `[0, 1)` every 1024 samples (or immediately if `phase_cycles` was
/// externally modified) to prevent long-run drift.
pub fn LockInAmplifier::step(
  self : LockInAmplifier,
  x : Double,
) -> LockInSample {
  if self.phase_cycles != self.last_phase_cycles {
    let theta = @numeric.TAU * self.phase_cycles
    self.cos_osc = @math.cos(theta)
    self.sin_osc = @math.sin(theta)
  }
  let c = self.cos_osc
  let s = self.sin_osc
  let next_phase = self.phase_cycles + self.cycles_per_sample
  let wrapped = next_phase - next_phase.floor()
  self.phase_cycles = wrapped
  self.last_phase_cycles = wrapped
  let next_step = self.step_count + 1
  self.step_count = next_step
  if (next_step & 1023) == 0 {
    let theta = @numeric.TAU * wrapped
    self.cos_osc = @math.cos(theta)
    self.sin_osc = @math.sin(theta)
  } else {
    self.cos_osc = c * self.dc - s * self.ds
    self.sin_osc = s * self.dc + c * self.ds
  }
  let mix_i = 2.0 * x * c
  let mix_q = -2.0 * x * s
  let i_ch = self.lpf_i.step(mix_i)
  let q_ch = self.lpf_q.step(mix_q)
  let amplitude = @numeric.hypot(i_ch, q_ch)
  let phase = @math.atan2(q_ch, i_ch)
  { i_ch, q_ch, amplitude, phase }
}

///|
/// Resets the internal phase accumulator and low-pass filter delay states.
pub fn LockInAmplifier::reset(self : LockInAmplifier) -> Unit {
  self.phase_cycles = 0.0
  self.last_phase_cycles = 0.0
  self.cos_osc = 1.0
  self.sin_osc = 0.0
  self.step_count = 0
  self.lpf_i.reset()
  self.lpf_q.reset()
}

///|
/// Batch quadrature lock-in demodulation result.
#derive(Debug)
pub(all) struct LockInResult {
  i_ch : Array[Double]
  q_ch : Array[Double]
  amplitude : Array[Double]
  phase : Array[Double]
}

///|
/// Batch zero-phase quadrature lock-in demodulation of `signal` at reference frequency `ref_freq`.
/// Uses `sosfiltfilt` on the mixed I and Q channels to eliminate filter group delay and
/// edge settling transients.
pub fn lock_in_demodulate(
  signal : Array[Double],
  ref_freq : Double,
  fs : Double,
  lpf_cutoff : Double,
  lpf_order? : Int = 4,
) -> LockInResult raise @numeric.NumericError {
  if fs <= 0.0 || !@numeric.is_finite(fs) {
    raise @numeric.InvalidInput("lock_in_demodulate: fs must be > 0")
  }
  if ref_freq <= 0.0 || ref_freq >= 0.5 * fs || !@numeric.is_finite(ref_freq) {
    raise @numeric.OutOfRange(
      "lock_in_demodulate: ref_freq must be strictly in (0, fs/2)",
    )
  }
  let sos = butterworth_sos(lpf_order, lpf_cutoff, fs, kind=LowPass)
  let n = signal.length()
  if n == 0 {
    return { i_ch: [], q_ch: [], amplitude: [], phase: [] }
  }
  let mix_i = Array::make(n, 0.0)
  let mix_q = Array::make(n, 0.0)
  let cps = ref_freq / fs
  let dtheta = @numeric.TAU * cps
  let dc = @math.cos(dtheta)
  let ds = @math.sin(dtheta)
  let mut c = 1.0
  let mut s = 0.0
  for k = 0; k < n; k = k + 1 {
    if k > 0 {
      if (k & 1023) == 0 {
        let cycles = cps * k.to_double()
        let theta = @numeric.TAU * (cycles - cycles.floor())
        c = @math.cos(theta)
        s = @math.sin(theta)
      } else {
        let cn = c * dc - s * ds
        let sn = s * dc + c * ds
        c = cn
        s = sn
      }
    }
    let xk = signal.unsafe_get(k)
    mix_i.unsafe_set(k, 2.0 * xk * c)
    mix_q.unsafe_set(k, -2.0 * xk * s)
  }
  let i_ch = sosfiltfilt(sos, mix_i)
  let q_ch = sosfiltfilt(sos, mix_q)
  let amplitude = Array::make(n, 0.0)
  let phase = Array::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    let iv = i_ch.unsafe_get(k)
    let qv = q_ch.unsafe_get(k)
    amplitude.unsafe_set(k, @numeric.hypot(iv, qv))
    phase.unsafe_set(k, @math.atan2(qv, iv))
  }
  { i_ch, q_ch, amplitude, phase }
}

///|
/// Total-order comparator placing `NaN` strictly after all non-NaN values so that
/// transient `NaN` samples never corrupt the sorted sliding-window invariant.
fn hampel_lt(a : Double, b : Double) -> Bool {
  a < b || (a == a && b != b)
}

///|
/// Total-order equality treating `NaN == NaN` for sliding-window bookkeeping.
fn hampel_eq(a : Double, b : Double) -> Bool {
  a == b || (a != a && b != b)
}

///|
/// Inserts `val` into sorted prefix `sorted[0..len-1]` using binary search + shift.
fn sorted_insert(sorted : FixedArray[Double], len : Int, val : Double) -> Unit {
  let mut lo = 0
  let mut hi = len
  while lo < hi {
    let mid = (lo + hi) >> 1
    if hampel_lt(sorted.unsafe_get(mid), val) {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  for k = len; k > lo; k = k - 1 {
    sorted.unsafe_set(k, sorted.unsafe_get(k - 1))
  }
  sorted.unsafe_set(lo, val)
}

///|
/// Finds index of `val` in sorted prefix `sorted[0..len-1]`.
fn sorted_find(sorted : FixedArray[Double], len : Int, val : Double) -> Int {
  let mut lo = 0
  let mut hi = len
  while lo < hi {
    let mid = (lo + hi) >> 1
    if hampel_lt(sorted.unsafe_get(mid), val) {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  if lo < len && hampel_eq(sorted.unsafe_get(lo), val) {
    return lo
  }
  for k = 0; k < len; k = k + 1 {
    if hampel_eq(sorted.unsafe_get(k), val) {
      return k
    }
  }
  len - 1
}

///|
/// Removes one occurrence of `val` from sorted prefix `sorted[0..len-1]`.
fn sorted_remove(sorted : FixedArray[Double], len : Int, val : Double) -> Unit {
  let pos = sorted_find(sorted, len, val)
  for k = pos; k < len - 1; k = k + 1 {
    sorted.unsafe_set(k, sorted.unsafe_get(k + 1))
  }
}

///|
/// Replaces one occurrence of `old_val` with `new_val` in sorted prefix `sorted[0..len-1]`
/// in a single minimal shift under the NaN-safe total order `hampel_lt`.
fn sorted_replace(
  sorted : FixedArray[Double],
  len : Int,
  old_val : Double,
  new_val : Double,
) -> Unit {
  if hampel_eq(old_val, new_val) {
    return
  }
  let old_pos = sorted_find(sorted, len, old_val)
  if hampel_lt(old_val, new_val) {
    let mut lo = old_pos + 1
    let mut hi = len
    while lo < hi {
      let mid = (lo + hi) >> 1
      if hampel_lt(sorted.unsafe_get(mid), new_val) {
        lo = mid + 1
      } else {
        hi = mid
      }
    }
    let target = lo - 1
    for k = old_pos; k < target; k = k + 1 {
      sorted.unsafe_set(k, sorted.unsafe_get(k + 1))
    }
    sorted.unsafe_set(target, new_val)
  } else {
    let mut lo = 0
    let mut hi = old_pos
    while lo < hi {
      let mid = (lo + hi) >> 1
      if hampel_lt(sorted.unsafe_get(mid), new_val) {
        lo = mid + 1
      } else {
        hi = mid
      }
    }
    let target = lo
    for k = old_pos; k > target; k = k - 1 {
      sorted.unsafe_set(k, sorted.unsafe_get(k - 1))
    }
    sorted.unsafe_set(target, new_val)
  }
}

///|
/// Computes exact `(median, mad)` of a sorted prefix `sorted[0..len-1]` (`len >= 1`)
/// in `O(len / 2)` time and zero extra memory using two-pointer bitonic merging around `med`.
fn median_and_mad_sorted(
  sorted : FixedArray[Double],
  len : Int,
) -> (Double, Double) {
  let mid = len >> 1
  if (len & 1) == 1 {
    let med = sorted.unsafe_get(mid)
    if mid == 0 {
      return (med, 0.0)
    }
    let mut l = mid - 1
    let mut r = mid + 1
    let mut curr = 0.0
    for _step = 0; _step < mid; _step = _step + 1 {
      if l < 0 {
        curr = sorted.unsafe_get(r) - med
        r += 1
      } else if r >= len {
        curr = med - sorted.unsafe_get(l)
        l -= 1
      } else {
        let dl = med - sorted.unsafe_get(l)
        let dr = sorted.unsafe_get(r) - med
        if dl <= dr {
          curr = dl
          l -= 1
        } else {
          curr = dr
          r += 1
        }
      }
    }
    (med, curr)
  } else {
    let med = 0.5 * (sorted.unsafe_get(mid - 1) + sorted.unsafe_get(mid))
    let mut l = mid - 1
    let mut r = mid
    let mut prev = 0.0
    let mut curr = 0.0
    for _step = 0; _step <= mid; _step = _step + 1 {
      prev = curr
      if l < 0 {
        curr = sorted.unsafe_get(r) - med
        r += 1
      } else if r >= len {
        curr = med - sorted.unsafe_get(l)
        l -= 1
      } else {
        let dl = med - sorted.unsafe_get(l)
        let dr = sorted.unsafe_get(r) - med
        if dl <= dr {
          curr = dl
          l -= 1
        } else {
          curr = dr
          r += 1
        }
      }
    }
    (med, 0.5 * (prev + curr))
  }
}

///|
/// Batch Hampel outlier/spike rejection filter using sliding-window median and
/// `1.4826 * MAD` scale estimator.
/// Returns `(cleaned_signal, spike_indices)`.
pub fn hampel_filter(
  xs : Array[Double],
  half_window? : Int = 3,
  n_sigma? : Double = 3.0,
) -> (Array[Double], Array[Int]) raise @numeric.NumericError {
  if half_window < 1 {
    raise @numeric.InvalidInput("hampel_filter: half_window must be >= 1")
  }
  if n_sigma < 0.0 || !@numeric.is_finite(n_sigma) {
    raise @numeric.InvalidInput(
      "hampel_filter: n_sigma must be finite and >= 0",
    )
  }
  let n = xs.length()
  if n == 0 {
    return ([], [])
  }
  let max_win = 2 * half_window + 1
  let sorted = FixedArray::make(max_win, 0.0)
  let cleaned = Array::make(n, 0.0)
  let spikes : Array[Int] = []
  let scale_factor = 1.4826 * n_sigma
  // Initialize window [0 .. init_hi]
  let mut prev_lo = 0
  let mut prev_hi = @cmp.minimum(n - 1, half_window)
  let mut wlen = 0
  for k = 0; k <= prev_hi; k = k + 1 {
    sorted_insert(sorted, wlen, xs.unsafe_get(k))
    wlen += 1
  }
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      let lo = @cmp.maximum(0, i - half_window)
      let hi = @cmp.minimum(n - 1, i + half_window)
      if lo > prev_lo && hi > prev_hi {
        sorted_replace(sorted, wlen, xs.unsafe_get(prev_lo), xs.unsafe_get(hi))
      } else if hi > prev_hi {
        sorted_insert(sorted, wlen, xs.unsafe_get(hi))
        wlen += 1
      } else if lo > prev_lo {
        sorted_remove(sorted, wlen, xs.unsafe_get(prev_lo))
        wlen -= 1
      }
      prev_lo = lo
      prev_hi = hi
    }
    let (med, mad) = median_and_mad_sorted(sorted, wlen)
    let xi = xs.unsafe_get(i)
    if (xi - med).abs() > scale_factor * mad {
      cleaned.unsafe_set(i, med)
      spikes.push(i)
    } else {
      cleaned.unsafe_set(i, xi)
    }
  }
  (cleaned, spikes)
}

///|
/// Streaming causal Hampel outlier/spike rejection filter with fixed circular buffer
/// and zero per-sample heap allocations.
pub struct HampelFilter {
  window_size : Int
  n_sigma : Double
  ring : FixedArray[Double]
  work : FixedArray[Double]
  mut head : Int
  mut count : Int
}

///|
/// Creates a streaming `HampelFilter` with sliding window length `window_size >= 1`.
pub fn HampelFilter::new(
  window_size : Int,
  n_sigma? : Double = 3.0,
) -> HampelFilter raise @numeric.NumericError {
  if window_size < 1 {
    raise @numeric.InvalidInput("HampelFilter::new: window_size must be >= 1")
  }
  if n_sigma < 0.0 || !@numeric.is_finite(n_sigma) {
    raise @numeric.InvalidInput(
      "HampelFilter::new: n_sigma must be finite and >= 0",
    )
  }
  {
    window_size,
    n_sigma,
    ring: FixedArray::make(window_size, 0.0),
    work: FixedArray::make(window_size, 0.0),
    head: 0,
    count: 0,
  }
}

///|
/// Processes one streaming sample `x` and returns `(filtered_value, is_spike)`.
pub fn HampelFilter::step(self : HampelFilter, x : Double) -> (Double, Bool) {
  let w = self.window_size
  if self.count < w {
    self.ring.unsafe_set(self.head, x)
    self.head = (self.head + 1) % w
    sorted_insert(self.work, self.count, x)
    self.count += 1
  } else {
    let old = self.ring.unsafe_get(self.head)
    self.ring.unsafe_set(self.head, x)
    self.head = (self.head + 1) % w
    sorted_replace(self.work, w, old, x)
  }
  if self.count < 3 {
    return (x, false)
  }
  let (med, mad) = median_and_mad_sorted(self.work, self.count)
  if (x - med).abs() > 1.4826 * self.n_sigma * mad {
    (med, true)
  } else {
    (x, false)
  }
}

///|
/// Resets the sliding window buffer to empty.
pub fn HampelFilter::reset(self : HampelFilter) -> Unit {
  self.head = 0
  self.count = 0
}

///|
/// Wraps an angle in radians to `[-pi, pi]`.
fn wrap_to_pi(angle : Double) -> Double {
  let tau = @numeric.TAU
  let pi = @numeric.PI
  let mut w = angle - tau * ((angle + pi) / tau).floor()
  if w > pi {
    w -= tau
  } else if w < -pi {
    w += tau
  }
  w
}

///|
/// Reusable 1D orthonormal DCT-II / IDCT-II plan supporting arbitrary length `n >= 1`:
/// - Power-of-2 (`n >= 4`): half-length `@fft.FftPlan` + precomputed rfft & Makhoul twiddles
/// - Non-power-of-2: Bluestein `@fft.FftPlan` + precomputed chirp & Makhoul twiddles
/// Performs zero heap allocations and zero trig calls during repeated transforms.
priv struct DctPlan1D {
  n : Int
  is_pow2 : Bool
  plan : @fft.FftPlan
  m : Int
  rfft_c : FixedArray[Double]
  rfft_s : FixedArray[Double]
  dct_c : FixedArray[Double]
  dct_s : FixedArray[Double]
  w_re : FixedArray[Double]
  w_im : FixedArray[Double]
  bh_re : FixedArray[Double]
  bh_im : FixedArray[Double]
  v_buf : FixedArray[Double]
  spec_re : FixedArray[Double]
  spec_im : FixedArray[Double]
  work_re : FixedArray[Double]
  work_im : FixedArray[Double]
  scale0 : Double
  scalek : Double
  iscale0 : Double
  iscalek : Double
}

///|
fn DctPlan1D::new(n : Int) -> DctPlan1D raise @numeric.NumericError {
  let empty : FixedArray[Double] = []
  let nf = n.to_double()
  let scale0 = 2.0 / (4.0 * nf).sqrt()
  let scalek = 2.0 / (2.0 * nf).sqrt()
  let iscale0 = 0.5 * (4.0 * nf).sqrt()
  let iscalek = 0.5 * (2.0 * nf).sqrt()
  if n <= 2 {
    let plan = @fft.FftPlan::new(1)
    return {
      n,
      is_pow2: true,
      plan,
      m: 1,
      rfft_c: empty,
      rfft_s: empty,
      dct_c: empty,
      dct_s: empty,
      w_re: empty,
      w_im: empty,
      bh_re: empty,
      bh_im: empty,
      v_buf: empty,
      spec_re: empty,
      spec_im: empty,
      work_re: empty,
      work_im: empty,
      scale0,
      scalek,
      iscale0,
      iscalek,
    }
  }
  let pair_lim = (n - 1) / 2
  let dct_c = FixedArray::make(pair_lim + 1, 1.0)
  let dct_s = FixedArray::make(pair_lim + 1, 0.0)
  let ang_step = @numeric.PI / (2 * n).to_double()
  for k = 1; k <= pair_lim; k = k + 1 {
    let a = ang_step * k.to_double()
    dct_c.unsafe_set(k, @math.cos(a))
    dct_s.unsafe_set(k, @math.sin(a))
  }
  let half = n / 2 + 1
  if is_pow2_sig(n) {
    let mh = n >> 1
    let plan = @fft.FftPlan::new(mh)
    let (rfft_c, rfft_s) = build_rfft_twiddles(n)
    {
      n,
      is_pow2: true,
      plan,
      m: mh,
      rfft_c,
      rfft_s,
      dct_c,
      dct_s,
      w_re: empty,
      w_im: empty,
      bh_re: empty,
      bh_im: empty,
      v_buf: FixedArray::make(n, 0.0),
      spec_re: FixedArray::make(half, 0.0),
      spec_im: FixedArray::make(half, 0.0),
      work_re: FixedArray::make(mh, 0.0),
      work_im: FixedArray::make(mh, 0.0),
      scale0,
      scalek,
      iscale0,
      iscalek,
    }
  } else {
    let m = @fft.next_pow2(2 * n - 1)
    let plan = @fft.FftPlan::new(m)
    let w_re = FixedArray::make(n, 0.0)
    let w_im = FixedArray::make(n, 0.0)
    let bh_re = FixedArray::make(m, 0.0)
    let bh_im = FixedArray::make(m, 0.0)
    let two_n = (2 * n).to_int64()
    let pi_over_n = @numeric.PI / nf
    w_re.unsafe_set(0, 1.0)
    w_im.unsafe_set(0, 0.0)
    bh_re.unsafe_set(0, 1.0)
    bh_im.unsafe_set(0, 0.0)
    for j = 1; j < n; j = j + 1 {
      let j64 = j.to_int64()
      let sq_mod = ((j64 * j64) % two_n).to_double()
      let ang = pi_over_n * sq_mod
      let c = @math.cos(ang)
      let s = @math.sin(ang)
      w_re.unsafe_set(j, c)
      w_im.unsafe_set(j, -s)
      bh_re.unsafe_set(j, c)
      bh_im.unsafe_set(j, s)
      bh_re.unsafe_set(m - j, c)
      bh_im.unsafe_set(m - j, s)
    }
    plan.transform_split_in_place(bh_re, bh_im, inverse=false)
    {
      n,
      is_pow2: false,
      plan,
      m,
      rfft_c: empty,
      rfft_s: empty,
      dct_c,
      dct_s,
      w_re,
      w_im,
      bh_re,
      bh_im,
      v_buf: FixedArray::make(n, 0.0),
      spec_re: FixedArray::make(n, 0.0),
      spec_im: FixedArray::make(n, 0.0),
      work_re: FixedArray::make(m, 0.0),
      work_im: FixedArray::make(m, 0.0),
      scale0,
      scalek,
      iscale0,
      iscalek,
    }
  }
}

///|
fn DctPlan1D::bluestein_exec(
  self : DctPlan1D,
  re : FixedArray[Double],
  im : FixedArray[Double],
  inverse : Bool,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  let m = self.m
  let w_re = self.w_re
  let w_im = self.w_im
  let a_re = self.work_re
  let a_im = self.work_im
  let bh_re = self.bh_re
  let bh_im = self.bh_im
  if inverse {
    for j = 0; j < n; j = j + 1 {
      let xr = re.unsafe_get(j)
      let xi = -im.unsafe_get(j)
      let wr = w_re.unsafe_get(j)
      let wi = w_im.unsafe_get(j)
      a_re.unsafe_set(j, xr * wr - xi * wi)
      a_im.unsafe_set(j, xr * wi + xi * wr)
    }
  } else {
    for j = 0; j < n; j = j + 1 {
      let xr = re.unsafe_get(j)
      let xi = im.unsafe_get(j)
      let wr = w_re.unsafe_get(j)
      let wi = w_im.unsafe_get(j)
      a_re.unsafe_set(j, xr * wr - xi * wi)
      a_im.unsafe_set(j, xr * wi + xi * wr)
    }
  }
  for j = n; j < m; j = j + 1 {
    a_re.unsafe_set(j, 0.0)
    a_im.unsafe_set(j, 0.0)
  }
  self.plan.transform_split_in_place(a_re, a_im, inverse=false)
  for j = 0; j < m; j = j + 1 {
    let ar = a_re.unsafe_get(j)
    let ai = a_im.unsafe_get(j)
    let br = bh_re.unsafe_get(j)
    let bi = bh_im.unsafe_get(j)
    a_re.unsafe_set(j, ar * br - ai * bi)
    a_im.unsafe_set(j, ar * bi + ai * br)
  }
  self.plan.transform_split_in_place(a_re, a_im, inverse=true)
  if inverse {
    let inv_n = 1.0 / n.to_double()
    for k = 0; k < n; k = k + 1 {
      let cr = a_re.unsafe_get(k)
      let ci = a_im.unsafe_get(k)
      let wr = w_re.unsafe_get(k)
      let wi = w_im.unsafe_get(k)
      re.unsafe_set(k, (cr * wr - ci * wi) * inv_n)
      im.unsafe_set(k, -(cr * wi + ci * wr) * inv_n)
    }
  } else {
    for k = 0; k < n; k = k + 1 {
      let cr = a_re.unsafe_get(k)
      let ci = a_im.unsafe_get(k)
      let wr = w_re.unsafe_get(k)
      let wi = w_im.unsafe_get(k)
      re.unsafe_set(k, cr * wr - ci * wi)
      im.unsafe_set(k, cr * wi + ci * wr)
    }
  }
}

///|
/// In-place orthonormal forward DCT-II on strided slice `data[offset + i * stride]`.
fn DctPlan1D::dct_in_place(
  self : DctPlan1D,
  data : FixedArray[Double],
  offset : Int,
  stride : Int,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if n <= 1 {
    return
  }
  if n == 2 {
    let x0 = data.unsafe_get(offset)
    let x1 = data.unsafe_get(offset + stride)
    let s = 0.5 * @numeric.SQRT_2
    data.unsafe_set(offset, (x0 + x1) * s)
    data.unsafe_set(offset + stride, (x0 - x1) * s)
    return
  }
  let v = self.v_buf
  let spec_re = self.spec_re
  let spec_im = self.spec_im
  let even_cnt = (n + 1) >> 1
  let odd_cnt = n >> 1
  let two_stride = stride << 1
  if self.is_pow2 {
    for m = 0; m < even_cnt; m = m + 1 {
      v.unsafe_set(m, data.unsafe_get(offset + m * two_stride))
    }
    for m = 0; m < odd_cnt; m = m + 1 {
      v.unsafe_set(n - 1 - m, data.unsafe_get(offset + m * two_stride + stride))
    }
    rfft_pow2_split(
      self.plan,
      self.rfft_c,
      self.rfft_s,
      v,
      n,
      spec_re,
      spec_im,
      self.work_re,
      self.work_im,
    )
  } else {
    for m = 0; m < even_cnt; m = m + 1 {
      spec_re.unsafe_set(m, data.unsafe_get(offset + m * two_stride))
      spec_im.unsafe_set(m, 0.0)
    }
    for m = 0; m < odd_cnt; m = m + 1 {
      spec_re.unsafe_set(
        n - 1 - m,
        data.unsafe_get(offset + m * two_stride + stride),
      )
      spec_im.unsafe_set(n - 1 - m, 0.0)
    }
    self.bluestein_exec(spec_re, spec_im, false)
  }
  let dct_c = self.dct_c
  let dct_s = self.dct_s
  let scalek = self.scalek
  data.unsafe_set(offset, self.scale0 * spec_re.unsafe_get(0))
  let pair_lim = (n - 1) / 2
  for k = 1; k <= pair_lim; k = k + 1 {
    let ck = dct_c.unsafe_get(k)
    let sk = dct_s.unsafe_get(k)
    let vr = spec_re.unsafe_get(k)
    let vi = spec_im.unsafe_get(k)
    data.unsafe_set(offset + k * stride, scalek * (ck * vr + sk * vi))
    data.unsafe_set(offset + (n - k) * stride, scalek * (sk * vr - ck * vi))
  }
  if (n & 1) == 0 {
    let mid = n >> 1
    data.unsafe_set(
      offset + mid * stride,
      scalek * (0.5 * @numeric.SQRT_2) * spec_re.unsafe_get(mid),
    )
  }
}

///|
/// In-place orthonormal inverse DCT-II (DCT-III) on strided slice `data[offset + i * stride]`.
fn DctPlan1D::idct_in_place(
  self : DctPlan1D,
  data : FixedArray[Double],
  offset : Int,
  stride : Int,
) -> Unit raise @numeric.NumericError {
  let n = self.n
  if n <= 1 {
    return
  }
  if n == 2 {
    let y0 = data.unsafe_get(offset)
    let y1 = data.unsafe_get(offset + stride)
    let s = 0.5 * @numeric.SQRT_2
    data.unsafe_set(offset, (y0 + y1) * s)
    data.unsafe_set(offset + stride, (y0 - y1) * s)
    return
  }
  let spec_re = self.spec_re
  let spec_im = self.spec_im
  let dct_c = self.dct_c
  let dct_s = self.dct_s
  let iscalek = self.iscalek
  spec_re.unsafe_set(0, self.iscale0 * data.unsafe_get(offset))
  spec_im.unsafe_set(0, 0.0)
  let pair_lim = (n - 1) / 2
  if self.is_pow2 {
    for k = 1; k <= pair_lim; k = k + 1 {
      let ck = dct_c.unsafe_get(k)
      let sk = dct_s.unsafe_get(k)
      let yk = data.unsafe_get(offset + k * stride) * iscalek
      let ynk = data.unsafe_get(offset + (n - k) * stride) * iscalek
      spec_re.unsafe_set(k, ck * yk + sk * ynk)
      spec_im.unsafe_set(k, sk * yk - ck * ynk)
    }
    let mid = n >> 1
    spec_re.unsafe_set(
      mid,
      iscalek * @numeric.SQRT_2 * data.unsafe_get(offset + mid * stride),
    )
    spec_im.unsafe_set(mid, 0.0)
    let v = self.v_buf
    irfft_pow2_split(
      self.plan,
      self.rfft_c,
      self.rfft_s,
      spec_re,
      spec_im,
      n,
      v,
      self.work_re,
      self.work_im,
    )
    let even_cnt = (n + 1) >> 1
    let odd_cnt = n >> 1
    let two_stride = stride << 1
    for m = 0; m < even_cnt; m = m + 1 {
      data.unsafe_set(offset + m * two_stride, v.unsafe_get(m))
    }
    for m = 0; m < odd_cnt; m = m + 1 {
      data.unsafe_set(offset + m * two_stride + stride, v.unsafe_get(n - 1 - m))
    }
  } else {
    for k = 1; k <= pair_lim; k = k + 1 {
      let ck = dct_c.unsafe_get(k)
      let sk = dct_s.unsafe_get(k)
      let yk = data.unsafe_get(offset + k * stride) * iscalek
      let ynk = data.unsafe_get(offset + (n - k) * stride) * iscalek
      let sr = ck * yk + sk * ynk
      let si = sk * yk - ck * ynk
      spec_re.unsafe_set(k, sr)
      spec_im.unsafe_set(k, si)
      spec_re.unsafe_set(n - k, sr)
      spec_im.unsafe_set(n - k, -si)
    }
    if (n & 1) == 0 {
      let mid = n >> 1
      spec_re.unsafe_set(
        mid,
        iscalek * @numeric.SQRT_2 * data.unsafe_get(offset + mid * stride),
      )
      spec_im.unsafe_set(mid, 0.0)
    }
    self.bluestein_exec(spec_re, spec_im, true)
    let even_cnt = (n + 1) >> 1
    let odd_cnt = n >> 1
    let two_stride = stride << 1
    for m = 0; m < even_cnt; m = m + 1 {
      data.unsafe_set(offset + m * two_stride, spec_re.unsafe_get(m))
    }
    for m = 0; m < odd_cnt; m = m + 1 {
      data.unsafe_set(
        offset + m * two_stride + stride,
        spec_re.unsafe_get(n - 1 - m),
      )
    }
  }
}

///|
/// Exact 2D unweighted least-squares phase unwrapping via DCT-II Poisson solver
/// (Ghiglia & Romero 1994).
///
/// Solves the discrete Neumann Poisson equation
/// `Delta_2D phi = div(wrap(grad(psi)))` in O(MN log(MN)) time using a flat
/// contiguous buffer and precomputed 1D DCT plans.
/// Recovers smooth 2D phase surfaces (ramps, Gaussians, interferograms) wrapped to `[-pi, pi]`
/// to machine precision (`< 1e-10`), anchored so `unwrapped[0, 0] == wrapped[0, 0]`.
pub fn unwrap_phase_2d(
  wrapped : @matrix.Matrix,
) -> @matrix.Matrix raise @numeric.NumericError {
  let rows = wrapped.rows()
  let cols = wrapped.cols()
  if rows == 0 || cols == 0 {
    raise @numeric.InvalidInput("unwrap_phase_2d: empty matrix")
  }
  if rows == 1 && cols == 1 {
    return wrapped.copy()
  }
  let w_raw = wrapped.raw_data()
  let out = @matrix.Matrix::zeros(rows, cols)
  let data = out.raw_data()
  // Step 1: Compute discrete divergence rho[i, j] directly into flat output buffer
  for i = 0; i < rows - 1; i = i + 1 {
    let r0 = i * cols
    let r1 = r0 + cols
    for j = 0; j < cols; j = j + 1 {
      let diff = wrap_to_pi(w_raw.unsafe_get(r1 + j) - w_raw.unsafe_get(r0 + j))
      data.unsafe_set(r0 + j, data.unsafe_get(r0 + j) + diff)
      data.unsafe_set(r1 + j, data.unsafe_get(r1 + j) - diff)
    }
  }
  for i = 0; i < rows; i = i + 1 {
    let r0 = i * cols
    for j = 0; j < cols - 1; j = j + 1 {
      let diff = wrap_to_pi(
        w_raw.unsafe_get(r0 + j + 1) - w_raw.unsafe_get(r0 + j),
      )
      data.unsafe_set(r0 + j, data.unsafe_get(r0 + j) + diff)
      data.unsafe_set(r0 + j + 1, data.unsafe_get(r0 + j + 1) - diff)
    }
  }
  // Step 2: Forward 2D orthonormal DCT-II in-place (rows then columns)
  let plan_c = DctPlan1D::new(cols)
  let plan_r = if rows == cols { plan_c } else { DctPlan1D::new(rows) }
  for i = 0; i < rows; i = i + 1 {
    plan_c.dct_in_place(data, i * cols, 1)
  }
  for j = 0; j < cols; j = j + 1 {
    plan_r.dct_in_place(data, j, cols)
  }
  // Step 3: Divide by exact Neumann Laplacian eigenvalues
  // lambda[p, q] = -4*(sin^2(pi*p/(2M)) + sin^2(pi*q/(2N)))
  let sin2_r = FixedArray::makei(rows, fn(p) {
    let s = @math.sin(@numeric.PI * p.to_double() / (2 * rows).to_double())
    s * s
  })
  let sin2_c = FixedArray::makei(cols, fn(q) {
    let s = @math.sin(@numeric.PI * q.to_double() / (2 * cols).to_double())
    s * s
  })
  data.unsafe_set(0, 0.0)
  for p = 0; p < rows; p = p + 1 {
    let sr = sin2_r.unsafe_get(p)
    let r0 = p * cols
    let q_start = if p == 0 { 1 } else { 0 }
    for q = q_start; q < cols; q = q + 1 {
      let denom = -4.0 * (sr + sin2_c.unsafe_get(q))
      data.unsafe_set(r0 + q, data.unsafe_get(r0 + q) / denom)
    }
  }
  // Step 4: Inverse 2D orthonormal DCT-II in-place (columns then rows)
  for j = 0; j < cols; j = j + 1 {
    plan_r.idct_in_place(data, j, cols)
  }
  for i = 0; i < rows; i = i + 1 {
    plan_c.idct_in_place(data, i * cols, 1)
  }
  // Anchor additive constant to wrapped[0, 0]
  let offset = w_raw.unsafe_get(0) - data.unsafe_get(0)
  let total = rows * cols
  for idx = 0; idx < total; idx = idx + 1 {
    data.unsafe_set(idx, data.unsafe_get(idx) + offset)
  }
  out
}
