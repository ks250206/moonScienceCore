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
/// Filters an array of samples sequentially, updating and preserving internal delay states.
pub fn SosFilter::filter_array(
  self : SosFilter,
  xs : Array[Double],
) -> Array[Double] {
  let n = xs.length()
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, self.step(xs.unsafe_get(i)))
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
  for i = 0; i < padlen; i = i + 1 {
    padded[i] = 2.0 * xs[0] - xs[padlen - i]
  }
  for i = 0; i < n; i = i + 1 {
    padded[padlen + i] = xs[i]
  }
  for i = 0; i < padlen; i = i + 1 {
    padded[padlen + n + i] = 2.0 * xs[n - 1] - xs[n - 2 - i]
  }
  let (zi1, zi2) = compute_sos_zi(sections)
  let flt = SosFilter::new(sections)
  // Forward pass initialized at padded[0]
  let x0 = padded[0]
  for s = 0; s < s_len; s = s + 1 {
    flt.z1.unsafe_set(s, zi1.unsafe_get(s) * x0)
    flt.z2.unsafe_set(s, zi2.unsafe_get(s) * x0)
  }
  let fwd = flt.filter_array(padded)
  // Backward pass initialized at fwd[total - 1]
  let y_last = fwd[total - 1]
  for s = 0; s < s_len; s = s + 1 {
    flt.z1.unsafe_set(s, zi1.unsafe_get(s) * y_last)
    flt.z2.unsafe_set(s, zi2.unsafe_get(s) * y_last)
  }
  let bwd = Array::make(total, 0.0)
  for i = 0; i < total; i = i + 1 {
    bwd[i] = flt.step(fwd[total - 1 - i])
  }
  Array::makei(n, fn(i) { bwd[total - 1 - (padlen + i)] })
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
  {
    cycles_per_sample: ref_freq / fs,
    lpf_i: SosFilter::new(sos),
    lpf_q: SosFilter::new(sos),
    phase_cycles: 0.0,
  }
}

///|
/// Processes one input sample `x` and returns the demodulated `(i_ch, q_ch, amplitude, phase)`.
/// Uses a wrapped fractional phase accumulator in `[0, 1)` to prevent long-run phase drift.
pub fn LockInAmplifier::step(
  self : LockInAmplifier,
  x : Double,
) -> LockInSample {
  let theta = @numeric.TAU * self.phase_cycles
  let next_phase = self.phase_cycles + self.cycles_per_sample
  self.phase_cycles = next_phase - next_phase.floor()
  let mix_i = 2.0 * x * @math.cos(theta)
  let mix_q = -2.0 * x * @math.sin(theta)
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
  for k = 0; k < n; k = k + 1 {
    let cycles = cps * k.to_double()
    let theta = @numeric.TAU * (cycles - cycles.floor())
    let xk = signal.unsafe_get(k)
    mix_i.unsafe_set(k, 2.0 * xk * @math.cos(theta))
    mix_q.unsafe_set(k, -2.0 * xk * @math.sin(theta))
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
/// Zero-allocation in-place sort of `buf[0..len-1]` (insertion sort for small `len`,
/// heapsort for larger `len`).
fn sort_fixed_prefix(buf : FixedArray[Double], len : Int) -> Unit {
  if len <= 16 {
    for i = 1; i < len; i = i + 1 {
      let key = buf.unsafe_get(i)
      let mut j = i - 1
      while j >= 0 && buf.unsafe_get(j) > key {
        buf.unsafe_set(j + 1, buf.unsafe_get(j))
        j -= 1
      }
      buf.unsafe_set(j + 1, key)
    }
    return
  }
  // Build max-heap
  let mut start = len / 2 - 1
  while start >= 0 {
    let mut root = start
    while true {
      let left = 2 * root + 1
      if left >= len {
        break
      }
      let mut swap_idx = root
      if buf.unsafe_get(swap_idx) < buf.unsafe_get(left) {
        swap_idx = left
      }
      let right = left + 1
      if right < len && buf.unsafe_get(swap_idx) < buf.unsafe_get(right) {
        swap_idx = right
      }
      if swap_idx == root {
        break
      }
      let tmp = buf.unsafe_get(root)
      buf.unsafe_set(root, buf.unsafe_get(swap_idx))
      buf.unsafe_set(swap_idx, tmp)
      root = swap_idx
    }
    start -= 1
  }
  // Extract elements
  let mut end = len - 1
  while end > 0 {
    let tmp = buf.unsafe_get(end)
    buf.unsafe_set(end, buf.unsafe_get(0))
    buf.unsafe_set(0, tmp)
    let mut root = 0
    while true {
      let left = 2 * root + 1
      if left >= end {
        break
      }
      let mut swap_idx = root
      if buf.unsafe_get(swap_idx) < buf.unsafe_get(left) {
        swap_idx = left
      }
      let right = left + 1
      if right < end && buf.unsafe_get(swap_idx) < buf.unsafe_get(right) {
        swap_idx = right
      }
      if swap_idx == root {
        break
      }
      let t2 = buf.unsafe_get(root)
      buf.unsafe_set(root, buf.unsafe_get(swap_idx))
      buf.unsafe_set(swap_idx, t2)
      root = swap_idx
    }
    end -= 1
  }
}

///|
/// Computes median of a sorted prefix `buf[0..len-1]` (`len >= 1`).
fn median_sorted(buf : FixedArray[Double], len : Int) -> Double {
  let mid = len >> 1
  if (len & 1) == 1 {
    buf.unsafe_get(mid)
  } else {
    0.5 * (buf.unsafe_get(mid - 1) + buf.unsafe_get(mid))
  }
}

///|
/// Computes `(median, mad)` of `vals[0..len-1]` in-place using `work[0..len-1]`.
fn median_and_mad(
  vals : FixedArray[Double],
  work : FixedArray[Double],
  len : Int,
) -> (Double, Double) {
  for i = 0; i < len; i = i + 1 {
    work.unsafe_set(i, vals.unsafe_get(i))
  }
  sort_fixed_prefix(work, len)
  let med = median_sorted(work, len)
  for i = 0; i < len; i = i + 1 {
    work.unsafe_set(i, (vals.unsafe_get(i) - med).abs())
  }
  sort_fixed_prefix(work, len)
  let mad = median_sorted(work, len)
  (med, mad)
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
  let vals = FixedArray::make(max_win, 0.0)
  let work = FixedArray::make(max_win, 0.0)
  let cleaned = Array::make(n, 0.0)
  let spikes : Array[Int] = []
  let scale_factor = 1.4826 * n_sigma
  for i = 0; i < n; i = i + 1 {
    let lo = @cmp.maximum(0, i - half_window)
    let hi = @cmp.minimum(n - 1, i + half_window)
    let wlen = hi - lo + 1
    for k = 0; k < wlen; k = k + 1 {
      vals.unsafe_set(k, xs.unsafe_get(lo + k))
    }
    let (med, mad) = median_and_mad(vals, work, wlen)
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
  self.ring.unsafe_set(self.head, x)
  self.head = (self.head + 1) % self.window_size
  if self.count < self.window_size {
    self.count += 1
  }
  if self.count < 3 {
    return (x, false)
  }
  let (med, mad) = median_and_mad(self.ring, self.work, self.count)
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
/// Exact 2D unweighted least-squares phase unwrapping via DCT-II Poisson solver
/// (Ghiglia & Romero 1994).
///
/// Solves the discrete Neumann Poisson equation
/// `Delta_2D phi = div(wrap(grad(psi)))` in O(MN log(MN)) time using `@fft.dct` / `@fft.idct`.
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
  // Step 1: Compute discrete divergence rho[i, j] = (dx[i, j] - dx[i-1, j]) + (dy[i, j] - dy[i, j-1])
  // with zero Neumann boundary fluxes (dx[-1, j] = dx[M-1, j] = dy[i, -1] = dy[i, N-1] = 0).
  let rho_rows : Array[Array[Double]] = Array::makei(rows, fn(_) {
    Array::make(cols, 0.0)
  })
  // Vertical (row) wrapped differences
  for i = 0; i < rows - 1; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let diff = wrap_to_pi(
        wrapped.unsafe_get(i + 1, j) - wrapped.unsafe_get(i, j),
      )
      rho_rows[i][j] += diff
      rho_rows[i + 1][j] -= diff
    }
  }
  // Horizontal (col) wrapped differences
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols - 1; j = j + 1 {
      let diff = wrap_to_pi(
        wrapped.unsafe_get(i, j + 1) - wrapped.unsafe_get(i, j),
      )
      rho_rows[i][j] += diff
      rho_rows[i][j + 1] -= diff
    }
  }
  // Step 2: Forward 2D DCT-II (rows then columns, orthonormal)
  let dct_rows : Array[Array[Double]] = Array::makei(rows, fn(i) {
    @fft.dct(rho_rows[i], ortho=true)
  })
  let dct_2d : Array[Array[Double]] = Array::makei(rows, fn(_) {
    Array::make(cols, 0.0)
  })
  let col_buf = Array::make(rows, 0.0)
  for j = 0; j < cols; j = j + 1 {
    for i = 0; i < rows; i = i + 1 {
      col_buf[i] = dct_rows[i][j]
    }
    let col_dct = @fft.dct(col_buf, ortho=true)
    for i = 0; i < rows; i = i + 1 {
      dct_2d[i][j] = col_dct[i]
    }
  }
  // Step 3: Divide by exact Neumann Laplacian eigenvalues
  // lambda[p, q] = 2*cos(pi*p/M) + 2*cos(pi*q/N) - 4 = -4*(sin^2(pi*p/(2M)) + sin^2(pi*q/(2N)))
  let sin2_r = FixedArray::makei(rows, fn(p) {
    let s = @math.sin(@numeric.PI * p.to_double() / (2 * rows).to_double())
    s * s
  })
  let sin2_c = FixedArray::makei(cols, fn(q) {
    let s = @math.sin(@numeric.PI * q.to_double() / (2 * cols).to_double())
    s * s
  })
  dct_2d[0][0] = 0.0
  for p = 0; p < rows; p = p + 1 {
    let sr = sin2_r.unsafe_get(p)
    for q = 0; q < cols; q = q + 1 {
      if p == 0 && q == 0 {
        continue
      }
      let denom = -4.0 * (sr + sin2_c.unsafe_get(q))
      dct_2d[p][q] = dct_2d[p][q] / denom
    }
  }
  // Step 4: Inverse 2D DCT-II (columns then rows, orthonormal)
  let idct_cols : Array[Array[Double]] = Array::makei(rows, fn(_) {
    Array::make(cols, 0.0)
  })
  for j = 0; j < cols; j = j + 1 {
    for i = 0; i < rows; i = i + 1 {
      col_buf[i] = dct_2d[i][j]
    }
    let col_rec = @fft.idct(col_buf, ortho=true)
    for i = 0; i < rows; i = i + 1 {
      idct_cols[i][j] = col_rec[i]
    }
  }
  let out = @matrix.Matrix::zeros(rows, cols)
  let phi_rows : Array[Array[Double]] = Array::makei(rows, fn(i) {
    @fft.idct(idct_cols[i], ortho=true)
  })
  // Anchor additive constant to wrapped[0, 0]
  let offset = wrapped.unsafe_get(0, 0) - phi_rows[0][0]
  for i = 0; i < rows; i = i + 1 {
    let row_i = phi_rows[i]
    for j = 0; j < cols; j = j + 1 {
      out.unsafe_set(i, j, row_i[j] + offset)
    }
  }
  out
}
