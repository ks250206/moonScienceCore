///|
/// Scientific random number generation: Xoshiro256** PRNG, continuous/discrete distributions
/// (Uniform, Normal, Exponential, Gamma, Beta, Poisson, Bernoulli), Latin Hypercube Sampling,
/// and low-discrepancy Sobol quasi-random sequences.

///|
/// SplitMix64 helper for seeding Xoshiro256** from a single 64-bit seed.
fn splitmix64(state : Ref[UInt64]) -> UInt64 {
  state.val = state.val + 0x9e3779b97f4a7c15UL
  let mut z = state.val
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL
  z ^ (z >> 31)
}

///|
fn rotl64(x : UInt64, k : Int) -> UInt64 {
  (x << k) | (x >> (64 - k))
}

///|
/// Seeded deterministic Xoshiro256** PRNG with cached Box-Muller spare normal variate.
pub struct Rng {
  mut s0 : UInt64
  mut s1 : UInt64
  mut s2 : UInt64
  mut s3 : UInt64
  mut spare_normal : Double?
}

///|
pub fn Rng::new(seed : UInt64) -> Rng {
  let st : Ref[UInt64] = { val: seed }
  let s0 = splitmix64(st)
  let s1 = splitmix64(st)
  let s2 = splitmix64(st)
  let s3 = splitmix64(st)
  { s0, s1, s2, s3, spare_normal: None }
}

///|
/// Generates the next uniform 64-bit unsigned integer.
pub fn Rng::next_u64(self : Rng) -> UInt64 {
  let result = rotl64(self.s1 * 5UL, 7) * 9UL
  let t = self.s1 << 17
  self.s2 = self.s2 ^ self.s0
  self.s3 = self.s3 ^ self.s1
  self.s1 = self.s1 ^ self.s2
  self.s0 = self.s0 ^ self.s3
  self.s2 = self.s2 ^ t
  self.s3 = rotl64(self.s3, 45)
  result
}

///|
/// Uniform floating-point variate in `[0.0, 1.0)` with full 53-bit mantissa precision.
pub fn Rng::uniform(self : Rng) -> Double {
  (self.next_u64() >> 11).to_double() * (1.0 / 9007199254740992.0)
}

///|
/// Uniform floating-point variate in `[low, high)`.
pub fn Rng::uniform_range(
  self : Rng,
  low : Double,
  high : Double,
) -> Double raise @numeric.NumericError {
  if low >= high {
    raise @numeric.InvalidInput("Rng::uniform_range: requires low < high")
  }
  low + (high - low) * self.uniform()
}

///|
/// Uniform integer in `[low, high)` (half-open).
pub fn Rng::int_range(
  self : Rng,
  low : Int,
  high : Int,
) -> Int raise @numeric.NumericError {
  if low >= high {
    raise @numeric.InvalidInput("Rng::int_range: requires low < high")
  }
  let span = (high - low).to_uint64()
  low + (self.next_u64() % span).to_int()
}

///|
/// Standard or scaled Gaussian `N(mean, std^2)` via Box-Muller transform.
pub fn Rng::normal(
  self : Rng,
  mean? : Double = 0.0,
  std? : Double = 1.0,
) -> Double {
  match self.spare_normal {
    Some(z) => {
      self.spare_normal = None
      mean + std * z
    }
    None => {
      let mut u1 = self.uniform()
      while u1 <= 1.0e-300 {
        u1 = self.uniform()
      }
      let u2 = self.uniform()
      let r = (-2.0 * @math.ln(u1)).sqrt()
      let theta = @numeric.TAU * u2
      self.spare_normal = Some(r * @math.sin(theta))
      mean + std * r * @math.cos(theta)
    }
  }
}

///|
/// Exponential distribution with rate `lambda > 0` (mean = `1 / lambda`).
pub fn Rng::exponential(
  self : Rng,
  rate? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if rate <= 0.0 {
    raise @numeric.OutOfRange("Rng::exponential: rate must be > 0")
  }
  let mut u = self.uniform()
  while u <= 1.0e-300 {
    u = self.uniform()
  }
  -@math.ln(u) / rate
}

///|
/// Gamma distribution `Gamma(shape, scale)` via Marsaglia-Tsang method.
pub fn Rng::gamma(
  self : Rng,
  shape : Double,
  scale? : Double = 1.0,
) -> Double raise @numeric.NumericError {
  if shape <= 0.0 || scale <= 0.0 {
    raise @numeric.OutOfRange("Rng::gamma: shape and scale must be > 0")
  }
  if shape < 1.0 {
    let g = self.gamma(shape + 1.0, scale=1.0)
    let mut u = self.uniform()
    while u <= 1.0e-300 {
      u = self.uniform()
    }
    return scale * g * @math.pow(u, 1.0 / shape)
  }
  let d = shape - 1.0 / 3.0
  let c = 1.0 / (9.0 * d).sqrt()
  while true {
    let mut x = self.normal()
    let mut v = 1.0 + c * x
    while v <= 0.0 {
      x = self.normal()
      v = 1.0 + c * x
    }
    v = v * v * v
    let u = self.uniform()
    let x2 = x * x
    if u < 1.0 - 0.0331 * x2 * x2 {
      return scale * d * v
    }
    if @math.ln(u) < 0.5 * x2 + d * (1.0 - v + @math.ln(v)) {
      return scale * d * v
    }
  }
  0.0
}

///|
/// Beta distribution `Beta(alpha, beta)` via ratio of Gamma variates.
pub fn Rng::beta(
  self : Rng,
  alpha : Double,
  beta_p : Double,
) -> Double raise @numeric.NumericError {
  let x = self.gamma(alpha)
  let y = self.gamma(beta_p)
  x / (x + y)
}

///|
/// Poisson distribution `Poisson(lam)` for `lam > 0`.
pub fn Rng::poisson(
  self : Rng,
  lam : Double,
) -> Int raise @numeric.NumericError {
  if lam < 0.0 {
    raise @numeric.OutOfRange("Rng::poisson: lam must be >= 0")
  }
  if lam == 0.0 {
    return 0
  }
  if lam < 30.0 {
    // Exact Knuth algorithm
    let l = @math.exp(-lam)
    let mut k = 0
    let mut p = 1.0
    while true {
      k += 1
      p *= self.uniform()
      if p <= l {
        return k - 1
      }
    }
    0
  } else {
    // Rejection / normal-approx fallback for large lambda
    let x = @math.round(lam + lam.sqrt() * self.normal())
    if x < 0.0 { 0 } else { x.to_int() }
  }
}

///|
/// Bernoulli trial returning `true` with probability `p`.
pub fn Rng::bernoulli(
  self : Rng,
  p : Double,
) -> Bool raise @numeric.NumericError {
  if p < 0.0 || p > 1.0 {
    raise @numeric.OutOfRange("Rng::bernoulli: p must be in [0, 1]")
  }
  self.uniform() < p
}

///|
/// Generates `n` standard normal samples.
pub fn Rng::normal_array(
  self : Rng,
  n : Int,
  mean? : Double = 0.0,
  std? : Double = 1.0,
) -> Array[Double] {
  if n <= 0 {
    return []
  }
  let out = Array::make(n, 0.0)
  let mut i = 0
  match self.spare_normal {
    Some(z) => {
      out.unsafe_set(0, mean + std * z)
      self.spare_normal = None
      i = 1
    }
    None => ()
  }
  while i + 1 < n {
    let mut u1 = self.uniform()
    while u1 <= 1.0e-300 {
      u1 = self.uniform()
    }
    let u2 = self.uniform()
    let r = (-2.0 * @math.ln(u1)).sqrt()
    let theta = @numeric.TAU * u2
    out.unsafe_set(i, mean + std * r * @math.cos(theta))
    out.unsafe_set(i + 1, mean + std * (r * @math.sin(theta)))
    i += 2
  }
  if i < n {
    let mut u1 = self.uniform()
    while u1 <= 1.0e-300 {
      u1 = self.uniform()
    }
    let u2 = self.uniform()
    let r = (-2.0 * @math.ln(u1)).sqrt()
    let theta = @numeric.TAU * u2
    self.spare_normal = Some(r * @math.sin(theta))
    out.unsafe_set(i, mean + std * r * @math.cos(theta))
  }
  out
}

///|
/// Generates `n` uniform `[0, 1)` samples.
pub fn Rng::uniform_array(self : Rng, n : Int) -> Array[Double] {
  if n <= 0 {
    return []
  }
  let out = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, self.uniform())
  }
  out
}

///|
/// In-place Fisher-Yates shuffle.
pub fn[T] Rng::shuffle(self : Rng, arr : Array[T]) -> Unit {
  let n = arr.length()
  for i = n - 1; i > 0; i = i - 1 {
    let j = (self.next_u64() % (i + 1).to_uint64()).to_int()
    let tmp = arr[i]
    arr[i] = arr[j]
    arr[j] = tmp
  }
}

///|
/// Latin Hypercube Sampling (LHS) generating `n_samples` points in `[0, 1)^dim`.
pub fn latin_hypercube(
  n_samples : Int,
  dim : Int,
  rng : Rng,
) -> Array[Array[Double]] raise @numeric.NumericError {
  if n_samples <= 0 || dim <= 0 {
    raise @numeric.InvalidInput("latin_hypercube: n_samples and dim must be > 0")
  }
  let out = Array::makei(n_samples, fn(_) { Array::make(dim, 0.0) })
  let inv_n = 1.0 / n_samples.to_double()
  for d = 0; d < dim; d = d + 1 {
    let perm = Array::makei(n_samples, fn(i) { i })
    rng.shuffle(perm)
    for i = 0; i < n_samples; i = i + 1 {
      out[i][d] = (perm[i].to_double() + rng.uniform()) * inv_n
    }
  }
  out
}

///|
/// Low-discrepancy Sobol quasi-random sequence generator (up to 10 dimensions, 32-bit Gray-code).
pub struct SobolSeq {
  dim : Int
  mut index : UInt
  x : FixedArray[UInt]
  v : Array[FixedArray[UInt]]
  priv v_flat : FixedArray[UInt] // flattened 32 * dim, indexed c * dim + d
}

///|
/// Primitive polynomials (degree s, coeff a) and initial odd direction numbers m_1..m_s (Joe & Kuo).
let sobol_polys : FixedArray[(Int, UInt, Array[UInt])] = [
  (1, 0U, [1U]), // dim 1 (Van der Corput)
  (2, 1U, [1U, 1U]), // dim 2
  (3, 1U, [1U, 3U, 7U]), // dim 3
  (3, 2U, [1U, 1U, 5U]), // dim 4
  (4, 1U, [1U, 3U, 1U, 1U]), // dim 5
  (4, 4U, [1U, 1U, 3U, 7U]), // dim 6
  (5, 2U, [1U, 3U, 3U, 9U, 9U]), // dim 7
  (5, 4U, [1U, 3U, 7U, 13U, 3U]), // dim 8
  (5, 7U, [1U, 1U, 5U, 11U, 27U]), // dim 9
  (5, 11U, [1U, 3U, 5U, 1U, 15U]), // dim 10
]

///|
pub fn SobolSeq::new(dim : Int) -> SobolSeq raise @numeric.NumericError {
  if dim < 1 || dim > 10 {
    raise @numeric.OutOfRange("SobolSeq::new: supports 1 <= dim <= 10")
  }
  let v_flat = FixedArray::make(32 * dim, 0U)
  let v = Array::makei(dim, fn(_) { FixedArray::make(32, 0U) })
  // Dimension 0: standard Van der Corput base-2 direction numbers
  for i = 0; i < 32; i = i + 1 {
    let val = 1U << (31 - i)
    v[0].unsafe_set(i, val)
    v_flat.unsafe_set(i * dim, val)
  }
  let m = FixedArray::make(32, 0U)
  for d = 1; d < dim; d = d + 1 {
    let (s, a, m_init) = sobol_polys[d]
    for i = 0; i < s; i = i + 1 {
      m.unsafe_set(i, m_init[i])
    }
    for i = s; i < 32; i = i + 1 {
      let mut val = m.unsafe_get(i - s) ^ (m.unsafe_get(i - s) << s)
      for k = 1; k < s; k = k + 1 {
        if ((a >> (s - 1 - k)) & 1U) != 0U {
          val = val ^ (m.unsafe_get(i - k) << k)
        }
      }
      m.unsafe_set(i, val)
    }
    for i = 0; i < 32; i = i + 1 {
      let vd = m.unsafe_get(i) << (31 - i)
      v[d].unsafe_set(i, vd)
      v_flat.unsafe_set(i * dim + d, vd)
    }
  }
  { dim, index: 0U, x: FixedArray::make(dim, 0U), v, v_flat }
}

///|
/// Returns the next `dim`-dimensional quasi-random point in `[0, 1)^dim`.
pub fn SobolSeq::next(self : SobolSeq) -> Array[Double] {
  let inv_2_32 = 1.0 / 4294967296.0
  let dim = self.dim
  if self.index == 0U {
    self.index = 1U
    return Array::make(dim, 0.0)
  }
  // Rightmost zero bit of (index - 1) via hardware ctz on bitwise NOT
  let c = (self.index - 1U).lnot().ctz()
  let base = c * dim
  let out = Array::make(dim, 0.0)
  for d = 0; d < dim; d = d + 1 {
    let xd = self.x.unsafe_get(d) ^ self.v_flat.unsafe_get(base + d)
    self.x.unsafe_set(d, xd)
    out.unsafe_set(d, xd.to_double() * inv_2_32)
  }
  self.index = self.index + 1U
  out
}

///|
/// Generates `n` points from the Sobol sequence (skipping the origin 0).
pub fn SobolSeq::take(self : SobolSeq, n : Int) -> Array[Array[Double]] {
  if self.index == 0U {
    ignore(self.next())
  }
  Array::makei(n, fn(_) { self.next() })
}
