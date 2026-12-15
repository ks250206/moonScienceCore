///|
/// Domain 4: GPU-accelerated Parallel Sampling, Particle / MD Forces, Parallel MCMC, and Batch Curve Fitting.
///
/// Covers:
/// - Parallel counter-based PCG32 uniform `[0,1)` and Box-Muller normal `N(mean, std^2)` generation
/// - Pairwise squared Euclidean distance matrix (`pairwise_dist_sq`)
/// - 3D Lennard-Jones 12-6 forces & potential energy (`lennard_jones_forces`, with cutoff & cubic PBC)
/// - 3D Softened Coulomb forces & potential energy (`coulomb_forces`)
/// - Massively parallel Metropolis-Hastings MCMC chains (`parallel_mcmc_gaussian`)
/// - Batch parallel 1D Gaussian peak LM fitting across thousands of spectra (`batch_fit_gaussian1d`)

///|
fn pcg_hash_u32(inp : UInt) -> UInt {
  let state = inp * 747796405U + 2891336453U
  let shift = (state >> 28) + 4U
  let word = ((state >> shift.reinterpret_as_int()) ^ state) * 277803737U
  (word >> 22) ^ word
}

///|
fn keyed_pcg_hash(idx : UInt, seed : UInt, stream : UInt) -> UInt {
  let k0 = pcg_hash_u32(seed + 0x9E3779B9U)
  let k1 = pcg_hash_u32(stream * 0x85EBCA6BU + 0xC2B2AE35U)
  pcg_hash_u32(pcg_hash_u32(idx ^ k0) ^ k1)
}

///|
fn round_ties_even(x : Double) -> Double {
  let f = x.floor()
  let frac = x - f
  if frac > 0.5 {
    f + 1.0
  } else if frac < 0.5 {
    f
  } else {
    let fi = f.to_int64()
    if (fi & 1L) == 0L {
      f
    } else {
      f + 1.0
    }
  }
}

///|
fn u32_to_unit_f32(u : UInt) -> Float {
  Float::from_double((u >> 8).to_double() * 5.960464477539063e-8)
}

///|
/// Generates `count` parallel PCG32 uniform `[0, 1)` `f32` samples directly on GPU/CPU.
pub fn pcg32_uniform(
  ctx : GpuContext,
  count : Int,
  seed : UInt,
  stream? : UInt = 0U,
) -> GpuBuffer raise @numeric.NumericError {
  if count < 0 || count > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension("gpu::pcg32_uniform: invalid count")
  }
  let out = GpuBuffer::alloc_output(ctx, count)
  errdefer out.destroy()
  if count == 0 {
    out.finish_cpu_write()
    return out
  }
  if ctx.is_gpu_available() && out.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_PCG32_RNG)
    let u = make_uniform(ctx, [
      count.reinterpret_as_uint(),
      seed,
      stream,
      0U,
      0U,
      f32_bits(Float::from_int(1)),
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [out, u], ceil_div(count, 64))
    return out
  }
  for i = 0; i < count; i = i + 1 {
    out.host_f32.unsafe_set(
      i,
      u32_to_unit_f32(keyed_pcg_hash(i.reinterpret_as_uint(), seed, stream)),
    )
  }
  out.finish_cpu_write()
  out
}

///|
/// Generates `count` parallel Box-Muller normal `N(mean, std^2)` `f32` samples on GPU/CPU.
pub fn pcg32_normal(
  ctx : GpuContext,
  count : Int,
  seed : UInt,
  mean? : Double = 0.0,
  std? : Double = 1.0,
  stream? : UInt = 0U,
) -> GpuBuffer raise @numeric.NumericError {
  if count < 0 || count > MAX_BUFFER_ELEMENTS {
    raise @numeric.InvalidDimension("gpu::pcg32_normal: invalid count")
  }
  if std < 0.0 {
    raise @numeric.InvalidInput("gpu::pcg32_normal: std must be >= 0")
  }
  let out = GpuBuffer::alloc_output(ctx, count)
  errdefer out.destroy()
  if count == 0 {
    out.finish_cpu_write()
    return out
  }
  if ctx.is_gpu_available() && out.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_PCG32_RNG)
    let u = make_uniform(ctx, [
      count.reinterpret_as_uint(),
      seed,
      stream,
      1U,
      f64_bits(mean),
      f64_bits(std),
      0U,
      0U,
    ])
    defer u.destroy()
    let n_pairs = ceil_div(count, 2)
    ctx.dispatch_1d(kern, [out, u], ceil_div(n_pairs, 64))
    return out
  }
  let two_pi = 6.283185307179586
  let mut i = 0
  while i < count {
    let u1_raw = u32_to_unit_f32(
      keyed_pcg_hash(i.reinterpret_as_uint(), seed, stream),
    ).to_double()
    let u1 = if u1_raw < 1.17549435e-38 { 1.17549435e-38 } else { u1_raw }
    let u2 = u32_to_unit_f32(
      keyed_pcg_hash(
        (i + 1).reinterpret_as_uint(),
        seed ^ 0xA5A5A5A5U,
        stream + 1U,
      ),
    ).to_double()
    let r = (-2.0 * @math.ln(u1)).sqrt()
    let theta = two_pi * u2
    out.host_f32.unsafe_set(
      i,
      Float::from_double(mean + std * r * @math.cos(theta)),
    )
    if i + 1 < count {
      out.host_f32.unsafe_set(
        i + 1,
        Float::from_double(mean + std * r * @math.sin(theta)),
      )
    }
    i += 2
  }
  out.finish_cpu_write()
  out
}

///|
/// Computes the `n_a x n_b` pairwise squared Euclidean distance matrix `D[i, j] = ||A[i] - B[j]||^2`.
pub fn pairwise_dist_sq(
  ctx : GpuContext,
  points_a : GpuBuffer,
  n_a : Int,
  points_b : GpuBuffer,
  n_b : Int,
  dim : Int,
) -> GpuBuffer raise @numeric.NumericError {
  points_a.check_alive("gpu::pairwise_dist_sq(a)")
  points_b.check_alive("gpu::pairwise_dist_sq(b)")
  if n_a <= 0 || n_b <= 0 || dim <= 0 {
    raise @numeric.InvalidDimension("gpu::pairwise_dist_sq: dimension mismatch")
  }
  let a_len = checked_mul(n_a, dim, "gpu::pairwise_dist_sq")
  let b_len = checked_mul(n_b, dim, "gpu::pairwise_dist_sq")
  let out_len = checked_mul(n_a, n_b, "gpu::pairwise_dist_sq")
  if points_a.length() != a_len || points_b.length() != b_len {
    raise @numeric.InvalidDimension("gpu::pairwise_dist_sq: dimension mismatch")
  }
  let out = GpuBuffer::alloc_output(ctx, out_len)
  errdefer out.destroy()
  if ctx.is_gpu_available() && points_a.is_on_gpu() && points_b.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_PAIRWISE_DIST_SQ)
    let u = make_uniform(ctx, [
      n_a.reinterpret_as_uint(),
      n_b.reinterpret_as_uint(),
      dim.reinterpret_as_uint(),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch(
      kern,
      [points_a, points_b, out, u],
      ceil_div(n_b, 16),
      workgroups_y=ceil_div(n_a, 16),
    )
    return out
  }
  points_a.sync_to_host()
  points_b.sync_to_host()
  let a = points_a.host_f32
  let b = points_b.host_f32
  let d_out = out.host_f32
  let zero = Float::from_int(0)
  for i = 0; i < n_a; i = i + 1 {
    let ao = i * dim
    let row = i * n_b
    for j = 0; j < n_b; j = j + 1 {
      let bo = j * dim
      let mut acc = zero
      for k = 0; k < dim; k = k + 1 {
        let diff = a.unsafe_get(ao + k) - b.unsafe_get(bo + k)
        acc = acc + diff * diff
      }
      d_out.unsafe_set(row + j, acc)
    }
  }
  out.finish_cpu_write()
  out
}

///|
/// Result of an N-body force evaluation: per-particle 3D force vector buffer (`3 * N`) and total potential energy.
pub struct ForceResult {
  forces : GpuBuffer
  potential_energy : Double
}

///|
/// Computes 3D Lennard-Jones 12-6 forces and total potential energy for `n_particles`
/// with flattened `[x0, y0, z0, ...]` positions, optional cutoff (`cutoff <= 0` disables cutoff),
/// and optional cubic periodic boundary box length (`box_len <= 0` disables PBC).
pub fn lennard_jones_forces(
  ctx : GpuContext,
  positions : GpuBuffer,
  n_particles : Int,
  epsilon? : Double = 1.0,
  sigma? : Double = 1.0,
  cutoff? : Double = 0.0,
  box_len? : Double = 0.0,
) -> ForceResult raise @numeric.NumericError {
  positions.check_alive("gpu::lennard_jones_forces")
  if n_particles <= 0 {
    raise @numeric.InvalidDimension("gpu::lennard_jones_forces: size mismatch")
  }
  let pos_len = checked_mul(n_particles, 3, "gpu::lennard_jones_forces")
  if positions.length() != pos_len {
    raise @numeric.InvalidDimension("gpu::lennard_jones_forces: size mismatch")
  }
  let rc2 = if cutoff > 0.0 { cutoff * cutoff } else { 0.0 }
  let forces = GpuBuffer::alloc_output(ctx, pos_len)
  errdefer forces.destroy()
  if ctx.is_gpu_available() && positions.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_LENNARD_JONES)
    let pe_buf = GpuBuffer::alloc_output(ctx, n_particles)
    defer pe_buf.destroy()
    let u = make_uniform(ctx, [
      n_particles.reinterpret_as_uint(),
      f64_bits(epsilon),
      f64_bits(sigma * sigma),
      f64_bits(rc2),
      f64_bits(box_len),
      0U,
      0U,
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(
      kern,
      [positions, forces, pe_buf, u],
      ceil_div(n_particles, 64),
    )
    let pe_total = reduce_buf(ctx, pe_buf, pe_buf, 0)
    return { forces, potential_energy: pe_total }
  }
  positions.sync_to_host()
  let pe_out = FixedArray::make(1, 0.0)
  if @webgpu.lj_forces_f32_fast(
      n_particles,
      Float::from_double(epsilon),
      Float::from_double(sigma),
      Float::from_double(if cutoff > 0.0 { cutoff } else { 0.0 }),
      Float::from_double(box_len),
      positions.host_f32,
      forces.host_f32,
      pe_out,
    ) ==
    0 {
    forces.finish_cpu_write()
    return { forces, potential_energy: pe_out[0] }
  }
  let pos = positions.host_f32
  let f_arr = forces.host_f32
  let sigma2 = sigma * sigma
  let use_pbc = box_len > 0.0
  let inv_box = if use_pbc { 1.0 / box_len } else { 0.0 }
  let mut pe_total = 0.0
  for i = 0; i < n_particles; i = i + 1 {
    let xi = pos.unsafe_get(3 * i).to_double()
    let yi = pos.unsafe_get(3 * i + 1).to_double()
    let zi = pos.unsafe_get(3 * i + 2).to_double()
    let mut fx = 0.0
    let mut fy = 0.0
    let mut fz = 0.0
    let mut pe_i = 0.0
    for j = 0; j < n_particles; j = j + 1 {
      if i == j {
        continue
      }
      let mut dx = xi - pos.unsafe_get(3 * j).to_double()
      let mut dy = yi - pos.unsafe_get(3 * j + 1).to_double()
      let mut dz = zi - pos.unsafe_get(3 * j + 2).to_double()
      if use_pbc {
        dx -= box_len * round_ties_even(dx * inv_box)
        dy -= box_len * round_ties_even(dy * inv_box)
        dz -= box_len * round_ties_even(dz * inv_box)
      }
      let r2 = dx * dx + dy * dy + dz * dz
      if r2 > 1.0e-12 && (rc2 <= 0.0 || r2 < rc2) {
        let inv_r2 = 1.0 / r2
        let sr2 = sigma2 * inv_r2
        let sr6 = sr2 * sr2 * sr2
        let sr12 = sr6 * sr6
        let f_over_r = 24.0 * epsilon * inv_r2 * (2.0 * sr12 - sr6)
        fx += f_over_r * dx
        fy += f_over_r * dy
        fz += f_over_r * dz
        pe_i += 4.0 * epsilon * (sr12 - sr6)
      }
    }
    f_arr.unsafe_set(3 * i, Float::from_double(fx))
    f_arr.unsafe_set(3 * i + 1, Float::from_double(fy))
    f_arr.unsafe_set(3 * i + 2, Float::from_double(fz))
    pe_total += 0.5 * pe_i
  }
  forces.finish_cpu_write()
  { forces, potential_energy: pe_total }
}

///|
/// Computes 3D softened Coulomb electrostatic forces and potential energy
/// `F_i = sum_{j!=i} k_e q_i q_j (r_i - r_j) / (|r_i - r_j|^2 + softening^2)^(3/2)`.
pub fn coulomb_forces(
  ctx : GpuContext,
  positions : GpuBuffer,
  charges : GpuBuffer,
  n_particles : Int,
  softening? : Double = 1.0e-3,
  k_e? : Double = 1.0,
) -> ForceResult raise @numeric.NumericError {
  positions.check_alive("gpu::coulomb_forces(positions)")
  charges.check_alive("gpu::coulomb_forces(charges)")
  if n_particles <= 0 {
    raise @numeric.InvalidDimension("gpu::coulomb_forces: size mismatch")
  }
  let pos_len = checked_mul(n_particles, 3, "gpu::coulomb_forces")
  if positions.length() != pos_len || charges.length() != n_particles {
    raise @numeric.InvalidDimension("gpu::coulomb_forces: size mismatch")
  }
  let forces = GpuBuffer::alloc_output(ctx, pos_len)
  errdefer forces.destroy()
  let soft2 = softening * softening
  if ctx.is_gpu_available() && positions.is_on_gpu() && charges.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_COULOMB)
    let pe_buf = GpuBuffer::alloc_output(ctx, n_particles)
    defer pe_buf.destroy()
    let u = make_uniform(ctx, [
      n_particles.reinterpret_as_uint(),
      f64_bits(soft2),
      f64_bits(k_e),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(
      kern,
      [positions, charges, forces, pe_buf, u],
      ceil_div(n_particles, 64),
    )
    let pe_total = reduce_buf(ctx, pe_buf, pe_buf, 0)
    return { forces, potential_energy: pe_total }
  }
  positions.sync_to_host()
  charges.sync_to_host()
  let pos = positions.host_f32
  let q = charges.host_f32
  let f_arr = forces.host_f32
  let mut pe_total = 0.0
  for i = 0; i < n_particles; i = i + 1 {
    let xi = pos.unsafe_get(3 * i).to_double()
    let yi = pos.unsafe_get(3 * i + 1).to_double()
    let zi = pos.unsafe_get(3 * i + 2).to_double()
    let qi = q.unsafe_get(i).to_double()
    let mut fx = 0.0
    let mut fy = 0.0
    let mut fz = 0.0
    let mut pe_i = 0.0
    for j = 0; j < n_particles; j = j + 1 {
      if i == j {
        continue
      }
      let dx = xi - pos.unsafe_get(3 * j).to_double()
      let dy = yi - pos.unsafe_get(3 * j + 1).to_double()
      let dz = zi - pos.unsafe_get(3 * j + 2).to_double()
      let r2 = dx * dx + dy * dy + dz * dz + soft2
      let inv_r = 1.0 / r2.sqrt()
      let inv_r3 = inv_r * inv_r * inv_r
      let kqq = k_e * qi * q.unsafe_get(j).to_double()
      let fs = kqq * inv_r3
      fx += fs * dx
      fy += fs * dy
      fz += fs * dz
      pe_i += kqq * inv_r
    }
    f_arr.unsafe_set(3 * i, Float::from_double(fx))
    f_arr.unsafe_set(3 * i + 1, Float::from_double(fy))
    f_arr.unsafe_set(3 * i + 2, Float::from_double(fz))
    pe_total += 0.5 * pe_i
  }
  forces.finish_cpu_write()
  { forces, potential_energy: pe_total }
}

///|
/// Runs `n_chains` independent Metropolis-Hastings MCMC chains in parallel for `n_steps`
/// targeting an independent Gaussian `N(target_mean, diag(1 / target_inv_var))`.
/// Returns the final chain states `[n_chains * dim]`.
pub fn parallel_mcmc_gaussian(
  ctx : GpuContext,
  init_states : GpuBuffer,
  n_chains : Int,
  dim : Int,
  target_mean : GpuBuffer,
  target_inv_var : GpuBuffer,
  step_size : Double,
  n_steps : Int,
  seed : UInt,
) -> GpuBuffer raise @numeric.NumericError {
  init_states.check_alive("gpu::parallel_mcmc_gaussian(init_states)")
  target_mean.check_alive("gpu::parallel_mcmc_gaussian(target_mean)")
  target_inv_var.check_alive("gpu::parallel_mcmc_gaussian(target_inv_var)")
  if n_chains <= 0 || dim <= 0 {
    raise @numeric.InvalidDimension("gpu::parallel_mcmc_gaussian: size mismatch")
  }
  let state_len = checked_mul(n_chains, dim, "gpu::parallel_mcmc_gaussian")
  if init_states.length() != state_len ||
    target_mean.length() != dim ||
    target_inv_var.length() != dim {
    raise @numeric.InvalidDimension("gpu::parallel_mcmc_gaussian: size mismatch")
  }
  if n_steps < 0 || step_size <= 0.0 {
    raise @numeric.InvalidInput("gpu::parallel_mcmc_gaussian: invalid params")
  }
  let states = init_states.clone(ctx)
  errdefer states.destroy()
  if n_steps == 0 {
    return states
  }
  let chunk_limit = 1024
  if ctx.is_gpu_available() &&
    states.is_on_gpu() &&
    target_mean.is_on_gpu() &&
    target_inv_var.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_MCMC_GAUSSIAN)
    let wg = ceil_div(n_chains, 64)
    let mut done = 0
    while done < n_steps {
      let rem = n_steps - done
      let chunk = if rem > chunk_limit { chunk_limit } else { rem }
      let u = make_uniform(ctx, [
        n_chains.reinterpret_as_uint(),
        dim.reinterpret_as_uint(),
        chunk.reinterpret_as_uint(),
        f64_bits(step_size),
        seed,
        done.reinterpret_as_uint(),
        0U,
        0U,
      ])
      defer u.destroy()
      ctx.dispatch_1d(kern, [states, target_mean, target_inv_var, u], wg)
      done += chunk
    }
    return states
  }
  states.sync_to_host()
  target_mean.sync_to_host()
  target_inv_var.sync_to_host()
  let st = states.host_f32
  let tm = target_mean.host_f32
  let tiv = target_inv_var.host_f32
  let two_pi = 6.283185307179586
  for c = 0; c < n_chains; c = c + 1 {
    let cu = c.reinterpret_as_uint()
    let inc = ((cu * 2U + 1U) * 0x9E3779B9U) | 1U
    let base = c * dim
    let mut done = 0
    while done < n_steps {
      let rem = n_steps - done
      let chunk = if rem > chunk_limit { chunk_limit } else { rem }
      let mut rng = pcg_hash_u32(
        pcg_hash_u32(seed ^ pcg_hash_u32(cu + 1U)) ^
        pcg_hash_u32(done.reinterpret_as_uint() * 0x85EBCA6BU + 7U),
      )
      for _s = 0; _s < chunk; _s = _s + 1 {
        for d = 0; d < dim; d = d + 1 {
          rng = rng * 747796405U + inc
          let w1 = ((rng >> ((rng >> 28) + 4U).reinterpret_as_int()) ^ rng) *
            277803737U
          let u1_raw = u32_to_unit_f32((w1 >> 22) ^ w1).to_double()
          let u1 = if u1_raw < 1.17549435e-38 {
            1.17549435e-38
          } else {
            u1_raw
          }
          rng = rng * 747796405U + inc
          let w2 = ((rng >> ((rng >> 28) + 4U).reinterpret_as_int()) ^ rng) *
            277803737U
          let u2 = u32_to_unit_f32((w2 >> 22) ^ w2).to_double()
          let z = (-2.0 * @math.ln(u1)).sqrt() * @math.cos(two_pi * u2)
          let old_x = st.unsafe_get(base + d).to_double()
          let new_x = old_x + step_size * z
          let m = tm.unsafe_get(d).to_double()
          let iv = tiv.unsafe_get(d).to_double()
          let old_d = old_x - m
          let new_d = new_x - m
          let dlp = -0.5 * (new_d * new_d - old_d * old_d) * iv
          rng = rng * 747796405U + inc
          let w3 = ((rng >> ((rng >> 28) + 4U).reinterpret_as_int()) ^ rng) *
            277803737U
          let au_raw = u32_to_unit_f32((w3 >> 22) ^ w3).to_double()
          let au = if au_raw < 1.17549435e-38 {
            1.17549435e-38
          } else {
            au_raw
          }
          if dlp >= 0.0 || @math.ln(au) < dlp {
            st.unsafe_set(base + d, Float::from_double(new_x))
          }
        }
      }
      done += chunk
    }
  }
  states.finish_cpu_write()
  states
}

///|
/// Batch parallel 1D Gaussian peak fitting via damped Levenberg-Marquardt across `n_spectra`
/// spectra simultaneously (e.g. hyperspectral Raman / XPS / XRD mapping).
///
/// Model per spectrum: `y(x) = A * exp(-0.5 * ((x - mu) / sigma)^2) + bg`.
/// - `x_grid`: length `n_points`
/// - `y_spectra`: flattened `[n_spectra * n_points]`
/// - `init_params`: flattened `[n_spectra * 4]` (`[A, mu, sigma, bg]` per spectrum)
/// Returns fitted `[n_spectra * 4]` parameter buffer.
pub fn batch_fit_gaussian1d(
  ctx : GpuContext,
  x_grid : GpuBuffer,
  y_spectra : GpuBuffer,
  n_spectra : Int,
  n_points : Int,
  init_params : GpuBuffer,
  max_iter? : Int = 25,
) -> GpuBuffer raise @numeric.NumericError {
  x_grid.check_alive("gpu::batch_fit_gaussian1d(x_grid)")
  y_spectra.check_alive("gpu::batch_fit_gaussian1d(y_spectra)")
  init_params.check_alive("gpu::batch_fit_gaussian1d(init_params)")
  if n_spectra <= 0 || n_points < 4 {
    raise @numeric.InvalidDimension("gpu::batch_fit_gaussian1d: size mismatch")
  }
  let y_len = checked_mul(n_spectra, n_points, "gpu::batch_fit_gaussian1d")
  let p_len = checked_mul(n_spectra, 4, "gpu::batch_fit_gaussian1d")
  if x_grid.length() != n_points ||
    y_spectra.length() != y_len ||
    init_params.length() != p_len {
    raise @numeric.InvalidDimension("gpu::batch_fit_gaussian1d: size mismatch")
  }
  let out = init_params.clone(ctx)
  errdefer out.destroy()
  if ctx.is_gpu_available() &&
    x_grid.is_on_gpu() &&
    y_spectra.is_on_gpu() &&
    out.is_on_gpu() {
    let kern = ctx.compile_wgsl(WGSL_BATCH_FIT_GAUSS1D)
    let u = make_uniform(ctx, [
      n_spectra.reinterpret_as_uint(),
      n_points.reinterpret_as_uint(),
      max_iter.reinterpret_as_uint(),
      0U,
    ])
    defer u.destroy()
    ctx.dispatch_1d(kern, [x_grid, y_spectra, out, u], ceil_div(n_spectra, 64))
    return out
  }
  out.sync_to_host()
  x_grid.sync_to_host()
  y_spectra.sync_to_host()
  let xg = x_grid.host_f32
  let ys = y_spectra.host_f32
  let po_arr = out.host_f32
  let h = FixedArray::make(16, 0.0)
  let g = FixedArray::make(4, 0.0)
  let jac = FixedArray::make(4, 0.0)
  let aug = FixedArray::make(20, 0.0)
  let dx = FixedArray::make(4, 0.0)
  for s = 0; s < n_spectra; s = s + 1 {
    let po = s * 4
    let mut amp = po_arr.unsafe_get(po).to_double()
    let mut mu = po_arr.unsafe_get(po + 1).to_double()
    let sig0 = po_arr.unsafe_get(po + 2).to_double().abs()
    let mut sig = if sig0 < 1.0e-4 { 1.0e-4 } else { sig0 }
    let mut bg = po_arr.unsafe_get(po + 3).to_double()
    let mut lam = 1.0e-3
    let yb = s * n_points
    let mut cur_cost = 0.0
    for k = 0; k < n_points; k = k + 1 {
      let t = (xg.unsafe_get(k).to_double() - mu) / sig
      let r = amp * @math.exp(-0.5 * t * t) + bg - ys.unsafe_get(yb + k).to_double()
      cur_cost += r * r
    }
    for _it = 0; _it < max_iter; _it = _it + 1 {
      for i = 0; i < 16; i = i + 1 {
        h.unsafe_set(i, 0.0)
      }
      for i = 0; i < 4; i = i + 1 {
        g.unsafe_set(i, 0.0)
      }
      let inv_s = 1.0 / sig
      for k = 0; k < n_points; k = k + 1 {
        let t = (xg.unsafe_get(k).to_double() - mu) * inv_s
        let e = @math.exp(-0.5 * t * t)
        let r = amp * e + bg - ys.unsafe_get(yb + k).to_double()
        jac.unsafe_set(0, e)
        jac.unsafe_set(1, amp * e * t * inv_s)
        jac.unsafe_set(2, amp * e * t * t * inv_s)
        jac.unsafe_set(3, 1.0)
        for r0 = 0; r0 < 4; r0 = r0 + 1 {
          g.unsafe_set(r0, g.unsafe_get(r0) + jac.unsafe_get(r0) * r)
          for c0 = 0; c0 < 4; c0 = c0 + 1 {
            h.unsafe_set(
              r0 * 4 + c0,
              h.unsafe_get(r0 * 4 + c0) + jac.unsafe_get(r0) * jac.unsafe_get(c0),
            )
          }
        }
      }
      for r0 = 0; r0 < 4; r0 = r0 + 1 {
        for c0 = 0; c0 < 4; c0 = c0 + 1 {
          let mut v = h.unsafe_get(r0 * 4 + c0)
          if r0 == c0 {
            let dscale = if v > 1.0e-6 { v } else { 1.0e-6 }
            v += lam * dscale
          }
          aug.unsafe_set(r0 * 5 + c0, v)
        }
        aug.unsafe_set(r0 * 5 + 4, -g.unsafe_get(r0))
      }
      let mut ok = true
      for col = 0; col < 4; col = col + 1 {
        let mut piv = col
        let mut maxv = aug.unsafe_get(col * 5 + col).abs()
        for r0 = col + 1; r0 < 4; r0 = r0 + 1 {
          let av = aug.unsafe_get(r0 * 5 + col).abs()
          if av > maxv {
            maxv = av
            piv = r0
          }
        }
        if maxv < 1.0e-12 {
          ok = false
          break
        }
        if piv != col {
          for c0 = col; c0 < 5; c0 = c0 + 1 {
            let tmp = aug.unsafe_get(col * 5 + c0)
            aug.unsafe_set(col * 5 + c0, aug.unsafe_get(piv * 5 + c0))
            aug.unsafe_set(piv * 5 + c0, tmp)
          }
        }
        let inv_p = 1.0 / aug.unsafe_get(col * 5 + col)
        for r0 = col + 1; r0 < 4; r0 = r0 + 1 {
          let f = aug.unsafe_get(r0 * 5 + col) * inv_p
          for c0 = col + 1; c0 < 5; c0 = c0 + 1 {
            aug.unsafe_set(
              r0 * 5 + c0,
              aug.unsafe_get(r0 * 5 + c0) - f * aug.unsafe_get(col * 5 + c0),
            )
          }
        }
      }
      if !ok {
        lam = if lam * 10.0 < 1.0e6 { lam * 10.0 } else { 1.0e6 }
        continue
      }
      for r0 = 3; r0 >= 0; r0 = r0 - 1 {
        let mut rhs = aug.unsafe_get(r0 * 5 + 4)
        for c0 = r0 + 1; c0 < 4; c0 = c0 + 1 {
          rhs -= aug.unsafe_get(r0 * 5 + c0) * dx.unsafe_get(c0)
        }
        dx.unsafe_set(r0, rhs / aug.unsafe_get(r0 * 5 + r0))
      }
      let n_amp = amp + dx.unsafe_get(0)
      let n_mu = mu + dx.unsafe_get(1)
      let ns0 = (sig + dx.unsafe_get(2)).abs()
      let n_sig = if ns0 < 1.0e-4 { 1.0e-4 } else { ns0 }
      let n_bg = bg + dx.unsafe_get(3)
      let mut new_cost = 0.0
      for k = 0; k < n_points; k = k + 1 {
        let t = (xg.unsafe_get(k).to_double() - n_mu) / n_sig
        let r = n_amp * @math.exp(-0.5 * t * t) + n_bg - ys.unsafe_get(yb + k).to_double()
        new_cost += r * r
      }
      if new_cost < cur_cost {
        let denom = if cur_cost > 1.0e-12 { cur_cost } else { 1.0e-12 }
        let rel = (cur_cost - new_cost) / denom
        amp = n_amp
        mu = n_mu
        sig = n_sig
        bg = n_bg
        cur_cost = new_cost
        lam = if lam * 0.3 > 1.0e-7 { lam * 0.3 } else { 1.0e-7 }
        if rel < 1.0e-7 {
          break
        }
      } else {
        lam = if lam * 5.0 < 1.0e6 { lam * 5.0 } else { 1.0e6 }
      }
    }
    po_arr.unsafe_set(po, Float::from_double(amp))
    po_arr.unsafe_set(po + 1, Float::from_double(mu))
    po_arr.unsafe_set(po + 2, Float::from_double(sig))
    po_arr.unsafe_set(po + 3, Float::from_double(bg))
  }
  out.finish_cpu_write()
  out
}
