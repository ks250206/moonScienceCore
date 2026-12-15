///|
/// Multidimensional regular-grid interpolation (`RegularGridInterpolator`),
/// Akima 1D shape-preserving interpolation (`Akima1DInterpolator`),
/// and penalized smoothing cubic splines (`UnivariateSpline`).

///|
/// Interpolation kernel for `RegularGridInterpolator`.
#derive(Eq, Debug)
pub(all) enum GridInterpMethod {
  Linear
  Cubic
}

///|
/// N-dimensional rectilinear grid interpolator supporting `Linear` (multilinear) and
/// `Cubic` (local 4-point tensor-product cubic Lagrange / NotAKnot stencil, `O(4^D)` per query)
/// evaluation in arbitrary dimension `D >= 1`.
#derive(Debug)
pub struct RegularGridInterpolator {
  grids : Array[Array[Double]]
  values : FixedArray[Double]
  shape : Array[Int]
  strides : Array[Int]
  kind : GridInterpMethod
  bounds_error : Bool
  fill_value : Double
}

///|
/// Constructs a `RegularGridInterpolator` over `grids = [x0_axis, x1_axis, ..., x_{D-1}_axis]`
/// and C-contiguous flattened `values` of length `prod_d grids[d].length()`.
pub fn RegularGridInterpolator::new(
  grids : Array[Array[Double]],
  values : Array[Double],
  kind? : GridInterpMethod = GridInterpMethod::Linear,
  bounds_error? : Bool = true,
  fill_value? : Double = 0.0 / 0.0,
) -> RegularGridInterpolator raise @numeric.NumericError {
  let ndim = grids.length()
  if ndim == 0 {
    raise @numeric.InvalidDimension("RegularGridInterpolator::new: empty grids")
  }
  let shape : Array[Int] = []
  let mut total = 1
  for d = 0; d < ndim; d = d + 1 {
    let g = grids[d]
    let m = g.length()
    if m < 2 {
      raise @numeric.InvalidInput(
        "RegularGridInterpolator::new: each axis must have at least 2 points",
      )
    }
    for i = 0; i + 1 < m; i = i + 1 {
      if g[i + 1] <= g[i] {
        raise @numeric.InvalidInput(
          "RegularGridInterpolator::new: axis coordinates must be strictly increasing",
        )
      }
    }
    shape.push(m)
    total *= m
  }
  if values.length() != total {
    raise @numeric.InvalidDimension(
      "RegularGridInterpolator::new: values length (\{values.length()}) != grid product (\{total})",
    )
  }
  let strides = Array::make(ndim, 1)
  for d = ndim - 2; d >= 0; d = d - 1 {
    strides[d] = strides[d + 1] * shape[d + 1]
  }
  let vals_fixed = FixedArray::makei(total, fn(i) { values[i] })
  let grids_copy = Array::makei(ndim, fn(d) { grids[d].copy() })
  {
    grids: grids_copy,
    values: vals_fixed,
    shape,
    strides,
    kind,
    bounds_error,
    fill_value,
  }
}

///|
fn find_grid_interval(axis : Array[Double], x : Double) -> Int {
  let n = axis.length()
  if x <= axis[0] {
    return 0
  }
  if x >= axis[n - 1] {
    return n - 2
  }
  let mut lo = 0
  let mut hi = n - 2
  while lo < hi {
    let mid = (lo + hi + 1) / 2
    if axis[mid] <= x {
      lo = mid
    } else {
      hi = mid - 1
    }
  }
  lo
}

///|
/// Computes up to 4 Lagrange weights for `axis[start .. start + win - 1]` at `x`
/// without heap allocation, returning `(start, win, w0, w1, w2, w3)`.
fn lagrange_stencil_weights(
  axis : Array[Double],
  x : Double,
) -> (Int, Int, Double, Double, Double, Double) {
  let m = axis.length()
  let idx = find_grid_interval(axis, x)
  let win = @cmp.minimum(4, m)
  let mut start = idx - 1
  if start < 0 {
    start = 0
  }
  if start + win > m {
    start = m - win
  }
  if win == 4 {
    let x0 = axis[start]
    let x1 = axis[start + 1]
    let x2 = axis[start + 2]
    let x3 = axis[start + 3]
    let d0 = x - x0
    let d1 = x - x1
    let d2 = x - x2
    let d3 = x - x3
    let w0 = d1 * d2 * d3 / ((x0 - x1) * (x0 - x2) * (x0 - x3))
    let w1 = d0 * d2 * d3 / ((x1 - x0) * (x1 - x2) * (x1 - x3))
    let w2 = d0 * d1 * d3 / ((x2 - x0) * (x2 - x1) * (x2 - x3))
    let w3 = d0 * d1 * d2 / ((x3 - x0) * (x3 - x1) * (x3 - x2))
    (start, 4, w0, w1, w2, w3)
  } else if win == 3 {
    let x0 = axis[start]
    let x1 = axis[start + 1]
    let x2 = axis[start + 2]
    let d0 = x - x0
    let d1 = x - x1
    let d2 = x - x2
    let w0 = d1 * d2 / ((x0 - x1) * (x0 - x2))
    let w1 = d0 * d2 / ((x1 - x0) * (x1 - x2))
    let w2 = d0 * d1 / ((x2 - x0) * (x2 - x1))
    (start, 3, w0, w1, w2, 0.0)
  } else {
    let x0 = axis[start]
    let x1 = axis[start + 1]
    let t = (x - x0) / (x1 - x0)
    (start, 2, 1.0 - t, t, 0.0, 0.0)
  }
}

///|
/// Zero-allocation recursive contraction over precomputed per-dimension Lagrange weights.
fn contract_cubic(
  values : FixedArray[Double],
  strides : Array[Int],
  starts : FixedArray[Int],
  wins : FixedArray[Int],
  weights : FixedArray[Double],
  dim : Int,
  ndim : Int,
  base_offset : Int,
) -> Double {
  let start = starts.unsafe_get(dim)
  let win = wins.unsafe_get(dim)
  let stride = strides[dim]
  let woff = dim * 4
  let mut acc = 0.0
  if dim == ndim - 1 {
    for i = 0; i < win; i = i + 1 {
      acc += weights.unsafe_get(woff + i) *
        values.unsafe_get(base_offset + (start + i) * stride)
    }
  } else {
    for i = 0; i < win; i = i + 1 {
      acc += weights.unsafe_get(woff + i) *
        contract_cubic(
          values,
          strides,
          starts,
          wins,
          weights,
          dim + 1,
          ndim,
          base_offset + (start + i) * stride,
        )
    }
  }
  acc
}

///|
/// Iterative multilinear folding for `ndim >= 4` using reusable scratch buffers:
/// folds axis `ndim - 1` during corner loads, then folds axes `ndim - 2 .. 0` sequentially
/// in `2^D - 1` FMAs instead of `D * 2^D` weight multiplications.
fn eval_linear_nd_fold(
  grids : Array[Array[Double]],
  vals : FixedArray[Double],
  strides : Array[Int],
  point : Array[Double],
  ndim : Int,
  fracs : FixedArray[Double],
  offs : FixedArray[Int],
  fold_buf : FixedArray[Double],
) -> Double {
  let mut base_off = 0
  for d = 0; d < ndim; d = d + 1 {
    let g = grids.unsafe_get(d)
    let x = point.unsafe_get(d)
    let idx = find_grid_interval(g, x)
    base_off += idx * strides.unsafe_get(d)
    let x0 = g.unsafe_get(idx)
    fracs.unsafe_set(d, (x - x0) / (g.unsafe_get(idx + 1) - x0))
  }
  // Build 2^(ndim-1) base offsets with bit b corresponding to axis (ndim - 2 - b)
  offs.unsafe_set(0, base_off)
  let mut step = 1
  for b = 0; b < ndim - 1; b = b + 1 {
    let st = strides.unsafe_get(ndim - 2 - b)
    for m = 0; m < step; m = m + 1 {
      offs.unsafe_set(m + step, offs.unsafe_get(m) + st)
    }
    step = step << 1
  }
  // Load corners and fold last axis (stride == 1) in one pass
  let half = step
  let t_last = fracs.unsafe_get(ndim - 1)
  for m = 0; m < half; m = m + 1 {
    let off = offs.unsafe_get(m)
    let v0 = vals.unsafe_get(off)
    fold_buf.unsafe_set(m, v0 + t_last * (vals.unsafe_get(off + 1) - v0))
  }
  // Iteratively fold axes ndim - 2 down to 0
  let mut cur_len = half >> 1
  for d = ndim - 2; d >= 0; d = d - 1 {
    let td = fracs.unsafe_get(d)
    for i = 0; i < cur_len; i = i + 1 {
      let a = fold_buf.unsafe_get(i << 1)
      let b = fold_buf.unsafe_get((i << 1) + 1)
      fold_buf.unsafe_set(i, a + td * (b - a))
    }
    cur_len = cur_len >> 1
  }
  fold_buf.unsafe_get(0)
}

///|
/// Evaluates the N-dimensional interpolator at a single query `point` of length `D`.
pub fn RegularGridInterpolator::eval(
  self : RegularGridInterpolator,
  point : Array[Double],
) -> Double raise @numeric.NumericError {
  let ndim = self.grids.length()
  if point.length() != ndim {
    raise @numeric.InvalidDimension("RegularGridInterpolator::eval: point dimension mismatch")
  }
  for d = 0; d < ndim; d = d + 1 {
    let g = self.grids[d]
    let x = point[d]
    if x < g[0] || x > g[g.length() - 1] {
      if self.bounds_error {
        raise @numeric.OutOfRange("RegularGridInterpolator::eval: point out of grid bounds")
      } else {
        return self.fill_value
      }
    }
  }
  let vals = self.values
  match self.kind {
    Linear =>
      if ndim == 1 {
        let g0 = self.grids[0]
        let x0 = point[0]
        let i0 = find_grid_interval(g0, x0)
        let t0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0])
        let v0 = vals.unsafe_get(i0)
        v0 + t0 * (vals.unsafe_get(i0 + 1) - v0)
      } else if ndim == 2 {
        let g0 = self.grids[0]
        let g1 = self.grids[1]
        let x0 = point[0]
        let x1 = point[1]
        let i0 = find_grid_interval(g0, x0)
        let i1 = find_grid_interval(g1, x1)
        let t0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0])
        let t1 = (x1 - g1[i1]) / (g1[i1 + 1] - g1[i1])
        let s0 = self.strides[0]
        let off0 = i0 * s0 + i1
        let off1 = off0 + s0
        let c00 = vals.unsafe_get(off0)
        let c01 = vals.unsafe_get(off0 + 1)
        let c10 = vals.unsafe_get(off1)
        let c11 = vals.unsafe_get(off1 + 1)
        let v0 = c00 + t1 * (c01 - c00)
        let v1 = c10 + t1 * (c11 - c10)
        v0 + t0 * (v1 - v0)
      } else if ndim == 3 {
        let g0 = self.grids[0]
        let g1 = self.grids[1]
        let g2 = self.grids[2]
        let x0 = point[0]
        let x1 = point[1]
        let x2 = point[2]
        let i0 = find_grid_interval(g0, x0)
        let i1 = find_grid_interval(g1, x1)
        let i2 = find_grid_interval(g2, x2)
        let t0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0])
        let t1 = (x1 - g1[i1]) / (g1[i1 + 1] - g1[i1])
        let t2 = (x2 - g2[i2]) / (g2[i2 + 1] - g2[i2])
        let s0 = self.strides[0]
        let s1 = self.strides[1]
        let b00 = i0 * s0 + i1 * s1 + i2
        let b01 = b00 + s1
        let b10 = b00 + s0
        let b11 = b10 + s1
        let c00 = vals.unsafe_get(b00) +
          t2 * (vals.unsafe_get(b00 + 1) - vals.unsafe_get(b00))
        let c01 = vals.unsafe_get(b01) +
          t2 * (vals.unsafe_get(b01 + 1) - vals.unsafe_get(b01))
        let c10 = vals.unsafe_get(b10) +
          t2 * (vals.unsafe_get(b10 + 1) - vals.unsafe_get(b10))
        let c11 = vals.unsafe_get(b11) +
          t2 * (vals.unsafe_get(b11 + 1) - vals.unsafe_get(b11))
        let c0 = c00 + t1 * (c01 - c00)
        let c1 = c10 + t1 * (c11 - c10)
        c0 + t0 * (c1 - c0)
      } else {
        let half = 1 << (ndim - 1)
        let fracs = FixedArray::make(ndim, 0.0)
        let offs = FixedArray::make(half, 0)
        let fold_buf = FixedArray::make(half, 0.0)
        eval_linear_nd_fold(
          self.grids,
          vals,
          self.strides,
          point,
          ndim,
          fracs,
          offs,
          fold_buf,
        )
      }
    Cubic =>
      if ndim == 1 {
        let (s0, w0_n, a0, a1, a2, a3) = lagrange_stencil_weights(
          self.grids[0],
          point[0],
        )
        let mut acc = a0 * vals.unsafe_get(s0) + a1 * vals.unsafe_get(s0 + 1)
        if w0_n >= 3 {
          acc += a2 * vals.unsafe_get(s0 + 2)
        }
        if w0_n == 4 {
          acc += a3 * vals.unsafe_get(s0 + 3)
        }
        acc
      } else if ndim == 2 {
        let (s0, n0, a0, a1, a2, a3) = lagrange_stencil_weights(
          self.grids[0],
          point[0],
        )
        let (s1, n1, b0, b1, b2, b3) = lagrange_stencil_weights(
          self.grids[1],
          point[1],
        )
        let st0 = self.strides[0]
        let mut total = 0.0
        for i = 0; i < n0; i = i + 1 {
          let wi = match i {
            0 => a0
            1 => a1
            2 => a2
            _ => a3
          }
          let row = (s0 + i) * st0 + s1
          let mut inner = b0 * vals.unsafe_get(row) +
            b1 * vals.unsafe_get(row + 1)
          if n1 >= 3 {
            inner += b2 * vals.unsafe_get(row + 2)
          }
          if n1 == 4 {
            inner += b3 * vals.unsafe_get(row + 3)
          }
          total += wi * inner
        }
        total
      } else if ndim == 3 {
        let (s0, n0, a0, a1, a2, a3) = lagrange_stencil_weights(
          self.grids[0],
          point[0],
        )
        let (s1, n1, b0, b1, b2, b3) = lagrange_stencil_weights(
          self.grids[1],
          point[1],
        )
        let (s2, n2, c0, c1, c2, c3) = lagrange_stencil_weights(
          self.grids[2],
          point[2],
        )
        let st0 = self.strides[0]
        let st1 = self.strides[1]
        let mut total = 0.0
        for i = 0; i < n0; i = i + 1 {
          let wi = match i {
            0 => a0
            1 => a1
            2 => a2
            _ => a3
          }
          let base0 = (s0 + i) * st0
          let mut sum1 = 0.0
          for j = 0; j < n1; j = j + 1 {
            let wj = match j {
              0 => b0
              1 => b1
              2 => b2
              _ => b3
            }
            let base1 = base0 + (s1 + j) * st1 + s2
            let mut sum2 = c0 * vals.unsafe_get(base1) +
              c1 * vals.unsafe_get(base1 + 1)
            if n2 >= 3 {
              sum2 += c2 * vals.unsafe_get(base1 + 2)
            }
            if n2 == 4 {
              sum2 += c3 * vals.unsafe_get(base1 + 3)
            }
            sum1 += wj * sum2
          }
          total += wi * sum1
        }
        total
      } else {
        let starts = FixedArray::make(ndim, 0)
        let wins = FixedArray::make(ndim, 0)
        let weights = FixedArray::make(ndim * 4, 0.0)
        for d = 0; d < ndim; d = d + 1 {
          let (st, wn, w0, w1, w2, w3) = lagrange_stencil_weights(
            self.grids[d],
            point[d],
          )
          starts.unsafe_set(d, st)
          wins.unsafe_set(d, wn)
          let woff = d * 4
          weights.unsafe_set(woff, w0)
          weights.unsafe_set(woff + 1, w1)
          weights.unsafe_set(woff + 2, w2)
          weights.unsafe_set(woff + 3, w3)
        }
        contract_cubic(vals, self.strides, starts, wins, weights, 0, ndim, 0)
      }
  }
}

///|
/// Batch evaluation at an array of query points with preallocated output and hoisted scratch buffers.
pub fn RegularGridInterpolator::eval_batch(
  self : RegularGridInterpolator,
  points : Array[Array[Double]],
) -> Array[Double] raise @numeric.NumericError {
  let nq = points.length()
  let out = Array::make(nq, 0.0)
  let ndim = self.grids.length()
  if ndim < 4 {
    for q = 0; q < nq; q = q + 1 {
      out.unsafe_set(q, self.eval(points.unsafe_get(q)))
    }
    return out
  }
  let vals = self.values
  match self.kind {
    Linear => {
      let half = 1 << (ndim - 1)
      let fracs = FixedArray::make(ndim, 0.0)
      let offs = FixedArray::make(half, 0)
      let fold_buf = FixedArray::make(half, 0.0)
      for q = 0; q < nq; q = q + 1 {
        let point = points.unsafe_get(q)
        if point.length() != ndim {
          raise @numeric.InvalidDimension(
            "RegularGridInterpolator::eval: point dimension mismatch",
          )
        }
        let mut oob = false
        for d = 0; d < ndim; d = d + 1 {
          let g = self.grids.unsafe_get(d)
          let x = point.unsafe_get(d)
          if x < g.unsafe_get(0) || x > g.unsafe_get(g.length() - 1) {
            if self.bounds_error {
              raise @numeric.OutOfRange(
                "RegularGridInterpolator::eval: point out of grid bounds",
              )
            } else {
              oob = true
              break
            }
          }
        }
        if oob {
          out.unsafe_set(q, self.fill_value)
        } else {
          out.unsafe_set(
            q,
            eval_linear_nd_fold(
              self.grids,
              vals,
              self.strides,
              point,
              ndim,
              fracs,
              offs,
              fold_buf,
            ),
          )
        }
      }
    }
    Cubic => {
      let starts = FixedArray::make(ndim, 0)
      let wins = FixedArray::make(ndim, 0)
      let weights = FixedArray::make(ndim * 4, 0.0)
      for q = 0; q < nq; q = q + 1 {
        let point = points.unsafe_get(q)
        if point.length() != ndim {
          raise @numeric.InvalidDimension(
            "RegularGridInterpolator::eval: point dimension mismatch",
          )
        }
        let mut oob = false
        for d = 0; d < ndim; d = d + 1 {
          let g = self.grids.unsafe_get(d)
          let x = point.unsafe_get(d)
          if x < g.unsafe_get(0) || x > g.unsafe_get(g.length() - 1) {
            if self.bounds_error {
              raise @numeric.OutOfRange(
                "RegularGridInterpolator::eval: point out of grid bounds",
              )
            } else {
              oob = true
              break
            }
          }
        }
        if oob {
          out.unsafe_set(q, self.fill_value)
        } else {
          for d = 0; d < ndim; d = d + 1 {
            let (st, wn, w0, w1, w2, w3) = lagrange_stencil_weights(
              self.grids.unsafe_get(d),
              point.unsafe_get(d),
            )
            starts.unsafe_set(d, st)
            wins.unsafe_set(d, wn)
            let woff = d * 4
            weights.unsafe_set(woff, w0)
            weights.unsafe_set(woff + 1, w1)
            weights.unsafe_set(woff + 2, w2)
            weights.unsafe_set(woff + 3, w3)
          }
          out.unsafe_set(
            q,
            contract_cubic(vals, self.strides, starts, wins, weights, 0, ndim, 0),
          )
        }
      }
    }
  }
  out
}

///|
/// Akima (1970) 1D local piecewise-cubic interpolator (`scipy.interpolate.Akima1DInterpolator`).
/// Produces smooth `C^1` curves without Gibbs overshoot near sharp steps or peaks.
#derive(Debug)
pub struct Akima1DInterpolator {
  xs : Array[Double]
  ys : Array[Double]
  slopes : Array[Double]
  priv c2 : FixedArray[Double]
  priv c3 : FixedArray[Double]
}

///|
pub fn Akima1DInterpolator::new(
  xs : Array[Double],
  ys : Array[Double],
) -> Akima1DInterpolator raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() || n < 2 {
    raise @numeric.InvalidDimension("Akima1DInterpolator::new: need >= 2 matching points")
  }
  for i = 0; i + 1 < n; i = i + 1 {
    if xs[i + 1] <= xs[i] {
      raise @numeric.InvalidInput("Akima1DInterpolator::new: xs must be strictly increasing")
    }
  }
  if n == 2 {
    let m = (ys[1] - ys[0]) / (xs[1] - xs[0])
    return {
      xs: xs.copy(),
      ys: ys.copy(),
      slopes: [m, m],
      c2: FixedArray::make(1, 0.0),
      c3: FixedArray::make(1, 0.0),
    }
  }
  // Secant slopes m[k] for k = 0..n-2 padded with 2 extrapolated slopes at each end -> length n + 3
  // m_ext[i + 2] = (y[i+1] - y[i]) / (x[i+1] - x[i])
  let m_ext = Array::make(n + 3, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    m_ext[i + 2] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
  }
  // Akima boundary slope extrapolation
  m_ext[1] = 2.0 * m_ext[2] - m_ext[3]
  m_ext[0] = 2.0 * m_ext[1] - m_ext[2]
  m_ext[n + 1] = 2.0 * m_ext[n] - m_ext[n - 1]
  m_ext[n + 2] = 2.0 * m_ext[n + 1] - m_ext[n]
  let slopes = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let dm1 = (m_ext[i + 3] - m_ext[i + 2]).abs()
    let dm2 = (m_ext[i + 1] - m_ext[i]).abs()
    let denom = dm1 + dm2
    if denom > 0.0 {
      slopes[i] = (dm1 * m_ext[i + 1] + dm2 * m_ext[i + 2]) / denom
    } else {
      slopes[i] = 0.5 * (m_ext[i + 1] + m_ext[i + 2])
    }
  }
  let segs = n - 1
  let c2 = FixedArray::make(segs, 0.0)
  let c3 = FixedArray::make(segs, 0.0)
  for i = 0; i < segs; i = i + 1 {
    let h = xs[i + 1] - xs[i]
    let delta = m_ext[i + 2]
    let s0 = slopes[i]
    let s1 = slopes[i + 1]
    c2[i] = (3.0 * delta - 2.0 * s0 - s1) / h
    c3[i] = (s0 + s1 - 2.0 * delta) / (h * h)
  }
  { xs: xs.copy(), ys: ys.copy(), slopes, c2, c3 }
}

///|
pub fn Akima1DInterpolator::eval(self : Akima1DInterpolator, x : Double) -> Double {
  let i = find_grid_interval(self.xs, x)
  let dx = x - self.xs[i]
  ((self.c3.unsafe_get(i) * dx + self.c2.unsafe_get(i)) * dx + self.slopes[i]) *
  dx +
  self.ys[i]
}

///|
pub fn Akima1DInterpolator::deriv(self : Akima1DInterpolator, x : Double) -> Double {
  let i = find_grid_interval(self.xs, x)
  let dx = x - self.xs[i]
  (3.0 * self.c3.unsafe_get(i) * dx + 2.0 * self.c2.unsafe_get(i)) * dx +
  self.slopes[i]
}

///|
pub fn Akima1DInterpolator::eval_array(
  self : Akima1DInterpolator,
  xs : Array[Double],
) -> Array[Double] {
  let qlen = xs.length()
  let out = Array::make(qlen, 0.0)
  let mut prev = 0
  for k = 0; k < qlen; k = k + 1 {
    let x = xs[k]
    let i = find_interval_hint(self.xs, x, prev)
    prev = i
    let dx = x - self.xs[i]
    out[k] = ((self.c3.unsafe_get(i) * dx + self.c2.unsafe_get(i)) * dx +
      self.slopes[i]) *
      dx +
      self.ys[i]
  }
  out
}

///|
/// Penalized natural cubic smoothing spline (`UnivariateSpline`) minimizing:
/// `sum_{i=0}^{n-1} w_i^2 * (y_i - s(x_i))^2 + lam * int_{x_0}^{x_{n-1}} (s''(x))^2 dx`.
/// Uses the exact Reinsch banded linear system, supporting either direct smoothing penalty `lam`
/// or a SciPy-style target weighted residual sum `s` (automatic safeguarded secant on `1/sqrt(RSS)`).
#derive(Debug)
pub struct UnivariateSpline {
  spline : CubicSpline
  lam : Double
  residual_sum : Double
}

///|
priv struct ReinschWorkspace {
  n : Int
  m : Int
  inv_w2 : FixedArray[Double]
  ws : FixedArray[Double]
  ys : FixedArray[Double]
  q_a : FixedArray[Double]
  q_b : FixedArray[Double]
  q_c : FixedArray[Double]
  r0 : FixedArray[Double]
  r1 : FixedArray[Double]
  qtq0 : FixedArray[Double]
  qtq1 : FixedArray[Double]
  qtq2 : FixedArray[Double]
  rhs : FixedArray[Double]
  // Reusable solver workspace
  dd : FixedArray[Double]
  l1 : FixedArray[Double]
  l2 : FixedArray[Double]
  sol : FixedArray[Double]
  qm : FixedArray[Double]
}

///|
fn ReinschWorkspace::new(
  xs : Array[Double],
  ys : Array[Double],
  ws : Array[Double],
) -> ReinschWorkspace {
  let n = xs.length()
  let m = n - 2
  let h = FixedArray::makei(n - 1, fn(i) { xs[i + 1] - xs[i] })
  let inv_w2 = FixedArray::makei(n, fn(i) { 1.0 / (ws[i] * ws[i]) })
  let ws_f = FixedArray::makei(n, fn(i) { ws[i] })
  let ys_f = FixedArray::makei(n, fn(i) { ys[i] })
  let q_a = FixedArray::makei(m, fn(j) { 1.0 / h[j] })
  let q_b = FixedArray::makei(m, fn(j) { -(1.0 / h[j] + 1.0 / h[j + 1]) })
  let q_c = FixedArray::makei(m, fn(j) { 1.0 / h[j + 1] })
  let r0 = FixedArray::make(m, 0.0)
  let r1 = FixedArray::make(if m > 1 { m - 1 } else { 0 }, 0.0)
  let qtq0 = FixedArray::make(m, 0.0)
  let qtq1 = FixedArray::make(if m > 1 { m - 1 } else { 0 }, 0.0)
  let qtq2 = FixedArray::make(if m > 2 { m - 2 } else { 0 }, 0.0)
  let rhs = FixedArray::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    r0[j] = (h[j] + h[j + 1]) / 3.0
    qtq0[j] = q_a[j] * q_a[j] * inv_w2[j] +
      q_b[j] * q_b[j] * inv_w2[j + 1] +
      q_c[j] * q_c[j] * inv_w2[j + 2]
    rhs[j] = q_a[j] * ys_f[j] + q_b[j] * ys_f[j + 1] + q_c[j] * ys_f[j + 2]
    if j + 1 < m {
      r1[j] = h[j + 1] / 6.0
      qtq1[j] = q_b[j] * q_a[j + 1] * inv_w2[j + 1] +
        q_c[j] * q_b[j + 1] * inv_w2[j + 2]
    }
    if j + 2 < m {
      qtq2[j] = q_c[j] * q_a[j + 2] * inv_w2[j + 2]
    }
  }
  {
    n,
    m,
    inv_w2,
    ws: ws_f,
    ys: ys_f,
    q_a,
    q_b,
    q_c,
    r0,
    r1,
    qtq0,
    qtq1,
    qtq2,
    rhs,
    dd: FixedArray::make(m, 0.0),
    l1: FixedArray::make(if m > 1 { m - 1 } else { 0 }, 0.0),
    l2: FixedArray::make(if m > 2 { m - 2 } else { 0 }, 0.0),
    sol: FixedArray::make(m, 0.0),
    qm: FixedArray::make(n, 0.0),
  }
}

///|
/// Solves `(R + lam * Q^T W^{-2} Q) m = Q^T y` in-place via symmetric pentadiagonal LDL^T
/// with zero heap allocations, updating `self.qm` and returning weighted `rss`.
fn ReinschWorkspace::solve_rss(
  self : ReinschWorkspace,
  lam : Double,
) -> Double raise @numeric.NumericError {
  let n = self.n
  let m = self.m
  if lam <= 0.0 || m <= 0 {
    for i = 0; i < n; i = i + 1 {
      self.qm.unsafe_set(i, 0.0)
    }
    return 0.0
  }
  let dd = self.dd
  let l1 = self.l1
  let l2 = self.l2
  let sol = self.sol
  let r0 = self.r0
  let r1 = self.r1
  let qtq0 = self.qtq0
  let qtq1 = self.qtq1
  let qtq2 = self.qtq2
  let mut spd_ok = true
  for j = 0; j < m; j = j + 1 {
    let mut dj = r0.unsafe_get(j) + lam * qtq0.unsafe_get(j)
    if j >= 1 {
      let lv1 = l1.unsafe_get(j - 1)
      dj -= lv1 * lv1 * dd.unsafe_get(j - 1)
    }
    if j >= 2 {
      let lv2 = l2.unsafe_get(j - 2)
      dj -= lv2 * lv2 * dd.unsafe_get(j - 2)
    }
    if dj <= 1.0e-300 {
      spd_ok = false
      break
    }
    dd.unsafe_set(j, dj)
    if j + 1 < m {
      let mut s1 = r1.unsafe_get(j) + lam * qtq1.unsafe_get(j)
      if j >= 1 {
        s1 -= l2.unsafe_get(j - 1) * l1.unsafe_get(j - 1) * dd.unsafe_get(j - 1)
      }
      l1.unsafe_set(j, s1 / dj)
    }
    if j + 2 < m {
      l2.unsafe_set(j, lam * qtq2.unsafe_get(j) / dj)
    }
  }
  if spd_ok {
    // Forward solve L z = rhs
    for j = 0; j < m; j = j + 1 {
      let mut v = self.rhs.unsafe_get(j)
      if j >= 1 {
        v -= l1.unsafe_get(j - 1) * sol.unsafe_get(j - 1)
      }
      if j >= 2 {
        v -= l2.unsafe_get(j - 2) * sol.unsafe_get(j - 2)
      }
      sol.unsafe_set(j, v)
    }
    // Diagonal + backward solve L^T x = D^{-1} z
    for j = m - 1; j >= 0; j = j - 1 {
      let mut v = sol.unsafe_get(j) / dd.unsafe_get(j)
      if j + 1 < m {
        v -= l1.unsafe_get(j) * sol.unsafe_get(j + 1)
      }
      if j + 2 < m {
        v -= l2.unsafe_get(j) * sol.unsafe_get(j + 2)
      }
      sol.unsafe_set(j, v)
    }
  } else {
    let d0 = Array::makei(m, fn(j) { r0[j] + lam * qtq0[j] })
    let d1 = Array::makei(if m > 1 { m - 1 } else { 0 }, fn(j) {
      r1[j] + lam * qtq1[j]
    })
    let d2 = Array::makei(if m > 2 { m - 2 } else { 0 }, fn(j) {
      lam * qtq2[j]
    })
    let rhs_arr = Array::makei(m, fn(j) { self.rhs[j] })
    let m_vec = @linalg.solve_symmetric_pentadiagonal(d0, d1, d2, rhs_arr)
    for j = 0; j < m; j = j + 1 {
      sol.unsafe_set(j, m_vec[j])
    }
  }
  let qm = self.qm
  for i = 0; i < n; i = i + 1 {
    qm.unsafe_set(i, 0.0)
  }
  for j = 0; j < m; j = j + 1 {
    let mj = sol.unsafe_get(j)
    qm.unsafe_set(j, qm.unsafe_get(j) + self.q_a.unsafe_get(j) * mj)
    qm.unsafe_set(j + 1, qm.unsafe_get(j + 1) + self.q_b.unsafe_get(j) * mj)
    qm.unsafe_set(j + 2, qm.unsafe_get(j + 2) + self.q_c.unsafe_get(j) * mj)
  }
  let mut rss = 0.0
  for i = 0; i < n; i = i + 1 {
    let diff = lam * self.inv_w2.unsafe_get(i) * qm.unsafe_get(i)
    let wr = self.ws.unsafe_get(i) * diff
    rss += wr * wr
  }
  rss
}

///|
fn ReinschWorkspace::extract_smoothed_y(
  self : ReinschWorkspace,
  lam : Double,
) -> Array[Double] {
  let n = self.n
  if lam <= 0.0 || self.m <= 0 {
    return Array::makei(n, fn(i) { self.ys.unsafe_get(i) })
  }
  Array::makei(n, fn(i) {
    self.ys.unsafe_get(i) -
    lam * self.inv_w2.unsafe_get(i) * self.qm.unsafe_get(i)
  })
}

///|
/// Fits a penalized smoothing cubic spline to `(xs, ys)` with optional weights `weights?`.
/// - If `lam` is provided, uses that smoothing penalty directly.
/// - Else if `s` (target weighted residual sum `sum w_i^2 (y_i - f(x_i))^2`) is provided,
///   solves for `lam` using Reinsch's safeguarded secant on `1/sqrt(RSS(p)) - 1/sqrt(s)`.
/// - Default (`lam=None, s=None`): uses `s = n` (standard SciPy smoothing default for unit-variance noise).
pub fn UnivariateSpline::new(
  xs : Array[Double],
  ys : Array[Double],
  weights? : Array[Double],
  lam? : Double,
  s? : Double,
) -> UnivariateSpline raise @numeric.NumericError {
  let n = xs.length()
  if n != ys.length() || n < 3 {
    raise @numeric.InvalidDimension("UnivariateSpline::new: requires >= 3 matching points")
  }
  for i = 0; i + 1 < n; i = i + 1 {
    if xs[i + 1] <= xs[i] {
      raise @numeric.InvalidInput("UnivariateSpline::new: xs must be strictly increasing")
    }
  }
  let ws = match weights {
    Some(w) => {
      if w.length() != n {
        raise @numeric.InvalidDimension("UnivariateSpline::new: weights length mismatch")
      }
      for wi in w {
        if wi <= 0.0 {
          raise @numeric.InvalidInput("UnivariateSpline::new: weights must be > 0")
        }
      }
      w.copy()
    }
    None => Array::make(n, 1.0)
  }
  let work = ReinschWorkspace::new(xs, ys, ws)
  let (chosen_lam, smooth_y, rss) = match lam {
    Some(l) => {
      if l < 0.0 {
        raise @numeric.InvalidInput("UnivariateSpline::new: lam must be >= 0")
      }
      let r = work.solve_rss(l)
      (l, work.extract_smoothed_y(l), r)
    }
    None => {
      let target = match s {
        Some(sv) =>
          if sv < 0.0 {
            raise @numeric.InvalidInput("UnivariateSpline::new: s must be >= 0")
          } else {
            sv
          }
        None => n.to_double()
      }
      if target == 0.0 {
        (0.0, ys.copy(), 0.0)
      } else {
        // Scale-invariant initial guess: lambda scales like h^3 * w^2
        let h_avg = (xs[n - 1] - xs[0]) / (n - 1).to_double()
        let mut w_avg = 0.0
        for wi in ws {
          w_avg += wi
        }
        w_avg /= n.to_double()
        let lam0 = @cmp.maximum(1.0e-300, h_avg * h_avg * h_avg * w_avg * w_avg)
        // Bidirectional bracketing: RSS(lam) is strictly monotonically increasing with lam
        let mut lo = lam0
        let mut hi = lam0
        let r0 = work.solve_rss(lam0)
        let mut r_lo = r0
        let mut r_hi = r0
        if r0 < target {
          for _step = 0; _step < 40; _step = _step + 1 {
            hi *= 10.0
            r_hi = work.solve_rss(hi)
            if r_hi >= target {
              break
            }
            lo = hi
            r_lo = r_hi
          }
        } else {
          for _step = 0; _step < 40; _step = _step + 1 {
            lo *= 0.1
            r_lo = work.solve_rss(lo)
            if r_lo <= target {
              break
            }
            hi = lo
            r_hi = r_lo
          }
        }
        if r_hi <= target {
          let r = work.solve_rss(hi)
          (hi, work.extract_smoothed_y(hi), r)
        } else {
          // Safeguarded Illinois secant on Reinsch's concave function
          // phi(p) = 1/sqrt(RSS(1/p)) - 1/sqrt(target), p = 1/lam
          // phi(p_lo) <= 0 <= phi(p_hi) where p_lo = 1/hi, p_hi = 1/lo
          let inv_sqrt_t = 1.0 / target.sqrt()
          let mut p_lo = 1.0 / hi
          let mut p_hi = 1.0 / lo
          let mut f_lo = 1.0 / r_hi.sqrt() - inv_sqrt_t
          let mut f_hi = if r_lo > 1.0e-300 {
            1.0 / r_lo.sqrt() - inv_sqrt_t
          } else {
            1.0e150
          }
          let mut best_lam = (lo * hi).sqrt()
          let mut best_r = r_hi
          let mut side = 0
          for it = 0; it < 32; it = it + 1 {
            let p_mid = if it % 4 == 3 ||
              f_hi > 1.0e100 ||
              (f_hi - f_lo).abs() <= 1.0e-30 {
              (p_lo * p_hi).sqrt()
            } else {
              let cand = p_lo - f_lo * (p_hi - p_lo) / (f_hi - f_lo)
              if cand > p_lo && cand < p_hi {
                cand
              } else {
                (p_lo * p_hi).sqrt()
              }
            }
            let lam_mid = 1.0 / p_mid
            let r_mid = work.solve_rss(lam_mid)
            best_lam = lam_mid
            best_r = r_mid
            if (r_mid - target).abs() <= 1.0e-11 * target ||
              (p_hi - p_lo).abs() <= 1.0e-12 * p_hi {
              break
            }
            let f_mid = if r_mid > 1.0e-300 {
              1.0 / r_mid.sqrt() - inv_sqrt_t
            } else {
              1.0e150
            }
            if f_mid < 0.0 {
              p_lo = p_mid
              f_lo = f_mid
              if side == -1 {
                f_hi *= 0.5
              }
              side = -1
            } else {
              p_hi = p_mid
              f_hi = f_mid
              if side == 1 {
                f_lo *= 0.5
              }
              side = 1
            }
          }
          let gy = work.extract_smoothed_y(best_lam)
          (best_lam, gy, best_r)
        }
      }
    }
  }
  let sp = CubicSpline::new(xs, smooth_y, bc=SplineBoundary::Natural)
  { spline: sp, lam: chosen_lam, residual_sum: rss }
}

///|
pub fn UnivariateSpline::eval(self : UnivariateSpline, x : Double) -> Double {
  self.spline.eval(x)
}

///|
pub fn UnivariateSpline::deriv(self : UnivariateSpline, x : Double) -> Double {
  self.spline.deriv(x)
}

///|
pub fn UnivariateSpline::eval_array(
  self : UnivariateSpline,
  xs : Array[Double],
) -> Array[Double] {
  self.spline.eval_array(xs)
}
