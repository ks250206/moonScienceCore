///|
/// 2D Image Morphology & Segmentation:
/// - Separable O(H*W) grayscale/binary morphological erosion, dilation, opening, and closing
///   with square `(2r+1) x (2r+1)` structuring element and clamped borders
/// - Otsu optimal global thresholding (`otsu_threshold`)
/// - Two-pass union-find 2D connected components labeling (`connected_components2d`)

///|
/// Connected-components labeling result for a 2D binary mask.
/// `labels[r * cols + c]` is `0` for background pixels and `1 .. num_components`
/// for foreground components in scanline discovery order; `areas[k - 1]` is the
/// pixel count of component `k`.
#derive(Debug)
pub struct ConnectedComponents2D {
  labels : Array[Int]
  num_components : Int
  areas : Array[Int]
}

///|
pub impl Show for ConnectedComponents2D with output(self, logger) {
  logger.write_string(
    "ConnectedComponents2D(num_components=\{self.num_components}, areas=[",
  )
  for i = 0; i < self.areas.length(); i = i + 1 {
    if i > 0 {
      logger.write_string(", ")
    }
    logger.write_string(self.areas[i].to_string())
  }
  logger.write_string("])")
}

///|
fn validate_image2d_dims(
  len : Int,
  rows : Int,
  cols : Int,
  ctx : String,
) -> Unit raise @numeric.NumericError {
  if rows <= 0 || cols <= 0 {
    raise @numeric.InvalidDimension(
      "\{ctx}: rows and cols must be positive",
    )
  }
  if rows.to_int64() * cols.to_int64() != len.to_int64() {
    raise @numeric.InvalidDimension(
      "\{ctx}: array length \{len} does not match rows*cols (\{rows}*\{cols})",
    )
  }
}

///|
/// Separable O(H*W) 2D sliding-window min (`is_dilate=false`) or max (`is_dilate=true`)
/// with square `(2*radius+1) x (2*radius+1)` structuring element and clamped borders.
fn morph_square2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius : Int,
  is_dilate : Bool,
  ctx : String,
) -> Array[Double] raise @numeric.NumericError {
  validate_image2d_dims(img.length(), rows, cols, ctx)
  if radius < 0 {
    raise @numeric.InvalidInput("\{ctx}: radius must be non-negative")
  }
  if radius == 0 {
    return img.copy()
  }
  let n_total = rows * cols
  let tmp = FixedArray::make(n_total, 0.0)
  let out = Array::make(n_total, 0.0)
  let dq_cap = if rows > cols { rows } else { cols }
  let dq = FixedArray::make(dq_cap, 0)
  // Pass 1: Horizontal 1D min/max along each row
  for r = 0; r < rows; r = r + 1 {
    let base = r * cols
    if radius >= cols - 1 {
      let mut best = img[base]
      for c = 1; c < cols; c = c + 1 {
        let v = img[base + c]
        if is_dilate {
          if v > best {
            best = v
          }
        } else if v < best {
          best = v
        }
      }
      for c = 0; c < cols; c = c + 1 {
        tmp.unsafe_set(base + c, best)
      }
    } else {
      let mut head = 0
      let mut tail = 0
      for j = 0; j < radius; j = j + 1 {
        let vj = img[base + j]
        if is_dilate {
          while tail > head && img[base + dq.unsafe_get(tail - 1)] <= vj {
            tail -= 1
          }
        } else {
          while tail > head && img[base + dq.unsafe_get(tail - 1)] >= vj {
            tail -= 1
          }
        }
        dq.unsafe_set(tail, j)
        tail += 1
      }
      for c = 0; c < cols; c = c + 1 {
        let hi = c + radius
        if hi < cols {
          let vhi = img[base + hi]
          if is_dilate {
            while tail > head && img[base + dq.unsafe_get(tail - 1)] <= vhi {
              tail -= 1
            }
          } else {
            while tail > head && img[base + dq.unsafe_get(tail - 1)] >= vhi {
              tail -= 1
            }
          }
          dq.unsafe_set(tail, hi)
          tail += 1
        }
        let lo = c - radius
        while head < tail && dq.unsafe_get(head) < lo {
          head += 1
        }
        tmp.unsafe_set(base + c, img[base + dq.unsafe_get(head)])
      }
    }
  }
  // Pass 2: Vertical 1D min/max along each column
  for c = 0; c < cols; c = c + 1 {
    if radius >= rows - 1 {
      let mut best = tmp.unsafe_get(c)
      for r = 1; r < rows; r = r + 1 {
        let v = tmp.unsafe_get(r * cols + c)
        if is_dilate {
          if v > best {
            best = v
          }
        } else if v < best {
          best = v
        }
      }
      for r = 0; r < rows; r = r + 1 {
        out.unsafe_set(r * cols + c, best)
      }
    } else {
      let mut head = 0
      let mut tail = 0
      for j = 0; j < radius; j = j + 1 {
        let vj = tmp.unsafe_get(j * cols + c)
        if is_dilate {
          while tail > head &&
                tmp.unsafe_get(dq.unsafe_get(tail - 1) * cols + c) <= vj {
            tail -= 1
          }
        } else {
          while tail > head &&
                tmp.unsafe_get(dq.unsafe_get(tail - 1) * cols + c) >= vj {
            tail -= 1
          }
        }
        dq.unsafe_set(tail, j)
        tail += 1
      }
      for r = 0; r < rows; r = r + 1 {
        let hi = r + radius
        if hi < rows {
          let vhi = tmp.unsafe_get(hi * cols + c)
          if is_dilate {
            while tail > head &&
                  tmp.unsafe_get(dq.unsafe_get(tail - 1) * cols + c) <= vhi {
              tail -= 1
            }
          } else {
            while tail > head &&
                  tmp.unsafe_get(dq.unsafe_get(tail - 1) * cols + c) >= vhi {
              tail -= 1
            }
          }
          dq.unsafe_set(tail, hi)
          tail += 1
        }
        let lo = r - radius
        while head < tail && dq.unsafe_get(head) < lo {
          head += 1
        }
        out.unsafe_set(r * cols + c, tmp.unsafe_get(dq.unsafe_get(head) * cols + c))
      }
    }
  }
  out
}

///|
/// 2D grayscale/binary morphological erosion with a square `(2*radius+1) x (2*radius+1)`
/// structuring element and clamped border handling.
pub fn erode2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius? : Int = 1,
) -> Array[Double] raise @numeric.NumericError {
  morph_square2d(img, rows, cols, radius, false, "signal::erode2d")
}

///|
/// 2D grayscale/binary morphological dilation with a square `(2*radius+1) x (2*radius+1)`
/// structuring element and clamped border handling.
pub fn dilate2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius? : Int = 1,
) -> Array[Double] raise @numeric.NumericError {
  morph_square2d(img, rows, cols, radius, true, "signal::dilate2d")
}

///|
/// 2D morphological opening (`dilate2d(erode2d(img, ...), ...)`), removing small bright
/// speckles while preserving larger foreground structures.
pub fn opening2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius? : Int = 1,
) -> Array[Double] raise @numeric.NumericError {
  let eroded = morph_square2d(
    img, rows, cols, radius, false, "signal::opening2d",
  )
  morph_square2d(eroded, rows, cols, radius, true, "signal::opening2d")
}

///|
/// 2D morphological closing (`erode2d(dilate2d(img, ...), ...)`), filling small dark
/// holes/gaps while preserving outer foreground boundaries.
pub fn closing2d(
  img : Array[Double],
  rows : Int,
  cols : Int,
  radius? : Int = 1,
) -> Array[Double] raise @numeric.NumericError {
  let dilated = morph_square2d(
    img, rows, cols, radius, true, "signal::closing2d",
  )
  morph_square2d(dilated, rows, cols, radius, false, "signal::closing2d")
}

///|
/// Computes Otsu's optimal global intensity threshold maximizing between-class variance
/// `w0 * w1 * (mu0 - mu1)^2` over an `n_bins`-bin histogram.
///
/// For constant images returns the constant intensity; when multiple adjacent thresholds
/// achieve the exact same maximum between-class variance (e.g., an empty valley between
/// two bimodal peaks), returns the midpoint of the optimal plateau.
pub fn otsu_threshold(
  img : Array[Double],
  n_bins? : Int = 256,
) -> Double raise @numeric.NumericError {
  let n = img.length()
  if n == 0 {
    raise @numeric.InvalidInput("signal::otsu_threshold: image must be non-empty")
  }
  if n_bins < 2 {
    raise @numeric.InvalidInput("signal::otsu_threshold: n_bins must be >= 2")
  }
  let mut v_min = img[0]
  let mut v_max = img[0]
  for i = 0; i < n; i = i + 1 {
    let v = img[i]
    if !@numeric.is_finite(v) {
      raise @numeric.InvalidInput(
        "signal::otsu_threshold: image contains non-finite values",
      )
    }
    if v < v_min {
      v_min = v
    }
    if v > v_max {
      v_max = v
    }
  }
  if v_min == v_max {
    return v_min
  }
  let span = v_max - v_min
  let inv_span = n_bins.to_double() / span
  let bin_width = span / n_bins.to_double()
  let hist = FixedArray::make(n_bins, 0)
  for i = 0; i < n; i = i + 1 {
    let mut b = ((img[i] - v_min) * inv_span).floor().to_int()
    if b < 0 {
      b = 0
    } else if b >= n_bins {
      b = n_bins - 1
    }
    hist.unsafe_set(b, hist.unsafe_get(b) + 1)
  }
  let n_d = n.to_double()
  let mut total_mean = 0.0
  for b = 0; b < n_bins; b = b + 1 {
    let p = hist.unsafe_get(b).to_double() / n_d
    let center = v_min + (b.to_double() + 0.5) * bin_width
    total_mean += p * center
  }
  let mut w0 = 0.0
  let mut sum0 = 0.0
  let mut best_var = -1.0
  let mut best_thresh_sum = 0.0
  let mut best_count = 0
  for b = 0; b < n_bins - 1; b = b + 1 {
    let p = hist.unsafe_get(b).to_double() / n_d
    let center = v_min + (b.to_double() + 0.5) * bin_width
    w0 += p
    sum0 += p * center
    let w1 = 1.0 - w0
    if w0 <= 0.0 || w1 <= 0.0 {
      continue
    }
    let mu0 = sum0 / w0
    let mu1 = (total_mean - sum0) / w1
    let diff = mu0 - mu1
    let between_var = w0 * w1 * diff * diff
    let boundary = v_min + (b + 1).to_double() * bin_width
    if between_var > best_var * (1.0 + 1.0e-12) {
      best_var = between_var
      best_thresh_sum = boundary
      best_count = 1
    } else if (between_var - best_var).abs() <= 1.0e-12 * best_var {
      best_thresh_sum += boundary
      best_count += 1
    }
  }
  if best_count == 0 {
    return 0.5 * (v_min + v_max)
  }
  best_thresh_sum / best_count.to_double()
}

///|
fn uf_find(parent : Array[Int], x : Int) -> Int {
  let mut root = x
  while parent[root] != root {
    root = parent[root]
  }
  let mut cur = x
  while parent[cur] != root {
    let nxt = parent[cur]
    parent[cur] = root
    cur = nxt
  }
  root
}

///|
fn uf_union(parent : Array[Int], a : Int, b : Int) -> Int {
  let ra = uf_find(parent, a)
  let rb = uf_find(parent, b)
  if ra == rb {
    return ra
  }
  if ra < rb {
    parent[rb] = ra
    ra
  } else {
    parent[ra] = rb
    rb
  }
}

///|
/// Two-pass union-find connected components labeling on a 2D binary `mask` (`rows x cols`).
///
/// - `connectivity8`: `false` (default) uses 4-connectivity (up/down/left/right);
///   `true` uses 8-connectivity (including diagonals).
/// - Background pixels (`false`) receive label `0`; foreground components receive
///   contiguous labels `1 .. num_components` with pixel counts in `areas[k - 1]`.
pub fn connected_components2d(
  mask : Array[Bool],
  rows : Int,
  cols : Int,
  connectivity8? : Bool = false,
) -> ConnectedComponents2D raise @numeric.NumericError {
  validate_image2d_dims(
    mask.length(),
    rows,
    cols,
    "signal::connected_components2d",
  )
  let n = rows * cols
  let labels = Array::make(n, 0)
  // Index 0 is unused placeholder for background
  let parent : Array[Int] = [0]
  let mut next_label = 1
  // Pass 1: provisional labeling and equivalence recording
  for r = 0; r < rows; r = r + 1 {
    let row_off = r * cols
    let prev_off = (r - 1) * cols
    for c = 0; c < cols; c = c + 1 {
      let idx = row_off + c
      if !mask[idx] {
        continue
      }
      let mut best = 0
      // Check left neighbor (r, c - 1)
      if c > 0 {
        let l = labels[idx - 1]
        if l != 0 {
          best = uf_find(parent, l)
        }
      }
      if r > 0 {
        // Check up neighbor (r - 1, c)
        let u = labels[prev_off + c]
        if u != 0 {
          best = if best == 0 { uf_find(parent, u) } else { uf_union(parent, best, u) }
        }
        if connectivity8 {
          // Check up-left neighbor (r - 1, c - 1)
          if c > 0 {
            let ul = labels[prev_off + c - 1]
            if ul != 0 {
              best = if best == 0 {
                uf_find(parent, ul)
              } else {
                uf_union(parent, best, ul)
              }
            }
          }
          // Check up-right neighbor (r - 1, c + 1)
          if c + 1 < cols {
            let ur = labels[prev_off + c + 1]
            if ur != 0 {
              best = if best == 0 {
                uf_find(parent, ur)
              } else {
                uf_union(parent, best, ur)
              }
            }
          }
        }
      }
      if best == 0 {
        labels.unsafe_set(idx, next_label)
        parent.push(next_label)
        next_label += 1
      } else {
        labels.unsafe_set(idx, best)
      }
    }
  }
  // Pass 2: flatten union-find and remap to contiguous 1..num_components in scanline order
  let remap = FixedArray::make(next_label, 0)
  let areas : Array[Int] = []
  let mut num_components = 0
  for i = 0; i < n; i = i + 1 {
    let l = labels.unsafe_get(i)
    if l == 0 {
      continue
    }
    let root = uf_find(parent, l)
    let mut final_lbl = remap.unsafe_get(root)
    if final_lbl == 0 {
      num_components += 1
      final_lbl = num_components
      remap.unsafe_set(root, final_lbl)
      areas.push(0)
    }
    labels.unsafe_set(i, final_lbl)
    areas[final_lbl - 1] = areas[final_lbl - 1] + 1
  }
  { labels, num_components, areas }
}
