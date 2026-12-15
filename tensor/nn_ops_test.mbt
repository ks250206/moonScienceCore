///|
test "Tensor indexing and masking: clip, where_select, gather, scatter_add" {
  let x = @tensor.Tensor::new([2, 3], [-2.5, -0.5, 0.0, 0.5, 2.0, 5.0])
  let clipped = x.clip(-1.0, 2.0)
  assert_eq(clipped.shape, [2, 3])
  assert_true(@numeric.approx_eq(clipped.get([0, 0]), -1.0))
  assert_true(@numeric.approx_eq(clipped.get([0, 1]), -0.5))
  assert_true(@numeric.approx_eq(clipped.get([1, 2]), 2.0))

  // where_select same-shape and broadcast
  let a = @tensor.Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let b = @tensor.Tensor::new([1, 3], [10.0, 20.0, 30.0])
  let mask = [true, false, true, false, true, false]
  let sel = @tensor.where_select(mask, a, b)
  assert_eq(sel.shape, [2, 3])
  assert_true(@numeric.approx_eq(sel.get([0, 0]), 1.0))
  assert_true(@numeric.approx_eq(sel.get([0, 1]), 20.0))
  assert_true(@numeric.approx_eq(sel.get([0, 2]), 3.0))
  assert_true(@numeric.approx_eq(sel.get([1, 0]), 10.0))
  assert_true(@numeric.approx_eq(sel.get([1, 1]), 5.0))
  assert_true(@numeric.approx_eq(sel.get([1, 2]), 30.0))

  // gather along axis 0 and axis 1
  let g0 = a.gather(0, [1, 0, 1])
  assert_eq(g0.shape, [3, 3])
  assert_true(@numeric.approx_eq(g0.get([0, 1]), 5.0))
  assert_true(@numeric.approx_eq(g0.get([1, 2]), 3.0))
  assert_true(@numeric.approx_eq(g0.get([2, 0]), 4.0))

  let g1 = a.gather(1, [2, 0])
  assert_eq(g1.shape, [2, 2])
  assert_true(@numeric.approx_eq(g1.get([0, 0]), 3.0))
  assert_true(@numeric.approx_eq(g1.get([0, 1]), 1.0))
  assert_true(@numeric.approx_eq(g1.get([1, 0]), 6.0))
  assert_true(@numeric.approx_eq(g1.get([1, 1]), 4.0))

  // Bounds validation for gather
  let mut caught = false
  try {
    let _ = a.gather(1, [0, 3])
  } catch {
    @numeric.BoundsError(_) => caught = true
    _ => ()
  }
  assert_true(caught)

  // scatter_add with duplicate indices along axis 0 and axis 1
  let base = @tensor.Tensor::zeros([3, 2])
  let upd0 = @tensor.Tensor::new([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let sc0 = base.scatter_add(0, [0, 2, 0], upd0)
  assert_true(@numeric.approx_eq(sc0.get([0, 0]), 6.0))
  assert_true(@numeric.approx_eq(sc0.get([0, 1]), 8.0))
  assert_true(@numeric.approx_eq(sc0.get([1, 0]), 0.0))
  assert_true(@numeric.approx_eq(sc0.get([2, 0]), 3.0))
  assert_true(@numeric.approx_eq(sc0.get([2, 1]), 4.0))

  let upd1 = @tensor.Tensor::new([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let sc1 = base.scatter_add(1, [1, 1], upd1)
  assert_true(@numeric.approx_eq(sc1.get([0, 0]), 0.0))
  assert_true(@numeric.approx_eq(sc1.get([0, 1]), 3.0))
  assert_true(@numeric.approx_eq(sc1.get([1, 1]), 7.0))
  assert_true(@numeric.approx_eq(sc1.get([2, 1]), 11.0))
}

///|
test "Numerically stable activations and normalizations" {
  let x = @tensor.Tensor::new([5], [-1000.0, -1.0, 0.0, 1.0, 1000.0])

  let r = x.relu()
  assert_true(@numeric.approx_eq(r.get([0]), 0.0))
  assert_true(@numeric.approx_eq(r.get([1]), 0.0))
  assert_true(@numeric.approx_eq(r.get([3]), 1.0))

  let lr = x.leaky_relu(alpha=0.2)
  assert_true(@numeric.approx_eq(lr.get([1]), -0.2))
  assert_true(@numeric.approx_eq(lr.get([3]), 1.0))

  let sig = x.sigmoid()
  assert_true(@numeric.approx_eq(sig.get([0]), 0.0, atol=1.0e-15))
  assert_true(@numeric.approx_eq(sig.get([2]), 0.5, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(sig.get([4]), 1.0, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(sig.get([1]) + sig.get([3]), 1.0, rtol=1.0e-14))

  let sp = x.softplus()
  assert_true(@numeric.approx_eq(sp.get([0]), 0.0, atol=1.0e-15))
  assert_true(@numeric.approx_eq(sp.get([2]), @numeric.LN_2, rtol=1.0e-14))
  assert_true(@numeric.approx_eq(sp.get([4]), 1000.0, rtol=1.0e-12))

  let sp2 = @tensor.Tensor::new([2], [0.0, 2.0]).softplus(beta=2.0)
  assert_true(@numeric.approx_eq(sp2.get([0]), @numeric.LN_2 / 2.0, rtol=1.0e-14))
  assert_true(
    @numeric.approx_eq(sp2.get([1]), 0.5 * @math.ln(1.0 + @math.exp(4.0)), rtol=1.0e-14),
  )

  let ge = @tensor.Tensor::new([3], [-1.0, 0.0, 1.0]).gelu()
  assert_true(@numeric.approx_eq(ge.get([1]), 0.0, atol=1.0e-15))
  // gelu(1.0) = 0.5 * (1 + erf(1/sqrt(2))) ≈ 0.8413447460685429
  assert_true(@numeric.approx_eq(ge.get([2]), 0.8413447460685429, rtol=1.0e-12))
  assert_true(@numeric.approx_eq(ge.get([0]), -0.15865525393145707, rtol=1.0e-12))

  let si = @tensor.Tensor::new([3], [-2.0, 0.0, 2.0]).silu()
  assert_true(@numeric.approx_eq(si.get([1]), 0.0, atol=1.0e-15))
  assert_true(
    @numeric.approx_eq(si.get([2]), 2.0 / (1.0 + @math.exp(-2.0)), rtol=1.0e-14),
  )

  let th = @tensor.Tensor::new([2], [0.0, 1.0]).tanh()
  assert_true(@numeric.approx_eq(th.get([0]), 0.0, atol=1.0e-15))
  assert_true(@numeric.approx_eq(th.get([1]), @math.tanh(1.0), rtol=1.0e-14))

  // logsumexp / softmax / log_softmax with huge shift (+1000)
  let logits = @tensor.Tensor::new(
    [2, 3],
    [1000.0, 1001.0, 1002.0, -500.0, -500.0, -500.0],
  )
  let lse = logits.logsumexp(1, keepdims=true)
  assert_eq(lse.shape, [2, 1])
  let expected_lse0 = 1002.0 + @math.ln(@math.exp(-2.0) + @math.exp(-1.0) + 1.0)
  assert_true(@numeric.approx_eq(lse.get([0, 0]), expected_lse0, rtol=1.0e-12))
  assert_true(@numeric.approx_eq(lse.get([1, 0]), -500.0 + @math.ln(3.0), rtol=1.0e-12))

  let sm = logits.softmax(1)
  assert_true(
    @numeric.approx_eq(sm.get([0, 0]) + sm.get([0, 1]) + sm.get([0, 2]), 1.0, rtol=1.0e-13),
  )
  assert_true(@numeric.approx_eq(sm.get([1, 0]), 1.0 / 3.0, rtol=1.0e-13))

  let lsm = logits.log_softmax(1)
  assert_true(@numeric.approx_eq(@math.exp(lsm.get([0, 2])), sm.get([0, 2]), rtol=1.0e-13))
  assert_true(@numeric.approx_eq(lsm.get([1, 1]), -@math.ln(3.0), rtol=1.0e-13))

  // Non-last axis softmax/logsumexp (axis 0)
  let sm0 = @tensor.Tensor::new([2, 2], [0.0, 1.0, 0.0, 1.0]).softmax(0)
  assert_true(@numeric.approx_eq(sm0.get([0, 0]), 0.5, rtol=1.0e-13))
  assert_true(@numeric.approx_eq(sm0.get([1, 1]), 0.5, rtol=1.0e-13))

  // Layer norm along axis 1 and axis 0
  let ln_in = @tensor.Tensor::new([2, 4], [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])
  let ln_out = ln_in.layer_norm(1, eps=1.0e-12)
  let row0_mean = (ln_out.get([0, 0]) + ln_out.get([0, 1]) + ln_out.get([0, 2]) + ln_out.get([0, 3])) / 4.0
  assert_true(@numeric.approx_eq(row0_mean, 0.0, atol=1.0e-12))
  let mut row0_var = 0.0
  for j = 0; j < 4; j = j + 1 {
    let v = ln_out.get([0, j])
    row0_var += v * v
  }
  assert_true(@numeric.approx_eq(row0_var / 4.0, 1.0, rtol=1.0e-10))
  // Scale invariance: row 1 is 10x row 0 -> identical normalized values
  for j = 0; j < 4; j = j + 1 {
    assert_true(@numeric.approx_eq(ln_out.get([0, j]), ln_out.get([1, j]), rtol=1.0e-9))
  }
}

///|
test "Loss functions: MSE, Huber, Cross-Entropy, KL Divergence" {
  let pred = @tensor.Tensor::new([4], [1.0, 2.0, 5.0, -1.0])
  let target = @tensor.Tensor::new([4], [1.5, 2.0, 2.0, 0.0])
  // diffs: -0.5, 0.0, 3.0, -1.0 -> sq: 0.25, 0.0, 9.0, 1.0 -> mean = 10.25 / 4 = 2.5625
  assert_true(@numeric.approx_eq(@tensor.mse_loss(pred, target), 2.5625, rtol=1.0e-14))

  // Huber with delta=1.0:
  // |d|=0.5 -> 0.125; |d|=0 -> 0; |d|=3 -> 1*(3 - 0.5) = 2.5; |d|=1 -> 0.5
  // mean = (0.125 + 0 + 2.5 + 0.5) / 4 = 3.125 / 4 = 0.78125
  assert_true(
    @numeric.approx_eq(@tensor.huber_loss(pred, target, delta=1.0), 0.78125, rtol=1.0e-14),
  )

  // Cross-entropy with extreme logits
  let logits = @tensor.Tensor::new([2, 3], [1000.0, 1001.0, 1002.0, 0.0, 0.0, 0.0])
  let ce = @tensor.cross_entropy_loss(logits, [2, 0])
  let ce0 = @math.ln(@math.exp(-2.0) + @math.exp(-1.0) + 1.0)
  let ce1 = @math.ln(3.0)
  assert_true(@numeric.approx_eq(ce, 0.5 * (ce0 + ce1), rtol=1.0e-12))

  // KL divergence
  let lp = @tensor.Tensor::new([3], [0.2, 0.5, 0.3]).map(fn(v) { @math.ln(v) })
  let lq = @tensor.Tensor::new([3], [0.25, 0.25, 0.5]).map(fn(v) { @math.ln(v) })
  assert_true(@numeric.approx_eq(@tensor.kl_divergence(lp, lp), 0.0, atol=1.0e-15))
  let expected_kl = 0.2 * @math.ln(0.2 / 0.25) +
    0.5 * @math.ln(0.5 / 0.25) +
    0.3 * @math.ln(0.3 / 0.5)
  assert_true(@numeric.approx_eq(@tensor.kl_divergence(lp, lq), expected_kl, rtol=1.0e-13))
}

///|
test "Convolutions (conv1d, conv2d) and Pooling (max_pool2d, avg_pool2d)" {
  // conv1d: N=2, C_in=2, L=5; C_out=3, K=3, stride=2, padding=1
  let x1 = @tensor.Tensor::new(
    [2, 2, 5],
    Array::makei(20, fn(i) { (i + 1).to_double() * 0.25 }),
  )
  let w1 = @tensor.Tensor::new(
    [3, 2, 3],
    Array::makei(18, fn(i) { ((i % 7) - 3).to_double() * 0.5 }),
  )
  let b1 = @tensor.Tensor::new([3], [0.1, -0.2, 0.3])
  let y1 = @tensor.conv1d(x1, w1, bias=b1, stride=2, padding=1)
  // L_out = (5 + 2 - 3) / 2 + 1 = 3
  assert_eq(y1.shape, [2, 3, 3])
  for n = 0; n < 2; n = n + 1 {
    for oc = 0; oc < 3; oc = oc + 1 {
      for o = 0; o < 3; o = o + 1 {
        let mut expected = b1.get([oc])
        for ic = 0; ic < 2; ic = ic + 1 {
          for k = 0; k < 3; k = k + 1 {
            let idx = o * 2 - 1 + k
            if idx >= 0 && idx < 5 {
              expected += x1.get([n, ic, idx]) * w1.get([oc, ic, k])
            }
          }
        }
        assert_true(@numeric.approx_eq(y1.get([n, oc, o]), expected, rtol=1.0e-12, atol=1.0e-12))
      }
    }
  }

  // conv2d: N=2, C_in=2, H=4, W=5; C_out=3, KH=3, KW=2, stride=2, padding=1
  let x2 = @tensor.Tensor::new(
    [2, 2, 4, 5],
    Array::makei(80, fn(i) { ((i * 3) % 11 - 5).to_double() * 0.2 }),
  )
  let w2 = @tensor.Tensor::new(
    [3, 2, 3, 2],
    Array::makei(36, fn(i) { ((i * 5) % 9 - 4).to_double() * 0.3 }),
  )
  let b2 = @tensor.Tensor::new([3], [0.5, -0.25, 0.75])
  let y2 = @tensor.conv2d(x2, w2, bias=b2, stride=2, padding=1)
  // H_out = (4 + 2 - 3)/2 + 1 = 2, W_out = (5 + 2 - 2)/2 + 1 = 3
  assert_eq(y2.shape, [2, 3, 2, 3])
  for n = 0; n < 2; n = n + 1 {
    for oc = 0; oc < 3; oc = oc + 1 {
      for oh = 0; oh < 2; oh = oh + 1 {
        for ow = 0; ow < 3; ow = ow + 1 {
          let mut expected = b2.get([oc])
          for ic = 0; ic < 2; ic = ic + 1 {
            for kh = 0; kh < 3; kh = kh + 1 {
              for kw = 0; kw < 2; kw = kw + 1 {
                let ih = oh * 2 - 1 + kh
                let iw = ow * 2 - 1 + kw
                if ih >= 0 && ih < 4 && iw >= 0 && iw < 5 {
                  expected += x2.get([n, ic, ih, iw]) * w2.get([oc, ic, kh, kw])
                }
              }
            }
          }
          assert_true(
            @numeric.approx_eq(y2.get([n, oc, oh, ow]), expected, rtol=1.0e-12, atol=1.0e-12),
          )
        }
      }
    }
  }

  // max_pool2d & avg_pool2d on [1, 1, 4, 4]
  let img = @tensor.Tensor::new(
    [1, 1, 4, 4],
    [
      1.0, 2.0, 3.0, 4.0,
      5.0, 6.0, 7.0, 8.0,
      9.0, 10.0, 11.0, 12.0,
      13.0, 14.0, 15.0, 16.0,
    ],
  )
  let mp = @tensor.max_pool2d(img, 2)
  assert_eq(mp.shape, [1, 1, 2, 2])
  assert_true(@numeric.approx_eq(mp.get([0, 0, 0, 0]), 6.0))
  assert_true(@numeric.approx_eq(mp.get([0, 0, 0, 1]), 8.0))
  assert_true(@numeric.approx_eq(mp.get([0, 0, 1, 0]), 14.0))
  assert_true(@numeric.approx_eq(mp.get([0, 0, 1, 1]), 16.0))

  let ap = @tensor.avg_pool2d(img, 2, stride=1)
  assert_eq(ap.shape, [1, 1, 3, 3])
  assert_true(@numeric.approx_eq(ap.get([0, 0, 0, 0]), 3.5))
  assert_true(@numeric.approx_eq(ap.get([0, 0, 2, 2]), 13.5))
}

///|
test "Fast paths: 1x1 conv1d/conv2d and flattened batched matmul" {
  // 1x1 conv1d (N=1 and N=2, with & without bias)
  let x1a = @tensor.Tensor::new([1, 3, 4], Array::makei(12, fn(i) { (i + 1).to_double() * 0.2 }))
  let w1a = @tensor.Tensor::new([2, 3, 1], [0.5, -0.3, 0.7, -0.2, 0.4, 0.1])
  let b1a = @tensor.Tensor::new([2], [0.25, -0.5])
  let y1a = @tensor.conv1d(x1a, w1a, bias=b1a)
  assert_eq(y1a.shape, [1, 2, 4])
  for oc = 0; oc < 2; oc = oc + 1 {
    for l = 0; l < 4; l = l + 1 {
      let mut exp = b1a.get([oc])
      for ic = 0; ic < 3; ic = ic + 1 {
        exp += x1a.get([0, ic, l]) * w1a.get([oc, ic, 0])
      }
      assert_true(@numeric.approx_eq(y1a.get([0, oc, l]), exp, rtol=1.0e-12, atol=1.0e-12))
    }
  }
  let x1b = @tensor.Tensor::new([2, 3, 4], Array::makei(24, fn(i) { ((i * 7) % 13 - 6).to_double() * 0.15 }))
  let y1b = @tensor.conv1d(x1b, w1a, bias=b1a)
  assert_eq(y1b.shape, [2, 2, 4])
  for n = 0; n < 2; n = n + 1 {
    for oc = 0; oc < 2; oc = oc + 1 {
      for l = 0; l < 4; l = l + 1 {
        let mut exp = b1a.get([oc])
        for ic = 0; ic < 3; ic = ic + 1 {
          exp += x1b.get([n, ic, l]) * w1a.get([oc, ic, 0])
        }
        assert_true(@numeric.approx_eq(y1b.get([n, oc, l]), exp, rtol=1.0e-12, atol=1.0e-12))
      }
    }
  }

  // 1x1 conv2d (N=1 and N=2, with bias)
  let x2a = @tensor.Tensor::new([2, 3, 2, 3], Array::makei(36, fn(i) { (i - 17).to_double() * 0.1 }))
  let w2a = @tensor.Tensor::new([2, 3, 1, 1], [0.6, -0.2, 0.4, 0.3, 0.5, -0.7])
  let b2a = @tensor.Tensor::new([2], [0.1, -0.2])
  let y2a = @tensor.conv2d(x2a, w2a, bias=b2a)
  assert_eq(y2a.shape, [2, 2, 2, 3])
  for n = 0; n < 2; n = n + 1 {
    for oc = 0; oc < 2; oc = oc + 1 {
      for h = 0; h < 2; h = h + 1 {
        for w = 0; w < 3; w = w + 1 {
          let mut exp = b2a.get([oc])
          for ic = 0; ic < 3; ic = ic + 1 {
            exp += x2a.get([n, ic, h, w]) * w2a.get([oc, ic, 0, 0])
          }
          assert_true(@numeric.approx_eq(y2a.get([n, oc, h, w]), exp, rtol=1.0e-12, atol=1.0e-12))
        }
      }
    }
  }

  // Flattened batched matmul: [2, 3, 2, 4] @ [4, 3] and [2, 3, 2, 4] @ [1, 1, 4, 3]
  let a = @tensor.Tensor::new([2, 3, 2, 4], Array::makei(48, fn(i) { (i + 1).to_double() * 0.1 }))
  let b2d = @tensor.Tensor::new([4, 3], Array::makei(12, fn(i) { (i - 5).to_double() * 0.25 }))
  let b4d = b2d.reshape([1, 1, 4, 3])
  let c1 = @tensor.matmul(a, b2d)
  let c2 = @tensor.matmul(a, b4d)
  assert_eq(c1.shape, [2, 3, 2, 3])
  assert_true(c1.approx_eq(c2, rtol=1.0e-12, atol=1.0e-12))
  for b0 = 0; b0 < 2; b0 = b0 + 1 {
    for b1 = 0; b1 < 3; b1 = b1 + 1 {
      for r = 0; r < 2; r = r + 1 {
        for col = 0; col < 3; col = col + 1 {
          let mut exp = 0.0
          for k = 0; k < 4; k = k + 1 {
            exp += a.get([b0, b1, r, k]) * b2d.get([k, col])
          }
          assert_true(@numeric.approx_eq(c1.get([b0, b1, r, col]), exp, rtol=1.0e-12, atol=1.0e-12))
        }
      }
    }
  }
}
