///|
test "tensor: squeeze, unsqueeze, slice_axis, concat, stack, max_argmin, and einsum" {
  let a = @tensor.Tensor::new([2, 3], [1.0, 5.0, 3.0, 4.0, 2.0, 6.0])
  let u = a.unsqueeze(0)
  assert_eq(u.shape, [1, 2, 3])
  assert_eq(u.squeeze().shape, [2, 3])

  let sl = a.slice_axis(1, 1, 3)
  assert_eq(sl.shape, [2, 2])
  assert_true(@numeric.approx_eq(sl.get([0, 0]), 5.0))
  assert_true(@numeric.approx_eq(sl.get([1, 1]), 6.0))

  let cat = @tensor.concat([a, a], 0)
  assert_eq(cat.shape, [4, 3])
  let st = @tensor.stack([a, a], 0)
  assert_eq(st.shape, [2, 2, 3])

  let (mx, argmx) = a.max_argmin_axis(1)
  assert_true(@numeric.approx_eq(mx.get([0]), 5.0))
  assert_true(@numeric.approx_eq(mx.get([1]), 6.0))
  assert_eq(argmx, [1, 2])

  // einsum: transpose, trace, matmul, outer, inner
  let at = @tensor.einsum("ij->ji", [a])
  assert_true(at.approx_eq(a.transpose()))
  let sq = @tensor.Tensor::new([2, 2], [2.0, 3.0, 4.0, 5.0])
  assert_true(@numeric.approx_eq(@tensor.einsum("ii->", [sq]).get([]), 7.0))
  let mm = @tensor.einsum("ij,jk->ik", [a, at])
  assert_true(mm.approx_eq(@tensor.matmul(a, at)))
  let v1 = @tensor.Tensor::new([2], [1.0, 2.0])
  let v2 = @tensor.Tensor::new([3], [3.0, 4.0, 5.0])
  let out_p = @tensor.einsum("i,j->ij", [v1, v2])
  assert_eq(out_p.shape, [2, 3])
  assert_true(@numeric.approx_eq(out_p.get([1, 2]), 10.0))
}

///|
test "tensor: einsum GEMM fast paths, batched, 3-operand greedy, odometer, and 3D axis kernels" {
  // Large 2D matmul via einsum ("ij,jk->ik") and transposed ("ij,kj->ik")
  let m = 24
  let k = 28
  let n = 22
  let a = @tensor.Tensor::new(
    [m, k],
    Array::makei(m * k, fn(i) { ((i * 5) % 11 - 5).to_double() * 0.2 }),
  )
  let b = @tensor.Tensor::new(
    [k, n],
    Array::makei(k * n, fn(i) { ((i * 7) % 13 - 6).to_double() * 0.2 }),
  )
  let mm_ref = @tensor.matmul(a, b)
  assert_true(@tensor.einsum("ij,jk->ik", [a, b]).approx_eq(mm_ref, rtol=1.0e-12, atol=1.0e-12))
  let bt = b.transpose()
  assert_true(@tensor.einsum("ij,kj->ik", [a, bt]).approx_eq(mm_ref, rtol=1.0e-12, atol=1.0e-12))

  // Batched einsum ("bij,bjk->bik") and batched trailing-2D transpose ("bij->bji")
  let ba = @tensor.Tensor::new(
    [4, 18, 20],
    Array::makei(4 * 18 * 20, fn(i) { ((i * 3) % 9 - 4).to_double() * 0.15 }),
  )
  let bb = @tensor.Tensor::new(
    [4, 20, 16],
    Array::makei(4 * 20 * 16, fn(i) { ((i * 5) % 7 - 3).to_double() * 0.15 }),
  )
  let b_mm = @tensor.matmul(ba, bb)
  assert_true(@tensor.einsum("bij,bjk->bik", [ba, bb]).approx_eq(b_mm, rtol=1.0e-12, atol=1.0e-12))
  let ba_t = @tensor.einsum("bij->bji", [ba])
  assert_true(ba_t.approx_eq(ba.transpose(axes=[0, 2, 1]), rtol=1.0e-12, atol=1.0e-12))

  // 3-operand greedy pairwise einsum: "ij,jk,kl->il"
  let c = @tensor.Tensor::new(
    [n, 15],
    Array::makei(n * 15, fn(i) { ((i * 11) % 13 - 6).to_double() * 0.1 }),
  )
  let abc_ref = @tensor.matmul(mm_ref, c)
  assert_true(@tensor.einsum("ij,jk,kl->il", [a, b, c]).approx_eq(abc_ref, rtol=1.0e-11, atol=1.0e-11))

  // Hadamard, inner product, solo reduction, and diagonal extraction (odometer)
  let had = @tensor.einsum("ij,ij->ij", [a, a])
  assert_true(had.approx_eq(a.mul(a), rtol=1.0e-12, atol=1.0e-12))
  let dot = @tensor.einsum("ij,ij->", [a, a])
  assert_true(@numeric.approx_eq(dot.get([]), a.mul(a).sum(), rtol=1.0e-11))
  let solo = @tensor.einsum("ij,jk->k", [a, b])
  assert_true(solo.approx_eq(mm_ref.sum_axis(0), rtol=1.0e-11, atol=1.0e-11))
  let sq4 = @tensor.Tensor::new([4, 4], Array::makei(16, fn(i) { (i + 1).to_double() }))
  let diag = @tensor.einsum("ii->i", [sq4])
  assert_eq(diag.shape, [4])
  assert_true(@numeric.approx_eq(diag.get([0]), 1.0))
  assert_true(@numeric.approx_eq(diag.get([3]), 16.0))

  // 3D axis kernels: sum_axis, mean_axis, slice_axis, concat, max_argmin_axis (min & max)
  let t3 = @tensor.Tensor::new(
    [3, 4, 5],
    Array::makei(60, fn(i) { ((i * 17) % 23 - 11).to_double() }),
  )
  for ax = 0; ax < 3; ax = ax + 1 {
    let s = t3.sum_axis(ax)
    let mn = t3.mean_axis(ax)
    let inv_len = 1.0 / t3.shape[ax].to_double()
    assert_true(mn.approx_eq(s.map(fn(v) { v * inv_len }), rtol=1.0e-12, atol=1.0e-12))
  }
  let s1 = t3.slice_axis(1, 0, 2)
  let s2 = t3.slice_axis(1, 2, 4)
  assert_true(@tensor.concat([s1, s2], 1).approx_eq(t3, rtol=1.0e-15, atol=1.0e-15))
  let (mx1, argmx1) = t3.max_argmin_axis(1)
  let (mn1, argmn1) = t3.max_argmin_axis(1, find_min=true)
  assert_eq(mx1.shape, [3, 5])
  assert_eq(mn1.shape, [3, 5])
  for i = 0; i < 3; i = i + 1 {
    for k2 = 0; k2 < 5; k2 = k2 + 1 {
      let flat_out = i * 5 + k2
      assert_true(@numeric.approx_eq(mx1.get([i, k2]), t3.get([i, argmx1[flat_out], k2])))
      assert_true(@numeric.approx_eq(mn1.get([i, k2]), t3.get([i, argmn1[flat_out], k2])))
    }
  }
}
