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
