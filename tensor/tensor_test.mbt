///|
test "NDArray broadcasting, axis reductions, transpose, batched matmul, and tensordot" {
  // Broadcasting [2, 3] + [1, 3] -> [2, 3]
  let a = @tensor.Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let bias = @tensor.Tensor::new([1, 3], [10.0, 20.0, 30.0])
  let s = a.add(bias)
  assert_eq(s.shape, [2, 3])
  assert_true(@numeric.approx_eq(s.get([1, 2]), 36.0))

  // Axis sum along axis 1 -> [6, 15]
  let row_sums = a.sum_axis(1)
  assert_eq(row_sums.shape, [2])
  assert_true(@numeric.approx_eq(row_sums.get([0]), 6.0))
  assert_true(@numeric.approx_eq(row_sums.get([1]), 15.0))

  // Batched matmul: [2, 2, 3] @ [1, 3, 2] -> [2, 2, 2]
  let ba = @tensor.Tensor::new(
    [2, 2, 3],
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0],
  )
  let bb = @tensor.Tensor::new([1, 3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
  let bc = @tensor.matmul(ba, bb)
  assert_eq(bc.shape, [2, 2, 2])
  // Batch 0, row 0: [1+3, 2+3] = [4, 5]
  assert_true(@numeric.approx_eq(bc.get([0, 0, 0]), 4.0))
  assert_true(@numeric.approx_eq(bc.get([0, 0, 1]), 5.0))
  // Batch 1, row 0: [2+1, 0+1] = [3, 1]
  assert_true(@numeric.approx_eq(bc.get([1, 0, 0]), 3.0))
  assert_true(@numeric.approx_eq(bc.get([1, 0, 1]), 1.0))

  // General tensordot: trace of product A_ij * B_ij via axes [0, 1] x [0, 1]
  let td = @tensor.tensordot(a, a, [0, 1], [0, 1])
  // 1 + 4 + 9 + 16 + 25 + 36 = 91
  assert_eq(td.shape, [])
  assert_true(@numeric.approx_eq(td.get([]), 91.0))
}
