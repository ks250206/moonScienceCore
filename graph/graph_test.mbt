///|
test "graph dijkstra, astar, components, SCC, topo_sort, MST, and linear_sum_assignment" {
  // 1. Dijkstra & A*
  let g = @graph.Graph::new(5, directed=true)
  g.add_edge(0, 1, weight=2.0)
  g.add_edge(0, 2, weight=5.0)
  g.add_edge(1, 2, weight=1.0)
  g.add_edge(1, 3, weight=4.0)
  g.add_edge(2, 3, weight=1.0)
  g.add_edge(3, 4, weight=2.0)
  let sp = @graph.dijkstra(g, 0)
  assert_true((sp.distances[4] - 6.0).abs() < 1.0e-12)
  assert_eq(sp.reconstruct_path(4), Some([0, 1, 2, 3, 4]))

  let a_res = @graph.astar(g, 0, 4, fn(_) { 0.0 })
  match a_res {
    Some((cost, path)) => {
      assert_true((cost - 6.0).abs() < 1.0e-12)
      assert_eq(path, [0, 1, 2, 3, 4])
    }
    None => abort("astar failed to find path")
  }

  // 2. Topological sort on DAG
  let topo = @graph.topological_sort(g)
  assert_eq(topo.length(), 5)
  assert_eq(topo[0], 0)
  assert_eq(topo[4], 4)

  // 3. Strongly connected components (add cycle 2 -> 1)
  g.add_edge(2, 1, weight=1.0)
  let sccs = @graph.strongly_connected_components(g)
  // {1, 2} form one SCC of size 2; 0, 3, 4 are singletons -> 4 SCCs total
  assert_eq(sccs.length(), 4)

  // 4. Undirected connected components & Kruskal MST
  let ug = @graph.Graph::new(5)
  ug.add_edge(0, 1, weight=1.0)
  ug.add_edge(1, 2, weight=2.0)
  ug.add_edge(0, 2, weight=5.0)
  ug.add_edge(3, 4, weight=3.0)
  let (n_cc, labels) = @graph.connected_components(ug)
  assert_eq(n_cc, 2)
  assert_true(labels[0] == labels[2] && labels[0] != labels[3])
  let (mst_w, mst_e) = @graph.minimum_spanning_tree(ug)
  assert_eq(mst_e.length(), 3)
  assert_true((mst_w - 6.0).abs() < 1.0e-12)

  // 5. Rectangular Linear Sum Assignment (SciPy doc example: [[4,1,3],[2,0,5],[3,2,2]])
  let cost = @matrix.Matrix::from_rows([
    [4.0, 1.0, 3.0],
    [2.0, 0.0, 5.0],
    [3.0, 2.0, 2.0],
  ])
  let asgn = @graph.linear_sum_assignment(cost)
  assert_eq(asgn.row_ind, [0, 1, 2])
  assert_eq(asgn.col_ind, [1, 0, 2])
  assert_true((asgn.total_cost - 5.0).abs() < 1.0e-12)

  // Rectangular 4x2 (more rows than cols)
  let tall = @matrix.Matrix::from_rows([
    [10.0, 1.0],
    [2.0, 10.0],
    [9.0, 9.0],
    [8.0, 8.0],
  ])
  let asgn2 = @graph.linear_sum_assignment(tall)
  assert_eq(asgn2.row_ind, [0, 1])
  assert_eq(asgn2.col_ind, [1, 0])
  assert_true((asgn2.total_cost - 3.0).abs() < 1.0e-12)
}

///|
test "linear_sum_assignment optimality on ties, maximize, wide rectangular, and 5x5 brute-force" {
  // All-equal degenerate cost matrix
  let eq_cost = @matrix.Matrix::from_rows([
    [5.0, 5.0, 5.0, 5.0],
    [5.0, 5.0, 5.0, 5.0],
    [5.0, 5.0, 5.0, 5.0],
    [5.0, 5.0, 5.0, 5.0],
  ])
  let eq_res = @graph.linear_sum_assignment(eq_cost)
  assert_true((eq_res.total_cost - 20.0).abs() < 1.0e-12)

  // Maximize with negative and positive costs
  let max_cost = @matrix.Matrix::from_rows([
    [-1.0, 10.0, 3.0],
    [8.0, 2.0, -5.0],
    [4.0, 9.0, 7.0],
  ])
  let max_res = @graph.linear_sum_assignment(max_cost, maximize=true)
  assert_true((max_res.total_cost - 25.0).abs() < 1.0e-12)

  // Wide rectangular 2x5
  let wide = @matrix.Matrix::from_rows([
    [10.0, 2.0, 9.0, 1.0, 8.0],
    [7.0, 3.0, 6.0, 1.5, 4.0],
  ])
  let wide_res = @graph.linear_sum_assignment(wide)
  assert_true((wide_res.total_cost - 3.5).abs() < 1.0e-12)

  // Exact brute-force check on 5x5 matrix
  let c5 = @matrix.Matrix::from_rows([
    [7.0, 2.0, 9.0, 4.0, 6.0],
    [3.0, 8.0, 1.0, 5.0, 7.0],
    [6.0, 4.0, 8.0, 2.0, 3.0],
    [9.0, 1.0, 5.0, 7.0, 4.0],
    [2.0, 6.0, 3.0, 8.0, 1.0],
  ])
  let res5 = @graph.linear_sum_assignment(c5)
  let mut bf_min = 1.0e300
  for p0 = 0; p0 < 5; p0 = p0 + 1 {
    for p1 = 0; p1 < 5; p1 = p1 + 1 {
      if p1 == p0 { continue }
      for p2 = 0; p2 < 5; p2 = p2 + 1 {
        if p2 == p0 || p2 == p1 { continue }
        for p3 = 0; p3 < 5; p3 = p3 + 1 {
          if p3 == p0 || p3 == p1 || p3 == p2 { continue }
          let p4 = 10 - p0 - p1 - p2 - p3
          let s = c5.unsafe_get(0, p0) + c5.unsafe_get(1, p1) + c5.unsafe_get(2, p2) +
            c5.unsafe_get(3, p3) + c5.unsafe_get(4, p4)
          if s < bf_min { bf_min = s }
        }
      }
    }
  }
  assert_true((res5.total_cost - bf_min).abs() < 1.0e-12)
}
