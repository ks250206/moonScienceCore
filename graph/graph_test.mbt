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
