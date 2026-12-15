///|
/// Weighted graph algorithms for molecular topology, crystal bond networks, percolation,
/// reaction networks, and scientific pathfinding:
/// - `Graph`: Adjacency-list directed/undirected weighted graph
/// - `dijkstra`, `astar`: Binary-heap shortest paths
/// - `connected_components`, `strongly_connected_components` (Tarjan)
/// - `topological_sort` (Kahn's algorithm)
/// - `minimum_spanning_tree` (Kruskal with union-find)

///|
/// A weighted directed edge `(to, weight)` in an adjacency list.
#derive(Debug)
pub struct Edge {
  to : Int
  weight : Double
}

///|
/// An edge triple `(u, v, weight)` used for MST and edge-list output.
#derive(Debug)
pub struct WeightedEdge {
  u : Int
  v : Int
  weight : Double
}

///|
/// Weighted graph stored as adjacency lists.
#derive(Debug)
pub struct Graph {
  n_nodes : Int
  directed : Bool
  adj : Array[Array[Edge]]
}

///|
pub fn Graph::new(
  n_nodes : Int,
  directed? : Bool = false,
) -> Graph raise @numeric.NumericError {
  if n_nodes < 0 {
    raise @numeric.InvalidInput("Graph::new: n_nodes must be >= 0")
  }
  {
    n_nodes,
    directed,
    adj: Array::makei(n_nodes, fn(_) { [] }),
  }
}

///|
pub fn Graph::add_edge(
  self : Graph,
  u : Int,
  v : Int,
  weight? : Double = 1.0,
) -> Unit raise @numeric.NumericError {
  if u < 0 || u >= self.n_nodes || v < 0 || v >= self.n_nodes {
    raise @numeric.OutOfRange("Graph::add_edge: node index out of range")
  }
  self.adj[u].push({ to: v, weight })
  if !self.directed && u != v {
    self.adj[v].push({ to: u, weight })
  }
}

///|
/// Result of single-source shortest path search (`dijkstra`).
#derive(Debug)
pub struct ShortestPathResult {
  distances : Array[Double]
  predecessors : Array[Int]
}

///|
/// Reconstructs the shortest path from `source` to `target` from a `ShortestPathResult`.
/// Returns `None` if `target` is unreachable.
pub fn ShortestPathResult::reconstruct_path(
  self : ShortestPathResult,
  target : Int,
) -> Array[Int]? {
  if target < 0 || target >= self.distances.length() || !@numeric.is_finite(self.distances[target]) {
    return None
  }
  let rev : Array[Int] = []
  let mut cur = target
  while cur != -1 {
    rev.push(cur)
    cur = self.predecessors[cur]
  }
  let m = rev.length()
  Some(Array::makei(m, fn(i) { rev[m - 1 - i] }))
}

///|
/// Binary min-heap storing `(priority, node)` pairs in parallel `FixedArray`s with hole-sifting
/// for low-overhead `O((V + E) log V)` Dijkstra & A*.
priv struct MinHeap {
  mut keys : FixedArray[Double]
  mut vals : FixedArray[Int]
  mut len : Int
}

///|
fn MinHeap::new(init_cap : Int) -> MinHeap {
  let cap = if init_cap < 16 { 16 } else { init_cap }
  {
    keys: FixedArray::make(cap, 0.0),
    vals: FixedArray::make(cap, 0),
    len: 0,
  }
}

///|
fn MinHeap::is_empty(self : MinHeap) -> Bool {
  self.len == 0
}

///|
fn MinHeap::grow(self : MinHeap) -> Unit {
  let old_cap = self.keys.length()
  let new_cap = old_cap * 2
  let new_keys = FixedArray::make(new_cap, 0.0)
  let new_vals = FixedArray::make(new_cap, 0)
  let old_keys = self.keys
  let old_vals = self.vals
  for i = 0; i < old_cap; i = i + 1 {
    new_keys.unsafe_set(i, old_keys.unsafe_get(i))
    new_vals.unsafe_set(i, old_vals.unsafe_get(i))
  }
  self.keys = new_keys
  self.vals = new_vals
}

///|
fn MinHeap::push(self : MinHeap, key : Double, val : Int) -> Unit {
  let n = self.len
  if n == self.keys.length() {
    self.grow()
  }
  self.len = n + 1
  let keys = self.keys
  let vals = self.vals
  let mut i = n
  while i > 0 {
    let p = (i - 1) >> 1
    let pk = keys.unsafe_get(p)
    if pk <= key {
      break
    }
    keys.unsafe_set(i, pk)
    vals.unsafe_set(i, vals.unsafe_get(p))
    i = p
  }
  keys.unsafe_set(i, key)
  vals.unsafe_set(i, val)
}

///|
fn MinHeap::pop(self : MinHeap) -> (Double, Int) {
  let keys = self.keys
  let vals = self.vals
  let k0 = keys.unsafe_get(0)
  let v0 = vals.unsafe_get(0)
  let n = self.len - 1
  self.len = n
  if n > 0 {
    let last_k = keys.unsafe_get(n)
    let last_v = vals.unsafe_get(n)
    let mut i = 0
    let half = n >> 1
    while i < half {
      let mut child = (i << 1) + 1
      let right = child + 1
      let mut ck = keys.unsafe_get(child)
      if right < n {
        let rk = keys.unsafe_get(right)
        if rk < ck {
          child = right
          ck = rk
        }
      }
      if last_k <= ck {
        break
      }
      keys.unsafe_set(i, ck)
      vals.unsafe_set(i, vals.unsafe_get(child))
      i = child
    }
    keys.unsafe_set(i, last_k)
    vals.unsafe_set(i, last_v)
  }
  (k0, v0)
}

///|
/// Dijkstra's shortest-path algorithm for graphs with non-negative edge weights.
pub fn dijkstra(
  g : Graph,
  source : Int,
) -> ShortestPathResult raise @numeric.NumericError {
  if source < 0 || source >= g.n_nodes {
    raise @numeric.OutOfRange("dijkstra: source node out of range")
  }
  let inf = 1.0 / 0.0
  let dist = Array::make(g.n_nodes, inf)
  let pred = Array::make(g.n_nodes, -1)
  dist[source] = 0.0
  let heap = MinHeap::new(g.n_nodes)
  heap.push(0.0, source)
  while !heap.is_empty() {
    let (d, u) = heap.pop()
    if d > dist[u] {
      continue
    }
    for e in g.adj[u] {
      if e.weight < 0.0 {
        raise @numeric.InvalidInput("dijkstra: negative edge weight encountered")
      }
      let nd = d + e.weight
      if nd < dist[e.to] {
        dist[e.to] = nd
        pred[e.to] = u
        heap.push(nd, e.to)
      }
    }
  }
  { distances: dist, predecessors: pred }
}

///|
/// A* shortest-path search from `source` to `goal` using an admissible heuristic `h(node) -> Double`.
/// Returns `Some((total_cost, path))` if reachable, or `None` if no path exists.
pub fn astar(
  g : Graph,
  source : Int,
  goal : Int,
  heuristic : (Int) -> Double,
) -> (Double, Array[Int])? raise @numeric.NumericError {
  if source < 0 || source >= g.n_nodes || goal < 0 || goal >= g.n_nodes {
    raise @numeric.OutOfRange("astar: source or goal out of range")
  }
  let inf = 1.0 / 0.0
  let g_score = Array::make(g.n_nodes, inf)
  let pred = Array::make(g.n_nodes, -1)
  let closed = FixedArray::make(g.n_nodes, false)
  g_score[source] = 0.0
  let heap = MinHeap::new(g.n_nodes)
  heap.push(heuristic(source), source)
  while !heap.is_empty() {
    let (_, u) = heap.pop()
    if closed.unsafe_get(u) {
      continue
    }
    closed.unsafe_set(u, true)
    if u == goal {
      let rev : Array[Int] = []
      let mut cur = goal
      while cur != -1 {
        rev.push(cur)
        cur = pred[cur]
      }
      let m = rev.length()
      return Some((g_score[goal], Array::makei(m, fn(i) { rev[m - 1 - i] })))
    }
    let gu = g_score[u]
    for e in g.adj[u] {
      if e.weight < 0.0 {
        raise @numeric.InvalidInput("astar: negative edge weight encountered")
      }
      let v = e.to
      if closed.unsafe_get(v) {
        continue
      }
      let cand = gu + e.weight
      if cand < g_score[v] {
        g_score[v] = cand
        pred[v] = u
        heap.push(cand + heuristic(v), v)
      }
    }
  }
  None
}

///|
/// Undirected (or weakly) connected components of `g`.
/// Returns `(n_components, labels)` where `labels[i]` is the 0-based component ID of node `i`.
pub fn connected_components(g : Graph) -> (Int, Array[Int]) {
  let n = g.n_nodes
  let labels = Array::make(n, -1)
  let mut comp = 0
  let stack : Array[Int] = []
  if !g.directed {
    // Undirected graph: traverse g.adj directly with zero graph copy
    for start = 0; start < n; start = start + 1 {
      if labels[start] != -1 {
        continue
      }
      labels[start] = comp
      stack.push(start)
      while !stack.is_empty() {
        let u = stack.pop().unwrap()
        for e in g.adj[u] {
          let v = e.to
          if labels[v] == -1 {
            labels[v] = comp
            stack.push(v)
          }
        }
      }
      comp += 1
    }
  } else {
    // Directed graph: build undirected adjacency for weakly connected components
    let undir : Array[Array[Int]] = Array::makei(n, fn(_) { [] })
    for u = 0; u < n; u = u + 1 {
      for e in g.adj[u] {
        undir[u].push(e.to)
        undir[e.to].push(u)
      }
    }
    for start = 0; start < n; start = start + 1 {
      if labels[start] != -1 {
        continue
      }
      labels[start] = comp
      stack.push(start)
      while !stack.is_empty() {
        let u = stack.pop().unwrap()
        for v in undir[u] {
          if labels[v] == -1 {
            labels[v] = comp
            stack.push(v)
          }
        }
      }
      comp += 1
    }
  }
  (comp, labels)
}

///|
/// Strongly connected components of a directed graph via iterative Tarjan's linear-time algorithm
/// (stack-overflow-safe for arbitrary graph depths).
/// Returns an array of components (each component is an array of node indices).
pub fn strongly_connected_components(g : Graph) -> Array[Array[Int]] {
  let n = g.n_nodes
  let index = Array::make(n, -1)
  let lowlink = Array::make(n, 0)
  let on_stack = Array::make(n, false)
  let tarjan_stack : Array[Int] = []
  let comps : Array[Array[Int]] = []
  let mut cur_idx = 0

  // Explicit DFS call stack storing (node, next_edge_index)
  let call_node : Array[Int] = []
  let call_edge : Array[Int] = []

  for start = 0; start < n; start = start + 1 {
    if index[start] != -1 {
      continue
    }
    index[start] = cur_idx
    lowlink[start] = cur_idx
    cur_idx += 1
    tarjan_stack.push(start)
    on_stack[start] = true
    call_node.push(start)
    call_edge.push(0)

    while !call_node.is_empty() {
      let top = call_node.length() - 1
      let v = call_node[top]
      let ei = call_edge[top]
      let edges_v = g.adj[v]
      if ei < edges_v.length() {
        call_edge[top] = ei + 1
        let w = edges_v[ei].to
        if index[w] == -1 {
          index[w] = cur_idx
          lowlink[w] = cur_idx
          cur_idx += 1
          tarjan_stack.push(w)
          on_stack[w] = true
          call_node.push(w)
          call_edge.push(0)
        } else if on_stack[w] {
          lowlink[v] = @cmp.minimum(lowlink[v], index[w])
        }
      } else {
        ignore(call_node.pop())
        ignore(call_edge.pop())
        if lowlink[v] == index[v] {
          let comp : Array[Int] = []
          while true {
            let w = tarjan_stack.pop().unwrap()
            on_stack[w] = false
            comp.push(w)
            if w == v {
              break
            }
          }
          comps.push(comp)
        }
        if !call_node.is_empty() {
          let parent = call_node[call_node.length() - 1]
          lowlink[parent] = @cmp.minimum(lowlink[parent], lowlink[v])
        }
      }
    }
  }
  comps
}

///|
/// Topological ordering of a DAG via Kahn's algorithm.
/// Raises `InvalidInput` if the graph contains a directed cycle.
pub fn topological_sort(g : Graph) -> Array[Int] raise @numeric.NumericError {
  let n = g.n_nodes
  let indeg = Array::make(n, 0)
  for u = 0; u < n; u = u + 1 {
    for e in g.adj[u] {
      indeg[e.to] = indeg[e.to] + 1
    }
  }
  let queue : Array[Int] = []
  for u = 0; u < n; u = u + 1 {
    if indeg[u] == 0 {
      queue.push(u)
    }
  }
  let order : Array[Int] = []
  let mut head = 0
  while head < queue.length() {
    let u = queue[head]
    head += 1
    order.push(u)
    for e in g.adj[u] {
      indeg[e.to] = indeg[e.to] - 1
      if indeg[e.to] == 0 {
        queue.push(e.to)
      }
    }
  }
  if order.length() != n {
    raise @numeric.InvalidInput("topological_sort: graph contains a cycle")
  }
  order
}

///|
/// Minimum spanning tree / forest of an undirected weighted graph via Kruskal's algorithm.
/// Returns `(total_weight, edges)`.
pub fn minimum_spanning_tree(g : Graph) -> (Double, Array[WeightedEdge]) {
  let n = g.n_nodes
  let edges : Array[WeightedEdge] = []
  for u = 0; u < n; u = u + 1 {
    for e in g.adj[u] {
      if g.directed || u < e.to {
        edges.push({ u, v: e.to, weight: e.weight })
      }
    }
  }
  edges.sort_by(fn(a, b) {
    if a.weight < b.weight { -1 } else if a.weight > b.weight { 1 } else { 0 }
  })
  let parent = Array::makei(n, fn(i) { i })
  let rank = Array::make(n, 0)
  fn find(x : Int) -> Int {
    let mut r = x
    while parent[r] != r {
      r = parent[r]
    }
    let mut c = x
    while parent[c] != r {
      let nxt = parent[c]
      parent[c] = r
      c = nxt
    }
    r
  }
  let mst : Array[WeightedEdge] = []
  let mut total = 0.0
  for e in edges {
    let ru = find(e.u)
    let rv = find(e.v)
    if ru != rv {
      if rank[ru] < rank[rv] {
        parent[ru] = rv
      } else if rank[ru] > rank[rv] {
        parent[rv] = ru
      } else {
        parent[rv] = ru
        rank[ru] = rank[ru] + 1
      }
      mst.push(e)
      total += e.weight
    }
  }
  (total, mst)
}
