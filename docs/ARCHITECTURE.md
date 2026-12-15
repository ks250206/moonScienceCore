# moonScienceCore Architecture

`moonScienceCore` is organized into a four-layer acyclic dependency graph:

1. **Layer 1 — Mathematical Data Types & Units**: `numeric`, `complex`, `vector`, `matrix`, `geometry`, `units`
2. **Layer 2 — Numerical Algorithms**: `linalg`, `blas`, `sparse`, `optimize`, `fft`, `signal`, `interpolate`, `special`, `integrate`, `roots`, `spatial`, `stats`, `random`, `graph`
3. **Layer 3 — Advanced Scientific Computing**: `fit`, `autodiff`, `uncertainty`, `bayes`, `control`, `ode`, `mesh`, `pde`
4. **Layer 4 — Tensors, NN Ops & Scientific I/O**: `tensor`, `io`

See [site/src/content/docs/guides/architecture.mdx](../site/src/content/docs/guides/architecture.mdx) for the full architecture documentation, dependency diagram, and error conventions.
