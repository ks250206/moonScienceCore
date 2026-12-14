# moonScienceCore Architecture

`moonScienceCore` is organized into a strict three-layer acyclic dependency graph:

1. **Layer 1 — Mathematical Data Types**: `numeric`, `complex`, `vector`, `matrix`, `geometry`
2. **Layer 2 — Numerical Algorithms**: `special`, `fft`, `linalg`, `optimize`, `signal`
3. **Layer 3 — Scientific Modeling & Fitting**: `fit`

See [site/src/content/docs/guides/architecture.mdx](../site/src/content/docs/guides/architecture.mdx) for the full architecture documentation, dependency diagram, error conventions, and Phase 1–6 roadmap.
