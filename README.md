# **GEODE:** **G**raph-**E**quivariant **O**ptimizer with **D**ihedral **E**dges for Neighborly Polyhedra

This project implements an EGNN-based approach to the open problem of finding a geometric realization of the K12 neighborly polyhedron in ℝ³. The system reformulates the combinatorial geometry problem as a differentiable optimization task on a face graph, enabling gradient-based search through the space of polyhedral configurations.

**Problem**: Given one of 59 combinatorial topologies (Altshuler enumeration), find 3D coordinates for 44 vertices such that the resulting polyhedron:
- Has 12 faces, each sharing an edge with every other face (K12 adjacency)
- Lives on a genus-6 orientable surface
- Has no face self-intersections (crossings) or inter-face penetrations

**Status**: This is an open problem - no valid realization is known to exist. HackerPoet's gradient descent search found the "Razorcross" near-miss (4 intersections on topology 42). Our GNN approach offers a new angle through learned message-passing optimization.

## Architecture

### Mathematical Formulation

**Plane parameterization** (following HackerPoet):
- Each of the 12 faces defines a plane: n_i · x = d_i
- Stored compactly as nd_i = n_i * d_i ∈ ℝ³ (36 parameters total)
- Vertices are computed as intersections of 3 planes (from topology data):
  v_k = M_k⁻¹ · d_k, where M_k = [n_a; n_b; n_c] for faces a,b,c meeting at vertex k

This is superior to direct vertex optimization because:
1. Automatic planarity guarantee (faces lie exactly on their planes)
2. Fewer parameters: 36 vs 132 (44 vertices × 3 coordinates)
3. Natural connection to the face graph structure

**EGNN on the face graph**:
- Graph: K_n fully connected (12 nodes for K12, 7 for K7)
- Node features: plane normal (3D) + distance (1D) + bias (1D) = 5D
- Node positions: face centroids (computed from current plane configuration)
- Edge features: cosine of dihedral angles between adjacent faces
- EGNN layers: 4 × EGCL (equivariant graph convolutional layers)
- Output: plane parameter updates (3D per face)

The E(3)-equivariance ensures:
- Rotation equivariance: rotating the input planes produces equally rotated output
- Translation equivariance: translating all planes shifts all vertices uniformly
- Reflection equivariance: enables discovery of mirror-symmetric solutions

### Differentiable Loss Functions

| Component | Formula | Weight | Purpose |
|-----------|---------|--------|---------|
| Crossing loss | Soft edge-crossing detection via sigmoid | 50-100 | Eliminate face self-intersections |
| Angle penalty | Σ cos²(angle) at each vertex | 1.0 | Prevent degenerate angles |
| Length penalty | Var(log(edge_lengths)) | 1.0 | Uniform edge lengths |
| Distance penalty | Σ 1/(dist² + ε) for vertex pairs | 0.1 | Keep vertices well-separated |
| Plane regularity | Σ dot(n_i, n_j)² for co-vertex planes | 0.1-5.0 | Prevent parallel planes |

Key innovation: all losses are differentiable (using sigmoid-based soft indicators), enabling gradient-based optimization through autograd.

### Training Strategy

**Phase 1 - Warm-up** (Direct optimization):
- Optimize only plane regularity: spread normals, stabilize distances
- L-BFGS-B on 36 plane parameters
- Goal: well-conditioned starting configuration for Phase 2

**Phase 2 - Geometry** (Direct + geometric loss):
- Add crossing loss, angle/length/distance penalties
- Continue L-BFGS-B from Phase 1 solution
- Multiple random restarts (10-20)

**Phase 3 - EGNN-guided** (Joint optimization):
- EGNN produces coordinate updates via learned message passing
- Joint optimization of plane params AND network weights
- Dihedral angle edge features provide geometric context

**Validation**: K7 (Szilassi polyhedron, known realization) used to verify the pipeline produces valid results before attempting K12.

## Project Structure

```
k12_gnn/
├── __init__.py      # Package metadata
├── topology.py      # Parse 59 K12 topologies + K7 Szilassi
├── geometry.py      # Differentiable plane operations
├── egnn.py          # EGNN model (autograd/numpy)
├── losses.py        # Differentiable loss functions
├── train.py         # Training pipeline (direct + EGNN)
└── config.py        # Hyperparameters with justifications

tests/
├── test_topology.py      # 19 tests: parsing, verification, graph structure
├── test_geometry.py       # 16 tests: planes, vertices, differentiability
└── test_egnn_losses.py    # 13 tests: EGNN layers, equivariance, losses
                           # Total: 48 tests, all passing
```

## Quick Start

```bash
# Install dependencies
pip install autograd scipy pytest

# Run tests (48 tests)
python -m pytest tests/ -v

# K7 validation
python -c "from k12_gnn.train import run_k7_validation; run_k7_validation()"

# K12 search (topology 42 = Razorcross)
python -c "from k12_gnn.train import run_k12_search; run_k12_search(41)"
```

## Dependencies

- Python 3.10+
- numpy (≥1.24)
- scipy (≥1.10)
- autograd (≥1.6) - automatic differentiation on numpy
- pytest (for testing)

For GPU acceleration (recommended for full K12 scan):
- PyTorch (≥2.0) - can replace autograd for production runs
- torch-geometric (optional) - for optimized GNN operations

## Key Design Decisions

### Why EGNN over other GNN architectures?

| Architecture | Equivariance | Complexity | Suitability |
|-------------|-------------|------------|-------------|
| GCN/GAT | None | O(N²d) | Poor - no geometric awareness |
| SchNet | E(n)-invariant | O(N²d) | Outputs are invariant, not equivariant |
| TFN/SE(3)-Transformer | SE(3) | O(N²d²L) | Expensive spherical harmonics |
| **EGNN** | **E(n)** | **O(N²d)** | **Best: equivariant + efficient** |
| PaiNN | E(3) | O(N²d) | Good alternative, more complex |

EGNN achieves equivariance without spherical harmonics, making it both simpler to implement and faster to run. The 32% error reduction over TFN in N-body systems (Satorras et al., 2021) validates this approach for geometric problems.

### Why plane parameterization over vertex optimization?

1. **Automatic planarity**: Every face is guaranteed planar (by construction)
2. **Compact representation**: 36 parameters vs 132
3. **Better conditioned**: Plane normal spreading prevents degeneracy
4. **Matches baseline**: Direct comparison with HackerPoet's method

### Why autograd over PyTorch?

For this prototype implementation, autograd provides:
- Exact automatic differentiation on standard numpy
- Zero-overhead integration with scipy.optimize
- No GPU dependency (problem is small: 36-dimensional optimization)
- Transparent computation (no framework magic)

For production scaling to all 59 topologies with large EGNN models, migrating to PyTorch is recommended.

## References

1. Satorras, V.G., Hoogeboom, E., Welling, M. (2021). "E(n) Equivariant Graph Neural Networks." ICML.
2. Altshuler, A., Bokowski, J., Schuchert, P. (1996). "Neighborly 2-Manifolds with 12 Vertices." J. Combinatorial Theory A.
3. Schewe, L. (2010). "Nonrealizable Minimal Vertex Triangulations of Surfaces." DCG.
4. HackerPoet/NeighborlyPolyhedra - gradient descent baseline and topology data.
5. Csaszar, A. (1949). "A polyhedron without diagonals." Acta Sci. Math.
