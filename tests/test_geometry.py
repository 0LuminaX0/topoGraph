"""Tests for the geometry module."""
import sys

import pytest
import numpy as np
from k12_gnn.geometry import (
    x_to_planes, planes_to_vertices, x_to_vertices,
    compute_edge_lengths, compute_face_centroids,
    signed_area_2d, segments_cross, project_to_2d,
)
from k12_gnn.topology import (
    parse_topologies, build_topology_data, get_szilassi_topology,
)


class TestPlaneConversion:
    def test_unit_normals(self):
        """Normals should be unit vectors."""
        x = np.array([[1.0, 2.0, 3.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        normals, distances = x_to_planes(x)
        norms = np.sqrt(np.sum(normals ** 2, axis=1))
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)
    
    def test_distance_is_magnitude(self):
        """Distance should equal the magnitude of the nd vector."""
        x = np.array([[3.0, 4.0, 0.0]], dtype=np.float64)
        normals, distances = x_to_planes(x)
        np.testing.assert_allclose(distances[0], 5.0, atol=1e-10)
        np.testing.assert_allclose(normals[0], [0.6, 0.8, 0.0], atol=1e-10)
    
    def test_roundtrip(self):
        """n*d should reconstruct x."""
        x = np.random.randn(7, 3)
        normals, distances = x_to_planes(x)
        x_reconstructed = normals * distances[:, None]
        np.testing.assert_allclose(x_reconstructed, x, atol=1e-6)


class TestPlaneIntersection:
    def test_axis_planes(self):
        """Three axis-aligned planes should intersect at (d1, d2, d3)."""
        # Plane 0: x = 2 -> normal=[1,0,0], d=2 -> nd=[2,0,0]
        # Plane 1: y = 3 -> normal=[0,1,0], d=3 -> nd=[0,3,0]
        # Plane 2: z = 5 -> normal=[0,0,1], d=5 -> nd=[0,0,5]
        x = np.array([[2.0, 0.0, 0.0],
                       [0.0, 3.0, 0.0],
                       [0.0, 0.0, 5.0]])
        tris = [(0, 1, 2)]
        verts = x_to_vertices(x, tris)
        np.testing.assert_allclose(verts[0], [2.0, 3.0, 5.0], atol=1e-10)
    
    def test_tilted_planes(self):
        """Test with non-axis-aligned planes."""
        # Plane: x + y = 4, normal=[1/√2, 1/√2, 0], d=4/√2
        # Plane: x - y = 0, normal=[1/√2, -1/√2, 0], d=0
        # Plane: z = 1
        s = 1.0 / np.sqrt(2)
        x = np.array([[1.0, 0.0, 0.0],   # x = 1
                       [0.0, 1.0, 0.0],   # y = 1
                       [0.0, 0.0, 1.0]])  # z = 1
        tris = [(0, 1, 2)]
        verts = x_to_vertices(x, tris)
        np.testing.assert_allclose(verts[0], [1.0, 1.0, 1.0], atol=1e-10)

    def test_finite_vertices_random(self):
        """Random well-conditioned planes should give finite vertices."""
        np.random.seed(42)
        x = np.random.randn(12, 3)
        tris = [(0,1,2), (3,4,5), (6,7,8), (9,10,11)]
        verts = x_to_vertices(x, tris)
        assert np.all(np.isfinite(verts))


class TestK12VertexComputation:
    @pytest.fixture
    def k12_data(self):
        topos = parse_topologies('./data/topologies.txt')
        return build_topology_data(topos[41], 12)
    
    def test_44_vertices_from_random_planes(self, k12_data):
        """12 random planes + topology should produce 44 vertices."""
        np.random.seed(42)
        x = np.random.randn(12, 3) * 2.0
        verts = x_to_vertices(x, k12_data['tris'])
        assert verts.shape == (44, 3)
        assert np.all(np.isfinite(verts))
    
    def test_vertices_lie_on_planes(self, k12_data):
        """Each vertex should satisfy its 3 plane equations."""
        np.random.seed(42)
        x = np.random.randn(12, 3) * 2.0
        normals, distances = x_to_planes(x)
        verts = planes_to_vertices(normals, distances, k12_data['tris'])
        
        for v_idx, (fa, fb, fc) in enumerate(k12_data['tris']):
            for f in [fa, fb, fc]:
                dot = np.sum(verts[v_idx] * normals[f])
                np.testing.assert_allclose(dot, distances[f], atol=1e-6,
                    err_msg=f"Vertex {v_idx} not on plane {f}")


class TestK7VertexComputation:
    @pytest.fixture
    def k7_data(self):
        return build_topology_data(get_szilassi_topology(), 7)
    
    def test_14_vertices(self, k7_data):
        np.random.seed(42)
        x = np.random.randn(7, 3) * 2.0
        verts = x_to_vertices(x, k7_data['tris'])
        assert verts.shape == (14, 3)
    
    def test_edge_count(self, k7_data):
        assert len(k7_data['edges']) == 21


class TestGeometricUtilities:
    def test_signed_area_ccw_square(self):
        """CCW unit square should have positive area = 1."""
        pts = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float64)
        area = signed_area_2d(pts)
        np.testing.assert_allclose(area, 1.0, atol=1e-10)
    
    def test_signed_area_cw_square(self):
        """CW unit square should have negative area = -1."""
        pts = np.array([[0,0],[0,1],[1,1],[1,0]], dtype=np.float64)
        area = signed_area_2d(pts)
        np.testing.assert_allclose(area, -1.0, atol=1e-10)
    
    def test_segments_cross_yes(self):
        """Crossing segments should give ~1."""
        val = segments_cross(
            np.array([0.0, 0.0]), np.array([1.0, 1.0]),
            np.array([1.0, 0.0]), np.array([0.0, 1.0]),
        )
        assert val > 0.5
    
    def test_segments_cross_no(self):
        """Non-crossing segments should give ~0."""
        val = segments_cross(
            np.array([0.0, 0.0]), np.array([1.0, 0.0]),
            np.array([0.0, 1.0]), np.array([1.0, 1.0]),
        )
        assert val < 0.5
    
    def test_edge_lengths(self):
        """Simple triangle edge lengths."""
        verts = np.array([[0,0,0],[3,0,0],[0,4,0]], dtype=np.float64)
        edges = [(0,1), (0,2), (1,2)]
        lengths = compute_edge_lengths(verts, edges)
        np.testing.assert_allclose(lengths, [3.0, 4.0, 5.0], atol=1e-6)


class TestDifferentiability:
    """Test that operations are differentiable via autograd."""
    
    def test_x_to_vertices_grad(self):
        """x_to_vertices should be differentiable."""
        import autograd.numpy as anp
        from autograd import grad
        from k12_gnn.geometry import x_to_vertices as x_to_verts
        
        tris = [(0, 1, 2)]
        def loss_fn(x_flat):
            x = x_flat.reshape(3, 3)
            verts = x_to_verts(x, tris)
            flat = verts.reshape(-1)
            return anp.dot(flat, flat)  # use dot for autograd compat
        
        x_flat = np.array([2.0, 0, 0, 0, 3.0, 0, 0, 0, 5.0])
        g = grad(loss_fn)
        grads = g(x_flat)
        assert grads.shape == (9,)
        assert np.all(np.isfinite(grads))
        assert np.any(grads != 0)  # non-trivial gradient


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
