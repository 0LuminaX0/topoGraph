"""Tests for EGNN model and loss functions."""
import sys

import pytest
import numpy as np
from k12_gnn.egnn import (
    EGNNParams, egnn_forward, egcl_layer, mlp_2layer,
    flatten_params, unflatten_params, count_params,
)
from k12_gnn.losses import (
    crossing_loss, angle_penalty, length_penalty,
    total_loss, total_loss_fast,
)
from k12_gnn.topology import (
    parse_topologies, build_topology_data, get_szilassi_topology,
)
from k12_gnn.geometry import x_to_planes, x_to_vertices


class TestMLP:
    def test_output_shape(self):
        W1 = np.random.randn(5, 8) * 0.1
        b1 = np.zeros(8)
        W2 = np.random.randn(8, 3) * 0.1
        b2 = np.zeros(3)
        x = np.random.randn(4, 5)
        out = mlp_2layer(x, W1, b1, W2, b2)
        assert out.shape == (4, 3)


class TestEGNNLayer:
    def test_output_shapes(self):
        """EGCL should preserve node count and update both h and x."""
        N, d = 7, 8
        h = np.random.randn(N, d)
        x = np.random.randn(N, 3)
        # Fully connected graph
        src = []; dst = []
        for i in range(N):
            for j in range(N):
                if i != j:
                    src.append(i); dst.append(j)
        edge_index = np.array([src, dst])
        
        config = EGNNParams(in_dim=d, hidden_dim=16, out_dim=3)
        params = config.init_params()
        layer_params = params['layer_0']
        
        h_new, x_new = egcl_layer(h, x, edge_index, None, layer_params)
        assert h_new.shape == (N, 16)
        assert x_new.shape == (N, 3)
    
    def test_translation_equivariance(self):
        """Positions should transform equivariantly under translation."""
        N, d = 5, 8
        h = np.random.randn(N, d)
        x = np.random.randn(N, 3)
        translation = np.array([10.0, -5.0, 3.0])
        
        src, dst = [], []
        for i in range(N):
            for j in range(N):
                if i != j:
                    src.append(i); dst.append(j)
        edge_index = np.array([src, dst])
        
        config = EGNNParams(in_dim=d, hidden_dim=16, out_dim=3)
        params = config.init_params(rng_key=42)
        layer_params = params['layer_0']
        
        # Forward on original
        h1, x1 = egcl_layer(h, x, edge_index, None, layer_params)
        
        # Forward on translated
        h2, x2 = egcl_layer(h, x + translation, edge_index, None, layer_params)
        
        # Features should be identical (invariant)
        np.testing.assert_allclose(h1, h2, atol=1e-5)
        
        # Positions should differ by the same translation
        np.testing.assert_allclose(x2 - x1, 
                                   np.tile(translation, (N, 1)), 
                                   atol=1e-5)


class TestEGNNForward:
    def test_full_forward(self):
        """Full EGNN should run without errors."""
        N, d_in = 7, 5
        h = np.random.randn(N, d_in)
        x = np.random.randn(N, 3)
        
        src, dst = [], []
        for i in range(N):
            for j in range(N):
                if i != j:
                    src.append(i); dst.append(j)
        edge_index = np.array([src, dst])
        
        config = EGNNParams(in_dim=d_in, hidden_dim=16, out_dim=3, num_layers=3)
        params = config.init_params()
        
        h_out, x_out = egnn_forward(h, x, edge_index, params)
        assert h_out.shape == (N, 3)
        assert x_out.shape == (N, 3)
    
    def test_with_edge_features(self):
        """Should work with edge attributes."""
        N, d_in = 5, 4
        h = np.random.randn(N, d_in)
        x = np.random.randn(N, 3)
        
        src, dst = [], []
        for i in range(N):
            for j in range(N):
                if i != j:
                    src.append(i); dst.append(j)
        edge_index = np.array([src, dst])
        E = len(src)
        edge_attr = np.random.randn(E, 1)
        
        config = EGNNParams(in_dim=d_in, hidden_dim=16, out_dim=3, 
                            edge_dim=1, num_layers=2)
        params = config.init_params()
        
        h_out, x_out = egnn_forward(h, x, edge_index, params, edge_attr=edge_attr)
        assert h_out.shape == (N, 3)


class TestFlattenUnflatten:
    def test_roundtrip(self):
        """Flatten then unflatten should preserve parameters."""
        config = EGNNParams(in_dim=5, hidden_dim=8, out_dim=3, num_layers=2)
        params = config.init_params()
        
        flat = flatten_params(params)
        restored = unflatten_params(flat, params)
        
        for key in params:
            if isinstance(params[key], dict):
                for subkey in params[key]:
                    np.testing.assert_array_equal(
                        restored[key][subkey], params[key][subkey])


class TestLossFunctions:
    @pytest.fixture
    def k7_data(self):
        return build_topology_data(get_szilassi_topology(), 7)
    
    @pytest.fixture
    def k12_data(self):
        topos = parse_topologies('./data/topologies.txt')
        return build_topology_data(topos[0], 12)
    
    def test_angle_penalty_positive(self, k7_data):
        """Angle penalty should be non-negative."""
        np.random.seed(42)
        x = np.random.randn(7, 3)
        verts = x_to_vertices(x, k7_data['tris'])
        normals, _ = x_to_planes(x)
        ap = angle_penalty(verts, k7_data['polys'])
        assert ap >= 0
    
    def test_length_penalty_positive(self, k7_data):
        """Length penalty should be non-negative."""
        np.random.seed(42)
        x = np.random.randn(7, 3)
        verts = x_to_vertices(x, k7_data['tris'])
        lp = length_penalty(verts, k7_data['edges'])
        assert lp >= 0
    
    def test_total_loss_finite(self, k7_data):
        """Total loss should be finite for reasonable inputs."""
        np.random.seed(42)
        x_flat = np.random.randn(21) * 1.0
        loss = total_loss(x_flat, k7_data)
        assert np.isfinite(loss)
    
    def test_total_loss_k12_finite(self, k12_data):
        """Total loss should work for K12."""
        np.random.seed(42)
        x_flat = np.random.randn(36) * 1.0
        loss = total_loss(x_flat, k12_data)
        assert np.isfinite(loss)
    
    def test_loss_differentiable(self, k7_data):
        """Total loss should be differentiable via autograd."""
        import autograd.numpy as anp
        from autograd import grad
        
        np.random.seed(42)
        x_flat = np.random.randn(21) * 1.0
        
        def loss_wrapper(x):
            return total_loss_fast(x, k7_data)
        
        g = grad(loss_wrapper)
        grads = g(x_flat)
        assert grads.shape == (21,)
        assert np.all(np.isfinite(grads))


class TestParamCount:
    def test_small_model(self):
        config = EGNNParams(in_dim=5, hidden_dim=8, out_dim=3, num_layers=2)
        params = config.init_params()
        n = count_params(params)
        assert n > 0
        assert n < 10000  # should be reasonably small
    
    def test_param_count_increases_with_layers(self):
        c2 = EGNNParams(in_dim=5, hidden_dim=8, out_dim=3, num_layers=2)
        c4 = EGNNParams(in_dim=5, hidden_dim=8, out_dim=3, num_layers=4)
        assert count_params(c4.init_params()) > count_params(c2.init_params())


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
