"""Tests for the topology module."""
import sys

import pytest
import numpy as np
from k12_gnn.topology import (
    parse_topologies, build_face_polygons, build_edges,
    build_topology_data, get_szilassi_topology, verify_topology,
    _hex_char_to_int,
)


class TestHexParsing:
    def test_digits(self):
        for i in range(10):
            assert _hex_char_to_int(str(i)) == i
    
    def test_letters(self):
        assert _hex_char_to_int('a') == 10
        assert _hex_char_to_int('b') == 11


class TestParseTopologies:
    @pytest.fixture
    def topologies(self):
        return parse_topologies('./data/topologies.txt')
    
    def test_count(self, topologies):
        """Should parse exactly 59 topologies."""
        assert len(topologies) == 59
    
    def test_vertices_per_topology(self, topologies):
        """Each K12 topology should have exactly 44 vertices."""
        for i, topo in enumerate(topologies):
            assert len(topo) == 44, f"Topology {i} has {len(topo)} vertices"
    
    def test_face_range(self, topologies):
        """All face indices should be in [0, 11]."""
        for i, topo in enumerate(topologies):
            for v_idx, (f0, f1, f2) in enumerate(topo):
                for f in (f0, f1, f2):
                    assert 0 <= f <= 11, \
                        f"Topology {i}, vertex {v_idx}: face {f} out of range"
    
    def test_distinct_faces_per_vertex(self, topologies):
        """Each vertex triple should have 3 distinct face indices."""
        for i, topo in enumerate(topologies):
            for v_idx, (f0, f1, f2) in enumerate(topo):
                assert len({f0, f1, f2}) == 3, \
                    f"Topology {i}, vertex {v_idx}: repeated faces"


class TestVerifyTopology:
    @pytest.fixture
    def topologies(self):
        return parse_topologies('./data/topologies.txt')

    def test_all_59_valid(self, topologies):
        """All 59 K12 topologies should pass verification."""
        for i, topo in enumerate(topologies):
            valid, msg = verify_topology(topo, 12)
            assert valid, f"Topology {i} invalid: {msg}"
    
    def test_k12_euler(self, topologies):
        """K12 should have genus 6 (chi = -10)."""
        topo = topologies[0]
        valid, msg = verify_topology(topo, 12)
        assert valid
        assert "g=6" in msg
    
    def test_szilassi_valid(self):
        """Szilassi (K7) should be valid with genus 1."""
        tris = get_szilassi_topology()
        valid, msg = verify_topology(tris, 7)
        assert valid, f"Szilassi invalid: {msg}"
        assert "V=14" in msg
        assert "g=1" in msg


class TestBuildTopologyData:
    @pytest.fixture
    def k12_data(self):
        topos = parse_topologies('./data/topologies.txt')
        return build_topology_data(topos[41], 12)  # topology_42 (Razorcross, 0-indexed=41)
    
    @pytest.fixture
    def k7_data(self):
        return build_topology_data(get_szilassi_topology(), 7)
    
    def test_k12_vertex_count(self, k12_data):
        assert k12_data['num_vertices'] == 44
    
    def test_k12_edge_count(self, k12_data):
        assert k12_data['num_edges'] == 66
    
    def test_k12_face_count(self, k12_data):
        assert k12_data['num_faces'] == 12
    
    def test_k12_face_sizes(self, k12_data):
        """Each K12 face should be an 11-gon."""
        for i, poly in enumerate(k12_data['polys']):
            assert len(poly) == 11, f"Face {i} has {len(poly)} vertices (expected 11)"
    
    def test_k7_vertex_count(self, k7_data):
        assert k7_data['num_vertices'] == 14
    
    def test_k7_edge_count(self, k7_data):
        assert k7_data['num_edges'] == 21
    
    def test_k7_face_sizes(self, k7_data):
        """Each K7 face should be a hexagon."""
        for i, poly in enumerate(k7_data['polys']):
            assert len(poly) == 6, f"Face {i} has {len(poly)} vertices (expected 6)"
    
    def test_face_edge_index_shape(self, k12_data):
        """Face edge index should represent K12 fully connected graph."""
        fei = k12_data['face_edge_index']
        assert fei.shape[0] == 2
        # K12 has C(12,2)=66 undirected edges, 132 directed
        assert fei.shape[1] == 132
    
    def test_each_vertex_in_exactly_3_faces(self, k12_data):
        """Each vertex should appear in exactly 3 faces."""
        vert_face_count = np.zeros(44, dtype=int)
        for poly in k12_data['polys']:
            for v in poly:
                vert_face_count[v] += 1
        assert np.all(vert_face_count == 3), \
            f"Vertex-face counts: {vert_face_count}"
    
    def test_each_edge_in_exactly_2_faces(self, k12_data):
        """Each edge should be shared by exactly 2 faces."""
        from collections import Counter
        edge_count = Counter()
        for poly in k12_data['polys']:
            n = len(poly)
            for i in range(n):
                v1, v2 = poly[i], poly[(i+1) % n]
                edge_count[(min(v1,v2), max(v1,v2))] += 1
        for edge, count in edge_count.items():
            assert count == 2, f"Edge {edge} appears in {count} faces"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
