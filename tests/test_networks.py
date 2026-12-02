import numpy as np
import pytest
import jax.numpy as jnp
from jax import random

import ksphere as ks


def test_complete_dense_sparse_agree():
    N, D = 30, 4
    key = random.PRNGKey(0)
    W = ks.random_rotations(key, N, D)
    s0 = ks.random_state(key, N, D, batch=2)
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    nets = {"complete": ks.complete(), "dense": ks.dense(np.full((N, N), 1.0 / N)),
            "sparse": ks.sparse(jj.ravel(), ii.ravel(), np.full(N * N, 1.0 / N), N)}
    out = {k: ks.run(W, 2.0, 0.05, 30, s0, network=f)[0] for k, f in nets.items()}
    assert float(jnp.max(jnp.abs(out["dense"] - out["complete"]))) < 1e-12
    assert float(jnp.max(jnp.abs(out["sparse"] - out["complete"]))) < 1e-12


def test_edge_builders():
    src, dst, w = ks.ring_edges(10)
    assert np.all(ks.degrees(src, dst, w, 10) == 2)
    src, dst, w = ks.lattice_edges(4, 2)
    assert np.all(ks.degrees(src, dst, w, 16) == 4)
    src, dst, w = ks.erdos_renyi_edges(200, 6.0, seed=1)
    assert np.all(src != dst) and abs(len(src) / 200 - 6.0) < 1.5
    J = np.zeros((5, 5)); J[2, 0] = 0.5
    s, d, ww = ks.edges_from_adjacency(J)
    assert (s[0], d[0], ww[0]) == (0, 2, 0.5)


def test_sparse_matches_dense_random_graph():
    N, D = 40, 3
    src, dst, w = ks.erdos_renyi_edges(N, 4.0, seed=3)
    J = np.zeros((N, N)); np.add.at(J, (dst, src), w)
    s = ks.random_state(random.PRNGKey(0), N, D)
    assert float(jnp.max(jnp.abs(ks.sparse(src, dst, w, N)(s) - ks.dense(J)(s)))) < 1e-13


def test_networkx_graph():
    nx = pytest.importorskip("networkx")
    G = nx.watts_strogatz_graph(60, 4, 0.2, seed=0)
    for u, v in G.edges:
        G[u][v]["weight"] = 0.5 + (u + v) % 3
    src, dst, w, nodes = ks.edges_from_networkx(G)
    J = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    s = ks.random_state(random.PRNGKey(0), 60, 4)
    assert float(jnp.max(jnp.abs(ks.sparse(src, dst, w, 60)(s) - ks.dense(J)(s)))) < 1e-13
    # graph passed directly to run() == explicit sparse field
    W = ks.random_rotations(random.PRNGKey(1), 60, 4, scale=0.3)
    a = ks.run(W, 1.0, 0.05, 20, s, network=G)[0]
    b = ks.run(W, 1.0, 0.05, 20, s, network=ks.sparse(src, dst, w, 60))[0]
    assert float(jnp.max(jnp.abs(a - b))) < 1e-14


def test_networkx_directed_labels_and_degree_normalization():
    nx = pytest.importorskip("networkx")
    G = nx.DiGraph([("a", "b"), ("c", "b")])
    src, dst, w, nodes = ks.edges_from_networkx(G, normalize="degree")
    assert nodes == ["a", "b", "c"]
    assert set(zip(src.tolist(), dst.tolist())) == {(0, 1), (2, 1)}
    assert np.allclose(w, 0.5)                        # node b averages its two in-neighbours
    G2 = nx.grid_2d_graph(5, 5, periodic=True)       # tuple node labels
    src, dst, w, nodes = ks.edges_from_networkx(G2)
    assert np.all(ks.degrees(src, dst, w, 25) == 4)


def test_as_network_inputs():
    N = 20
    src, dst, w = ks.ring_edges(N)
    J = np.zeros((N, N)); np.add.at(J, (dst, src), w)
    s = ks.random_state(random.PRNGKey(3), N, 3)
    ref = ks.dense(J)(s)
    import scipy.sparse as sp
    for net in [(src, dst, w), J, sp.csr_matrix(J)]:
        assert float(jnp.max(jnp.abs(ks.as_network(net, N)(s) - ref))) < 1e-13
    assert float(jnp.max(jnp.abs(ks.as_network((src, dst, w), N, normalize="degree")(s) - ref / 2))) < 1e-13
