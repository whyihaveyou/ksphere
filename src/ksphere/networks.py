"""
Coupling networks.  A network is a *field function* ``field(s) -> h`` that maps
states of shape (..., N, D) to local fields h_i = sum_j J_ij sigma_j of the
same shape.  Build one with

    complete()                 J_ij = 1/N        (h_i = rho, O(N D))
    dense(J)                   any (N, N) matrix (O(N^2 D))
    sparse(src, dst, w, N)     edge list         (O(|E| D), GPU segment sum)

and the edge-list helpers ``ring_edges``, ``lattice_edges``,
``erdos_renyi_edges`` or ``edges_from_adjacency``.  NetworkX graphs are
accepted through ``from_networkx`` / ``edges_from_networkx`` (optional
dependency), and ``as_network`` turns any supported description into a field.
"""
import numpy as np
import jax
import jax.numpy as jnp


class Network:
    """Base class of coupling networks.

    ``net(s)`` returns the linear field h_i = sum_j J_ij sigma_j.
    ``net.pair_field(s, g, src)`` returns sum_j J_ij g(sigma_i . src_j) src_j, where
    ``src`` (default ``s``) holds the states seen through the links, e.g. delayed
    states, and ``g`` acts elementwise on the cosines.  ``degree`` is the
    polynomial degree of g if known (lets the complete graph use moment tensors).
    """

    def __call__(self, s, src=None):
        return self.pair_field(s, None, src)

    def pair_field(self, s, g, src=None, degree=None):
        raise NotImplementedError


class _Complete(Network):
    def pair_field(self, s, g, src=None, degree=None):
        src = s if src is None else src
        if g is None or degree == 0:
            h = jnp.mean(src, axis=-2, keepdims=True)
            return h if g is None else g(jnp.ones(())) * h
        if degree == 1:                                   # g(c) = a + b c: (a rho + b Q sigma_i), Q = <src src^T>
            a = g(jnp.zeros(()))
            b = g(jnp.ones(())) - a
            Q = jnp.einsum("...jd,...je->...de", src, src) / src.shape[-2]
            return a * jnp.mean(src, axis=-2, keepdims=True) + b * jnp.einsum("...de,...ie->...id", Q, s)
        C = jnp.einsum("...id,...jd->...ij", s, src)      # O(N^2 n) for higher harmonics
        return jnp.einsum("...ij,...jd->...id", g(C), src) / src.shape[-2]


class _Dense(Network):
    def __init__(self, J):
        self.J = jnp.asarray(J)

    def pair_field(self, s, g, src=None, degree=None):
        src = s if src is None else src
        J = self.J.astype(s.dtype)
        if g is None:
            return jnp.einsum("ij,...jd->...id", J, src)
        C = jnp.einsum("...id,...jd->...ij", s, src)
        return jnp.einsum("...ij,...jd->...id", J * g(C), src)


class _Sparse(Network):
    def __init__(self, src, dst, weight, N):
        self.src, self.dst, self.weight = (jnp.asarray(a) for a in (src, dst, weight))
        self.N = int(N)

    def pair_field(self, s, g, src=None, degree=None):
        src_s = s if src is None else src
        x = src_s[..., self.src, :]                        # (..., E, n)
        w = self.weight.astype(s.dtype)
        if g is not None:
            w = w * g(jnp.sum(s[..., self.dst, :] * x, axis=-1))
            msg = jnp.moveaxis(x * w[..., None], -2, 0)
        else:
            msg = jnp.moveaxis(x, -2, 0) * w.reshape((-1,) + (1,) * (s.ndim - 1))
        return jnp.moveaxis(jax.ops.segment_sum(msg, self.dst, num_segments=self.N), 0, -2)


class _Function(Network):
    """Wraps a user function field(s) -> h (linear coupling only)."""

    def __init__(self, f):
        self.f = f

    def pair_field(self, s, g, src=None, degree=None):
        if g is not None or src is not None:
            raise ValueError("a plain field function supports only linear, undelayed coupling; "
                             "use complete(), dense(J), sparse(...) or a NetworkX graph")
        return self.f(s)


_COMPLETE = _Complete()


def complete():
    """All-to-all coupling J_ij = 1/N (the self term drops out of the tangent projection)."""
    return _COMPLETE


def dense(J):
    """Dense weighted coupling, h_i = sum_j J[i, j] sigma_j."""
    return _Dense(J)


def sparse(src, dst, weight, N):
    """Sparse coupling: h[dst] += weight * sigma[src] for every directed edge src -> dst."""
    return _Sparse(src, dst, weight, N)


def _undirected(i, j, w=None):
    w = np.ones(len(i)) if w is None else np.asarray(w, float)
    return np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([w, w])


def ring_edges(N, k=1):
    """Ring of N nodes, each coupled with weight 1 to its k nearest neighbours on either side."""
    i = np.tile(np.arange(N), k)
    j = (i + np.repeat(np.arange(1, k + 1), N)) % N
    return _undirected(i, j)


def lattice_edges(L, d):
    """Periodic hypercubic lattice L^d with nearest-neighbour weight 1 (both directions)."""
    idx = np.arange(L ** d).reshape((L,) * d)
    i = np.concatenate([idx.ravel() for _ in range(d)])
    j = np.concatenate([np.roll(idx, -1, axis=a).ravel() for a in range(d)])
    return _undirected(i, j)


def erdos_renyi_edges(N, mean_degree, seed=0):
    """Undirected Erdos-Renyi graph G(N, p) with p = mean_degree/(N-1), weight 1."""
    rng = np.random.default_rng(seed)
    p = mean_degree / (N - 1)
    m = rng.binomial(N * (N - 1) // 2, p)
    pairs = set()
    while len(pairs) < m:
        a, b = rng.integers(0, N, size=(2, 2 * (m - len(pairs)) + 8))
        for x, y in zip(a, b):
            if x != y:
                pairs.add((min(x, y), max(x, y)))
            if len(pairs) == m:
                break
    i, j = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    return _undirected(i, j)


def edges_from_adjacency(J):
    """Convert a (dense numpy or scipy.sparse) weight matrix J to (src, dst, w) with h_i = sum_j J_ij sigma_j."""
    try:
        import scipy.sparse as sp
        if sp.issparse(J):
            J = sp.coo_matrix(J)
            return J.col, J.row, J.data
    except ImportError:
        pass
    J = np.asarray(J)
    dst, src = np.nonzero(J)
    return src, dst, J[dst, src]


def degrees(src, dst, weight, N):
    """Weighted in-degree of every node (useful to normalize couplings, e.g. weight / degree)."""
    return np.bincount(np.asarray(dst), weights=np.asarray(weight, float), minlength=N)


def _normalize_weights(src, dst, weight, N, normalize):
    if normalize is None:
        return weight
    if normalize == "degree":          # h_i = weighted mean of the neighbours of i
        k = degrees(src, dst, weight, N)
        return weight / k[dst]
    if normalize == "mean":            # h_i = (1/<k>) sum_j J_ij sigma_j
        return weight * N / np.sum(weight)
    raise ValueError("normalize must be None, 'degree' or 'mean'")


def edges_from_networkx(G, weight="weight", nodelist=None, normalize=None):
    """Edge list (src, dst, w) and node order of a NetworkX graph.

    Node ``nodelist[i]`` is oscillator ``i`` (default ``list(G.nodes)``).
    Undirected edges couple both ways; a directed edge u -> v means that
    sigma_u enters the local field of v.  ``weight`` is the edge attribute
    used as J (missing attributes count as 1; ``weight=None`` ignores weights).
    ``normalize``: None, "degree" (J_ij / k_i, each oscillator feels the mean
    of its neighbours) or "mean" (J_ij / <k>).
    Returns (src, dst, w, nodelist).
    """
    nodelist = list(G.nodes) if nodelist is None else list(nodelist)
    index = {v: i for i, v in enumerate(nodelist)}
    if len(index) != len(nodelist):
        raise ValueError("nodelist contains duplicates")
    src, dst, w = [], [], []
    for u, v, d in G.edges(data=True):
        if u not in index or v not in index:
            continue
        x = 1.0 if weight is None else float(d.get(weight, 1.0))
        src.append(index[u]); dst.append(index[v]); w.append(x)
        if not G.is_directed() and u != v:
            src.append(index[v]); dst.append(index[u]); w.append(x)
    src, dst, w = np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(w, float)
    return src, dst, _normalize_weights(src, dst, w, len(nodelist), normalize), nodelist


def from_networkx(G, weight="weight", nodelist=None, normalize=None):
    """Sparse field function for a NetworkX graph (see ``edges_from_networkx``); returns (field, nodelist)."""
    src, dst, w, nodes = edges_from_networkx(G, weight, nodelist, normalize)
    return sparse(src, dst, w, len(nodes)), nodes


def as_network(net, N=None, normalize=None):
    """Turn a network description into a field function.

    Accepts None (complete graph), a field function, a NetworkX graph,
    an (src, dst, w) edge list (needs N), a scipy.sparse matrix or a dense array.
    """
    if net is None:
        return complete()
    if isinstance(net, Network):
        return net
    if hasattr(net, "nodes") and hasattr(net, "edges"):
        field, _ = from_networkx(net, normalize=normalize)
        return field
    if callable(net):
        return _Function(net)
    if isinstance(net, tuple) and len(net) == 3:
        src, dst, w = net
        if N is None:
            raise ValueError("N is required for an edge list")
        return sparse(src, dst, _normalize_weights(np.asarray(src), np.asarray(dst), np.asarray(w, float), N, normalize), N)
    src, dst, w = edges_from_adjacency(net)
    n = np.shape(net)[0]
    return sparse(src, dst, _normalize_weights(np.asarray(src), np.asarray(dst), np.asarray(w, float), n, normalize), n)
