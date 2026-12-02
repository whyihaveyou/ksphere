"""Convenience layer: random initial data, observables, compiled drivers, parameter sweeps, checkpoints."""
import numpy as np
import jax
import jax.numpy as jnp
from jax import random

from .integrators import make_step, simulate, simulate_stats, normalize, delay_state, history_of, DelayState
from .networks import as_network
from .coupling import as_coupling
from .rotations import PlaneRotations, random_rotations  # noqa: F401  (re-exported)


def random_state(key, N, D, batch=(), dtype=None):
    """Independent uniform points on S^{D-1}, shape (*batch, N, D)."""
    dtype = dtype or jnp.zeros(()).dtype
    batch = (batch,) if isinstance(batch, int) else tuple(batch)
    return normalize(random.normal(key, batch + (N, D), dtype))


def order_vector(s):
    """rho = (1/N) sum_i sigma_i, shape (..., D)."""
    return jnp.mean(s, axis=-2)


def order_parameter(s):
    """rho = |rho|, shape (...)."""
    return jnp.linalg.norm(order_vector(s), axis=-1)


def nematic_order(s):
    """Largest eigenvalue-based nematic order S = (n lambda_max(Q) - 1)/(n - 1), Q = <sigma sigma^T>
    (relevant for the second harmonic, where states with rho = 0 can be ordered)."""
    n = s.shape[-1]
    Q = jnp.einsum("...jd,...je->...de", s, s) / s.shape[-2]
    return (n * jnp.linalg.eigvalsh(Q)[..., -1] - 1) / (n - 1)


def binder_cumulant(m2, m4, n):
    """U = 1 - n <rho^4> / ((n + 2) <rho^2>^2): 0 for a Gaussian (disordered) n-vector, 2/(n+2) when ordered."""
    return 1.0 - n * m4 / ((n + 2) * m2 ** 2)


def susceptibility(m1, m2, N):
    """chi = N (<rho^2> - <rho>^2)."""
    return N * (m2 - m1 ** 2)


_CACHE = {}


def _runner(Omegas, dt, n_steps, scheme, network, every, observe, coupling, stats, n_burn, powers, vmap_K):
    """Compile (once per configuration) f(s0, K, W) -> results; W traced, K traced or vmapped."""
    planes = isinstance(Omegas, PlaneRotations)
    ck = (scheme, float(dt), int(n_steps), id(network), every, id(observe), coupling.key(), stats, n_burn,
          powers, vmap_K, planes, None if not planes else (Omegas.D, Omegas.basis is None))
    hit = _CACHE.get(ck)
    if hit is not None and hit[1] is network and hit[2] is observe:
        return hit[0]

    def body(s0, K, W):
        Om = PlaneRotations(W[0], Omegas.D, W[1]) if planes else W
        step = make_step(scheme, Om, K, dt, network, coupling)
        if coupling.delay > 0 and not isinstance(s0, DelayState):
            s0 = delay_state(s0, coupling.delay, dt)
        if stats:
            return simulate_stats(step, s0, n_burn, n_steps, observe, every, powers)
        return simulate(step, s0, n_steps, observe, every)

    f = jax.vmap(body, in_axes=(None, 0, None)) if vmap_K else body
    f = jax.jit(f)
    _CACHE[ck] = (f, network, observe)
    return f


def _W_args(Omegas, dtype):
    if isinstance(Omegas, PlaneRotations):
        return (jnp.asarray(Omegas.freqs, dtype), None if Omegas.basis is None else jnp.asarray(Omegas.basis, dtype))
    return jnp.asarray(Omegas, dtype)


def _arr(s0):
    return s0.s if isinstance(s0, DelayState) else s0


def run(Omegas, K, dt, n_steps, s0, scheme="strang", network=None, every=1, observe=order_parameter,
        normalize=None, coupling=None, history=None, stats=False, n_burn=0, powers=(1, 2, 4)):
    """Integrate the model.  Compiled once per configuration; changing K, s0 or the values of
    Omegas reuses the compiled code.

    Parameters
    ----------
    Omegas : (N, n, n) antisymmetric natural rotations or ks.PlaneRotations (O(N n) memory).
    K, dt : coupling strength and time step.
    n_steps : number of (measured) steps, a multiple of ``every``.
    s0 : initial state (..., N, n) on the sphere (leading axes = independent initial conditions),
         or a DelayState returned by a previous delayed run.
    scheme : one of ks.SCHEMES; "strang" is the structure-preserving splitting.
    network : None (complete graph), a ks network, a NetworkX graph, an (src, dst, w) edge list,
              a scipy.sparse matrix or a dense (N, N) array J.
    normalize : None, "degree" or "mean" weight normalization of the network.
    coupling : ks.Coupling(harmonics=..., matrix=..., delay=...) or a dict of these.
    history : initial history (L, ..., N, n), oldest first, for delayed coupling (default: constant s0).
    stats : if True, return on-device time averages {p: <observe**p>} over n_steps after n_burn
            steps instead of the time series.

    Returns
    -------
    (final state, observations (n_steps // every, ...))   or   (final state, {p: mean}) if stats.
    The final state is an array, or a DelayState for delayed coupling (continue with s0=state).
    """
    cp = as_coupling(coupling)
    a = _arr(s0)
    net = as_network(network, a.shape[-2], normalize)
    if cp.delay > 0 and history is not None and not isinstance(s0, DelayState):
        s0 = delay_state(s0, cp.delay, dt, history)
    f = _runner(Omegas, dt, n_steps, scheme, net, every, observe, cp, stats, n_burn, tuple(powers), False)
    return f(s0, jnp.asarray(K, a.dtype), _W_args(Omegas, a.dtype))


def sweep(Omegas, Ks, dt, n_steps, s0, scheme="strang", network=None, every=1, observe=order_parameter,
          normalize=None, coupling=None, stats=False, n_burn=0, powers=(1, 2, 4)):
    """Run for every coupling in Ks in parallel (one compilation, vmapped over K).

    Same arguments as ``run``; results gain a leading axis of length len(Ks).
    """
    cp = as_coupling(coupling)
    net = as_network(network, s0.shape[-2], normalize)
    f = _runner(Omegas, dt, n_steps, scheme, net, every, observe, cp, stats, n_burn, tuple(powers), True)
    return f(s0, jnp.asarray(Ks, s0.dtype), _W_args(Omegas, s0.dtype))


def save_checkpoint(path, state, **meta):
    """Save a state (array or DelayState) and metadata (e.g. t=..., K=...) to an .npz file."""
    data = {}
    if isinstance(state, DelayState):
        data.update(s=np.asarray(state.s), history=np.asarray(history_of(state)))
    else:
        data["s"] = np.asarray(state)
    for k, v in meta.items():
        data["meta_" + k] = np.asarray(v)
    np.savez(path, **data)


def load_checkpoint(path):
    """Return (s, history or None, meta dict) saved by save_checkpoint."""
    z = np.load(path)
    meta = {k[5:]: z[k][()] for k in z.files if k.startswith("meta_")}
    return jnp.asarray(z["s"]), (jnp.asarray(z["history"]) if "history" in z.files else None), meta
