"""
One-step maps for the n-dimensional Kuramoto model on S^{n-1} on a network

    d sigma_i / dt = W_i sigma_i + K P_i M sum_j J_ij g(sigma_i . sigma_j) sigma_j ,
    P_i = 1 - sigma_i sigma_i^T .

The network J is any object accepted by `ksphere.as_network` (default: complete
graph, J_ij = 1/N, i.e. h_i = rho); the coupling (harmonics g, coupling matrix M,
delay) is a `ksphere.Coupling`; the natural rotations W_i are a dense (N, n, n)
array or `ksphere.PlaneRotations`.  State arrays have shape (..., N, n); leading
axes are independent initial conditions sharing W and the network.

Schemes (``make_step`` returns step(state, key=None) -> state):
  strang      C(h/2) . exp(W h) . C(h/2): exact rotation, projected Heun coupling,
              Strang splitting (second order, conserves the latitude of a free rotor)
  cayley      Q . Heun(h) . Q with Q = Cayley(W h / 2)  (rotation with phase error)
  lie_euler   exp((W_i + U_i) h) with U_i frozen over the step (Lee 2023 / de Aguiar 2024)
  proj_euler  explicit Euler + projection (the conventional scheme)
  proj_rk4    RK4 + projection
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

from .networks import complete, dense, sparse, lattice_edges, as_network  # noqa: F401  (re-exported)
from .coupling import as_coupling, make_drift
from .rotations import PlaneRotations, as_dense


def normalize(s):
    """Project every row of s (..., N, n) onto the unit sphere."""
    return s / jnp.linalg.norm(s, axis=-1, keepdims=True)


def heun(s, h, f1, f2=None):
    """Projected Heun step for a tangent drift; f2 (default f1) is the drift at the end of the step."""
    f2 = f1 if f2 is None else f2
    k1 = f1(s)
    k2 = f2(normalize(s + h * k1))
    return normalize(s + 0.5 * h * (k1 + k2))


def rotate(R, s):
    return jnp.einsum("nij,...nj->...ni", R, s)


def cayley(A):
    I = jnp.eye(A.shape[-1], dtype=A.dtype)
    return jnp.linalg.solve(I - A / 2.0, I + A / 2.0)


class DelayState(NamedTuple):
    """State of a delayed system: current s, ring buffer of the last L states, index of the oldest."""
    s: jnp.ndarray
    buf: jnp.ndarray        # (L, ..., N, n)
    ptr: jnp.ndarray


def delay_steps(delay, h):
    L = int(round(delay / h))
    if abs(L * h - delay) > 1e-9 * max(1.0, delay):
        raise ValueError(f"delay {delay} must be a multiple of the time step {h}")
    return L


def delay_state(s0, delay, h, history=None):
    """Initial DelayState: constant history s0, or ``history`` (L, ..., N, n) ordered oldest -> newest."""
    L = delay_steps(delay, h)
    buf = jnp.broadcast_to(s0, (L,) + s0.shape) if history is None else jnp.asarray(history, s0.dtype)
    if buf.shape != (L,) + s0.shape:
        raise ValueError(f"history must have shape {(L,) + s0.shape}")
    return DelayState(s0, buf, jnp.zeros((), jnp.int32))


def history_of(state):
    """History of a DelayState ordered oldest -> newest (for checkpoints)."""
    return jnp.roll(state.buf, -state.ptr, axis=0)


SCHEMES = ("strang", "cayley", "lie_euler", "proj_euler", "proj_rk4")


def make_step(scheme, Omegas, K, h, field=None, coupling=None):
    """Return step(state, key=None) -> state advancing all oscillators by h with the given scheme.

    Omegas: dense (N, n, n) array or PlaneRotations.  field: any network accepted by
    ksphere.as_network (default complete graph).  coupling: ksphere.Coupling (harmonics,
    coupling matrix, delay).  With a delay (scheme "strang" only) the state is a DelayState.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")
    planes = isinstance(Omegas, PlaneRotations)
    N = Omegas.shape[0]
    if not planes:
        Omegas = jnp.asarray(Omegas)
    network = as_network(field, N)
    cp = as_coupling(coupling)
    drift = make_drift(K, cp, network)
    L = delay_steps(cp.delay, h) if cp.delay > 0 else 0
    if L and scheme != "strang":
        raise ValueError("delayed coupling is implemented for scheme='strang' only")

    if scheme == "strang":
        if planes:
            rot = Omegas.rotator(h)
        else:
            R = jax.vmap(lambda O: expm(O * h))(Omegas)
            rot = lambda s: rotate(R, s)

        if not L:
            def step(s, key=None):
                return heun(rot(heun(s, h / 2, drift)), h / 2, drift)
            return step

        def step(state, key=None):
            s, buf, ptr = state
            d0 = buf[ptr]                                            # sigma(t - tau)
            d1 = buf[(ptr + 1) % L] if L > 1 else s                  # sigma(t - tau + h)
            dm = normalize(d0 + d1)                                  # sigma(t - tau + h/2), O(h^2)
            s_new = heun(s, h / 2, lambda x: drift(x, d0), lambda x: drift(x, dm))
            s_new = heun(rot(s_new), h / 2, lambda x: drift(x, dm), lambda x: drift(x, d1))
            return DelayState(s_new, buf.at[ptr].set(s), (ptr + 1) % L)
        return step

    Wd = as_dense(Omegas)

    if scheme == "cayley":
        Q = cayley(Wd * h / 2.0)

        def step(s, key=None):
            return rotate(Q, heun(rotate(Q, s), h, drift))
        return step

    if scheme == "lie_euler":
        def step(s, key=None):
            f = drift(s)
            V = Wd + (f[..., :, None] * s[..., None, :] - s[..., :, None] * f[..., None, :])
            return jnp.einsum("...nij,...nj->...ni", expm(V * h), s)
        return step

    def full_drift(s):
        return rotate(Wd, s) + drift(s)

    if scheme == "proj_euler":
        def step(s, key=None):
            return normalize(s + h * full_drift(s))
        return step

    def step(s, key=None):
        k1 = full_drift(s); k2 = full_drift(s + h / 2 * k1); k3 = full_drift(s + h / 2 * k2); k4 = full_drift(s + h * k3)
        return normalize(s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return step


def current(state):
    """Oscillator array of a state (array or DelayState)."""
    return state.s if isinstance(state, DelayState) else state


def _advance(step, s, n):
    return jax.lax.scan(lambda x, _: (step(x), None), s, None, length=n)[0]


def simulate(step, s0, n_steps, observe, every=1):
    """Run n_steps (a multiple of every) with lax.scan; return (final state, observe(s) every 'every' steps)."""
    if n_steps % every:
        raise ValueError("n_steps must be a multiple of every")

    def outer(s, _):
        s = _advance(step, s, every)
        return s, observe(current(s))

    return jax.lax.scan(outer, s0, None, length=n_steps // every)


def simulate_stats(step, s0, n_burn, n_meas, observe, every=1, powers=(1, 2, 4)):
    """Run n_burn steps, then accumulate the time averages of observe(s)**p (p in powers) every 'every'
    steps on the device without storing the time series.  Returns (final state, {p: mean})."""
    if n_meas % every:
        raise ValueError("n_meas must be a multiple of every")
    if n_burn:
        s0 = _advance(step, s0, n_burn)
    o = observe(current(s0))
    acc0 = {p: jnp.zeros_like(o) for p in powers}

    def outer(carry, _):
        s, acc = carry
        s = _advance(step, s, every)
        o = observe(current(s))
        return (s, {p: acc[p] + o ** p for p in powers}), None

    n_rec = n_meas // every
    (s, acc), _ = jax.lax.scan(outer, (s0, acc0), None, length=n_rec)
    return s, {p: acc[p] / n_rec for p in powers}
