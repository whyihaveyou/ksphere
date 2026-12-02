import numpy as np
import jax.numpy as jnp
from jax import random
import pytest

import ksphere as ks
from ksphere.coupling import make_drift


def _phases(N, key=0):
    th = np.random.default_rng(key).uniform(0, 2 * np.pi, N)
    return th, jnp.asarray(np.stack([np.cos(th), np.sin(th)], -1))


@pytest.mark.parametrize("harm", [(1.0,), (0.7, 0.3), (0.5, -0.4, 0.2)])
@pytest.mark.parametrize("net", ["complete", "dense", "sparse"])
def test_harmonics_reduce_to_sine_series(harm, net):
    N = 25
    th, s = _phases(N)
    J = np.full((N, N), 1.0 / N)
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    network = {"complete": ks.complete(), "dense": ks.dense(J), "sparse": ks.sparse(jj.ravel(), ii.ravel(), J.ravel(), N)}[net]
    f = make_drift(1.3, ks.Coupling(harmonics=harm), network)(s)
    e = np.stack([-np.sin(th), np.cos(th)], -1)
    d = th[None, :] - th[:, None]
    ref = 1.3 * sum(a * np.sin((m + 1) * d).mean(1) for m, a in enumerate(harm))
    assert np.max(np.abs(np.sum(np.asarray(f) * e, -1) - ref)) < 1e-12
    assert np.max(np.abs(np.sum(np.asarray(f) * np.asarray(s), -1))) < 1e-13      # tangent


def test_phase_lag_is_sakaguchi():
    N, alpha = 30, 0.6
    th, s = _phases(N, 1)
    f = make_drift(2.0, ks.Coupling(matrix=ks.phase_lag_matrix(2, alpha)), ks.complete())(s)
    e = np.stack([-np.sin(th), np.cos(th)], -1)
    ref = 2.0 * np.sin(th[None, :] - th[:, None] - alpha).mean(1)
    assert np.max(np.abs(np.sum(np.asarray(f) * e, -1) - ref)) < 1e-12


def test_general_coupling_preserves_norm_and_networks_agree():
    N, D = 20, 5
    key = random.PRNGKey(0)
    M = np.asarray(random.normal(key, (D, D)))
    cp = ks.Coupling(harmonics=(1.0, 0.5, 0.2), matrix=M)
    W = ks.random_rotations(key, N, D, scale=0.5)
    s0 = ks.random_state(random.PRNGKey(1), N, D, batch=2)
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    out = {}
    for name, net in [("c", None), ("d", np.full((N, N), 1.0 / N)), ("s", (jj.ravel(), ii.ravel(), np.full(N * N, 1.0 / N)))]:
        out[name] = ks.run(W, 1.5, 0.05, 30, s0, network=net, coupling=cp)[0]
    assert float(jnp.max(jnp.abs(jnp.linalg.norm(out["c"], axis=-1) - 1))) < 1e-12
    assert float(jnp.max(jnp.abs(out["d"] - out["c"]))) < 1e-11
    assert float(jnp.max(jnp.abs(out["s"] - out["c"]))) < 1e-11


def test_general_coupling_second_order():
    N, D = 12, 4
    key = random.PRNGKey(3)
    W = ks.random_rotations(key, N, D)
    s0 = ks.random_state(random.PRNGKey(4), N, D)
    cp = ks.Coupling(harmonics=(1.0, 0.8), matrix=ks.phase_lag_matrix(D, 0.4))
    sol = {h: ks.run(W, 2.0, h, int(round(1 / h)), s0, coupling=cp)[0] for h in [0.1, 0.05, 0.025, 0.003125]}
    e = [float(jnp.max(jnp.abs(sol[h] - sol[0.003125]))) for h in [0.1, 0.05, 0.025]]
    assert min(np.log2(e[0] / e[1]), np.log2(e[1] / e[2])) > 1.8


def _delay_reference(th0, om, K, tau, t_end, dt=2e-5):
    """Phase-form Euler with constant history, fine step."""
    L = int(round(tau / dt)); n = int(round(t_end / dt))
    hist = np.tile(th0, (L + 1, 1))
    th = th0.copy()
    for k in range(n):
        thd = hist[k % (L + 1)]
        th_new = th + dt * (om + K * np.sin(thd[None, :] - th[:, None]).mean(1))
        hist[k % (L + 1)] = th
        th = th_new
    return th


def test_delay_against_phase_reference():
    N, K, tau, t_end = 8, 1.5, 0.4, 2.0
    rng = np.random.default_rng(0)
    th0, om = rng.uniform(0, 2 * np.pi, N), rng.normal(0, 0.5, N)
    W = ks.PlaneRotations(jnp.asarray(om)[:, None], 2)
    s0 = jnp.asarray(np.stack([np.cos(th0), np.sin(th0)], -1))
    ref = _delay_reference(th0, om, K, tau, t_end)
    th = {}
    for dt in [0.04, 0.02, 0.01, 0.0025]:
        st, _ = ks.run(W, K, dt, int(round(t_end / dt)), s0, coupling=ks.Coupling(delay=tau))
        th[dt] = np.arctan2(np.asarray(st.s[:, 1]), np.asarray(st.s[:, 0]))
    d = lambda x, y: np.max(np.abs(np.angle(np.exp(1j * (x - y)))))
    assert d(th[0.0025], ref) < 1e-4                       # limited by the O(dt) Euler reference
    e = [d(th[h], th[0.0025]) for h in [0.04, 0.02, 0.01]]
    assert min(np.log2(e[0] / e[1]), np.log2(e[1] / e[2])) > 1.7


def test_delay_continuation():
    N, D = 10, 3
    W = ks.random_rotations(random.PRNGKey(0), N, D)
    s0 = ks.random_state(random.PRNGKey(1), N, D)
    cp = ks.Coupling(delay=0.3)
    full, _ = ks.run(W, 2.0, 0.05, 40, s0, coupling=cp)
    half, _ = ks.run(W, 2.0, 0.05, 20, s0, coupling=cp)
    rest, _ = ks.run(W, 2.0, 0.05, 20, half, coupling=cp)
    assert float(jnp.max(jnp.abs(rest.s - full.s))) < 1e-13
    again, _ = ks.run(W, 2.0, 0.05, 20, half.s, coupling=cp, history=ks.history_of(half))
    assert float(jnp.max(jnp.abs(again.s - full.s))) < 1e-13
    with pytest.raises(ValueError):
        ks.run(W, 2.0, 0.07, 10, s0, coupling=cp)
