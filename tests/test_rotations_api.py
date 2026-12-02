import numpy as np
import jax.numpy as jnp
from jax import random
from jax.scipy.linalg import expm
import pytest

import ksphere as ks


@pytest.mark.parametrize("D,basis", [(5, None), (6, "random"), (2, None)])
def test_plane_rotations_exact(D, basis):
    W = ks.plane_rotations(random.PRNGKey(0), 7, D, scale=1.5, mean=0.3, basis=basis)
    s = ks.random_state(random.PRNGKey(1), 7, D, batch=2)
    Wd = W.dense()
    assert float(jnp.max(jnp.abs(Wd + jnp.swapaxes(Wd, 1, 2)))) == 0.0
    ref = jnp.einsum("nij,bnj->bni", jnp.stack([expm(w * 0.37) for w in Wd]), s)
    assert float(jnp.max(jnp.abs(W.rotator(0.37)(s) - ref))) < 1e-12
    a = ks.run(W, 1.0, 0.05, 20, s)[0]
    b = ks.run(Wd, 1.0, 0.05, 20, s)[0]
    assert float(jnp.max(jnp.abs(a - b))) < 1e-11


def test_frequency_distributions():
    key = random.PRNGKey(0)
    g = ks.plane_rotations(key, 20000, 2, scale=0.5, mean=1.0).freqs[:, 0]
    l = ks.plane_rotations(key, 20000, 2, scale=0.5, mean=1.0, dist="lorentzian").freqs[:, 0]
    u = ks.plane_rotations(key, 20000, 2, scale=0.5, mean=1.0, dist="uniform").freqs[:, 0]
    i = ks.plane_rotations(key, 10, 4, mean=jnp.array([1.0, 2.0]), dist="identical").freqs
    assert abs(float(jnp.std(g)) - 0.5) < 0.02 and abs(float(jnp.median(l)) - 1.0) < 0.03
    q = np.quantile(np.asarray(l), [0.25, 0.75])
    assert abs((q[1] - q[0]) / 2 - 0.5) < 0.03                      # half-width
    assert float(jnp.min(u)) >= 0.5 and float(jnp.max(u)) <= 1.5
    assert np.all(np.asarray(i) == [1.0, 2.0])
    Wd = ks.random_rotations(key, 5, 4, dist="lorentzian")
    assert float(jnp.max(jnp.abs(Wd + jnp.swapaxes(Wd, 1, 2)))) == 0.0


def test_sweep_matches_individual_runs():
    N, D = 30, 4
    W = ks.random_rotations(random.PRNGKey(0), N, D, scale=0.3)
    s0 = ks.random_state(random.PRNGKey(1), N, D, batch=3)
    Ks = jnp.array([0.5, 2.0, 4.0])
    sw_s, sw_r = ks.sweep(W, Ks, 0.05, 40, s0, every=10)
    for k, K in enumerate(Ks):
        s, r = ks.run(W, float(K), 0.05, 40, s0, every=10)
        assert float(jnp.max(jnp.abs(sw_s[k] - s))) < 1e-12 and float(jnp.max(jnp.abs(sw_r[k] - r))) < 1e-12


def test_stats_match_series_and_cache():
    N, D = 30, 3
    W = ks.random_rotations(random.PRNGKey(0), N, D, scale=0.3)
    s0 = ks.random_state(random.PRNGKey(1), N, D, batch=4)
    kw = dict(every=5)
    _, st = ks.run(W, 2.0, 0.05, 100, s0, stats=True, n_burn=0, **kw)
    _, series = ks.run(W, 2.0, 0.05, 100, s0, **kw)
    for p in (1, 2, 4):                                                  # time averages of the series
        assert float(jnp.max(jnp.abs(st[p] - jnp.mean(series ** p, axis=0)))) < 1e-12
    U = ks.binder_cumulant(st[2], st[4], D)
    assert np.all(np.asarray(U) < 2 / (D + 2) + 1e-12)
    n_cache = len(ks.api._CACHE)
    ks.run(W, 3.0, 0.05, 100, s0, **kw)          # new K: no new compilation
    assert len(ks.api._CACHE) == n_cache


def test_checkpoint_roundtrip(tmp_path):
    N, D = 6, 3
    W = ks.random_rotations(random.PRNGKey(0), N, D)
    s0 = ks.random_state(random.PRNGKey(1), N, D)
    st, _ = ks.run(W, 1.0, 0.05, 10, s0, coupling=ks.Coupling(delay=0.2))
    p = tmp_path / "ck.npz"
    ks.save_checkpoint(p, st, t=0.5)
    s, hist, meta = ks.load_checkpoint(p)
    assert float(jnp.max(jnp.abs(s - st.s))) == 0 and float(meta["t"]) == 0.5
    assert float(jnp.max(jnp.abs(hist - ks.history_of(st)))) == 0


def test_nematic_and_binder_limits():
    s = jnp.zeros((10, 3)).at[:5, 0].set(1).at[5:, 0].set(-1)            # antipodal: rho = 0, nematic = 1
    assert float(ks.order_parameter(s)) < 1e-15 and abs(float(ks.nematic_order(s)) - 1) < 1e-12
    assert abs(ks.binder_cumulant(1.0, 1.0, 3) - 2 / 5) < 1e-15


def test_exact_references():
    assert abs(ks.exact.lorentzian_rho(2.0, 0.5) - np.sqrt(0.5)) < 1e-15 and ks.exact.lorentzian_rho(0.5, 0.5) == 0
    Om = ks.exact.delay_frequencies(1.0, 1.0, 0.5)
    assert len(Om) == 1 and abs(Om[0] - 1.0 + np.sin(Om[0] * 0.5)) < 1e-12
