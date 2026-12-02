import numpy as np
import jax.numpy as jnp
from jax import random
from jax.scipy.linalg import expm
import pytest

import ksphere as ks


@pytest.mark.parametrize("scheme", ks.SCHEMES)
def test_norm_preserved(scheme):
    key = random.PRNGKey(1)
    W = ks.random_rotations(key, 16, 4, scale=0.5)
    s0 = ks.random_state(key, 16, 4, batch=3)
    s, _ = ks.run(W, 1.5, 0.05, 40, s0, scheme=scheme)
    assert np.max(np.abs(np.linalg.norm(s, axis=-1) - 1)) < 1e-12


def test_free_rotation_exact():
    """K = 0: the Strang scheme is the exact rotation exp(W t) for any step."""
    key = random.PRNGKey(0)
    W = ks.random_rotations(key, 5, 6, scale=2.0)
    s0 = ks.random_state(random.PRNGKey(3), 5, 6)
    s, _ = ks.run(W, 0.0, 0.5, 20, s0)
    ref = jnp.einsum("nij,nj->ni", expm(W * 10.0), s0)
    assert np.max(np.abs(s - ref)) < 1e-11


def test_latitude_projection_drift():
    """Lee et al.: projected Euler drifts to the equator, the Strang scheme does not."""
    W = jnp.zeros((1, 3, 3)).at[0, 0, 1].set(-2.2).at[0, 1, 0].set(2.2)
    s0 = jnp.array([[0.8, 0.0, 0.6]])
    z = {sc: float(ks.run(W, 0.0, 0.01, 10000, s0, scheme=sc)[0][0, 2]) for sc in ["strang", "cayley", "proj_euler"]}
    assert abs(z["strang"] - 0.6) < 1e-12 and abs(z["cayley"] - 0.6) < 1e-12
    assert abs(z["proj_euler"] - ks.exact.projected_euler_latitude(0.6, 2.2, 0.01, 100.0)) < 1e-10
    assert z["proj_euler"] < 0.5


@pytest.mark.parametrize("scheme,order", [("strang", 2), ("cayley", 2), ("proj_rk4", 4), ("lie_euler", 1), ("proj_euler", 1)])
def test_convergence_orders(scheme, order):
    key = random.PRNGKey(4)
    W = ks.random_rotations(key, 12, 4, scale=1.0)
    s0 = ks.random_state(random.PRNGKey(5), 12, 4)
    ref = ks.run(W, 2.0, 0.001, 1000, s0, scheme="proj_rk4")[0]
    hs = [0.1, 0.05, 0.025] if order < 4 else [0.2, 0.1, 0.05]
    e = [float(jnp.max(jnp.abs(ks.run(W, 2.0, h, int(round(1 / h)), s0, scheme=scheme)[0] - ref))) for h in hs]
    p = np.log2(e[1] / e[2])
    assert abs(p - order) < 0.35, (scheme, e, p)
