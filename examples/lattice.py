"""Coarsening on a periodic 64 x 64 lattice of n = 3 oscillators (sparse edge list, runs on GPU unchanged)."""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

L, D, K, dt = 64, 3, 1.0, 0.05
N = L * L
src, dst, w = ks.lattice_edges(L, 2)
net = ks.sparse(src, dst, w, N)
s0 = ks.random_state(jax.random.PRNGKey(0), N, D)
bond = lambda s: jnp.mean(jnp.sum(s[src] * s[dst], axis=-1))          # <sigma_i . sigma_j> over bonds
s, b = ks.run(jnp.zeros((N, D, D)), K, dt, n_steps=2000, s0=s0, network=net,
              every=200, observe=bond)
print("mean bond correlation vs time:", np.round(np.asarray(b), 3))
print("max | |sigma| - 1 | =", float(jnp.max(jnp.abs(jnp.linalg.norm(s, axis=-1) - 1))))
