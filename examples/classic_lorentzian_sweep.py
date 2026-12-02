"""Classic Kuramoto (n = 2) with Lorentzian frequencies of half-width gamma, swept over K in one
compiled, vmapped call.  Kuramoto's exact result: rho = sqrt(1 - 2 gamma / K) for K > K_c = 2 gamma."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

N, gamma, dt = 20000, 0.5, 0.05
key = jax.random.PRNGKey(0)
# deterministic quantiles instead of random draws reduce finite-N scatter of the frequency sample
u = (np.arange(N) + 0.5) / N
W = ks.PlaneRotations(jnp.asarray(gamma * np.tan(np.pi * (u - 0.5)))[:, None], 2)
s0 = ks.random_state(key, N, 2)
Ks = jnp.linspace(0.5, 4.0, 15)
t0 = time.time()
_, st = ks.sweep(W, Ks, dt, 2000, s0, stats=True, n_burn=2000, every=10)
print(f"15 couplings, 4000 steps each, one compilation: {time.time() - t0:.1f} s")
for K, r in zip(np.asarray(Ks), np.asarray(st[1])):
    exact = ks.exact.lorentzian_rho(K, gamma)
    print(f"K = {K:4.2f}   rho = {r:.3f}   exact {exact:.3f}")
