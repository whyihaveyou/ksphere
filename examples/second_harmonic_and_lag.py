"""Generalized couplings on the complete graph.

 * n = 3, pure second harmonic: oscillators align or anti-align -> nematic order S > 0 with rho ~ 0.
 * n = 2, Sakaguchi phase lag alpha (coupling matrix M = rotation by -alpha) with Gaussian frequencies:
   the lag weakens synchronization.  (For n = 3 with rotations and lag in one plane the system
   synchronizes at the pole of that plane, where neither acts.)
"""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

key = jax.random.PRNGKey(0)
both = lambda s: jnp.stack([ks.order_parameter(s), ks.nematic_order(s)])

N, D, dt = 2000, 3, 0.02
s0 = ks.random_state(key, N, D)
W = ks.plane_rotations(key, N, D, scale=0.05)
for name, cp in [("n = 3, first harmonic      ", ks.Coupling(harmonics=(1.0,))),
                 ("n = 3, second harmonic only", ks.Coupling(harmonics=(0.0, 1.0)))]:
    _, st = ks.run(W, 1.0, dt, 2500, s0, coupling=cp, observe=both, stats=True, n_burn=2500, every=25)
    r, S = np.asarray(st[1])
    print(f"{name}  rho = {r:.3f}   nematic S = {S:.3f}")

N, D = 4000, 2
W = ks.plane_rotations(key, N, D, scale=0.3)
s0 = ks.random_state(key, N, D)
for alpha in [0.0, 0.4, 0.8, 1.2]:
    _, st = ks.run(W, 1.0, dt, 2500, s0, coupling=ks.Coupling(matrix=ks.phase_lag_matrix(D, alpha)),
                   stats=True, n_burn=2500, every=25)
    print(f"n = 2, phase lag alpha = {alpha:.1f}:  rho = {float(st[1]):.3f}")
