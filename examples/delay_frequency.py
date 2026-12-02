"""Delayed coupling, identical oscillators (n = 2).  The in-phase state rotates with a collective
frequency Omega solving Omega = omega - K sin(Omega tau), stable when K cos(Omega tau) > 0
(Yeung & Strogatz, PRL 82, 648 (1999))."""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

N, omega, K, dt = 200, 1.0, 1.0, 0.01
W = ks.plane_rotations(jax.random.PRNGKey(0), N, 2, mean=omega, dist="identical")
s0 = ks.normalize(ks.random_state(jax.random.PRNGKey(1), N, 2) + jnp.array([1.5, 0.0]))
for tau in [0.5, 1.0, 2.0]:
    st, rho_vec = ks.run(W, K, dt, 4000, s0, coupling=ks.Coupling(delay=tau),
                         observe=ks.order_vector, every=10)
    phase = np.unwrap(np.arctan2(np.asarray(rho_vec)[:, 1], np.asarray(rho_vec)[:, 0]))
    Om = (phase[-1] - phase[200]) / (dt * 10 * (len(phase) - 1 - 200))
    stable = ks.exact.delay_frequencies(omega, K, tau)
    print(f"tau = {tau}:  measured Omega = {Om:.4f}, stable roots {np.round(stable, 4)}, "
          f"rho = {float(jnp.linalg.norm(rho_vec[-1])):.4f}")
