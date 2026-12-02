"""Why the integrator matters (Lee, Hong, Yeo 2023): N = 100 oscillators on S^2 rotating about z with mean
frequency 8 and spread 0.1, K = 0.5.  The order parameter should turn to the pole; Euler + projection keeps it
in the equatorial plane.  Also: latitude of a single free rotor after t = 100."""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

N, dt = 100, 0.01
W = ks.plane_rotations(jax.random.PRNGKey(0), N, 3, scale=0.1, mean=8.0)
s0 = ks.random_state(jax.random.PRNGKey(1), N, 3)
rho_z = lambda s: ks.order_vector(s)[..., 2]
print("rho_z(t = 80) with K = 0.5:")
for sc in ks.SCHEMES:
    _, rz = ks.run(W, 0.5, dt, 8000, s0, scheme=sc, observe=rho_z, every=8000)
    print(f"  {sc:10s} {float(rz[-1]):+.3f}")

Wr = ks.PlaneRotations(jnp.array([[2.2]]), 3)
s1 = jnp.array([[0.8, 0.0, 0.6]])
print("single rotor, omega = 2.2, z0 = 0.6, dt = 0.01: |z(t = 100) - z0|")
for sc in ks.SCHEMES:
    s, _ = ks.run(Wr, 0.0, dt, 10000, s1, scheme=sc, every=10000)
    print(f"  {sc:10s} {abs(float(s[0, 2]) - 0.6):.1e}")
