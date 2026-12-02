"""Practical performance features: compile once, sweep in one call, O(N n) natural rotations."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import ksphere as ks

N, D, dt = 2000, 40, 0.01
key = jax.random.PRNGKey(0)
s0 = ks.random_state(key, N, D)
Wp = ks.plane_rotations(key, N, D, scale=0.3, basis="random")      # shared random basis, O(N n) storage
Wd = Wp.dense()
print(f"natural rotations: dense {Wd.nbytes / 1e6:.0f} MB  vs  PlaneRotations {(Wp.freqs.nbytes + Wp.basis.nbytes) / 1e6:.2f} MB")

for label, W in [("dense", Wd), ("planes", Wp)]:
    for K in [0.5, 1.0]:
        t0 = time.time()
        s, rho = ks.run(W, K, dt, 500, s0, every=50)
        rho.block_until_ready()
        print(f"{label:6s} K = {K}: {time.time() - t0:5.2f} s  (first call compiles, second reuses)  rho = {float(rho[-1]):.3f}")

Ks = jnp.linspace(0.1, 1.5, 8)
t0 = time.time()
_, r = ks.sweep(Wp, Ks, dt, 500, s0, every=50)
r.block_until_ready()
print(f"sweep over {len(Ks)} couplings in one call: {time.time() - t0:.2f} s; rho(K) =", jnp.round(r[:, -1], 3))
