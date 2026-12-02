"""Order parameter rho(t) on the complete graph, n = 10, with Gaussian natural rotations."""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import ksphere as ks

N, D, dt = 1000, 10, 0.01
key1, key2 = jax.random.split(jax.random.PRNGKey(0))
W = ks.random_rotations(key1, N, D, scale=0.2)          # quenched natural rotations W_i
s0 = ks.random_state(key2, N, D)                        # uniform initial state
for K in [0.2, 2.0]:
    s, rho = ks.run(W, K, dt, n_steps=3000, s0=s0, every=30)
    print(f"K = {K}:  rho(t) at t = 3, 15, 30 ->", np.round(np.asarray(rho)[[9, 49, 99]], 3))

try:
    import matplotlib.pyplot as plt
    t = dt * 30 * np.arange(1, 101)
    plt.plot(t, rho); plt.xlabel("t"); plt.ylabel("rho"); plt.savefig("quickstart.png", dpi=150)
    print("saved quickstart.png")
except ImportError:
    pass
