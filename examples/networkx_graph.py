"""Any NetworkX graph as coupling network: small-world (Watts-Strogatz) rings, n = 3, with natural rotations.

Rewiring creates shortcuts; with enough of them the oscillators order globally within t = 100."""
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import networkx as nx
import ksphere as ks

N, D, K, dt = 2000, 3, 1.0, 0.02
s0 = ks.random_state(jax.random.PRNGKey(0), N, D)
W = ks.plane_rotations(jax.random.PRNGKey(3), N, D, scale=0.05)
for p in [0.0, 0.01, 0.1, 1.0]:
    G = nx.watts_strogatz_graph(N, 6, p, seed=1)
    # the graph is passed directly; normalize="degree" makes h_i the mean of the neighbours of i
    _, rho = ks.run(W, K, dt, n_steps=5000, s0=s0, network=G, normalize="degree", every=100)
    print(f"rewiring p = {p:<5}  rho(t = 100) = {float(rho[-1]):.3f}")
