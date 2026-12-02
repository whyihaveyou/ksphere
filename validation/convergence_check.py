#!/usr/bin/env python3
"""Observed convergence orders of every scheme (final-state error at t = 2 against a fine RK4 reference),
on the complete graph and on an Erdos-Renyi graph, with standard and generalized coupling."""
import argparse
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
import ksphere as ks

p = argparse.ArgumentParser()
p.add_argument("--N", type=int, default=64)
p.add_argument("--D", type=int, nargs="+", default=[3, 10, 30])
p.add_argument("--K", type=float, default=2.0)
p.add_argument("--h-list", type=float, nargs="+", default=[0.1, 0.05, 0.025, 0.0125])
a = p.parse_args()

src, dst, w = ks.erdos_renyi_edges(a.N, 6.0, seed=1)
nets = {"complete": None, "ER <k>=6": (src, dst, w / ks.degrees(src, dst, w, a.N)[dst])}
for D in a.D:
    W = ks.random_rotations(jax.random.PRNGKey(D), a.N, D, scale=1.0)
    s0 = ks.random_state(jax.random.PRNGKey(D + 1), a.N, D)
    for cname, cp in [("standard", None), ("harmonics (1, .5) + lag .5", ks.Coupling(harmonics=(1.0, 0.5), matrix=ks.phase_lag_matrix(D, 0.5)))]:
        for nname, net in nets.items():
            ref = ks.run(W, a.K, 1e-3, 2000, s0, scheme="proj_rk4", network=net, coupling=cp)[0]
            print(f"n = {D:2d}  {nname:9s}  {cname}")
            for sc in ks.SCHEMES:
                e = [float(jnp.max(jnp.abs(ks.run(W, a.K, h, int(round(2 / h)), s0, scheme=sc, network=net, coupling=cp)[0] - ref)))
                     for h in a.h_list]
                orders = " ".join(f"{np.log2(e[i] / e[i + 1]):5.2f}" for i in range(len(e) - 1))
                print(f"    {sc:10s} errors {' '.join(f'{x:.1e}' for x in e)}   orders {orders}", flush=True)
