#!/usr/bin/env python3
"""
N = 1, D = 3, K = 0, T = 0:  d sigma/dt = Omega sigma with constant Omega.
Exact solution: sigma rotates about w (Omega = [w]_x) on a fixed small circle,
latitude z = sigma.w_hat conserved, phase advances by |w| t.

Compare after time t_end:
  euler_proj : (sigma + dt Omega sigma) / |.|            (conventional, Lee Eq. 10)
  rk4_proj   : RK4 step, then normalize
  cayley     : Cayley(Omega dt) sigma
  expm       : expm(Omega dt) sigma
Report latitude error |z - z0| and phase error (angle around w).
"""
import numpy as np
from scipy.linalg import expm

w = np.array([0.0, 0.0, 2.2])
W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
s0 = np.array([np.sqrt(1 - 0.6**2), 0.0, 0.6])


def phase(s):
    return np.arctan2(s[1], s[0])


def run(name, dt, t_end):
    n = int(round(t_end / dt))
    s = s0.copy()
    if name == "cayley":
        I = np.eye(3); Q = np.linalg.solve(I - W * dt / 2, I + W * dt / 2)
    elif name == "expm":
        Q = expm(W * dt)
    for _ in range(n):
        if name == "euler_proj":
            s = s + dt * W @ s
        elif name == "rk4_proj":
            k1 = W @ s; k2 = W @ (s + dt / 2 * k1); k3 = W @ (s + dt / 2 * k2); k4 = W @ (s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            s = Q @ s
        s = s / np.linalg.norm(s)
    dz = abs(s[2] - s0[2])
    dphi = np.angle(np.exp(1j * (phase(s) - (phase(s0) + w[2] * n * dt))))
    return dz, abs(dphi)


print(f"{'scheme':<11} {'dt':>5} {'t_end':>6} {'|dz| (latitude)':>16} {'|dphase|':>10}")
for dt in (0.1, 0.01):
    for t_end in (10.0, 1000.0):
        for name in ("euler_proj", "rk4_proj", "cayley", "expm"):
            dz, dp = run(name, dt, t_end)
            print(f"{name:<11} {dt:>5} {t_end:>6.0f} {dz:>16.3e} {dp:>10.3e}")
        print("-" * 52)
