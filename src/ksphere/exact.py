"""Exact reference results for the deterministic model."""
import numpy as np
from scipy.optimize import brentq


def lorentzian_rho(K, gamma):
    """Kuramoto (n = 2) with Lorentzian frequencies of half-width gamma, N -> inf: rho = sqrt(1 - 2 gamma/K)."""
    K = np.asarray(K, float)
    return np.sqrt(np.clip(1 - 2 * gamma / K, 0.0, None))


def lorentzian_critical_coupling(gamma):
    """K_c = 2 gamma."""
    return 2.0 * gamma


def delay_frequencies(omega, K, tau, stable_only=True):
    """Collective frequencies Omega of in-phase locking of identical oscillators (n = 2) with delay tau:
    Omega = omega - K sin(Omega tau); stable when K cos(Omega tau) > 0 (Yeung & Strogatz 1999)."""
    f = lambda x: x - omega + K * np.sin(x * tau)
    lo, hi = omega - abs(K) - 1e-9, omega + abs(K) + 1e-9
    grid = np.linspace(lo, hi, 20001)
    v = f(grid)
    roots = [brentq(f, a, b) for a, b, fa, fb in zip(grid[:-1], grid[1:], v[:-1], v[1:]) if fa * fb < 0]
    return np.array([x for x in roots if K * np.cos(x * tau) > 0] if stable_only else roots)


def free_rotation(W, s0, t):
    """sigma(t) = exp(W t) sigma(0) for a single oscillator (no coupling)."""
    from scipy.linalg import expm
    return expm(np.asarray(W) * t) @ np.asarray(s0)


def projected_euler_latitude(z0, omega, dt, t):
    """Latitude of a free rotor about z under Euler + projection (Lee et al. 2023):
    z_{k+1} = z_k / sqrt(1 + omega^2 (1 - z_k^2) dt^2)."""
    z = float(z0)
    for _ in range(int(round(t / dt))):
        z = z / np.sqrt(1 + omega ** 2 * (1 - z * z) * dt ** 2)
    return z
