"""
Natural rotations W_i and their distributions.

Two representations are accepted wherever ``Omegas`` appears:
  * a dense array (N, n, n) of antisymmetric matrices;
  * ``PlaneRotations(freqs, basis)``: W_i = Q B_i Q^T with B_i block-diagonal,
    i.e. oscillator i rotates with frequency freqs[i, k] in the plane
    (Q e_{2k}, Q e_{2k+1}).  The basis Q is shared by all oscillators, so the
    exact rotation needs O(N n) memory instead of O(N n^2) (and O(N n) work
    when Q is the identity).  For n = 2 this is the usual frequency omega_i.
"""
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from jax import random


@dataclass(frozen=True, eq=False)
class PlaneRotations:
    freqs: object            # (N, n // 2)
    D: int                   # dimension n
    basis: object = None     # shared orthogonal (n, n) matrix Q or None (identity)

    @property
    def shape(self):
        return (self.freqs.shape[0], self.D, self.D)

    @property
    def dtype(self):
        return jnp.asarray(self.freqs).dtype

    def dense(self):
        """Dense (N, n, n) antisymmetric matrices."""
        f = jnp.asarray(self.freqs)
        N, P = f.shape
        W = jnp.zeros((N, self.D, self.D), f.dtype)
        k = jnp.arange(P)
        W = W.at[:, 2 * k + 1, 2 * k].set(f).at[:, 2 * k, 2 * k + 1].set(-f)
        if self.basis is not None:
            Q = jnp.asarray(self.basis, f.dtype)
            W = jnp.einsum("ab,nbc,dc->nad", Q, W, Q)
            W = 0.5 * (W - jnp.swapaxes(W, 1, 2))
        return W

    def rotator(self, h):
        """Return rot(s) = exp(W_i h) s_i using O(N n) memory."""
        f = jnp.asarray(self.freqs)
        c, s_ = jnp.cos(f * h), jnp.sin(f * h)
        Q = None if self.basis is None else jnp.asarray(self.basis, f.dtype)
        P = f.shape[1]

        def rot(s):
            x = s if Q is None else s @ Q                       # coordinates in the basis
            x0, x1 = x[..., 0:2 * P:2], x[..., 1:2 * P:2]
            y0, y1 = c * x0 - s_ * x1, s_ * x0 + c * x1
            y = jnp.stack([y0, y1], axis=-1).reshape(x.shape[:-1] + (2 * P,))
            y = jnp.concatenate([y, x[..., 2 * P:]], axis=-1)
            return y if Q is None else y @ Q.T
        return rot


def _draw(key, shape, dist, scale, mean, dtype):
    if dist == "gaussian":
        x = random.normal(key, shape, dtype)
    elif dist == "lorentzian":
        x = jnp.tan(jnp.pi * (random.uniform(key, shape, dtype) - 0.5))
    elif dist == "uniform":
        x = 2 * random.uniform(key, shape, dtype) - 1
    elif dist == "identical":
        x = jnp.zeros(shape, dtype)
    else:
        raise ValueError("dist must be 'gaussian', 'lorentzian', 'uniform' or 'identical'")
    return mean + scale * x


def haar_orthogonal(key, n, dtype=None):
    """Haar-random orthogonal n x n matrix."""
    dtype = dtype or jnp.zeros(()).dtype
    Q, R = jnp.linalg.qr(random.normal(key, (n, n), dtype))
    return Q * jnp.sign(jnp.diag(R))


def random_rotations(key, N, D, scale=1.0, mean=None, dist="gaussian", dtype=None):
    """Dense quenched rotations W_i, shape (N, D, D): every upper-triangular entry drawn from ``dist``.

    dist: "gaussian" (std ``scale``), "lorentzian" (half-width ``scale``), "uniform" (on [-scale, scale])
    or "identical"; ``mean`` (a (D, D) antisymmetric matrix) is added to every oscillator.
    """
    dtype = dtype or jnp.zeros(()).dtype
    A = _draw(key, (N, D, D), dist, scale, 0.0, dtype)
    W = jnp.triu(A, 1)
    W = W - jnp.swapaxes(W, -1, -2)
    if mean is not None:
        W = W + jnp.asarray(mean, dtype)
    return W


def plane_rotations(key, N, D, scale=1.0, mean=0.0, dist="gaussian", basis=None, dtype=None):
    """Natural rotations with frequencies freqs[i, k] ~ dist in the n//2 invariant planes of a shared basis.

    basis: None (coordinate planes), "random" (one Haar-random Q shared by all oscillators) or an (n, n)
    orthogonal matrix.  ``mean`` may be a scalar or an array of n//2 mean frequencies.  For D = 2 the
    frequencies are the natural frequencies omega_i of the Kuramoto model.
    """
    dtype = dtype or jnp.zeros(()).dtype
    k1, k2 = random.split(key)
    freqs = _draw(k1, (N, D // 2), dist, scale, jnp.asarray(mean, dtype), dtype)
    if isinstance(basis, str):
        if basis != "random":
            raise ValueError("basis must be None, 'random' or a matrix")
        basis = haar_orthogonal(k2, D, dtype)
    return PlaneRotations(freqs, D, basis)


def as_dense(Omegas):
    return Omegas.dense() if isinstance(Omegas, PlaneRotations) else jnp.asarray(Omegas)
