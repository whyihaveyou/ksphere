"""
Generalized coupling.  The coupling drift of oscillator i is

    f_i = K * Proj_i  M  sum_j J_ij g(sigma_i . sigma_j(t - tau)) sigma_j(t - tau),
    g(c) = sum_m a_m U_{m-1}(c),      Proj_i = 1 - sigma_i sigma_i^T,

with U the Chebyshev polynomials of the second kind.  For n = 2 the harmonic m
gives exactly a_m sin m(theta_j - theta_i), i.e. g is the gradient of the pair
potential -sum_m a_m T_m(c)/m; a = (1,) is the standard model.  M is an n x n
coupling matrix (frustration, de Aguiar 2023); M = phase_lag_matrix(n, alpha)
gives the Sakaguchi phase lag sin(theta_j - theta_i - alpha) for n = 2.
tau >= 0 is a coupling delay (a multiple of the time step).

Every f_i is tangent at sigma_i, so its generator f_i sigma_i^T - sigma_i f_i^T
is horizontal and the projected Heun sub-step stays free of geometric bias.
"""
from dataclasses import dataclass
import numpy as np
import jax.numpy as jnp


@dataclass(frozen=True, eq=False)
class Coupling:
    """Coupling specification.

    harmonics : weights (a_1, a_2, ...) of sin(theta), sin(2 theta), ... (n = 2 language).
    matrix    : n x n coupling matrix M (None = identity).
    delay     : coupling delay tau (0 = instantaneous).
    """
    harmonics: tuple = (1.0,)
    matrix: object = None
    delay: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "harmonics", tuple(float(a) for a in np.atleast_1d(self.harmonics)))
        if self.matrix is not None:
            object.__setattr__(self, "matrix", np.asarray(self.matrix, float))
        if self.delay < 0:
            raise ValueError("delay must be >= 0")

    @property
    def degree(self):
        """Polynomial degree of g (harmonic m contributes degree m - 1)."""
        nz = [m for m, a in enumerate(self.harmonics, start=1) if a != 0.0]
        return max(nz) - 1 if nz else 0

    @property
    def is_standard(self):
        return self.harmonics == (1.0,) and self.matrix is None

    def g(self):
        """Elementwise g(c) = sum_m a_m U_{m-1}(c), or None for the standard linear coupling."""
        if self.harmonics == (1.0,):
            return None
        a = self.harmonics

        def g(c):
            u_prev, u = jnp.zeros_like(c), jnp.ones_like(c)      # U_{-1}, U_0
            acc = a[0] * u
            for m in range(1, len(a)):
                u_prev, u = u, 2 * c * u - u_prev                  # U_m
                acc = acc + a[m] * u
            return acc
        return g

    def key(self):
        m = None if self.matrix is None else (self.matrix.shape, self.matrix.tobytes())
        return (self.harmonics, m, float(self.delay))


STANDARD = Coupling()


def as_coupling(c):
    if c is None:
        return STANDARD
    if isinstance(c, Coupling):
        return c
    if isinstance(c, dict):
        return Coupling(**c)
    raise TypeError("coupling must be None, a Coupling or a dict")


def phase_lag_matrix(n, alpha):
    """Block-diagonal rotation by -alpha in the planes (0,1), (2,3), ...: Sakaguchi lag alpha for n = 2."""
    M = np.eye(n)
    c, s = np.cos(alpha), np.sin(alpha)
    for k in range(0, n - 1, 2):
        M[k:k + 2, k:k + 2] = [[c, s], [-s, c]]
    return M


def make_drift(K, coupling, network):
    """Return drift(s, src=None) -> f with f_i tangent at s_i (src: states seen through the links)."""
    g, M, deg = coupling.g(), coupling.matrix, coupling.degree

    def drift(s, src=None):
        h = network.pair_field(s, g, src, degree=deg) if (g is not None) else network.pair_field(s, None, src)
        if M is not None:
            h = jnp.einsum("de,...ie->...id", jnp.asarray(M, s.dtype), h)
        return K * (h - jnp.sum(s * h, axis=-1, keepdims=True) * s)
    return drift
