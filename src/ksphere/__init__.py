"""ksphere: structure-preserving integrators for Kuramoto oscillators on S^{n-1}.

Quick start::

    import jax; jax.config.update("jax_enable_x64", True)
    import ksphere as ks
    key = jax.random.PRNGKey(0)
    W = ks.random_rotations(key, N=1000, D=10, scale=0.1)
    s0 = ks.random_state(key, N=1000, D=10)
    s, rho = ks.run(W, K=2.0, dt=0.01, n_steps=2000, s0=s0, every=10)
"""
from .integrators import (SCHEMES, make_step, simulate, simulate_stats, normalize, DelayState, delay_state,
                          history_of, current)
from .networks import (Network, complete, dense, sparse, ring_edges, lattice_edges, erdos_renyi_edges,
                       edges_from_adjacency, degrees, edges_from_networkx, from_networkx, as_network)
from .coupling import Coupling, phase_lag_matrix
from .rotations import PlaneRotations, random_rotations, plane_rotations, haar_orthogonal
from .api import (random_state, order_vector, order_parameter, nematic_order, binder_cumulant, susceptibility, run,
                  sweep, save_checkpoint, load_checkpoint)
from . import exact

__version__ = "0.3.0"

__all__ = [n for n in dir() if not n.startswith("_")]
