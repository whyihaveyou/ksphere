**English** | [中文](README.zh-CN.md)

# ksphere: structure-preserving integrators for Kuramoto oscillators on high-dimensional spheres

`ksphere` simulates the generalized (high-dimensional) Kuramoto model of $N$ unit vectors $\boldsymbol\sigma_i\in S^{n-1}$:

- any dimension $n$ (for $n=2$ it is the ordinary Kuramoto model);
- arbitrary coupling networks; NetworkX graphs, edge lists, and sparse or dense matrices are accepted;
- higher harmonics, coupling matrices (frustration, phase lag), and coupling delays;
- Gaussian, Lorentzian, uniform, or identical natural frequencies.

The default scheme applies the natural rotations **exactly** and advances the coupling by a projected Heun step, combined in a symmetric Strang splitting. It keeps every oscillator on the sphere, has no secular drift of the trajectories, and is second order. It is written in JAX and runs unchanged on CPUs and GPUs.

```python
import jax; jax.config.update("jax_enable_x64", True)
import ksphere as ks

key = jax.random.PRNGKey(0)
W  = ks.random_rotations(key, N=1000, D=10, scale=0.2)   # quenched natural rotations W_i
s0 = ks.random_state(key, N=1000, D=10)                  # uniform initial state on the sphere
s, rho = ks.run(W, K=2.0, dt=0.01, n_steps=3000, s0=s0, every=30)
```

---

## Contents

1. [Model](#1-model)
2. [Why a dedicated integrator](#2-why-a-dedicated-integrator)
3. [Algorithm and available schemes](#3-algorithm-and-available-schemes)
4. [Installation](#4-installation)
5. [Usage](#5-usage)
6. [Validation](#6-validation)
7. [Tests](#7-tests)
8. [Performance and practical advice](#8-performance-and-practical-advice)
9. [Limitations and roadmap](#9-limitations-and-roadmap)
10. [Repository layout](#10-repository-layout)
11. [References](#11-references)

---

## 1. Model

$$
\frac{d\boldsymbol\sigma_i}{dt}=W_i\boldsymbol\sigma_i+K\,P_i\,M\sum_j J_{ij}\,g\big(\boldsymbol\sigma_i\cdot\boldsymbol\sigma_j(t-\tau)\big)\,\boldsymbol\sigma_j(t-\tau),
\qquad P_i=\mathbb 1-\boldsymbol\sigma_i\boldsymbol\sigma_i^\top .
$$

| Symbol | Meaning | Default |
|---|---|---|
| $\boldsymbol\sigma_i\in S^{n-1}$ | oscillator $i$, $\lvert\boldsymbol\sigma_i\rvert=1$; in the code the dimension is called `D` ($=n$) | — |
| $W_i=-W_i^\top$ | quenched natural rotation (contains $n(n-1)/2$ natural frequencies) | — |
| $K$ | coupling strength | — |
| $J_{ij}$ | network weights | complete graph $J_{ij}=1/N$ |
| $g(c)=\sum_m a_mU_{m-1}(c)$ | pair function; harmonic $m$ gives $\sin m(\theta_j-\theta_i)$ for $n=2$ ($U$: Chebyshev polynomials of the second kind) | $g=1$ |
| $M$ | $n\times n$ coupling matrix (frustration, phase lag) | $\mathbb 1$ |
| $\tau$ | coupling delay | $0$ |
| $\boldsymbol\rho=\frac1N\sum_j\boldsymbol\sigma_j$, $\rho=\lvert\boldsymbol\rho\rvert$ | order parameter | — |

With the defaults this is the standard model $\dot{\boldsymbol\sigma}_i=W_i\boldsymbol\sigma_i+K[\mathbf h_i-(\boldsymbol\sigma_i\cdot\mathbf h_i)\boldsymbol\sigma_i]$, $\mathbf h_i=\sum_jJ_{ij}\boldsymbol\sigma_j$ (Olfati-Saber 2006; Lohe 2009; Chandra, Girvan, Ott 2019).

---

## 2. Why a dedicated integrator

The usual integrator is an explicit step followed by a renormalization onto the sphere. Lee, Hong, and Yeo (2023) showed that this drives even a single oscillator with a constant natural rotation from its circle of latitude to the equator, and that it changes long-time collective states. They ($n=3$) and de Aguiar (2024, closed forms up to $n=4$) update the oscillators by rotations instead; both freeze the generator during a step, which makes the schemes first order.

`ksphere` treats the two terms of the equation separately:

- the natural rotations $W_i$ are constant, so $e^{W_i\Delta t}$ is the exact flow for any step; it is computed once;
- the coupling term is tangent to the sphere and is advanced by a projected Heun step;
- the two are combined in a symmetric Strang splitting, which is second order.

As a result the latitude of a free rotor is conserved to machine precision for every step size, the scheme is second order in all tested dimensions and networks, and it applies to any dimension at a cost of $\mathcal O(Nn^2)$ per step.

---

## 3. Algorithm and available schemes

One step of the default scheme `strang`:

$$
\Phi_{\Delta t}=\mathcal C_{\Delta t/2}\circ\mathcal R_{\Delta t}\circ\mathcal C_{\Delta t/2},
$$

1. **$\mathcal C_{\Delta t/2}$, coupling half step**: projected Heun. With the coupling drift $\mathbf f$ of Sec. 1, compute $\tilde{\boldsymbol\sigma}=\mathcal P[\boldsymbol\sigma+\tfrac{\Delta t}{2}\mathbf f(\boldsymbol\sigma)]$, then $\boldsymbol\sigma\leftarrow\mathcal P[\boldsymbol\sigma+\tfrac{\Delta t}{4}(\mathbf f(\boldsymbol\sigma)+\mathbf f(\tilde{\boldsymbol\sigma}))]$, where $\mathcal P$ normalizes every oscillator.
2. **$\mathcal R_{\Delta t}$, exact rotation**: $\boldsymbol\sigma_i\leftarrow e^{W_i\Delta t}\boldsymbol\sigma_i$ (precomputed).
3. **$\mathcal C_{\Delta t/2}$**: as in step 1.

| Scheme (`scheme=`) | Description | Latitude of a free rotor | Order | Cost/step |
|---|---|---|---|---|
| `strang` | this library (default) | exact | 2 | $Nn^2$ |
| `cayley` | Cayley transform of $W_i\Delta t/2$ around a Heun step | exact, with phase error | 2 | $Nn^2$ (+ $Nn^3$ once) |
| `lie_euler` | frozen-generator exponential (Lee 2023 / de Aguiar 2024) | exact | 1 | $Nn^3$ |
| `proj_euler` | Euler + projection | drifts to the equator | 1 | $Nn^2$ |
| `proj_rk4` | RK4 + projection | drifts $\propto\Delta t^4$ | 4 | $4Nn^2$ |

All schemes other than `strang` are provided for comparison.

---

## 4. Installation

```bash
git clone https://github.com/whyihaveyou/ksphere.git
cd ksphere
pip install -e .                 # CPU
pip install -e ".[cuda12]"       # NVIDIA GPU (CUDA 12)
pip install -e ".[networkx]"     # NetworkX graph support (optional)
pip install -e ".[test,examples]"
```

- **Dependencies**: `jax>=0.4.20`, `numpy`, `scipy`; `networkx` is optional. Development and testing used JAX 0.4.29 (CPU).
- **Precision**: enable double precision before importing `ksphere`, `jax.config.update("jax_enable_x64", True)`. FP32 works too, but **do not use BF16**: its resolution $2^{-7}$ exceeds the increment per step for typical parameters.

---

## 5. Usage

### 5.1 One call

```python
s, obs = ks.run(W, K, dt, n_steps, s0,
                scheme="strang",         # see the table above
                network=None,            # complete graph by default
                every=10,                # record every 10 steps
                observe=ks.order_parameter)
```

- `s0` may have shape `(N, D)` or `(M, N, D)`. A leading axis holds $M$ independent initial conditions that share `W` and the network and run as one batch on the GPU.
- `observe` can be any JAX function `state -> array`.
- The whole time loop runs inside `lax.scan` and is compiled with `jit`.

### 5.2 Networks

`network=` accepts any of the following:

| Input | Example | Notes |
|---|---|---|
| `None` | — | complete graph (default) |
| NetworkX graph | `nx.watts_strogatz_graph(N, 6, 0.1)` | oscillator $i$ is `list(G.nodes)[i]`; undirected edges couple both ways, a directed edge `u -> v` means that $\boldsymbol\sigma_u$ enters $\mathbf h_v$; the edge attribute `weight` is used as $J_{ij}$ (default 1) |
| edge list `(src, dst, w)` | `ks.ring_edges(N)` | `w[e]` is $J_{\rm dst,src}$ |
| sparse or dense matrix | `scipy.sparse.csr_matrix(J)`, `np.ndarray` | $\mathbf h_i=\sum_jJ_{ij}\boldsymbol\sigma_j$ |
| network object | `ks.sparse(...)`, `ks.dense(J)`, `ks.complete()` | the low-level form that all other inputs are converted to |

All inputs except network objects can be combined with `normalize=`: `"degree"` uses $J_{ij}/k_i$, so that every oscillator feels the mean of its neighbours, and `"mean"` uses $J_{ij}/\langle k\rangle$. NetworkX graphs and matrices are converted internally to a sparse edge list, at a cost of $\mathcal O(\lvert E\rvert n)$.

```python
import networkx as nx
G = nx.barabasi_albert_graph(5000, 3, seed=0)
s, rho = ks.run(W, K, dt, n_steps, s0, network=G, normalize="degree")

net, nodes = ks.from_networkx(G, weight="weight", normalize="degree")    # nodes[i] is oscillator i
src, dst, w = ks.ring_edges(N)                 # ring; k= sets the number of neighbours
src, dst, w = ks.lattice_edges(L, d)           # periodic hypercubic lattice L^d
src, dst, w = ks.erdos_renyi_edges(N, 6.0)     # Erdos-Renyi graph with mean degree 6
src, dst, w = ks.edges_from_adjacency(J)       # any numpy / scipy.sparse weight matrix
```

### 5.3 Generalized coupling: higher harmonics, coupling matrix (frustration, phase lag), delay

```python
cp = ks.Coupling(harmonics=(1.0, 0.5),                  # a_1 sin(theta) + a_2 sin(2 theta) for n = 2
                 matrix=ks.phase_lag_matrix(n, alpha),  # coupling matrix M (frustration / phase lag)
                 delay=0.5)                             # coupling delay tau (a multiple of dt)
s, obs = ks.run(W, K, dt, n_steps, s0, coupling=cp, network=G)
```

| Option | Meaning |
|---|---|
| `harmonics=(a_1, a_2, ...)` | for $n=2$ exactly $\sum_m a_m\sin m(\theta_j-\theta_i)$; for any $n$ the gradient of the pair potential $-\sum_m a_mT_m(c)/m$ |
| `matrix=M` | any $n\times n$ coupling matrix (frustration in the sense of de Aguiar 2023) |
| `ks.phase_lag_matrix(n, alpha)` | rotation by $-\alpha$ in the planes $(0,1),(2,3),\dots$: the Sakaguchi lag $\sin(\theta_j-\theta_i-\alpha)$ for $n=2$ |
| `delay=tau` | delayed coupling $\boldsymbol\sigma_j(t-\tau)$ with constant or user-given history |

- Every generalized coupling term is tangent to the sphere, so the scheme and its second order are unchanged.
- **Cost**: harmonics $m\le2$ on the complete graph cost $\mathcal O(Nn^2)$; $m\ge3$ on the complete graph and any $m$ on dense networks cost $\mathcal O(N^2n)$; sparse networks and NetworkX graphs cost $\mathcal O(\lvert E\rvert n)$ for any $m$.
- **Delay**: a ring buffer keeps the last $\tau/\Delta t$ states; the half-step state $\boldsymbol\sigma(t-\tau+\Delta t/2)$ is the normalized mean of its neighbours, an $\mathcal O(\Delta t^2)$ interpolation that keeps second order. With a delay, `run` returns a `DelayState`; pass it back as `s0` to continue, or use `ks.history_of(state)` and `history=` for checkpoints. Delay is implemented for `scheme="strang"`.

### 5.4 Natural rotations and frequency distributions

```python
W = ks.random_rotations(key, N, n, scale=0.2, dist="lorentzian")   # dense (N, n, n): every entry ~ dist
W = ks.plane_rotations(key, N, n, scale=0.5, mean=1.0,              # frequencies in the n//2 invariant planes
                       dist="gaussian", basis=None)                 # basis: None, "random" or an orthogonal matrix
```

- `dist`: `"gaussian"` (standard deviation `scale`), `"lorentzian"` (half-width `scale`), `"uniform"` (on $[\text{mean}-\text{scale},\text{mean}+\text{scale}]$), `"identical"`. For $n=2$, `plane_rotations` gives exactly the natural frequencies $\omega_i$ of the Kuramoto model.
- `plane_rotations` returns a `PlaneRotations` object, $W_i=QB_iQ^\top$ with block-diagonal $B_i$ and one basis $Q$ shared by all oscillators. The exact rotation then needs $\mathcal O(Nn)$ memory instead of $\mathcal O(Nn^2)$ (26 MB → 0.33 MB at $N=2000$, $n=40$), and $\mathcal O(Nn)$ work when $Q$ is the identity. Use `.dense()` to obtain the matrices.

### 5.5 Parameter sweeps, time averages, checkpoints

```python
# compiled once per configuration: new K, s0 or values of W reuse the compiled code
s, rho = ks.run(W, K, dt, n_steps, s0)

# many couplings in one compiled, vmapped call
s, rho = ks.sweep(W, jnp.linspace(1, 4, 16), dt, n_steps, s0, every=10)

# time averages <rho^p> accumulated on the device, no time series stored
s, m = ks.run(W, K, dt, n_meas, s0, stats=True, n_burn=10_000, every=10)

# long runs in chunks
ks.save_checkpoint("run.npz", s, t=t, K=K)
s, history, meta = ks.load_checkpoint("run.npz")
```

Observables: `order_parameter`, `order_vector`, `nematic_order` (for even harmonics, where $\rho$ can vanish in an ordered state), or any JAX function of the state; `stats=True` works for vector observables too. `binder_cumulant` and `susceptibility` combine the moments.

### 5.6 Low-level interface

```python
step = ks.make_step("strang", W, K, dt, field=net, coupling=cp)    # step(state) -> state
s, obs = ks.simulate(step, s0, n_steps, observe, every)
```

### 5.7 Exact references (`ks.exact`)

- `lorentzian_rho(K, gamma)`: $\rho=\sqrt{1-2\gamma/K}$ of the $n=2$ model with Lorentzian frequencies (Kuramoto);
- `delay_frequencies(omega, K, tau)`: stable collective frequencies $\Omega=\omega-K\sin\Omega\tau$ of identical delayed oscillators (Yeung & Strogatz);
- `projected_euler_latitude(z0, omega, dt, t)`: latitude of a free rotor under Euler + projection (Lee *et al.*);
- `free_rotation(W, s0, t)`: $e^{Wt}\boldsymbol\sigma_0$.

### 5.8 Examples (`examples/`)

| Script | Content |
|---|---|
| `quickstart.py` | $\rho(t)$ on the complete graph, $n=10$ |
| `compare_schemes.py` | the setting of Lee *et al.*: $\rho_z$ of $N=100$ rotating oscillators and the latitude of one free rotor for every scheme |
| `classic_lorentzian_sweep.py` | $n=2$, Lorentzian frequencies, 15 couplings in one `sweep`: $\rho(K)$ against $\sqrt{1-2\gamma/K}$ |
| `second_harmonic_and_lag.py` | second harmonic (nematic order, $\rho\approx0$) and Sakaguchi phase lag ($\rho$ falls with $\alpha$) |
| `delay_frequency.py` | delayed coupling: collective frequency against $\Omega=\omega-K\sin\Omega\tau$ |
| `networkx_graph.py` | a NetworkX small-world graph passed directly: effect of the rewiring probability on $\rho$ |
| `lattice.py` | coarsening on a $64\times64$ lattice, $n=3$, sparse edge list |
| `memory_and_compile.py` | memory of dense vs `PlaneRotations`, compile once, `sweep` |

Each runs in seconds to a minute on one CPU.

---

## 6. Validation

**Convergence** (`validation/convergence_check.py`; $N=64$, $K=2$, Gaussian $W_i$, error of the final state at $t=2$ against a fine RK4 reference, $\Delta t=0.1\to0.0125$; full output in `validation/logs/`). The observed orders, for $n=3,10,30$, on the complete graph and on an Erdős–Rényi graph ($\langle k\rangle=6$), with the standard coupling and with harmonics $(1,0.5)$ plus a phase lag $0.5$:

| Scheme | Observed order | Error at $\Delta t=0.1$, $n=30$, complete graph |
|---|---|---|
| `strang` | 1.99–2.02 in every case | $3.3\times10^{-3}$ |
| `cayley` | 2 | $1.1\times10^{-1}$ |
| `lie_euler` | 1 | $3.9\times10^{-2}$ |
| `proj_euler` | 1 (not yet asymptotic at large $n$) | $9.5\times10^{-1}$ |
| `proj_rk4` | 4 | $3.7\times10^{-2}$ |

`proj_rk4` is of higher order and becomes more accurate than `strang` at small steps; it costs four evaluations of the full drift per step, and it does not conserve the latitude of a rotating oscillator, so its error accumulates in long runs (see below). At large steps and large $n$ the error of `strang` is the smallest.

**Long-time geometry** (`examples/compare_schemes.py`, the setting of Lee *et al.*):

- single rotor, $\omega=2.2$, $z_0=0.6$, $\Delta t=0.01$, $t=100$: latitude error $4\times10^{-14}$ (`strang`), $8\times10^{-14}$ (`cayley`), $3\times10^{-9}$ (`proj_rk4`), $0.53$ (`proj_euler`, equal to the exact recursion of Lee *et al.*);
- $N=100$ oscillators rotating about $z$, $K=0.5$: $\rho_z(t=80)=0.861$ with `strang`, `cayley`, `lie_euler`, `proj_rk4`, but $0.000$ with `proj_euler`, which keeps $\boldsymbol\rho$ in the equatorial plane.

**Exact results for the model extensions**

| Test | Result |
|---|---|
| $n=2$, Lorentzian $\gamma=0.5$, $N=20000$ | $\rho(K)$ equals $\sqrt{1-2\gamma/K}$ to three digits for $K\ge1.25$ |
| delay, identical oscillators, $\omega=K=1$ | collective frequency $0.6708,\ 0.5110,\ 0.3523$ for $\tau=0.5,1,2$, equal to the stable roots of $\Omega=\omega-K\sin\Omega\tau$ |
| harmonics, phase lag, $n=2$ | drift equals the sine series / Sakaguchi formula to $10^{-12}$ |
| complete / dense / sparse / NetworkX | identical results to $10^{-11}$ or better |
| `PlaneRotations` | equal to $\exp(W_i\Delta t)$ of the dense matrices to $10^{-12}$ |

---

## 7. Tests

```bash
pytest -q                                       # 41 tests, ~15 s on one CPU
python -u validation/convergence_check.py       # convergence orders of all schemes (a few minutes)
python validation/single_rotor_check.py         # free rotor, numpy only
```

The test suite covers norm conservation and convergence order of every scheme, the exact free rotation, the projection drift of Lee *et al.*, the higher harmonics and phase lag against the $n=2$ formulas, the delay (convergence, continuation, checkpoints), all network inputs including NetworkX, `PlaneRotations`, the frequency distributions, `sweep`, time averages, the compile cache, and the exact references. CI runs it on Python 3.10 and 3.12.

---

## 8. Performance and practical advice

- **Compilation**: `run` compiles once per configuration (scheme, $\Delta t$, number of steps, network object, observable, coupling); new values of $K$, $s_0$, or $W$ reuse it. Pass the same network object, not a new NetworkX conversion, to keep the cache warm. Use `sweep` for many $K$ and `stats=True` for long measurements.
- **Memory**: with `PlaneRotations` the natural rotations cost $\mathcal O(Nn)$ instead of $\mathcal O(Nn^2)$, which is what limits $N$ at large $n$ on a GPU.
- **GPU**: put independent initial conditions on the leading axis of `s0`; sparse networks use a `segment_sum`; for small $N$ the kernel-launch overhead dominates, so increase the batch.
- **Step size**: the error of `strang` comes only from the coupling (the rotation is exact), so the step is limited by $K\Delta t$, not by the natural frequencies.

---

## 9. Limitations and roadmap

- Delay is implemented for `scheme="strang"` only, with $\tau$ a multiple of $\Delta t$.
- With a coupling matrix and several harmonics, $M$ multiplies the whole pair field.
- `PlaneRotations` require a basis shared by all oscillators; independent random eigenbases need the dense form.
- Not yet implemented: thermal noise (a stochastic extension is in preparation), inertia (second-order models), higher-order (hypergraph) interactions, time-dependent natural rotations.
- GPU timings have not yet been benchmarked systematically.

---

## 10. Repository layout

```
src/ksphere/
  integrators.py   make_step for every scheme, simulate, simulate_stats, delay state
  networks.py      complete / dense / sparse, ring / lattice / ER edge lists, NetworkX and matrix conversion
  coupling.py      Coupling: harmonics, coupling matrix / phase lag, delay
  rotations.py     natural rotations: distributions, PlaneRotations (O(N n) memory)
  api.py           run, sweep, time averages, checkpoints, observables
  exact.py         exact references
tests/             pytest suite (run by CI)
examples/          runnable examples
validation/        convergence study and its output
```

---

## 11. References

- H. K. Lee, H. Hong, J. Yeo, *Improved numerical scheme for the generalized Kuramoto model*, J. Stat. Mech. **2023**, 043403. [doi:10.1088/1742-5468/accce4](https://doi.org/10.1088/1742-5468/accce4)
- M. A. M. de Aguiar, *On the numerical integration of the multidimensional Kuramoto model*, Braz. J. Phys. **54**, 119 (2024). [doi:10.1007/s13538-024-01493-z](https://doi.org/10.1007/s13538-024-01493-z)
- M. A. M. de Aguiar, Phys. Rev. E **107**, 044205 (2023) (coupling matrices / frustration).
- R. Olfati-Saber, Proc. 45th IEEE CDC, 5060 (2006); M. A. Lohe, J. Phys. A **42**, 395101 (2009).
- S. Chandra, M. Girvan, E. Ott, Phys. Rev. X **9**, 011002 (2019).
- A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett, A. Zanna, *Lie-group methods*, Acta Numer. **9**, 215 (2000).
- G. Strang, SIAM J. Numer. Anal. **5**, 506 (1968); R. I. McLachlan, G. R. W. Quispel, Acta Numer. **11**, 341 (2002).
- Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence* (Springer, 1984).
- H. Sakaguchi, Y. Kuramoto, Prog. Theor. Phys. **76**, 576 (1986) (phase lag).
- M. K. S. Yeung, S. H. Strogatz, Phys. Rev. Lett. **82**, 648 (1999) (time delay).

If you use this code, please cite this repository (a paper is in preparation).

License: MIT.
