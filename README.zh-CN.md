[English](README.md) | **中文**

# ksphere：高维球面 Kuramoto 振子的保结构积分器

`ksphere` 模拟由 $N$ 个单位向量 $\boldsymbol\sigma_i\in S^{n-1}$ 组成的广义（高维）Kuramoto 模型：

- 任意维数 $n$（$n=2$ 时就是普通的 Kuramoto 模型）；
- 任意耦合网络，可以直接传入 NetworkX 图、边表、稀疏或稠密矩阵；
- 高次谐波、耦合矩阵（挫折、相位滞后）、时滞耦合；
- 高斯、Lorentz、均匀或全同的自然频率。

默认格式对自然转动做**精确**积分，耦合用投影 Heun 步推进，两者用对称的 Strang 分裂组合。它让每个振子都留在球面上，轨迹没有长期漂移，精度为二阶。代码基于 JAX，不改一行就能在 CPU 和 GPU 上运行。

```python
import jax; jax.config.update("jax_enable_x64", True)
import ksphere as ks

key = jax.random.PRNGKey(0)
W  = ks.random_rotations(key, N=1000, D=10, scale=0.2)   # 淬火自然转动 W_i
s0 = ks.random_state(key, N=1000, D=10)                  # 球面上均匀分布的初态
s, rho = ks.run(W, K=2.0, dt=0.01, n_steps=3000, s0=s0, every=30)
```

---

## 目录

1. [模型](#1-模型)
2. [为什么需要专门的积分器](#2-为什么需要专门的积分器)
3. [算法与可选格式](#3-算法与可选格式)
4. [安装](#4-安装)
5. [使用](#5-使用)
6. [验证结果](#6-验证结果)
7. [测试](#7-测试)
8. [性能与实用建议](#8-性能与实用建议)
9. [局限与计划](#9-局限与计划)
10. [仓库结构](#10-仓库结构)
11. [参考文献](#11-参考文献)

---

## 1. 模型

$$
\frac{d\boldsymbol\sigma_i}{dt}=W_i\boldsymbol\sigma_i+K\,P_i\,M\sum_j J_{ij}\,g\big(\boldsymbol\sigma_i\cdot\boldsymbol\sigma_j(t-\tau)\big)\,\boldsymbol\sigma_j(t-\tau),
\qquad P_i=\mathbb 1-\boldsymbol\sigma_i\boldsymbol\sigma_i^\top .
$$

| 符号 | 含义 | 默认值 |
|---|---|---|
| $\boldsymbol\sigma_i\in S^{n-1}$ | 第 $i$ 个振子，$\lvert\boldsymbol\sigma_i\rvert=1$；代码里维数记为 `D`（$=n$） | — |
| $W_i=-W_i^\top$ | 淬火的自然转动（含 $n(n-1)/2$ 个自然频率） | — |
| $K$ | 耦合强度 | — |
| $J_{ij}$ | 网络权重 | 完全图 $J_{ij}=1/N$ |
| $g(c)=\sum_m a_mU_{m-1}(c)$ | 对函数；$n=2$ 时第 $m$ 阶谐波给出 $\sin m(\theta_j-\theta_i)$（$U$ 为第二类 Chebyshev 多项式） | $g=1$ |
| $M$ | $n\times n$ 耦合矩阵（挫折、相位滞后） | $\mathbb 1$ |
| $\tau$ | 耦合时滞 | $0$ |
| $\boldsymbol\rho=\frac1N\sum_j\boldsymbol\sigma_j$，$\rho=\lvert\boldsymbol\rho\rvert$ | 序参量 | — |

取默认值时就是标准模型 $\dot{\boldsymbol\sigma}_i=W_i\boldsymbol\sigma_i+K[\mathbf h_i-(\boldsymbol\sigma_i\cdot\mathbf h_i)\boldsymbol\sigma_i]$，$\mathbf h_i=\sum_jJ_{ij}\boldsymbol\sigma_j$（Olfati-Saber 2006；Lohe 2009；Chandra、Girvan、Ott 2019）。

---

## 2. 为什么需要专门的积分器

常见的做法是显式走一步，再归一化回球面。Lee、Hong、Yeo（2023）指出，这样做连单个以常角速度自转的振子都会从它的纬度圈漂到赤道上，长时间的集体状态也会被改变。他们（$n=3$）和 de Aguiar（2024，闭式解到 $n=4$）改用旋转来更新振子，但都在一步内冻结生成元，所以只有一阶精度。

`ksphere` 把方程的两项分开处理：

- 自然转动 $W_i$ 是常数，$e^{W_i\Delta t}$ 对任意步长都是精确解，只需算一次；
- 耦合项与球面相切，用投影 Heun 步推进；
- 两者用对称的 Strang 分裂组合，整体为二阶。

结果是：自由转子的纬度对任意步长都保持到机器精度；在测试过的所有维数和网络上都是二阶；适用于任意维数，每步代价 $\mathcal O(Nn^2)$。

---

## 3. 算法与可选格式

默认格式 `strang` 的一步：

$$
\Phi_{\Delta t}=\mathcal C_{\Delta t/2}\circ\mathcal R_{\Delta t}\circ\mathcal C_{\Delta t/2},
$$

1. **$\mathcal C_{\Delta t/2}$，耦合半步**：投影 Heun。记第 1 节的耦合项为 $\mathbf f$，先算 $\tilde{\boldsymbol\sigma}=\mathcal P[\boldsymbol\sigma+\tfrac{\Delta t}{2}\mathbf f(\boldsymbol\sigma)]$，再算 $\boldsymbol\sigma\leftarrow\mathcal P[\boldsymbol\sigma+\tfrac{\Delta t}{4}(\mathbf f(\boldsymbol\sigma)+\mathbf f(\tilde{\boldsymbol\sigma}))]$，其中 $\mathcal P$ 表示把每个振子归一化。
2. **$\mathcal R_{\Delta t}$，精确旋转**：$\boldsymbol\sigma_i\leftarrow e^{W_i\Delta t}\boldsymbol\sigma_i$（预先算好）。
3. **$\mathcal C_{\Delta t/2}$**：同第 1 步。

| 格式（`scheme=`） | 说明 | 自由转子的纬度 | 阶 | 每步代价 |
|---|---|---|---|---|
| `strang` | 本库（默认） | 精确保持 | 2 | $Nn^2$ |
| `cayley` | 以 $W_i\Delta t/2$ 的 Cayley 变换夹住一个 Heun 步 | 保持，但有相位误差 | 2 | $Nn^2$（另加一次性的 $Nn^3$） |
| `lie_euler` | 冻结生成元的指数格式（Lee 2023 / de Aguiar 2024） | 保持 | 1 | $Nn^3$ |
| `proj_euler` | Euler + 投影 | 漂向赤道 | 1 | $Nn^2$ |
| `proj_rk4` | RK4 + 投影 | 漂移 $\propto\Delta t^4$ | 4 | $4Nn^2$ |

除 `strang` 外，其余格式都只用于对照。

---

## 4. 安装

```bash
git clone https://github.com/whyihaveyou/ksphere.git
cd ksphere
pip install -e .                 # CPU
pip install -e ".[cuda12]"       # NVIDIA GPU (CUDA 12)
pip install -e ".[networkx]"     # NetworkX 图支持（可选）
pip install -e ".[test,examples]"
```

- **依赖**：`jax>=0.4.20`、`numpy`、`scipy`；`networkx` 为可选依赖。开发和测试使用的是 JAX 0.4.29（CPU）。
- **精度**：建议在 `import ksphere` 之前打开双精度，`jax.config.update("jax_enable_x64", True)`。FP32 也能用，但**不要用 BF16**：它的分辨率 $2^{-7}$ 比常见参数下的每步增量还大。

---

## 5. 使用

### 5.1 一次调用

```python
s, obs = ks.run(W, K, dt, n_steps, s0,
                scheme="strang",         # 见上表
                network=None,            # 默认完全图
                every=10,                # 每 10 步记录一次
                observe=ks.order_parameter)
```

- `s0` 的形状可以是 `(N, D)`，也可以是 `(M, N, D)`。多出的前导轴表示 $M$ 组独立初态，它们共享同一组 `W` 和网络，整批一起在 GPU 上并行。
- `observe` 可以是任何 `state -> array` 的 JAX 函数。
- 整个时间循环在 `lax.scan` 中执行，并被 `jit` 编译。

### 5.2 网络

`network=` 接受以下任意一种：

| 输入 | 示例 | 说明 |
|---|---|---|
| `None` | — | 完全图（默认） |
| NetworkX 图 | `nx.watts_strogatz_graph(N, 6, 0.1)` | 第 $i$ 个振子对应 `list(G.nodes)[i]`；无向边双向耦合，有向边 `u -> v` 表示 $\boldsymbol\sigma_u$ 进入 $\mathbf h_v$；边属性 `weight` 作为 $J_{ij}$（缺省为 1） |
| 边表 `(src, dst, w)` | `ks.ring_edges(N)` | `w[e]` 是 $J_{\rm dst,src}$ |
| 稀疏或稠密矩阵 | `scipy.sparse.csr_matrix(J)`、`np.ndarray` | $\mathbf h_i=\sum_jJ_{ij}\boldsymbol\sigma_j$ |
| 网络对象 | `ks.sparse(...)`、`ks.dense(J)`、`ks.complete()` | 底层形式，其余输入都会被转换成它 |

除网络对象外，其余输入都可以配合 `normalize=` 使用：`"degree"` 表示 $J_{ij}/k_i$，即每个振子感受的是邻居的平均；`"mean"` 表示 $J_{ij}/\langle k\rangle$。NetworkX 图和矩阵在内部都会转换成稀疏边表，计算量是 $\mathcal O(\lvert E\rvert n)$。

```python
import networkx as nx
G = nx.barabasi_albert_graph(5000, 3, seed=0)
s, rho = ks.run(W, K, dt, n_steps, s0, network=G, normalize="degree")

net, nodes = ks.from_networkx(G, weight="weight", normalize="degree")    # nodes[i] 是第 i 个振子
src, dst, w = ks.ring_edges(N)                 # 环，可用 k= 设定近邻数
src, dst, w = ks.lattice_edges(L, d)           # 周期超立方格点 L^d
src, dst, w = ks.erdos_renyi_edges(N, 6.0)     # ER 随机图，平均度 6
src, dst, w = ks.edges_from_adjacency(J)       # 任意 numpy / scipy.sparse 权重矩阵
```

### 5.3 推广的耦合：高次谐波、耦合矩阵（挫折、相位滞后）、时滞

```python
cp = ks.Coupling(harmonics=(1.0, 0.5),                  # n = 2 时为 a_1 sin(theta) + a_2 sin(2 theta)
                 matrix=ks.phase_lag_matrix(n, alpha),  # 耦合矩阵 M（挫折 / 相位滞后）
                 delay=0.5)                             # 时滞 tau（须为 dt 的整数倍）
s, obs = ks.run(W, K, dt, n_steps, s0, coupling=cp, network=G)
```

| 选项 | 含义 |
|---|---|
| `harmonics=(a_1, a_2, ...)` | $n=2$ 时严格等于 $\sum_m a_m\sin m(\theta_j-\theta_i)$；任意 $n$ 时是对势 $-\sum_m a_mT_m(c)/m$ 的梯度 |
| `matrix=M` | 任意 $n\times n$ 耦合矩阵（de Aguiar 2023 意义下的挫折） |
| `ks.phase_lag_matrix(n, alpha)` | 在 $(0,1),(2,3),\dots$ 平面内各转 $-\alpha$：$n=2$ 时即 Sakaguchi 滞后 $\sin(\theta_j-\theta_i-\alpha)$ |
| `delay=tau` | 时滞耦合 $\boldsymbol\sigma_j(t-\tau)$，历史可以是常数或自行给定 |

- 推广后的耦合项仍与球面相切，所以格式和它的二阶精度都不变。
- **计算量**：完全图上 $m\le2$ 的谐波为 $\mathcal O(Nn^2)$；完全图上 $m\ge3$ 以及稠密网络上任意 $m$ 为 $\mathcal O(N^2n)$；稀疏网络和 NetworkX 图对任意 $m$ 都是 $\mathcal O(\lvert E\rvert n)$。
- **时滞**：用环形缓冲保存最近 $\tau/\Delta t$ 步的状态；半步处的 $\boldsymbol\sigma(t-\tau+\Delta t/2)$ 取前后两步的归一化平均，误差 $\mathcal O(\Delta t^2)$，不影响二阶精度。有时滞时 `run` 返回 `DelayState`，把它作为 `s0` 传回即可接着算；做断点时用 `ks.history_of(state)` 取历史，再通过 `history=` 传入。时滞目前只支持 `scheme="strang"`。

### 5.4 自然转动与频率分布

```python
W = ks.random_rotations(key, N, n, scale=0.2, dist="lorentzian")   # 稠密 (N, n, n)：每个矩阵元服从 dist
W = ks.plane_rotations(key, N, n, scale=0.5, mean=1.0,              # 在 n//2 个不变平面内各给一个频率
                       dist="gaussian", basis=None)                 # basis：None、"random" 或一个正交矩阵
```

- `dist`：`"gaussian"`（标准差 `scale`）、`"lorentzian"`（半宽 `scale`）、`"uniform"`（在 $[\text{mean}-\text{scale},\text{mean}+\text{scale}]$ 上均匀）、`"identical"`（全同）。$n=2$ 时，`plane_rotations` 给出的就是 Kuramoto 模型的自然频率 $\omega_i$。
- `plane_rotations` 返回 `PlaneRotations` 对象：$W_i=QB_iQ^\top$，$B_i$ 分块对角，基 $Q$ 由所有振子共享。这样精确旋转只需 $\mathcal O(Nn)$ 内存，而不是 $\mathcal O(Nn^2)$（$N=2000$、$n=40$ 时从 26 MB 降到 0.33 MB）；$Q$ 为单位阵时计算量也是 $\mathcal O(Nn)$。需要矩阵形式时用 `.dense()`。

### 5.5 参数扫描、时间平均、断点续算

```python
# 每种配置只编译一次：换 K、s0 或 W 的数值都复用已编译的代码
s, rho = ks.run(W, K, dt, n_steps, s0)

# 一次编译、vmap 并行跑多个耦合强度
s, rho = ks.sweep(W, jnp.linspace(1, 4, 16), dt, n_steps, s0, every=10)

# 在设备上累积时间平均 <rho^p>，不存时间序列
s, m = ks.run(W, K, dt, n_meas, s0, stats=True, n_burn=10_000, every=10)

# 长时间模拟分段运行
ks.save_checkpoint("run.npz", s, t=t, K=K)
s, history, meta = ks.load_checkpoint("run.npz")
```

观测量：`order_parameter`、`order_vector`、`nematic_order`（偶次谐波下有序态的 $\rho$ 可能为零，此时看它），或任何以状态为输入的 JAX 函数；`stats=True` 对矢量观测量同样适用。`binder_cumulant` 和 `susceptibility` 用这些矩组合出 Binder 累积量和磁化率。

### 5.6 底层接口

```python
step = ks.make_step("strang", W, K, dt, field=net, coupling=cp)    # step(state) -> state
s, obs = ks.simulate(step, s0, n_steps, observe, every)
```

### 5.7 精确参考解（`ks.exact`）

- `lorentzian_rho(K, gamma)`：$n=2$、Lorentz 频率时的 $\rho=\sqrt{1-2\gamma/K}$（Kuramoto）；
- `delay_frequencies(omega, K, tau)`：全同时滞振子的稳定集体频率，$\Omega=\omega-K\sin\Omega\tau$（Yeung & Strogatz）；
- `projected_euler_latitude(z0, omega, dt, t)`：Euler + 投影下自由转子的纬度（Lee 等）；
- `free_rotation(W, s0, t)`：$e^{Wt}\boldsymbol\sigma_0$。

### 5.8 示例（`examples/`）

| 脚本 | 内容 |
|---|---|
| `quickstart.py` | $n=10$ 完全图上的 $\rho(t)$ |
| `compare_schemes.py` | Lee 等人的设定：每个格式下 $N=100$ 个转动振子的 $\rho_z$，以及单个自由转子的纬度 |
| `classic_lorentzian_sweep.py` | $n=2$、Lorentz 频率，一次 `sweep` 跑 15 个耦合强度：$\rho(K)$ 与 $\sqrt{1-2\gamma/K}$ 对比 |
| `second_harmonic_and_lag.py` | 二次谐波（向列序，$\rho\approx0$）与 Sakaguchi 相位滞后（$\rho$ 随 $\alpha$ 下降） |
| `delay_frequency.py` | 时滞耦合：集体频率与 $\Omega=\omega-K\sin\Omega\tau$ 对比 |
| `networkx_graph.py` | 直接传入 NetworkX 小世界网络：重连概率对 $\rho$ 的影响 |
| `lattice.py` | $64\times64$ 格点、$n=3$ 的粗化过程，用稀疏边表 |
| `memory_and_compile.py` | 稠密矩阵与 `PlaneRotations` 的内存对比、只编译一次、`sweep` |

每个示例在单 CPU 上几秒到一分钟。

---

## 6. 验证结果

**收敛阶**（`validation/convergence_check.py`；$N=64$，$K=2$，高斯 $W_i$，以细步长 RK4 为参考，比较 $t=2$ 时末态的误差，$\Delta t=0.1\to0.0125$；完整输出在 `validation/logs/`）。测试覆盖 $n=3,10,30$，完全图与 ER 图（$\langle k\rangle=6$），以及标准耦合与"谐波 $(1,0.5)$ 加相位滞后 $0.5$"两种耦合：

| 格式 | 实测阶数 | $n=30$、完全图、$\Delta t=0.1$ 时的误差 |
|---|---|---|
| `strang` | 所有情形均为 1.99–2.02 | $3.3\times10^{-3}$ |
| `cayley` | 2 | $1.1\times10^{-1}$ |
| `lie_euler` | 1 | $3.9\times10^{-2}$ |
| `proj_euler` | 1（大 $n$ 时尚未进入渐近区） | $9.5\times10^{-1}$ |
| `proj_rk4` | 4 | $3.7\times10^{-2}$ |

`proj_rk4` 阶数更高，在小步长下比 `strang` 更准；但它每步要算四次完整的右端项，而且不保持转动振子的纬度，长时间运行时误差会累积（见下）。在大步长、大 $n$ 时，`strang` 的误差最小。

**长时间几何性质**（`examples/compare_schemes.py`，Lee 等人的设定）：

- 单个自由转子，$\omega=2.2$，$z_0=0.6$，$\Delta t=0.01$，$t=100$：纬度误差分别为 $4\times10^{-14}$（`strang`）、$8\times10^{-14}$（`cayley`）、$3\times10^{-9}$（`proj_rk4`）、$0.53$（`proj_euler`，与 Lee 等人的精确递推一致）；
- $N=100$ 个绕 $z$ 轴转动的振子，$K=0.5$：`strang`、`cayley`、`lie_euler`、`proj_rk4` 给出 $\rho_z(t=80)=0.861$，而 `proj_euler` 给出 $0.000$，即 $\boldsymbol\rho$ 一直停在赤道面内。

**模型推广的精确解检验**

| 检验 | 结果 |
|---|---|
| $n=2$，Lorentz 频率 $\gamma=0.5$，$N=20000$ | $K\ge1.25$ 时 $\rho(K)$ 与 $\sqrt{1-2\gamma/K}$ 吻合到三位小数 |
| 时滞，全同振子，$\omega=K=1$ | $\tau=0.5,1,2$ 时集体频率为 $0.6708,\ 0.5110,\ 0.3523$，与 $\Omega=\omega-K\sin\Omega\tau$ 的稳定根一致 |
| 高次谐波、相位滞后，$n=2$ | 耦合项与正弦级数 / Sakaguchi 公式相差 $10^{-12}$ |
| 完全图 / 稠密 / 稀疏 / NetworkX | 结果一致，相差 $10^{-11}$ 或更小 |
| `PlaneRotations` | 与稠密矩阵的 $\exp(W_i\Delta t)$ 相差 $10^{-12}$ |

---

## 7. 测试

```bash
pytest -q                                       # 41 个测试，单 CPU 约 15 秒
python -u validation/convergence_check.py       # 所有格式的收敛阶（几分钟）
python validation/single_rotor_check.py         # 自由转子，只用 numpy
```

测试覆盖：所有格式的模长守恒和收敛阶；精确的自由转动；Lee 等人的投影漂移；高次谐波和相位滞后与 $n=2$ 公式的对比；时滞（收敛、接着算、断点）；包括 NetworkX 在内的所有网络输入；`PlaneRotations`；频率分布；`sweep`；时间平均；编译缓存；精确参考解。CI 在 Python 3.10 和 3.12 上运行。

---

## 8. 性能与实用建议

- **编译**：`run` 对每种配置（格式、$\Delta t$、步数、网络对象、观测量、耦合设定）只编译一次；换 $K$、$s_0$ 或 $W$ 的数值都复用已编译的代码。要让缓存生效，请重复传入同一个网络对象，而不是每次重新转换 NetworkX 图。扫很多个 $K$ 用 `sweep`，长时间测量用 `stats=True`。
- **内存**：用 `PlaneRotations` 时，自然转动只占 $\mathcal O(Nn)$ 而不是 $\mathcal O(Nn^2)$；大 $n$ 下在 GPU 上限制 $N$ 的正是这部分内存。
- **GPU**：把独立初态放在 `s0` 的前导轴上；稀疏网络内部用 `segment_sum`；$N$ 很小时 kernel 启动开销占主导，此时应该加大批量。
- **步长**：`strang` 的误差只来自耦合（旋转是精确的），所以步长受 $K\Delta t$ 限制，而不受自然频率限制。

---

## 9. 局限与计划

- 时滞只支持 `scheme="strang"`，且 $\tau$ 须为 $\Delta t$ 的整数倍。
- 同时使用耦合矩阵和多个谐波时，$M$ 作用在整个对场上。
- `PlaneRotations` 要求所有振子共享同一组基；每个振子各有独立随机本征基时，需要用稠密形式。
- 尚未实现：热噪声（随机版本正在准备中）、惯性（二阶模型）、高阶（超图）相互作用、随时间变化的自然转动。
- 还没有在 GPU 上系统测速。

---

## 10. 仓库结构

```
src/ksphere/
  integrators.py   各格式的 make_step、simulate、simulate_stats、时滞状态
  networks.py      complete / dense / sparse、ring / lattice / ER 边表、NetworkX 与矩阵转换
  coupling.py      Coupling：高次谐波、耦合矩阵 / 相位滞后、时滞
  rotations.py     自然转动：频率分布、PlaneRotations（O(N n) 内存）
  api.py           run、sweep、时间平均、断点续算、观测量
  exact.py         精确参考解
tests/             pytest 测试（CI 自动运行）
examples/          可直接运行的示例
validation/        收敛性研究及其输出
```

---

## 11. 参考文献

- H. K. Lee, H. Hong, J. Yeo, *Improved numerical scheme for the generalized Kuramoto model*, J. Stat. Mech. **2023**, 043403. [doi:10.1088/1742-5468/accce4](https://doi.org/10.1088/1742-5468/accce4)
- M. A. M. de Aguiar, *On the numerical integration of the multidimensional Kuramoto model*, Braz. J. Phys. **54**, 119 (2024). [doi:10.1007/s13538-024-01493-z](https://doi.org/10.1007/s13538-024-01493-z)
- M. A. M. de Aguiar, Phys. Rev. E **107**, 044205 (2023)（耦合矩阵 / 挫折）。
- R. Olfati-Saber, Proc. 45th IEEE CDC, 5060 (2006)；M. A. Lohe, J. Phys. A **42**, 395101 (2009)。
- S. Chandra, M. Girvan, E. Ott, Phys. Rev. X **9**, 011002 (2019)。
- A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett, A. Zanna, *Lie-group methods*, Acta Numer. **9**, 215 (2000)。
- G. Strang, SIAM J. Numer. Anal. **5**, 506 (1968)；R. I. McLachlan, G. R. W. Quispel, Acta Numer. **11**, 341 (2002)。
- Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence* (Springer, 1984)。
- H. Sakaguchi, Y. Kuramoto, Prog. Theor. Phys. **76**, 576 (1986)（相位滞后）。
- M. K. S. Yeung, S. H. Strogatz, Phys. Rev. Lett. **82**, 648 (1999)（时滞）。

如果使用了本代码，请引用本仓库（论文准备中）。

许可证：MIT。
