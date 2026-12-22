# Architecture & Concepts

Kamaji separates **simulation mechanics** (time stepping, multi-threading, deterministic seeding, HDF5 logging) from **domain models and control algorithms** through six compact Julia abstract interfaces.

---

## 1. The Six Modular Interfaces

Every modular component subtypes one abstract type in `src/core/types.jl` and implements a small set of methods. The step loop (`src/core/simulate.jl`) interacts exclusively with these methods:

| Abstract Type | Role | Core Methods |
|---|---|---|
| `AbstractDynamics` | Control-affine plant $\dot{x} = f(x) + g(x)u$ | `f`, `g`, `nx`, `nu`, `position`, `admissible`, `initial_state` |
| `AbstractNominal` | Performance / goal-tracking controller | `u_nominal(nom, dyn, x, goal, t)` |
| `AbstractBarrier` | Pairwise or single-agent safety function ($h \ge 0$ safe) | `h(b, pi, pj)` / `h(b, ai, aj, pi, pj)` or `h(b, p)` |
| `AbstractSafetyFilter` | Maps nominal inputs $u_{\text{nom}}$ to safe inputs $u$ | `apply_filter!(sf, agents, obstacles, intruders, xI, x, unom, t, active)` |
| `AbstractMechanism` | Allocates avoidance credit $c_i$ across interacting agents | `allocate(m, c_min, ctx)` |
| `AbstractScenario` | Generates agents, initial states, obstacles, and intruders | `generate(s, vehicles, seed)` (+ optional `obstacles`, `intruders`) |

---

## 2. Lifecycle of a Simulation Run

1. **Scenario Generation:** `generate(scenario, vehicles, seed)` constructs the `Agent` list (each holding its class name, dynamics struct, nominal controller, 2D/3D goal, and optional category) together with initial states $x_0$. All randomness draws from purpose-keyed streams `stream(seed, :purpose)`.
2. **Zero-Order-Hold Control Period ($\Delta t$):** At each control instant $t_k = k \Delta t$:
   - Each active agent evaluates its nominal control $u_{\text{nom},i} = \text{u\_nominal}(n_i, d_i, x_i, g_i, t_k)$.
   - The safety filter computes applied controls $u$ and a dictionary of per-step diagnostics `diag`.
   - Each active agent's continuous dynamics are integrated over $\Delta t$ using fixed-step **RK4** (`substeps` steps per control period; `euler` optional) with $u_i$ held constant, followed by `project_state(d_i, x_i)` (e.g., $\mathrm{SO}(3)$ re-orthonormalization for rigid-body attitude).
3. **Logging & Goal Arrival:** Every `log_every`-th control step is recorded. When `stop_at_goal = true` (default), an agent leaves the simulation on the first step within `goal_tol` (or per-class `goal_tolerance(dyn)`) of its goal: that arrival step is always logged, subsequent samples for that agent are recorded as `NaN`, and the safety filter automatically reallocates over the remaining active agents until all have arrived.

---

## 3. Automatic High-Order Control Barrier Functions (HOCBFs)

For dynamics where control inputs appear only after $r$ time derivatives of position (e.g., $r = 2$ for double integrators and augmented unicycles; $r = 4$ for thrust-augmented quadrotors and fixed-wing aircraft), a smooth safety constraint $h(x) \ge 0$ is enforced via the recursive HOCBF chain:

$$
\psi_0(x) = h(x), \qquad \psi_m(x) = L_F \psi_{m-1}(x) + \kappa \, \psi_{m-1}(x) \quad (m = 1, \dots, r-1)
$$

yielding the affine control condition $L_F \psi_{r-1}(x) + L_G \psi_{r-1}(x) u + \kappa \, \psi_{r-1}(x) \ge 0$ at level $r$.

Writing symbolic 4th-order Lie derivatives by hand for coupled 3D vehicles with nonlinear aerodynamics and ellipsoidal barriers is tedious and error-prone, while naive nested automatic gradients blow up compile time at degree 4. Kamaji eliminates both problems:

- **Order-4 Taylor Jets (`src/core/jet.jl`):** For $r \le 4$, Kamaji propagates stack-allocated `Jet4` truncated Taylor polynomials through each agent's drift flow in $O(N)$ per step, then evaluates pairwise and obstacle barriers on those position jets to obtain exact Lie derivatives matching `ForwardDiff` to $< 10^{-10}$ at $> 100\times$ higher speed.
- **Directional-Derivative Fallback (`src/core/polytope.jl`):** For $r > 4$ or general state functions, `along(φ, y, w) = ForwardDiff.derivative(ε -> φ(y .+ ε .* w), 0.0)` nests scalar directional derivatives without ever forming high-order Hessian tensors.

---

## 4. Box vs. `Polytope` Admissible Input Sets

Each dynamics model defines its instantaneous admissible input set $\mathcal{V}_i(x_i)$ via `admissible(d, x)`:

- **Input Box `(lb, ub)`:** Simple lower/upper actuator bounds $u_{\min} \le u_i \le u_{\max}$. Nominal projection, maximum capacity $\Delta_i^{\max}$, and local min-norm synthesis reduce to exact, allocation-free closed forms.
- **State-Dependent `Polytope` (`{u : C u ≥ d}`):** Combines `nhard` **hard actuator rows** (e.g., per-rotor thrust bounds through a mixer matrix) with **soft state-envelope CBF rows** (e.g., maximum tilt angle, load-factor limits, stall/overspeed bounds). At each step:
  1. Emptiness is checked; if the intersection is empty, soft rows are relaxed by the minimum $w$-weighted $\ell_1$ slack while hard actuator rows remain strictly enforced.
  2. $u_{\text{nom},i}$ is projected onto $\mathcal{V}_i(x_i)$ in $\rho$-scaled coordinates.
  3. Maximum avoidance capacity $\Delta_i^{\max}$ is solved via a dense linear program, and local synthesis is solved via an active-set $\rho$-weighted quadratic program (`src/core/polytope.jl`).

---

## 5. The `TwoStage` Resource-Allocation Safety Filter

`TwoStage` (`src/filters/two_stage.jl`) formulates multi-agent collision and obstacle avoidance as a **cooperative resource-allocation problem** executed in two stages per connected component:

```mermaid
flowchart TD
    B["Pairwise & Obstacle Barriers h_k ≥ 0"] --> J["HOCBF Chain to Degree r<br/>(Taylor Jet4 / ForwardDiff)"]
    J --> S["Smooth Saturation Scaling S_k<br/>& Log-Sum-Exp Soft-Min H"]
    S --> S1["Stage 1: Collective Safety Assessment<br/>Sensitivities A_i = L_{G_i} H, Capacities Δ_i^max,<br/>Total Capacity β = Σ Δ_i^max, Optimal Decay ω*, Deficit D"]
    S1 --> T{"Event Trigger?<br/>(D > 0 onset, held target infeasible,<br/>component change, or newcomer entry)"}
    T -- Yes --> M["Stage 2a: Feasibility Floors c_{i,min}<br/>& Mechanism allocate(m, c_min, ctx) → c"]
    T -- No --> HLD["Reuse Held Credits c"]
    M --> S2["Stage 2b: Local Decentralized Synthesis<br/>Target δ_i = (1 - c_i) D, min-norm u_i ∈ 𝒱_i"]
    HLD --> S2
```

### Stage 1: Barrier Composition & Collective Deficit

1. Each active barrier's top HOCBF level $\psi_k$ is scaled (`tanh` on the safe side, linear on the unsafe side, with scale $S_k = \kappa_k^{r-1} h_{\text{sat}}$ when `h_sat` is specified, or `S_nom` otherwise) and composed into a smooth soft-minimum global barrier $H$ via log-sum-exp with sharpness $\lambda$.
2. Stage 1 evaluates each agent's sensitivity $A_i = L_{G_i} H$, maximum available safety authority $\Delta_i^{\max} = \max_{u_i \in \mathcal{V}_i} A_i (u_i - u_{\text{nom},i}) \ge 0$, collective capacity $\beta = \sum_i \Delta_i^{\max}$, feasibility-preserving decay multiplier $\omega^* = \max\!\big(1,\, (-L_F H - \sum_i A_i u_{\text{nom},i} - \beta) / (\kappa_H H)\big)$, and required collective intervention **deficit** $D = \max(0,\, b - \sum_i A_i u_{\text{nom},i})$.

### Stage 2: Credit Allocation & Local Synthesis

1. Each agent receives an **avoidance credit** $c_i \in [0, 1]$ representing the fraction of $D$ it is *excused* from providing, so its assigned **burden target** is $\delta_i = (1 - c_i) D$.
2. Individual feasibility $\delta_i \le \Delta_i^{\max}$ induces a lower bound (**feasibility floor**) $c_{i,\min} = \max(0, 1 - \Delta_i^{\max}/D)$, while covering $D$ requires **budget balance** $\sum_{i=1}^N c_i = N - 1$. Whenever $D \le \beta$, the **surplus credit** $(N - 1) - \sum_i c_{i,\min} \ge 0$ is distributed by the chosen `AbstractMechanism` (e.g., `EvenSurplus` or `CapacitySplit`).
3. Credits are **held constant** across steps and recomputed only on discrete events: conflict onset ($D > 0$), held-target infeasibility, component membership change, or an previously inactive agent entering the conflict (`entry_low` / `entry_high` hysteresis).
4. Finally, each agent independently solves for the minimum-deviation control $u_i \in \mathcal{V}_i(x_i)$ delivering $A_i (u_i - u_{\text{nom},i}) \ge \delta_i$.

---

## 6. Interaction Graphs (`edge_rule`)

- **`edge_rule = "complete"`:** All active agents share a single global barrier $H$ and one shared credit budget.
- **`edge_rule = "envelope"`:** Agents form a dynamic **control-envelope interaction graph**. An undirected edge $(i, j)$ is added immediately whenever the worst-case pairwise control margin $m_{ij} < 0$, and dropped only after $m_{ij} \ge 0$ has held continuously for `edge_dwell` seconds (eliminating chattering). Single-agent barriers (obstacles, walls, uncontrolled intruders) attach strictly to their owning agent and never artificially bridge distant agents. Each connected component runs Stage 1 and Stage 2 independently.
