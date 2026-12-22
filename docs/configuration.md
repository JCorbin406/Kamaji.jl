# YAML Configuration & Built-in Types Reference

Kamaji uses three composable YAML file types—**Vehicle**, **Scenario**, and **Campaign**—resolved through `src/core/registry.jl`.

- Relative file paths inside any YAML file resolve **relative to that YAML file's directory**.
- Any mapping with a `type:` key constructs the registered `Base.@kwdef` Julia struct of that name and passes all other keys as keyword arguments. **Unknown or misspelled keys raise an error immediately.**

---

## 1. Vehicle YAML (`dynamics`, `category`)

Defines one vehicle class's dynamics and optional separation category (`passenger` or `delivery`):

```yaml
category: passenger     # optional: "passenger" | "delivery" (used by Separation barrier)
dynamics:
  type: DoubleIntegrator
  dim: 2
  a_max: 1.0
```

### Built-in Vehicle Presets (`configs/vehicles/`)

| File | Dynamics Type | Category | Description |
|---|---|---|---|
| `double_integrator.yaml` | `DoubleIntegrator` | — | 2D unit-acceleration point mass (`a_max = 1.0`) |
| `robotarium_unicycle.yaml` | `AugmentedUnicycle` | — | Georgia Tech Robotarium GRITSbot differential-drive robot (`v ∈ [0.01, 0.10] m/s`) |
| `nasa_quad.yaml` | `Quadrotor` | `passenger` | 2,593 kg 6-passenger eVTOL quadrotor (`V_init = 50.4 m/s`, Silva et al. 2018) |
| `delivery_quad.yaml` | `Quadrotor` | `delivery` | 20 kg package-delivery quadrotor (`V_init = 20.6 m/s`, Govindarajan & Sridharan 2020) |
| `lift_cruise.yaml` | `FixedWing` | `passenger` | 3,724 kg NASA electric Lift+Cruise aircraft in wing-borne cruise (`V_init = 57.6 m/s`) |
| `qbit.yaml` | `FixedWing` | `delivery` | 20 kg QBiT tailsitter aircraft in cruise flight (`V_init = 28.3 m/s`) |

---

## 2. Scenario YAML (`generator`, `vehicles`, `nominal`)

Maps local class names to vehicle YAML files, configures the `AbstractScenario` generator, and assigns either a single `nominal` controller to all classes or a per-class mapping:

```yaml
generator:
  type: Antipodal
  n_agents: 8
  radius: 0.85
  vehicle: unicycle
  goal_offset: 0.05
vehicles:
  unicycle: ../../configs/vehicles/robotarium_unicycle.yaml
nominal:
  type: UnicycleGoTo
  k_vel: 1.0
  k_theta: 2.0
  k_accel: 3.0
```

For heterogeneous fleets, `nominal:` maps each class name to its own controller:

```yaml
nominal:
  nasa_quad: {type: QuadGoTo, v_max: 50.4, kp: 0.070, kv: 0.34, ω_att: 1.5, k_f: 3.5}
  lift_cruise: {type: WingGoTo, V_cmd: 57.6, k_act: 3.4241, r: 4.1121}
```

---

## 3. Campaign YAML

| Key | Required | Default | Description |
|---|---|---|---|
| `name` | Yes | — | Short identifier used in the output folder name `<date>_<time>_<name>` |
| `group` | Yes | — | Logical subfolder under `runs/` (may contain slashes, e.g., `examples` or `study/sweeps`) |
| `description` | Yes | — | One-sentence summary recorded in `manifest.yaml` |
| `scenario` | Yes | — | Relative path to the Scenario YAML file |
| `filter` | Yes | — | `AbstractSafetyFilter` block (e.g., `{type: NoFilter}` or `{type: TwoStage, ...}`) |
| `sim` | Yes | — | `SimSettings` mapping (`dt`, `duration`, `substeps`, `integrator`, `log_every`, `stop_at_goal`, `goal_tol`) |
| `seed` | No | `1` | Master integer RNG seed |
| `seeds_per_case` | No | `1` | Number of paired random seeds executed per sweep case |
| `sweep` | No | — | Mapping of dotted config paths to lists of values (Cartesian product; mutually exclusive with `cases`) |
| `cases` | No | — | Explicit list of override dicts `[{"path.a": v1, ...}, ...]` (mutually exclusive with `sweep`) |
| `trace` | No | `"all"` | Trace retention policy: `"all"`, `"failures"`, or `"none"` |

### `sim:` (`SimSettings`) Fields

| Field | Default | Description |
|---|---|---|
| `dt` | *(required)* | Zero-order-hold control period [s] |
| `duration` | *(required)* | Maximum simulated time [s] |
| `substeps` | `1` | Continuous integration substeps per control period `dt` |
| `integrator` | `"rk4"` | `"rk4"` (4th-order Runge-Kutta) or `"euler"` (forward Euler) |
| `log_every` | `1` | Log states/controls/diagnostics every $k$-th control step (goal arrival steps are always logged) |
| `stop_at_goal` | `true` | Remove each agent upon entering its goal capture radius; end early once all agents arrive |
| `goal_tol` | `nothing` | Optional scalar capture radius override [m]; when omitted, uses `goal_tolerance(dyn)` (`5.0 m` default, `50.0 m` for `FixedWing`) |

---

## 4. Built-in Registered Types Reference

### Dynamics (`AbstractDynamics`)

| Type | State $x$ (`nx`) | Input $u$ (`nu`) | Admissible Set | Key Parameters |
|---|---|---|---|---|
| `DoubleIntegrator` | `[p; v]` (`2 * dim`) | `a` (`dim`) | Box `[-a_max, a_max]` | `dim = 2`, `a_max = 1.0` |
| `AugmentedUnicycle` | `[px, py, θ, v]` (`4`) | `[ω, a]` (`2`) | Velocity-CBF + turn box | `v_min = 0.01`, `v_max = 0.10`, `omega_max = 1.818`, `alpha_v = 4.0` |
| `Quadrotor` | `[p; v; vec(R); Ω; f; ḟ]` (`20`, NED) | `[f̈, M1, M2, M3]` (`4`) | 13–14 row `Polytope` | `m`, `J`, `a`, `c_tauf`, `f_max`, `f_min = 0`, `thrust_reserve = 0`, `V_max`, `tilt_max`, `az_min`, `az_max = Inf`, `kappa_f`, `kappa_tilt`, `kappa_az`, `kappa_V`, `V_init = 0`, `R_rotor = 0` |
| `FixedWing` | `[pn, pe, pd, V, ψ, γ, T, α, φ, Ṫ, α̇, φ̇]` (`12`, NED) | `[T̈, α̈, φ̈]` (`3`) | 10–11 row `Polytope` | `m`, `S`, `AR`, `CL0`, `CLa`, `CD0`, `K`, `P`, `alpha_stall`, `phi_max`, `V_min`, `V_max`, `gamma_min = -Inf`, `az_min`, `az_max = Inf`, `k_lim = 2.0`, `weighting = "flown"`, `kappa_V`, `kappa_gamma`, `kappa_az`, `V_init` |
| `ConstantVelocity` | `p` (`length(velocity)`) | none (`0`) | — | `velocity` (used for uncontrolled `Intruder` traffic) |

### Nominal Controllers (`AbstractNominal`)

| Type | Target Dynamics | Parameters |
|---|---|---|
| `GoalPD` | `DoubleIntegrator` | `kp = 0.5`, `kd = 1.2` |
| `UnicycleGoTo` | `AugmentedUnicycle` | `k_vel = 1.0`, `k_theta = 2.0`, `k_accel = 3.0` |
| `QuadGoTo` | `Quadrotor` | `kp = 0.3`, `kv = 0.8`, `v_max = 20.0`, `tilt_max = deg2rad(20)`, `az_max = 0.15*9.81`, `ω_att = 1.5`, `ζ_att = 1.0`, `yaw_hold = 20.0`, `k_f = 4.0` |
| `WingGoTo` | `FixedWing` | `V_cmd` *(required)*, `k_act = 2.0`, `r = 0.0` (when `r > 0`, outer gains derive automatically from cascade ratio `r`; when `r == 0`, uses explicit `k_ψ`, `k_h`, `γ_max`, `k_γ`, `k_V`) |

### Safety Barriers (`AbstractBarrier`)

| Type | Scope | Formula & Parameters |
|---|---|---|
| `Distance` | Pairwise | $h = \|p_i - p_j\|^2 - d_{\text{safe}}^2$; parameter: `d_safe` [m] |
| `Separation` | Pairwise (3D NED) | Radial ellipsoidal clearance $h = d - d/\sqrt{s}$ [m] enclosing NMAC (`passenger_R = 152.4`, `passenger_H = 30.48`) or sNMAC (`delivery_R = 15.24`, `delivery_H = 4.572`) |
| `NoFlyZone` | Single-agent obstacle | Horizontal cylinder clearance $h = \sqrt{(p_n - c_n)^2 + (p_e - c_e)^2} - r$ [m]; parameters: `center` (`[north, east]`), `radius` |
| `Wall` | Single-agent obstacle | Half-space clearance $h = n \cdot p + \text{offset}$ [m]; parameters: `normal` (unit vector into allowed region), `offset` |

### Safety Filters (`AbstractSafetyFilter`)

| Type | Parameters |
|---|---|
| `NoFilter` | Passes `u_nominal` directly to the plant with zero modification. |
| `TwoStage` | `barrier`, `mechanism`, `relative_degree = 2`, `kappa_pair = NaN` (or pair-type `kappa_qq`, `kappa_ww`, `kappa_wq`), `kappa_H`, `S_nom = 1.0` (or `h_sat = NaN` for $S_k = \kappa_k^{r-1} h_{\text{sat}}$), `lambda`, `entry_low = 0.01`, `entry_high = 0.05` (`0.0` disables), `edge_rule = "complete"` (`"complete"` or `"envelope"`), `edge_dwell = 1.0` [s] |

### Allocation Mechanisms (`AbstractMechanism`)

| Type | Rule & Parameters |
|---|---|
| `EvenSurplus` | Equal share of surplus above `c_min`, water-filled with upper cap $c_i \le 1$ (`cap = true`, default; `cap = false` for legacy uncapped formula) |
| `CapacitySplit` | Burden proportional to individual capacity: $\delta_i = D \, \Delta_i^{\max} / \beta$, i.e., $c_i = 1 - \Delta_i^{\max} / \beta$ |

### Scenario Generators (`AbstractScenario`)

| Type | Parameters |
|---|---|
| `Antipodal` | 2D/3D ring swap: `n_agents`, `radius`, `vehicle`, `dim = 2`, `goal_offset = 0.0`, `random_rotation = false` |
| `Waypoint` | Single-agent point-to-point with optional `aim`, `obstacles` list, and `intruders` list: `start`, `goal`, `vehicle` |
| `HeadOn` | Two-agent head-on encounter at `altitude` [m AGL]: `vehicle_a`, `vehicle_b`, `distance`, `offset = 0.0`, `altitude = 152.4`, optional `obstacles`, `intruders` |
| `AntipodalFleet` | Multi-class 3D fleet generator: `n_agents`, `fleet` (`{class: fraction}`), `layout = "ring"` (`ring`, `even_annulus`, `random_annulus`), `radius = 15000.0`, `r_min = 10000.0`, `altitude = 152.4`, `noise = 0.0`, `goal_offset = 0.001`, `spawn_kappa = 0.35`, `spawn_rd = 4` |
