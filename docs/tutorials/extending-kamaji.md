# Extend Kamaji in 20 Lines

Every modular piece of Kamaji is a plain Julia struct that subtypes one of **six abstract interfaces** and calls `register!(MyType)`. You **do not need to fork or edit `src/`**—define your type in your own script or package, call `register!`, and reference `type: MyType` directly in YAML (or pass your struct directly to `simulate`).

| Abstract Interface | Purpose | Required Methods |
|---|---|---|
| [`AbstractDynamics`](#1-custom-dynamics-abstractdynamics) | Control-affine vehicle/robot physics $\dot{x} = f(x) + g(x)u$ | `nx`, `nu`, `position`, `f`, `g`, `admissible`, `initial_state` |
| [`AbstractNominal`](#2-custom-nominal-controller-abstractnominal) | Goal/trajectory tracking controller | `u_nominal(nom, dyn, x, goal, t)` |
| [`AbstractBarrier`](#3-custom-safety-barrier-abstractbarrier) | Pairwise or obstacle safety constraint $h \ge 0$ | `h(b, pi, pj)` / `h(b, ai, aj, pi, pj)` or `h(b, p)` |
| [`AbstractMechanism`](#4-custom-allocation-mechanism-abstractmechanism) | Stage-2 avoidance-credit allocation rule | `allocate(m, c_min, ctx)` |
| [`AbstractSafetyFilter`](#5-custom-safety-filter-abstractsafetyfilter) | Maps nominal controls to safe controls | `apply_filter!(sf, agents, obstacles, intruders, xI, x, unom, t, active)` |
| [`AbstractScenario`](#6-custom-scenario-generator-abstractscenario) | Procedural initial conditions, obstacles, intruders | `generate(s, vehicles, seed)` |

!!! important "Two golden rules when extending Kamaji"
    1. **Import interface functions before adding methods:** In Julia, write `import Kamaji: f, g, nx, nu, position, admissible, initial_state` (or qualify as `Kamaji.f(...)`) so your methods extend Kamaji's dispatch table rather than creating a separate local function.
    2. **Keep `f(d, x)` and `h(b, ...)` element-type generic:** Kamaji propagates Taylor jets (`Jet4`) and `ForwardDiff.Dual` numbers through `f` and `h` to compute HOCBF Lie derivatives automatically. Avoid hardcoding `Float64` containers inside `f` or `h` (e.g., use `zeros(eltype(x), ...)` or array literals `[...]`, and guard `sqrt(v^2 + 1e-12)` if differentiating at $v = 0$).

---

## 1. Custom Dynamics (`AbstractDynamics`)

### A. Box-Constrained Nonlinear Dynamics (~20 Lines)

Here is the complete nonlinear `UnderwaterROV` model from [`examples/04_custom_extension/run.jl`](https://github.com/JCorbin406/Kamaji.jl/blob/main/examples/04_custom_extension/run.jl) with quadratic hydrodynamic drag:

```julia
using Kamaji, LinearAlgebra
import Kamaji: f, g, nx, nu, position, admissible, initial_state

Base.@kwdef struct UnderwaterROV <: AbstractDynamics
    mass::Float64 = 12.0
    drag::Float64 = 4.5
    thrust_max::Float64 = 18.0
end
register!(UnderwaterROV)

nx(::UnderwaterROV) = 4
nu(::UnderwaterROV) = 2
position(::UnderwaterROV, x) = x[1:2]
function f(d::UnderwaterROV, x)
    vx, vy = x[3], x[4]
    speed = sqrt(vx * vx + vy * vy + 1e-12)
    [vx, vy, -d.drag * speed * vx / d.mass, -d.drag * speed * vy / d.mass]
end
g(d::UnderwaterROV, x) = [zeros(eltype(x), 2, 2); Matrix{eltype(x)}(I, 2, 2) ./ d.mass]
admissible(d::UnderwaterROV, x) = (fill(-d.thrust_max, 2), fill(d.thrust_max, 2))
initial_state(::UnderwaterROV, p, goal) = [p; 0.0; 0.0]
```

Now any vehicle YAML can instantiate it by name and validate every field automatically:

```yaml
dynamics:
  type: UnderwaterROV
  mass: 15.0
  drag: 5.0
  thrust_max: 24.0
```

### B. State-Dependent `Polytope` Admissible Sets (Actuator + Envelope Limits)

When a vehicle has coupled actuator limits or state limits (such as maximum speed, bank angle, or load factor), return a `Polytope(C, rhs, nhard, w, soft_names, ρ)` representing $\{u : C u \ge d_{\text{rhs}}\}$:

- The first `nhard` rows are **hard actuator limits** (never relaxed).
- Remaining rows are **soft state-limit CBF chains** with slack weights `w` (relaxed by minimal weighted slack only if the intersection becomes empty) and names `soft_names`.
- `ρ` is the vector of natural input scales used to weight nominal projection and local QP synthesis.

You can convert any smooth state constraint $\ell(x) \ge 0$ of relative degree $r$ into a half-space row $a^\top u \ge b$ in **one line** using `Kamaji.chain_row(d, ℓ, x, r, κ)`:

```julia
function admissible(d::UnderwaterROV, x)
    # 4 hard thruster box rows: u_1 >= -Tmax, -u_1 >= -Tmax, u_2 >= -Tmax, -u_2 >= -Tmax
    T = d.thrust_max
    C_hard = [1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0]
    rhs_hard = [-T, -T, -T, -T]

    # 1 soft speed-limit CBF row: ℓ(x) = v_max^2 - (vx^2 + vy^2) >= 0 (relative degree 1, gain κ = 2.0)
    v_max = 1.5
    a_spd, b_spd = Kamaji.chain_row(d, z -> v_max^2 - (z[3]^2 + z[4]^2), x, 1, 2.0)

    C = vcat(C_hard, a_spd')
    rhs = vcat(rhs_hard, b_spd)
    Polytope(C, rhs, 4, [1.0 / (2.0 * v_max^2)], ["speed_limit"], [2T, 2T])
end
```

### Optional `AbstractDynamics` Hooks

| Optional Method | Default | When to Override |
|---|---|---|
| `goal_tolerance(d)` | `5.0` [m] | Set per-class capture radius for `stop_at_goal` (e.g., `0.05` for tabletop robots, `50.0` for fixed-wing aircraft). |
| `project_state(d, x)` | `x` | Project state back onto a manifold after each integration step (e.g., $\mathrm{SO}(3)$ rotation matrix orthonormalization). |
| `attitude(d, x)` | `nothing` | Return a $3 \times 3$ body-to-world rotation matrix so `simviz` orients 3D vehicle meshes. |
| `state_names(d)` | `["x1", ...]` | Human-readable state labels saved to HDF5 and used as plot titles in `simviz`. |
| `input_names(d)` | `["u1", ...]` | Human-readable control labels saved to HDF5. |

---

## 2. Custom Nominal Controller (`AbstractNominal`)

Nominal controllers dispatch on **both** the controller type and the dynamics type, allowing one scenario to pair different controllers with different vehicle classes:

```julia
import Kamaji: u_nominal

Base.@kwdef struct ROVGoTo <: AbstractNominal
    kp::Float64 = 6.0
    kd::Float64 = 10.0
end
register!(ROVGoTo)

function u_nominal(n::ROVGoTo, d::UnderwaterROV, x, goal, t)
    u = n.kp .* (goal - x[1:2]) .- n.kd .* x[3:4]
    clamp.(u, -d.thrust_max, d.thrust_max)
end
```

---

## 3. Custom Safety Barrier (`AbstractBarrier`)

Because `TwoStage` differentiates barriers automatically through the dynamics, **you only write $h$ itself** ($h \ge 0$ is safe; returning clearance in metres keeps scaling intuitive across mixed constraints).

### Pairwise Agent–Agent Barrier

```julia
import Kamaji: h

Base.@kwdef struct EllipticCylinder <: AbstractBarrier
    rx::Float64 = 2.0
    ry::Float64 = 1.0
end
register!(EllipticCylinder)

# Simple position-only form:
function h(b::EllipticCylinder, pi, pj)
    dx, dy = pi[1] - pj[1], pi[2] - pj[2]
    s = sqrt((dx / b.rx)^2 + (dy / b.ry)^2 + 1e-12)
    d = hypot(dx, dy)
    d - d / s
end
```

*(If your pairwise clearance depends on agent metadata such as `ai.category` or vehicle size, implement the 5-argument method `h(b::MyBarrier, ai, aj, pi, pj)` instead—see `src/barriers/separation.jl`.)*

### Single-Agent Obstacle Barrier

Implement the 2-argument `h(b::MyObstacle, p)` and list it under `obstacles:` in a `Waypoint` or `HeadOn` scenario (or return it from `obstacles(s::MyScenario)`):

```julia
Base.@kwdef struct BoxKeepOut <: AbstractBarrier
    center::Vector{Float64} = [0.0, 0.0]
    half_extents::Vector{Float64} = [1.0, 1.0]
    smooth_k::Float64 = 10.0
end
register!(BoxKeepOut)

function h(b::BoxKeepOut, p)
    # Smooth inner-safe under-approximation of max(|dx| - hx, |dy| - hy):
    # subtracting log(2)/k ensures h(p) <= max(q1, q2) everywhere, so h(p) >= 0 strictly excludes the box.
    q1 = abs(p[1] - b.center[1]) - b.half_extents[1]
    q2 = abs(p[2] - b.center[2]) - b.half_extents[2]
    m = max(q1, q2)
    m + (log(exp(b.smooth_k * (q1 - m)) + exp(b.smooth_k * (q2 - m))) - log(2.0)) / b.smooth_k
end
```

---

## 4. Custom Allocation Mechanism (`AbstractMechanism`)

In `TwoStage`, Stage 1 computes the collective safety deficit $D$, per-agent capacities $\Delta_i^{\max}$, collective capacity $\beta = \sum_i \Delta_i^{\max}$, and feasibility floors $c_{i,\min} = \max(0, 1 - \Delta_i^{\max}/D)$.

A custom mechanism implements `allocate(m, c_min, ctx)` and returns a credit vector $c \in \mathbb{R}^N$ satisfying:

- **Individual rationality (feasibility):** $c_{i,\min} \le c_i \le 1$ (so agent $i$'s assigned burden $(1 - c_i)D$ neither exceeds its capacity $\Delta_i^{\max}$ nor goes negative).
- **Budget balance:** $\sum_{i=1}^N c_i = N - 1$ (so assigned burdens sum to $D$).

Here is a complete **priority-weighted surplus mechanism** in 18 lines:

```julia
import Kamaji: allocate

Base.@kwdef struct WeightedSurplus <: AbstractMechanism
    weights::Vector{Float64} = Float64[]   # higher weight => receives more credit (less burden)
end
register!(WeightedSurplus)

function allocate(m::WeightedSurplus, c_min, ctx)
    N = length(c_min)
    c = clamp.(c_min, 0.0, 1.0)
    w = isempty(m.weights) ? ones(N) : copy(m.weights[1:N])
    rem = (N - 1) - sum(c)
    free = c .< 1.0 - 1e-12
    while rem > 1e-12 && any(free)
        w_sum = sum(w[i] for i in 1:N if free[i])
        shares = [free[i] ? rem * (w[i] / w_sum) : 0.0 for i in 1:N]
        hit_cap = any(i -> free[i] && c[i] + shares[i] >= 1.0, 1:N)
        for i in 1:N
            free[i] || continue
            if hit_cap && c[i] + shares[i] >= 1.0
                rem -= 1.0 - c[i]; c[i] = 1.0; free[i] = false
            elseif !hit_cap
                c[i] += shares[i]
            end
        end
        hit_cap || break
    end
    return c
end
```

---

## 5. Custom Safety Filter (`AbstractSafetyFilter`)

Want to benchmark your own centralized QP, decentralized CBF, velocity-obstacle controller, or RL shield against `TwoStage` on the exact same scenarios and metrics? Subtype `AbstractSafetyFilter` and implement `apply_filter!`:

```julia
import Kamaji: apply_filter!

Base.@kwdef struct ClampedNominalFilter <: AbstractSafetyFilter
    gain_scale::Float64 = 1.0
end
register!(ClampedNominalFilter)

function apply_filter!(sf::ClampedNominalFilter, agents, obstacles, intruders, xI, x, unom, t, active)
    N = length(agents)
    u = Vector{Vector{Float64}}(undef, N)
    for i in 1:N
        if !active[i]
            u[i] = fill(NaN, Kamaji.nu(agents[i].dyn))
            continue
        end
        adm = Kamaji.admissible(agents[i].dyn, x[i])
        u_scaled = sf.gain_scale .* unom[i]
        u[i] = adm isa Tuple ? clamp.(u_scaled, adm[1], adm[2]) : u_scaled
    end
    # Return (applied_inputs, per_step_diagnostics_dict)
    # Note: global diag keys must remain consistent across all steps!
    diag = Dict{String,Vector{Float64}}("active_count" => [Float64(count(active))])
    return u, diag
end
```

---

## 6. Custom Scenario Generator (`AbstractScenario`)

Subtype `AbstractScenario` and implement `generate(s, vehicles, seed)` returning `(agents, x0)`. Always draw random numbers from `stream(seed, :purpose)` for deterministic pairing across sweeps:

```julia
import Kamaji: generate, obstacles

Base.@kwdef struct CrossingLanes <: AbstractScenario
    n_per_lane::Int = 3
    spacing::Float64 = 0.6
    jitter::Float64 = 0.05
    vehicle::String = "unicycle"
end
register!(CrossingLanes)

function generate(s::CrossingLanes, vehicles, seed)
    rng = stream(seed, :jitter)
    dyn = vehicles[s.vehicle].dyn
    agents, x0 = Agent[], Vector{Float64}[]
    # Eastbound lane
    for k in 1:s.n_per_lane
        start = [-1.5 - (k - 1) * s.spacing, (2rand(rng) - 1) * s.jitter]
        goal  = [ 1.5 + (s.n_per_lane - k) * s.spacing, 0.0]
        push!(agents, agent(vehicles, s.vehicle, goal))
        push!(x0, Kamaji.initial_state(dyn, start, goal))
    end
    # Northbound lane
    for k in 1:s.n_per_lane
        start = [(2rand(rng) - 1) * s.jitter, -1.5 - (k - 1) * s.spacing]
        goal  = [0.0,  1.5 + (s.n_per_lane - k) * s.spacing]
        push!(agents, agent(vehicles, s.vehicle, goal))
        push!(x0, Kamaji.initial_state(dyn, start, goal))
    end
    return agents, x0
end
```
