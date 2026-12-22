# Running Experiments & Parameter Sweeps

Kamaji is built around **reproducible computational experiments**: you describe *what* to test in declarative YAML files, execute hundreds or thousands of runs across all CPU threads, and get back **one self-documenting HDF5 file** containing summary metrics, trajectories, and verbatim copies of every configuration file that produced them.

---

## 1. The Three-File Configuration Hierarchy

Separating vehicle physics, scenario geometry, and experiment sweeps lets you mix and match components without duplicating parameters:

1. **Vehicle YAML** (`dynamics`, optional `category`) — Physical parameters and actuator/envelope limits of one vehicle class.
2. **Scenario YAML** (`generator`, `vehicles`, `nominal`) — Initial/goal geometry, obstacles, intruders, which vehicle files participate, and their nominal controllers.
3. **Campaign YAML** (`name`, `group`, `description`, `scenario`, `filter`, `sim`, optional `sweep` or `cases`) — The safety filter, timestep/duration, seed count, and parameter variations.

!!! info "Relative paths & strict key checking"
    - File paths inside any YAML file are resolved **relative to that YAML file's own folder**.
    - Every `type:` block maps directly to a `Base.@kwdef` Julia struct, so **a typo in any parameter name raises an immediate error** instead of silently falling back to a default.

---

## 2. Grid Parameter Sweeps (`sweep:`)

To test a Cartesian product of parameters, add a `sweep:` block mapping **dotted paths** into the merged configuration to lists of values:

```yaml
name: mechanism_and_density_sweep
group: my_study/sweeps
description: "Compare EvenSurplus vs CapacitySplit across fleet sizes N = 4, 8, 12 with 5 paired seeds per condition."
scenario: ../01_planar_swap/scenario.yaml
filter:
  type: TwoStage
  barrier: {type: Distance, d_safe: 0.16}
  mechanism: {type: EvenSurplus}
  relative_degree: 2
  kappa_pair: 1.0
  kappa_H: 1.0
  S_nom: 1.0
  lambda: 60.0
sim:
  dt: 0.033
  duration: 45.0
  stop_at_goal: true
  goal_tol: 0.03
seed: 42
seeds_per_case: 5
trace: all
sweep:
  filter.mechanism.type: [EvenSurplus, CapacitySplit]
  scenario.generator.n_agents: [4, 8, 12]
```

This single file defines $2 \times 3 = 6$ **cases** $\times\ 5$ **seeds** $= 30$ runs, all executed in parallel via:

```bash
julia --project -t auto bin/sim.jl run my_sweep.yaml --note "Initial mechanism scaling study"
```

### How Dotted Paths Address Nested Configs

When Kamaji loads a campaign, it inlines the scenario YAML under `scenario` and each vehicle YAML under `scenario.vehicles.<class_name>`. You can therefore sweep **any** parameter at any depth:

| Dotted Path Example | What It Sweeps |
|---|---|
| `filter.mechanism.type` | Switches between `EvenSurplus`, `CapacitySplit`, or your custom mechanism |
| `filter.lambda` | Log-sum-exp composition sharpness $\lambda$ |
| `sim.dt` | Control period $\Delta t$ [s] |
| `scenario.generator.n_agents` | Number of agents $N$ |
| `scenario.nominal.kp` | Proportional gain (single nominal) or `scenario.nominal.nasa_quad.kp` (per-class nominal) |
| `scenario.vehicles.unicycle.dynamics.v_max` | Top speed inside the `unicycle` vehicle YAML |

---

## 3. Explicit Case Lists (`cases:`) for Latin-Hypercube / Custom Designs

When running random parameter samples, Latin-hypercube designs, or hand-picked operating points where a full Cartesian product would explode combinatorially, use `cases:` instead of `sweep:` (giving both is an error):

```yaml
cases:
  - {"filter.kappa_pair": 0.8, "filter.lambda": 40.0, "filter.mechanism.type": EvenSurplus}
  - {"filter.kappa_pair": 1.2, "filter.lambda": 80.0, "filter.mechanism.type": EvenSurplus}
  - {"filter.kappa_pair": 1.2, "filter.lambda": 80.0, "filter.mechanism.type": CapacitySplit}
```

*(Note: Every dictionary in `cases:` should override the same set of dotted keys so the summary table has uniform sweep columns.)*

---

## 4. Paired Random Seeds & Independent Purpose Streams

Fair A/B comparisons require that **Case 1 (e.g., `EvenSurplus`) and Case 2 (e.g., `CapacitySplit`) face the exact same initial conditions and perturbations**.

Kamaji guarantees this at two levels:

1. **Paired per-case seeds:** `seeds_per_case: K` derives $K$ run seeds from the campaign's master `seed` and reuses those **exact same $K$ seeds** for every case in `sweep` or `cases`. Thus run $k$ of Case A and run $k$ of Case B are strictly paired.
2. **Purpose-keyed RNG streams (`stream(seed, :purpose)`):** Inside a run, each random draw (e.g., `:permutation`, `:noise`, `:radii`, `:angles`) hashes its symbol via FNV-1a into an independent `Xoshiro` stream. Turning `noise: 0.0` on or off changes *only* altitude perturbations without shifting vehicle slot assignments or radii.

---

## 5. Scaling to Large Monte Carlo Campaigns (1,000+ Runs)

Full state and diagnostic traces for 10,000 runs of 32 3D vehicles can occupy gigabytes, whereas scalar summary metrics take kilobytes. Control storage via the `trace:` policy:

- `trace: all` *(default)* — Save full time-series arrays for every run (best for demos, visualizations, and small sweeps).
- `trace: failures` — Save summary metrics for *every* run, and keep full time-series traces **only for runs that threw an error** (ideal for debugging large sweeps).
- `trace: none` — Save only `/summary` metrics and `/meta` provenance (ideal for 10,000-run Monte Carlo statistics and gain-tuning sweeps).

For long multi-hour sweeps on memory-constrained machines, cap thread count and give Julia's garbage collector a heap hint:

```bash
julia --project -t 4 --heap-size-hint=3G bin/sim.jl run large_monte_carlo.yaml
```

You can also direct output run folders to an external data drive with `--root`:

```bash
julia --project -t auto bin/sim.jl run large_monte_carlo.yaml --root /mnt/data/kamaji_runs
```

---

## 6. Analyzing Campaign Results in Python & Julia

### Python (`simviz` + Pandas)

```python
import simviz

# 1. Load one row per run (indexed by run_id = 1..M)
df = simviz.load_summary("runs/my_study/sweeps/<timestamp>_mechanism_and_density_sweep")

# Inspect pass rate, minimum barrier clearance, and arrival times grouped by mechanism & N
grouped = df.groupby(["filter.mechanism.type", "scenario.generator.n_agents"]).agg(
    n_ok=("status", lambda s: (s == "ok").sum()),
    worst_min_h=("metric:min_h", "min"),
    mean_time_to_goal=("metric:time_to_goal", "mean"),
    max_deviation=("metric:max_deviation", "max"),
)
print(grouped)

# 2. Pull full trajectories & filter diagnostics for a specific run_id
run = simviz.load_run("runs/my_study/sweeps/<timestamp>_mechanism_and_density_sweep", run_id=1)
t = run.time                          # (T,)
P = run.positions()                   # (T, N, dim) across all agent classes
H = run.diag["H"][:, 0]               # (T,) composed global barrier
D = run.diag["D"][:, 0]               # (T,) Stage-1 safety deficit
credits = run.diag["c"]               # (T, N) Stage-2 avoidance credits
```

### Julia (`HDF5.jl`)

```julia
using HDF5

h5open("runs/examples/<timestamp>_planar_swap/campaign.h5", "r") do f
    statuses = read(f["summary/status"])
    min_hs   = read(f["summary/metric:min_h"])
    t        = read(f["runs/000001/time"])
    # Note: Julia stores arrays column-major as (nx, N_class, T)
    X        = read(f["runs/000001/state/unicycle"])
    println("Runs: ", length(statuses), ", min_h = ", minimum(min_hs), ", state size = ", size(X))
end
```
