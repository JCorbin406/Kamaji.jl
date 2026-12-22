# Getting Started

This guide walks you from a fresh machine to running multi-agent simulations and rendering visualizations in **under 5 minutes**—even if you have never used Julia before.

---

## 1. Install Julia (1 minute)

Kamaji requires **Julia 1.10 or newer** (installed via the official [`juliaup`](https://github.com/JuliaLang/juliaup) version manager).

=== "Windows (PowerShell)"

    ```powershell
    winget install --id Julialang.Juliaup
    ```
    Close and reopen your terminal, then verify:
    ```powershell
    julia --version
    ```

=== "macOS / Linux"

    ```bash
    curl -fsSL https://install.julialang.org | sh
    ```
    Open a new shell (or source your profile), then verify:
    ```bash
    julia --version
    ```

!!! tip "New to Julia? Three concepts that make everything click"
    1. **`--project`**: Passing `--project` tells Julia to use the `Project.toml` environment in the `Kamaji.jl` directory (just like activating a virtual environment in Python).
    2. **`-t auto`**: Starts Julia with one worker thread per CPU core so parameter sweeps run in parallel automatically.
    3. **Just-In-Time (JIT) compilation**: The first simulation in a fresh command takes ~2–3 seconds while Julia compiles native machine code. Subsequent runs in the same Julia session execute in **milliseconds**—see [Staying in the Julia REPL](#5-fast-interactive-workflow-in-the-julia-repl) below.

---

## 2. Clone & Instantiate `Kamaji.jl`

```bash
git clone https://github.com/JCorbin406/Kamaji.jl.git
cd Kamaji.jl
julia --project -e "using Pkg; Pkg.instantiate()"
```

!!! note "Low-memory machines"
    If you are on a laptop with tight available RAM/swap during initial package precompilation, set `JULIA_NUM_PRECOMPILE_TASKS=1` first (`$env:JULIA_NUM_PRECOMPILE_TASKS = "1"` in PowerShell, or `export JULIA_NUM_PRECOMPILE_TASKS=1` in bash). Kamaji intentionally avoids heavy external solver packages so its footprint stays small.

Verify your installation by running the unit and regression test suite:

```bash
julia --project -e "using Pkg; Pkg.test()"
```

---

## 3. Install the Python Visualization Toolkit (`simviz`, Optional)

The Julia simulator has **zero Python runtime dependencies**—it writes standard HDF5 files (`campaign.h5`). To inspect runs interactively, load summary tables in Pandas, or render `.gif`/`.mp4` animations, install `viz/` into a Python 3.10+ virtual environment:

=== "Windows (PowerShell)"

    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e viz
    ```
    *(If PowerShell blocks script activation once, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)*

=== "macOS / Linux"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e viz
    ```

Verify the `simviz` CLI is available:

```bash
simviz --help
```

---

## 4. Run & Visualize Your First Simulation

Run **Example 1** (8 planar differential-drive unicycle robots swapping antipodal positions on a 0.85 m ring with `d_safe = 0.16 m`):

```bash
julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml
```

You will see output like:

```text
1 runs (1 cases × 1 seeds) on 8 threads → runs/examples/2026-12-22_1200_planar_swap
1/1 done
```

Every execution creates a **fresh, immutable run directory** under `runs/<group>/<timestamp>_<name>/` containing:

- `campaign.h5` — Summary metrics table, full state/control/diagnostic traces, and verbatim copies of all YAML configs used.
- `manifest.yaml` — Execution metadata (timestamps, status, git commit, thread count, wall time).
- `config/` — Snapshot copies of the campaign, scenario, and vehicle YAML files.

### List and visualize your run

List recent runs, newest first:

```bash
simviz runs
```

Render an animated GIF (uses Pillow—no external `ffmpeg` install required!):

```bash
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.gif
```

Or open the interactive 3D/2D **Rerun** telemetry viewer to scrub through trajectories, controls, and barrier values on a synchronized timeline:

```bash
simviz view runs/examples/<timestamp>_planar_swap 1
```

### Inspect the data in 4 lines of Python

```python
import simviz

summary = simviz.load_summary("runs/examples/<timestamp>_planar_swap")
print(summary[["status", "min_separation", "metric:min_h", "metric:time_to_goal"]])

run = simviz.load_run("runs/examples/<timestamp>_planar_swap", 1)
print(run.state["unicycle"].shape)   # (T, 8, 4) -> [px, py, θ, v]
```

---

## 5. Fast Interactive Workflow in the Julia REPL

When iterating on scenarios or tuning gains, start Julia **once** and run campaigns directly from the REPL so you never pay startup/JIT overhead twice:

```julia
julia --project -t auto
```

```julia
julia> using Kamaji

julia> dir = run_campaign("examples/01_planar_swap/campaign.yaml")

julia> dir2 = run_campaign("examples/02_quadrotor_nfz/campaign.yaml"; note="testing tighter obstacle clearance")
```

You can also bypass YAML entirely and construct simulations directly in Julia code:

```julia
using Kamaji

dyn = construct(Dict("type" => "DoubleIntegrator", "dim" => 2, "a_max" => 2.0))
nom = construct(Dict("type" => "GoalPD", "kp" => 1.0, "kd" => 1.8))

agents = [
    Agent("robot", dyn, nom, [ 2.0,  0.0]),
    Agent("robot", dyn, nom, [-2.0,  0.0]),
]
x0 = [
    [-2.0,  0.05, 0.0, 0.0],
    [ 2.0, -0.05, 0.0, 0.0],
]

sf = construct(Dict(
    "type" => "TwoStage",
    "barrier" => Dict("type" => "Distance", "d_safe" => 0.4),
    "mechanism" => Dict("type" => "EvenSurplus"),
    "kappa_pair" => 1.5,
    "kappa_H" => 1.0,
    "S_nom" => 1.0,
    "lambda" => 30.0,
))

trace = simulate(agents, x0, sf, SimSettings(dt=0.02, duration=8.0, goal_tol=0.05))
metrics = run_metrics(trace, agents; goal_tol=0.05)
println("Closest approach: ", round(trace.min_separation; digits=3), " m (d_safe = 0.4 m)")
```

---

## Next Steps

- Walk through all four built-in examples in **[Examples Walkthrough](tutorials/examples-walkthrough.md)**.
- Learn how to run multi-dimensional parameter sweeps in **[Running Experiments & Sweeps](tutorials/running-experiments.md)**.
- Build your own dynamics model, barrier, or allocation mechanism in **[Extend Kamaji in 20 Lines](tutorials/extending-kamaji.md)**.
