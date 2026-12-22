# Kamaji.jl

[![CI](https://github.com/JCorbin406/Kamaji.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JCorbin406/Kamaji.jl/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-indigo)](https://jcorbin406.github.io/Kamaji.jl/)
[![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia)](https://julialang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Kamaji.jl** is a general-purpose, modular simulation environment for **multi-agent safety-critical control**. Define dynamics, nominal controllers, safety barriers, safety filters, and resource-allocation mechanisms in compact Julia code, run multi-threaded parameter sweeps from declarative **YAML** configs into a single self-documenting **HDF5** file, and inspect or render results with the companion **Python `simviz` toolkit** (Rerun, PyVista, Matplotlib).

<p align="center">
  <img src="docs/assets/heterogeneous_uam.gif" alt="Heterogeneous 3D Urban Air Mobility Fleet" width="88%">
</p>

<p align="center">
  <img src="docs/assets/planar_swap.gif" alt="2D Multi-Robot Antipodal Swap" width="88%">
</p>

---

## 3-Command Quickstart

Requires **Julia 1.10+** ([install via `juliaup`](https://github.com/JuliaLang/juliaup)) and optional **Python 3.10+** for `simviz`:

```bash
# 1. Install Julia dependencies (and optional Python visualization CLI)
julia --project -e "using Pkg; Pkg.instantiate()"
pip install -e viz

# 2. Run an 8-robot 2D antipodal swap with cooperative safety filtering (< 1 s warm; ~15 s first-run JIT)
julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml

# 3. Render an animated GIF (or open the interactive 2D/3D Rerun viewer with `simviz view`)
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.gif
```

---

## Key Capabilities

- **Pluggable Architecture (`src/core/types.jl`):** Six clean abstract interfaces (`AbstractDynamics`, `AbstractNominal`, `AbstractBarrier`, `AbstractSafetyFilter`, `AbstractMechanism`, `AbstractScenario`) wired to YAML via `register!(MyType)`.
- **Automatic High-Order CBFs (`Jet4` + `ForwardDiff`):** Evaluates Lie derivatives up to relative degree 4 using stack-allocated Taylor jets in $O(N)$ per step (with a directional-derivative fallback for arbitrary relative degree)—**zero symbolic or hand-derived Lie derivatives**.
- **Box & Polytope Admissible Input Sets:** Exact closed-form synthesis for box-constrained actuators and built-in dense LP/QP solvers for state-dependent `Polytope` actuator/envelope constraints (zero heavy external solver dependencies).
- **Cooperative Resource-Allocation Filtering (`TwoStage`):** Smooth log-sum-exp barrier composition, feasibility-preserving decay adaptation, pluggable credit-allocation mechanisms (`EvenSurplus`, `CapacitySplit`), event-triggered reallocation, and dynamic control-envelope interaction graphs.
- **Reproducible Multi-Threaded Campaigns:** Cartesian `sweep:` grids or explicit `cases:` lists execute across all CPU threads with purpose-keyed paired RNG streams (`stream(seed, :purpose)`) and write one compressed `campaign.h5` embedding all source YAML files verbatim.

---

## Ready-to-Run Domain Examples (`examples/`)

| Example | Domain | Highlights | Command |
|---|---|---|---|
| [`examples/01_planar_swap`](examples/01_planar_swap/) | **2D Ground Robotics** | 8 differential-drive unicycles, Euclidean `Distance` barrier, `EvenSurplus` credit allocation | `julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml` |
| [`examples/02_quadrotor_nfz`](examples/02_quadrotor_nfz/) | **3D Rotorcraft** | 20-state $\mathrm{SO}(3)$ `Quadrotor`, relative-degree-4 HOCBFs, 14-row `Polytope` limits, 3 cylindrical `NoFlyZone`s | `julia --project -t auto bin/sim.jl run examples/02_quadrotor_nfz/campaign.yaml` |
| [`examples/03_heterogeneous_uam`](examples/03_heterogeneous_uam/) | **3D Heterogeneous UAM** | Mixed passenger & delivery `Quadrotor` + `FixedWing` fleet, ellipsoidal NMAC/sNMAC `Separation`, `envelope` graph | `julia --project -t auto bin/sim.jl run examples/03_heterogeneous_uam/campaign.yaml` |
| [`examples/04_custom_extension`](examples/04_custom_extension/) | **Custom Plugin (~20 Lines)** | Standalone `UnderwaterROV` with quadratic hydrodynamic drag registered externally and driven from YAML | `julia --project -t auto examples/04_custom_extension/run.jl` |

---

## Extend Kamaji in ~20 Lines

Add a brand-new nonlinear dynamics model in your own script without modifying `src/`—HOCBF differentiation and YAML deserialization work automatically:

```julia
using Kamaji, LinearAlgebra
import Kamaji: f, g, nx, nu, position, admissible, initial_state

Base.@kwdef struct UnderwaterROV <: AbstractDynamics
    mass::Float64 = 12.0
    drag::Float64 = 4.5
    thrust_max::Float64 = 24.0
end
register!(UnderwaterROV)   # immediately usable in YAML as `type: UnderwaterROV`

nx(::UnderwaterROV) = 4
nu(::UnderwaterROV) = 2
position(::UnderwaterROV, x) = x[1:2]
function f(d::UnderwaterROV, x)
    vx, vy = x[3], x[4]
    s = sqrt(vx^2 + vy^2 + 1e-12)
    [vx, vy, -d.drag * s * vx / d.mass, -d.drag * s * vy / d.mass]
end
g(d::UnderwaterROV, x) = [zeros(eltype(x), 2, 2); Matrix{eltype(x)}(I, 2, 2) ./ d.mass]
admissible(d::UnderwaterROV, x) = (fill(-d.thrust_max, 2), fill(d.thrust_max, 2))
initial_state(::UnderwaterROV, p, goal) = [p; 0.0; 0.0]
```

See **[Extend Kamaji in 20 Lines](https://jcorbin406.github.io/Kamaji.jl/tutorials/extending-kamaji/)** for complete templates covering all six plugin interfaces.

---

## Documentation

Full documentation, beginner Julia guides, experiment sweep tutorials, and HDF5 data schemas live in [`docs/`](docs/index.md) (hosted at **[jcorbin406.github.io/Kamaji.jl](https://jcorbin406.github.io/Kamaji.jl/)**), or browse locally with:

```bash
pip install "mkdocs<2" mkdocs-material
mkdocs serve
```

## Testing

```bash
julia --project -e "using Pkg; Pkg.test()"
```

## Citation & License

Released under the [MIT License](LICENSE). If you use **Kamaji.jl** in published research, please cite it via GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)).

> *Looking for the legacy `v0.x` Python prototype? See the archived repository at [`JCorbin406/Kamaji`](https://github.com/JCorbin406/Kamaji).*
