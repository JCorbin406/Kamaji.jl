# Kamaji.jl

**Kamaji.jl** is a general-purpose, modular simulation environment for **multi-agent safety-critical control**. It combines a fast, multi-threaded **Julia simulation core** with declarative **YAML experiment campaigns**, single-file **HDF5 provenance logging**, and a **Python visualization toolkit (`simviz`)** powered by Rerun, PyVista, and Matplotlib.

![Heterogeneous 3D UAM Fleet](assets/heterogeneous_uam.gif)

![2D Multi-Robot Antipodal Swap](assets/planar_swap.gif)

---

## Why Kamaji?

- **Pluggable by Multiple Dispatch:** Every component—dynamics, nominal controller, safety barrier, safety filter, allocation mechanism, and scenario generator—is a compact Julia struct implementing a 1-to-7 method interface and registered via `register!(MyType)`. Adding a new robot model or control law never touches the simulation loop.
- **Zero Hand-Derived Lie Derivatives:** High-Order Control Barrier Functions (HOCBFs) are differentiated automatically through nonlinear control-affine dynamics ($\dot{x} = f(x) + g(x)u$) using stack-allocated order-4 Taylor jets (`Jet4`, $O(N)$ per step) with a `ForwardDiff` directional-derivative fallback for arbitrary relative degree.
- **Box & Polytope Admissible Sets:** Supports simple actuator boxes $(u_{\min}, u_{\max})$ with exact closed-form local synthesis as well as state-dependent `Polytope` admissible sets combining hard actuator limits with soft state-envelope CBF chains (solved via lightweight built-in dense LP/QP routines—no heavy solver dependencies).
- **Reproducible Multi-Threaded Campaigns:** One YAML file specifies a scenario, filter, and parameter sweep (`sweep` grid or `cases` list). Independent `(case, seed)` runs execute concurrently across all CPU threads and stream into a single compressed `campaign.h5` file that embeds every input YAML verbatim.
- **Domain-Agnostic Core, Aerospace-Grade Showcase:** Equally at home simulating 2D differential-drive ground robots, underwater ROVs with hydrodynamic drag, 3D rigid-body $\mathrm{SO}(3)$ quadrotors, or heterogeneous 3D Urban Air Mobility (UAM) fleets mixing rotorcraft and fixed-wing eVTOLs at relative degree 4.

---

## End-to-End Architecture

```mermaid
flowchart LR
    subgraph Config["Declarative YAML"]
        V["Vehicle YAML<br/>(Dynamics)"]
        S["Scenario YAML<br/>(Generator + Nominal)"]
        C["Campaign YAML<br/>(Filter + Sim + Sweep)"]
        V --> S --> C
    end

    subgraph Core["Julia Simulation Core (Multi-Threaded)"]
        R["Type Registry<br/>register!(T)"]
        G["Scenario Generator<br/>stream(seed, :purpose)"]
        L["Step Loop (RK4 / Euler)<br/>Nominal → Safety Filter → Dynamics"]
        C --> R --> G --> L
    end

    subgraph Output["Immutable Run Folder"]
        H["campaign.h5<br/>(Summary + Traces + Verbatim YAMLs)"]
        M["manifest.yaml<br/>+ config/ copies"]
        L --> H
        L --> M
    end

    subgraph Viz["Python Visualization (simviz)"]
        P1["simviz view<br/>(Interactive Rerun 2D/3D)"]
        P2["simviz animate<br/>(2D Planar & 3D Debug GIF/MP4)"]
        P3["simviz present / multiview<br/>(1080p PyVista 3D Renders)"]
        P4["Python / Pandas API<br/>load_summary & load_run"]
        H --> P1
        H --> P2
        H --> P3
        H --> P4
    end
```

---

## Quick Navigation

| Goal | Start Here |
|---|---|
| **Install Julia, run your first simulation, and view it in 5 minutes** | [Getting Started](getting-started.md) |
| **Explore the 4 ready-to-run examples (2D robots, 3D quadrotors, heterogeneous UAM, custom ROV)** | [Examples Walkthrough](tutorials/examples-walkthrough.md) |
| **Run multi-parameter sweeps, paired-seed Monte Carlo studies, and analyze HDF5 data** | [Running Experiments & Sweeps](tutorials/running-experiments.md) |
| **Implement your own dynamics, controller, barrier, filter, or mechanism in ~20 lines** | [Extend Kamaji in 20 Lines](tutorials/extending-kamaji.md) |
| **Render animations, interactive 3D dashboards, and presentation videos** | [Visualization Guide (`simviz`)](tutorials/visualization.md) |
| **Understand the math behind `TwoStage`, Taylor-jet HOCBFs, and polytope synthesis** | [Architecture & Concepts](concepts.md) |
| **Look up YAML keys, built-in types, CLI flags, or HDF5 dataset shapes** | [YAML Configuration](configuration.md) · [CLI Reference](cli.md) · [HDF5 Format](data-format.md) |

---

## Legacy Python Prototype (`v0.x`)

Looking for the earlier Python-only prototype of Kamaji? It remains archived at [`github.com/JCorbin406/Kamaji`](https://github.com/JCorbin406/Kamaji). **`Kamaji.jl` (`v1.0.0+`)** is the canonical, actively maintained platform.
