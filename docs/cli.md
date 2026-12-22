# CLI & REPL Reference

All commands assume your working directory is the `Kamaji.jl` repository root.

---

## 1. Julia Simulation Commands

| Task | Command |
|---|---|
| Instantiate dependencies (first time) | `julia --project -e "using Pkg; Pkg.instantiate()"` |
| Run unit & regression test suite | `julia --project -e "using Pkg; Pkg.test()"` |
| Run a campaign across all CPU cores | `julia --project -t auto bin/sim.jl run <campaign.yaml>` |
| Attach a run note to `manifest.yaml` | `julia --project -t auto bin/sim.jl run <campaign.yaml> --note "baseline sweep"` |
| Write output folder to a custom directory | `julia --project -t auto bin/sim.jl run <campaign.yaml> --root /path/to/runs` |
| Run a custom plugin script | `julia --project -t auto examples/04_custom_extension/run.jl` |
| Memory-bounded long sweep | `julia --project -t 4 --heap-size-hint=3G bin/sim.jl run <campaign.yaml>` |

### Interactive Julia REPL API

```julia
using Kamaji

# Run a YAML campaign and receive the newly created output directory path
dir = run_campaign("examples/01_planar_swap/campaign.yaml"; note="interactive test")

# Load and inspect a campaign configuration without executing it
c = load_campaign("examples/03_heterogeneous_uam/campaign.yaml")

# Programmatically simulate one episode and compute summary metrics
trace   = simulate(agents, x0, safety_filter, SimSettings(dt=0.02, duration=20.0))
metrics = run_metrics(trace, agents)
```

---

## 2. Python Visualization Commands (`simviz`)

Activate your Python virtual environment (`source .venv/bin/activate` on macOS/Linux, `.\.venv\Scripts\Activate.ps1` on Windows PowerShell) after running `pip install -e viz`:

| Task | Command |
|---|---|
| List all recorded campaign executions | `simviz runs` |
| Filter executions by group | `simviz runs examples` |
| Open interactive Rerun 2D/3D viewer | `simviz view <run_folder> <run_id>` |
| Export portable `.rrd` recording | `simviz view <run_folder> <run_id> --save run1.rrd` |
| Render 2D planar or 3D debug GIF/MP4/PNG | `simviz animate <run_folder> <run_id> [out.gif\|out.mp4\|out.png] [--speed S] [--fps F]` |
| Render 1080p 3D presentation GIF/MP4/PNG | `simviz present <run_folder> <run_id...> [--out out.mp4] [--volumes] [--encounter] [--speed S] [--z-scale Z] [--title "..."]` |
| Render 4-angle synchronized engineering video | `simviz multiview <run_folder> <run_id> out.mp4 --title "..." [--speed S] [--z-scale Z]` |
| Render multi-panel comparison montage | `simviz montage out.mp4 --panel "Title|run_folder|run_ids[|volumes]" [--cols C]` |
| Show flags for any subcommand | `simviz <subcommand> --help` |

### Output Run Folder Layout

```text
runs/<group>/<yyyy-mm-dd>_<HHMM>_<name>/
├── manifest.yaml     # name, group, description, note, status, timestamps, git commit, thread count, ok/total runs
├── config/           # snapshot copies of the campaign, scenario, and vehicle YAML files
├── campaign.h5       # compressed HDF5 dataset (see HDF5 Data Format)
└── media/            # default destination for rendered videos and .rrd recordings
```

---

## 3. Documentation Commands

| Task | Command |
|---|---|
| Install MkDocs Material | `pip install "mkdocs<2" mkdocs-material` |
| Live-reload docs server (`http://127.0.0.1:8000`) | `mkdocs serve` |
| Strict link & build check (used in CI) | `mkdocs build --strict` |
