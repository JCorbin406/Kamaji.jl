# Visualization Guide (`simviz`)

The Python `simviz` package (`viz/simviz`) reads `campaign.h5` files produced by Kamaji and provides **interactive 2D/3D telemetry inspection**, **animated debug plots**, and **1080p presentation renders**.

---

## Overview of `simviz` Commands

| Command | Best For | Renderer | Output Formats |
|---|---|---|---|
| `simviz runs` | Listing completed/running campaigns, newest first | Terminal table | Console |
| `simviz view` | Interactive debugging of states, controls, and filter diagnostics on a synced timeline | [Rerun](https://rerun.io) | Live viewer or `.rrd` file |
| `simviz animate` | 2D planar multi-agent swaps **or** 3D vehicle chase/fleet debug animations | Matplotlib | `.gif`, `.mp4`, `.png` |
| `simviz present` | Clean perspective renders of 3D flights over a receding ground grid | PyVista | `.mp4`, `.gif`, `.png` |
| `simviz multiview` | Synchronized 4-panel engineering view (3D overview, true-scale close-up, plan, side) | PyVista | `.mp4` |
| `simviz montage` | Tiling multiple runs/scenarios side-by-side on a shared clock (1920×1080) | PyVista | `.mp4` |

Every command accepts **either** a run directory (`runs/examples/2026-12-22_1200_planar_swap`) **or** the path to its `campaign.h5` file directly.

---

## 1. Browsing Campaign Runs (`simviz runs`)

```bash
simviz runs                  # list all executions under runs/
simviz runs examples         # filter to a specific group
simviz runs --root /my/runs  # inspect an alternate runs directory
```

---

## 2. Interactive Telemetry Dashboard (`simviz view`)

Opens an interactive Rerun dashboard displaying 2D or 3D trajectories, safety spheres or oriented 3D vehicle meshes (`Quadrotor`, `FixedWing`), obstacles, and synchronized time-series plots of every state, input, model limit, and safety-filter diagnostic (`H`, `D`, `beta`, `omega_star`, `c`, `Delta_max`):

```bash
simviz view runs/examples/<timestamp>_planar_swap 1
simviz view runs/examples/<timestamp>_heterogeneous_uam 1
```

Working over SSH or want to share an interactive recording with a colleague? Save a self-contained `.rrd` file:

```bash
simviz view runs/examples/<timestamp>_heterogeneous_uam 1 --save uam_run1.rrd
rerun uam_run1.rrd
```

---

## 3. 2D Planar & 3D Debug Animations (`simviz animate`)

`simviz animate` automatically adapts to the spatial dimension of the run:

- **2D planar runs (`dim == 2`):** Renders an equal-aspect 2D arena with true-scale `d_safe / 2` safety discs, heading indicators, pairwise separation distance vs. $d_{\text{safe}}$, and Stage-2 credit allocation $c_i(t)$.
- **3D single-agent runs (or `--agent K`):** Renders a 3D chase camera tracking the oriented vehicle mesh alongside a top-down map and physical envelope/rotor telemetry panels.
- **3D multi-agent runs:** Renders a fleet map (with automatic violation halos if any pair ever breaches $h < 0$), minimum separation barrier $h(t)$, and altitude profiles.

```bash
# 2D GIF (uses Pillow — works out of the box without FFmpeg!)
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.gif

# 2D static summary figure (.png)
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.png

# 3D single-agent debug dashboard video (.mp4 requires ffmpeg on PATH, or use .gif)
simviz animate runs/examples/<timestamp>_quadrotor_nfz 1 --speed 4 quad_debug.gif
```

---

## 4. 3D Presentation Renders (`simviz present`)

`simviz present` uses off-screen PyVista supersampling (`1920 × 1080`) to produce clean perspective visuals with shaded aircraft models, translucent cylindrical `NoFlyZone` volumes, translucent `Wall` corridors, ground tracks, and a single minimal telemetry readout.

```bash
# Single vehicle past no-fly zones
simviz present runs/examples/<timestamp>_quadrotor_nfz 1 \
    --speed 6 --z-scale 2 \
    --title "Quadrotor No-Fly-Zone Avoidance" \
    --out quad_nfz.mp4

# Heterogeneous fleet with half-size separation ellipsoids (--volumes)
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 \
    --volumes --speed 18 --z-scale 3 \
    --title "Heterogeneous UAM Fleet (CapacitySplit)" \
    --out uam_fleet.gif

# Zoom into the closest-approach encounter window only (--encounter)
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 \
    --volumes --encounter --speed 2 \
    --out uam_closeup.mp4

# Overlay multiple sweep runs in one scene to compare trajectories directly!
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 2 \
    --speed 18 --z-scale 3 \
    --title "CapacitySplit (Run 1) vs EvenSurplus (Run 2)" \
    --out mechanism_overlay.mp4
```

### Key `simviz present` Options

- `--volumes`: Draws half-size separation ellipsoids around each vehicle so two ellipsoids touch at $h = 0$.
- `--encounter`: Automatically trims and frames the camera around the closest pairwise approach ($\pm 5\,\text{s}$ around the window within $5\times$ minimum separation).
- `--z-scale <float>`: Exaggerates vertical altitude relative to horizontal range for long-range flights.
- `--speed <float>`: Playback speed multiplier relative to simulation time.
- `--out <file>`: Output path (`.mp4`, `.gif`, or `.png`; defaults to `<run_folder>/media/run<id>_present.mp4`).

---

## 5. Multi-Angle & Multi-Panel Slide Layouts (`multiview` & `montage`)

For research talks and paper supplementary videos:

```bash
# Four synchronized views of one run (3D overview, true-scale close-up, plan view, side view)
simviz multiview runs/examples/<timestamp>_heterogeneous_uam 1 uam_multiview.mp4 \
    --title "Heterogeneous UAM Encounter" --speed 12 --z-scale 3

# Multi-panel montage tiling several runs on a shared clock
simviz montage comparison.mp4 --cols 2 --speed 15 --z-scale 3 \
    --panel "CapacitySplit|runs/examples/<timestamp>_heterogeneous_uam|1|volumes" \
    --panel "EvenSurplus|runs/examples/<timestamp>_heterogeneous_uam|2|volumes"
```

---

## 6. Adding a Custom 3D Mesh for a New Dynamics Type

When a custom 3D `AbstractDynamics` model implements `attitude(d, x)` (returning a $3 \times 3$ body-FRD-to-NED rotation matrix), `simviz` looks up `info["dynamics"]` in `BUILDERS` inside `viz/simviz/models.py`.

To give your custom 3D vehicle its own mesh, add a builder function returning `(vertices, triangles, face_rgb_uint8)` to `BUILDERS` in `viz/simviz/models.py`—every numeric struct field of your Julia dynamics type is automatically passed as a keyword argument from the HDF5 metadata!
