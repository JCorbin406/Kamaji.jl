# Example 2: 3D Quadrotor Navigation with No-Fly Zones

A 20-state rigid-body `Quadrotor` on $\mathrm{SO}(3)$ flies a 1.8 km cruise course at 152.4 m AGL while weaving past three cylindrical `NoFlyZone` obstacles (`radius = 45.72 m`).

- **Domain:** 3D rotorcraft navigation with state-dependent `Polytope` admissible sets (8 per-rotor thrust bounds, 2 thrust-rate chain rows, and soft tilt, vertical-acceleration, and airspeed envelope chains)
- **Safety filter:** Relative-degree-4 `TwoStage` HOCBF filter evaluated via stack-allocated order-4 Taylor jets (`Jet4`)
- **Runtime:** ~4–5 s in an active Julia REPL (~20–25 s from a cold CLI start including Julia JIT compilation)

## Run

From the repository root:

```bash
julia --project -t auto bin/sim.jl run examples/02_quadrotor_nfz/campaign.yaml
```

## Visualize

Render a 3D perspective presentation clip (`.mp4` or `.gif`) via PyVista, or open the interactive Rerun telemetry dashboard:

```bash
simviz runs examples
simviz present runs/examples/<timestamp>_quadrotor_nfz 1 --speed 6 --z-scale 2 --title "3D Quadrotor No-Fly-Zone Avoidance" --out quadrotor_nfz.gif
simviz view runs/examples/<timestamp>_quadrotor_nfz 1
```
