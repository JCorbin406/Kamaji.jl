# Example 3: Heterogeneous 3D Urban Air Mobility (UAM) Fleet

Four aircraft with fundamentally different dynamics, cruise speeds, and maneuverability envelopes—a 2,593 kg passenger `Quadrotor`, a 20 kg delivery `Quadrotor`, a 3,724 kg `FixedWing` Lift+Cruise eVTOL, and a 20 kg `FixedWing` delivery aircraft—cross a 1.5 km radius ring simultaneously at 152.4 m AGL.

- **Domain:** Heterogeneous 3D aerospace fleet with category-dependent ellipsoidal `Separation` barriers (NMAC for passenger pairs, sNMAC for delivery-only pairs)
- **Safety filter:** Relative-degree-4 `TwoStage` filter with pair-type HOCBF gains (`kappa_qq`, `kappa_ww`, `kappa_wq`), control-envelope interaction graph (`edge_rule: envelope`), and a 2-case YAML sweep comparing `CapacitySplit` (Run 1) vs. `EvenSurplus` (Run 2) in parallel across threads
- **Runtime:** ~12–18 s across 4+ threads in an active Julia REPL (~30–40 s from a cold CLI start including Julia JIT compilation)

## Run

From the repository root:

```bash
julia --project -t auto bin/sim.jl run examples/03_heterogeneous_uam/campaign.yaml
```

## Visualize

Render the 3D fleet encounter with half-size separation ellipsoids (`--volumes`, which touch right when $h = 0$), or inspect all states and allocation diagnostics in Rerun:

```bash
simviz runs examples
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 --volumes --speed 18 --z-scale 3 --title "Heterogeneous 3D UAM Fleet (CapacitySplit)" --out heterogeneous_uam.gif
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 2 --speed 18 --z-scale 3 --title "CapacitySplit vs EvenSurplus" --out uam_compare.mp4
simviz view runs/examples/<timestamp>_heterogeneous_uam 1
```
