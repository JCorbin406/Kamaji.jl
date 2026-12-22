# Example 1: 2D Multi-Robot Antipodal Swap

Eight differential-drive ground robots (`AugmentedUnicycle`) start evenly spaced around a 0.85 m ring and cross through the center simultaneously to reach their antipodal goals, maintaining at least `d_safe = 0.16 m` pairwise separation at all times.

- **Domain:** 2D planar robotics (no aerospace state variables)
- **Safety filter:** `TwoStage` (relative degree 2) with `Distance` pairwise barrier and `EvenSurplus` avoidance-credit allocation
- **Runtime:** < 1 s in an active Julia REPL (~15–20 s from a cold CLI start including Julia JIT compilation)

## Run

From the repository root:

```bash
julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml
```

## Visualize

List the generated run folder, then render an animated GIF (or interactive Rerun dashboard):

```bash
simviz runs examples
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.gif
simviz view runs/examples/<timestamp>_planar_swap 1
```
