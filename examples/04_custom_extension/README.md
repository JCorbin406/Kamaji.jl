# Example 4: Extending Kamaji in ~20 Lines (`UnderwaterROV`)

Demonstrates how to define and `register!` a custom nonlinear control-affine dynamics model (`UnderwaterROV` with quadratic hydrodynamic drag) and nominal controller (`ROVGoTo`) in an external script—without editing a single line of `src/`—and immediately drive them from declarative YAML configs.

## Run

```bash
julia --project -t auto examples/04_custom_extension/run.jl
```

## Visualize

```bash
simviz animate runs/examples/<timestamp>_custom_rov_swap 1 custom_rov.gif
```
