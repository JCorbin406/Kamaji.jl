# Kamaji.jl — Developer & Agent Notes

Modular multi-agent safety-critical control simulation environment: Julia core (`src/`), YAML campaign engine, single-file HDF5 output with full config provenance, and Python visualization package (`viz/simviz`).

## Architecture Invariants

- **Control-affine dynamics (`ẋ = f(x) + g(x) u`).** Every modular component subtypes one of the 6 abstract interfaces in `src/core/types.jl` (`AbstractDynamics`, `AbstractNominal`, `AbstractBarrier`, `AbstractSafetyFilter`, `AbstractMechanism`, `AbstractScenario`).
- **Declarative YAML registry.** Every configurable struct uses `Base.@kwdef` and calls `register!(MyType)` so YAML `type: MyType` resolves automatically and unknown keys raise immediate errors.
- **Automatic HOCBF differentiation.** Order-4 Taylor jets (`src/core/jet.jl`) evaluate Lie derivatives up to relative degree 4 in `O(N)` per step, with `ForwardDiff` directional derivatives (`along` in `src/core/polytope.jl`) as fallback for higher degrees. Functions `f(d, x)` and `h(b, ...)` must stay generic over element types (`eltype(x)`).
- **Deterministic seeded streams.** All scenario randomness must draw from `stream(seed, :purpose)` (FNV-1a keyed `Xoshiro`) so independent draws never shift one another across parameter sweeps.
- **Thread-safe HDF5 campaigns.** Worker threads execute `(case, seed)` runs in parallel via `Threads.@threads`; only the single writer task in `src/campaign.jl` touches the output `campaign.h5` file.
- **Immutable run folders.** Every campaign execution writes a fresh `runs/<group>/<yyyy-mm-dd_HHMM>_<name>/` folder containing `manifest.yaml`, `config/` copies, `campaign.h5`, and `media/`.
- **Zero heavy solver dependencies.** Polytope admissible sets (`src/core/polytope.jl`) use lightweight, self-contained dense LP/QP routines rather than `MathOptInterface`-based packages to keep precompilation fast and memory usage low.

## Key Commands

- Instantiate Julia deps: `julia --project -e "using Pkg; Pkg.instantiate()"`
- Run test suite: `julia --project -e "using Pkg; Pkg.test()"`
- Run an example campaign: `julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml`
- Install Python viewer: `pip install -e viz`
- Serve documentation locally: `mkdocs serve` (verify strict build with `mkdocs build --strict`)
- Low-memory precompile tip: set `JULIA_NUM_PRECOMPILE_TASKS=1` if precompiling on a memory-constrained machine.
