# Every modular piece is a subtype of one of these. A new model is a new
# struct plus the methods listed under its abstract type.

"""
Control-affine dynamics `ẋ = f(x) + g(x) u`.

Required: `f(d, x)`, `g(d, x)`, `nx(d)`, `nu(d)`, `position(d, x)`,
`admissible(d, x)` returning the admissible input set, a box `(lb, ub)` or a `Polytope`,
and `initial_state(d, p, goal)`, the state at position `p` set up to head for `goal`.
Optional, for viewers: `attitude(d, x)` (body → world rotation; default `nothing`),
`state_names(d)`, `input_names(d)`.
"""
abstract type AbstractDynamics end

"""
Safety barrier; `h ≥ 0` is safe. Pairwise barriers implement `h(b, pi, pj)` on the two
agents' positions, or `h(b, ai, aj, pi, pj)` when the barrier depends on the agents
(e.g. separation dimensions set by their categories). Single-agent barriers (obstacles,
walls) implement `h(b, p)` on one agent's position.
"""
abstract type AbstractBarrier end

"""
Nominal controller. Required: `u_nominal(n, d, x, goal, t)`.
"""
abstract type AbstractNominal end

"""
Safety filter: maps nominal inputs to applied inputs.

Required: `apply_filter!(sf, agents, obstacles, intruders, xI, x, unom, t, active)` returning `(u, diag)`, where
`u` is a vector of input vectors and `diag` a `Dict{String,Vector{Float64}}`
of per-step diagnostics (empty if none). `active` marks the agents still in the simulation;
the others have left at their goals and must be ignored. `diag` must have the same keys and
lengths at every step, except per-agent `agent<i>/...` keys, which may stop once agent `i` leaves.
"""
abstract type AbstractSafetyFilter end

"""
Allocation mechanism for avoidance credit. Required: `allocate(m, c_min, ctx)`
returning credit `c` with `c ≥ c_min` and `Σ c = N - 1`; `ctx` is the Stage-1
result (`A`, `Δmax`, `D`, ...).
"""
abstract type AbstractMechanism end

"""
Scenario generator. Required: `generate(s, vehicles, seed)` returning `(agents, x0)`;
optional `obstacles(s)`, the single-agent barriers every agent sees, and `intruders(s)`,
the uncontrolled vehicles (both default none), where `vehicles` maps class name to `(dyn, nominal, category)`; build agents with
`agent(vehicles, class, goal)`. Draw randomness
from `stream(seed, :name)`, one stream per purpose, so changing one draw leaves
the others alone.
"""
abstract type AbstractScenario end

function f end
function g end
function nx end
function nu end
function position end
function admissible end
function h end
function u_nominal end
function apply_filter! end
function allocate end
function generate end
function initial_state end

obstacles(::AbstractScenario) = AbstractBarrier[]
intruders(::AbstractScenario) = []
"A barrier's scale `S_k` relative to the filter's `S_nom`; 1 for clearance barriers in metres."
barrier_scale(::AbstractBarrier) = 1.0

h(b::AbstractBarrier, ai, aj, pi, pj) = h(b, pi, pj)
agent(vehicles, class, goal) = (v = vehicles[class]; Agent(class, v.dyn, v.nominal, goal, v.category))

attitude(d::AbstractDynamics, x) = nothing
state_names(d::AbstractDynamics) = ["x$i" for i in 1:nx(d)]
input_names(d::AbstractDynamics) = ["u$i" for i in 1:nu(d)]
"Default arrival capture radius [m] for `stop_at_goal`."
goal_tolerance(::AbstractDynamics) = 5.0
"Project a stepped state back onto its manifold (e.g. SO(3) for a quadrotor); identity by default."
project_state(::AbstractDynamics, x) = x

# Independent RNG per (run seed, purpose), e.g. :permutation, :noise, :radii, :angles.
# FNV-1a rather than Base.hash, which may change between Julia versions.
stream(seed::Integer, name::Symbol) = Xoshiro(UInt64[seed, hash_name(name)])
hash_name(name::Symbol) = foldl((h, c) -> (h * 0x100000001b3) ⊻ UInt64(c), string(name); init=0xcbf29ce484222325)

struct Agent{D<:AbstractDynamics,N<:AbstractNominal}
    class::String
    dyn::D
    nominal::N
    goal::Vector{Float64}
    category::String       # e.g. passenger / delivery; selects separation dimensions
end
Agent(class, dyn, nominal, goal) = Agent(class, dyn, nominal, goal, "")
