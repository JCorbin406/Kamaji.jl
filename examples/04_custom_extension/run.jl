# Example 4: Extending Kamaji in ~20 Lines (Custom Underwater ROV Dynamics + Mechanism)
#
# Run from the repository root:
#   julia --project -t auto examples/04_custom_extension/run.jl

using Kamaji, LinearAlgebra
import Kamaji: f, g, nx, nu, position, admissible, initial_state, u_nominal, allocate

# 1. Custom control-affine dynamics: 2D Underwater ROV with quadratic hydrodynamic drag
#    State x = [px, py, vx, vy], Input u = [Tx, Ty] (thruster forces [N])
Base.@kwdef struct UnderwaterROV <: AbstractDynamics
    mass::Float64 = 12.0
    drag::Float64 = 4.5        # quadratic drag coefficient [N / (m/s)^2]
    thrust_max::Float64 = 18.0 # per-axis thruster limit [N]
end
register!(UnderwaterROV)

nx(::UnderwaterROV) = 4
nu(::UnderwaterROV) = 2
position(::UnderwaterROV, x) = x[1:2]
function f(d::UnderwaterROV, x)
    vx, vy = x[3], x[4]
    speed = sqrt(vx * vx + vy * vy + 1e-12)   # smooth at v = 0 for automatic differentiation
    [vx, vy, -d.drag * speed * vx / d.mass, -d.drag * speed * vy / d.mass]
end
g(d::UnderwaterROV, x) = [zeros(eltype(x), 2, 2); Matrix{eltype(x)}(I, 2, 2) ./ d.mass]
admissible(d::UnderwaterROV, x) = (fill(-d.thrust_max, 2), fill(d.thrust_max, 2))
initial_state(::UnderwaterROV, p, goal) = [p; 0.0; 0.0]

# 2. Custom nominal controller: PD + ambient cross-current feedforward compensation
Base.@kwdef struct ROVGoTo <: AbstractNominal
    kp::Float64 = 6.0
    kd::Float64 = 10.0
end
register!(ROVGoTo)

function u_nominal(n::ROVGoTo, d::UnderwaterROV, x, goal, t)
    u = n.kp .* (goal - x[1:2]) .- n.kd .* x[3:4]
    clamp.(u, -d.thrust_max, d.thrust_max)
end

# Execute the YAML campaign that references `type: UnderwaterROV` and `type: ROVGoTo`!
campaign_path = joinpath(@__DIR__, "campaign.yaml")
out_dir = run_campaign(campaign_path; note="Custom UnderwaterROV plugin demo")
println("Custom plugin campaign saved to: ", out_dir)
