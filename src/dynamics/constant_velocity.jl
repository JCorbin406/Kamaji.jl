"""
Uncontrolled single integrator at constant velocity: `ṗ = velocity` [m/s, NED],
the velocity held in the drift, no inputs. Used as an uncontrolled intruder model.
"""
Base.@kwdef struct ConstantVelocity <: AbstractDynamics
    velocity::Vector{Float64}
end
register!(ConstantVelocity)

f(d::ConstantVelocity, x) = d.velocity
g(::ConstantVelocity, x) = zeros(3, 0)
nx(::ConstantVelocity) = 3
nu(::ConstantVelocity) = 0
position(::ConstantVelocity, x) = x
state_names(::ConstantVelocity) = ["p_n", "p_e", "p_d"]
