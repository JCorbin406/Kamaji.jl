"""
PD toward the goal position, clipped to the admissible box:
`u = clip(-kp (p - goal) - kd v)`. For double-integrator-like states `[p; v]`.
"""
Base.@kwdef struct GoalPD <: AbstractNominal
    kp::Float64 = 1.0
    kd::Float64 = 2.0
end
register!(GoalPD)

function u_nominal(n::GoalPD, d::DoubleIntegrator, x, goal, t)
    p, v = x[1:d.dim], x[d.dim+1:end]
    clamp.(-n.kp * (p - goal) - n.kd * v, -d.a_max, d.a_max)
end
