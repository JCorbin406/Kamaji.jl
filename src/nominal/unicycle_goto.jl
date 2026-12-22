"""
Go-to-goal for the augmented unicycle: heading law `ω = k_theta wrap(∠(goal - p) - θ)`,
approach speed `v_cmd = clamp(k_vel |goal - p|, 0, v_max)`, lifted to `a = k_accel (v_cmd - v)`,
then clipped to the admissible box.
"""
Base.@kwdef struct UnicycleGoTo <: AbstractNominal
    k_vel::Float64 = 1.0
    k_theta::Float64 = 2.0
    k_accel::Float64 = 3.0
end
register!(UnicycleGoTo)

function u_nominal(n::UnicycleGoTo, d::AugmentedUnicycle, x, goal, t)
    e = goal - x[1:2]
    ω = n.k_theta * (mod(atan(e[2], e[1]) - x[3] + π, 2π) - π)
    v_cmd = clamp(n.k_vel * norm(e), 0.0, d.v_max)
    lb, ub = admissible(d, x)
    clamp.([ω, n.k_accel * (v_cmd - x[4])], lb, ub)
end
