"""
Go-to-goal for the fixed wing: P loops on course, altitude and airspeed set a bank, a
flight-path angle and an along-path acceleration; inverting the force balances gives the
`(T, α, φ)` that produce them, and critically damped second-order loops (bandwidth `k_act`)
drive the states there through `(T̈, α̈, φ̈)`, as `QuadGoTo` does for thrust.

`φ_cmd = sat(k_ψ wrap(∠goal - ψ), 0.9 phi_max)`, `γ_cmd = sat(k_h (h_goal - h), γ_max)`,
`N = m (g cos γ + V k_γ (γ_cmd - γ)) / cos φ`, `T cos α - D = m (k_V (V_cmd - V) + g sin γ)`.

With `r > 0` the outer gains follow from `k_act` by a bandwidth ratio `r` per cascade level, so
the linearized loops are damped for any `k_act` (ζ ≥ 0.55 at `r ≥ 3`):
`k_γ = k_V = k_act/r`, `k_h = k_act/(r² V_cmd)`, `k_ψ = k_act V_cmd/(r g)`. `r = 0` uses the
explicit gains.
"""
Base.@kwdef struct WingGoTo <: AbstractNominal
    V_cmd::Float64
    k_ψ::Float64 = 1.0
    k_h::Float64 = 0.01        # rad / m
    γ_max::Float64 = deg2rad(5)
    k_γ::Float64 = 0.5
    k_V::Float64 = 0.2
    k_act::Float64 = 2.0
    r::Float64 = 0.0
end
register!(WingGoTo)

function u_nominal(n::WingGoTo, d::FixedWing, x, goal, t)
    V, ψ, γ, T, α, φ = x[4], x[5], x[6], x[7], x[8], x[9]
    a, r = n.k_act, n.r
    kψ, kh, kγ, kV = r > 0 ? (a * n.V_cmd / (r * d.g), a / (r^2 * n.V_cmd), a / r, a / r) : (n.k_ψ, n.k_h, n.k_γ, n.k_V)
    e = goal - x[1:3]
    φc = clamp(kψ * (mod(atan(e[2], e[1]) - ψ + π, 2π) - π), -0.9d.phi_max, 0.9d.phi_max)
    γc = clamp(kh * (x[3] - goal[3]), -n.γ_max, n.γ_max)   # altitude error, h = -p_d
    N = d.m * (d.g * cos(γ) + V * kγ * (γc - γ)) / cos(φ)
    A = d.m * (kV * (n.V_cmd - V) + d.g * sin(γ))
    q = isa_density(-x[3]) * V^2 / 2
    Tc, αc = T, α
    for _ in 1:5   # N = L(α) + T sin α and T cos α = D(α) + A, by fixed-point iteration
        αc = clamp(((N - Tc * sin(αc)) / (q * d.S) - d.CL0) / d.CLa, -0.95d.alpha_stall, 0.95d.alpha_stall)
        Tc = clamp((q * d.S * (d.CD0 + d.K * (d.CL0 + d.CLa * αc)^2) + A) / cos(αc), 0.0, d.P / V)
    end
    lb, ub = box(d, x)   # hard rows only; the filter projects onto the full set
    clamp.(n.k_act^2 .* ([Tc, αc, φc] .- x[7:9]) .- 2n.k_act .* x[10:12], lb, ub)
end
