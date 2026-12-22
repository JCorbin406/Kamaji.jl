"""
Unicycle with its speed integrated into the state: `x = [px, py, θ, v]`, `u = [ω, a]`.
`|ω| ≤ omega_max`; the acceleration box `-alpha_v (v - v_min) ≤ a ≤ alpha_v (v_max - v)`
is the speed-bound CBF that keeps `v ∈ [v_min, v_max]`. Defaults are the Robotarium
values used in `cbf_auction`.
"""
Base.@kwdef struct AugmentedUnicycle <: AbstractDynamics
    v_min::Float64 = 0.01
    v_max::Float64 = 0.10
    omega_max::Float64 = 0.1 / 0.055
    alpha_v::Float64 = 4.0
end
register!(AugmentedUnicycle)

nx(::AugmentedUnicycle) = 4
nu(::AugmentedUnicycle) = 2
position(::AugmentedUnicycle, x) = x[1:2]
f(::AugmentedUnicycle, x) = [x[4] * cos(x[3]), x[4] * sin(x[3]), zero(x[4]), zero(x[4])]
g(::AugmentedUnicycle, x) = [0.0 0.0; 0.0 0.0; 1.0 0.0; 0.0 1.0]
admissible(d::AugmentedUnicycle, x) =
    ([-d.omega_max, -d.alpha_v * (x[4] - d.v_min)], [d.omega_max, d.alpha_v * (d.v_max - x[4])])
state_names(::AugmentedUnicycle) = ["p_x", "p_y", "θ", "v"]
input_names(::AugmentedUnicycle) = ["ω", "a"]
initial_state(::AugmentedUnicycle, p, goal) = [p; atan(goal[2] - p[2], goal[1] - p[1]); 0.0]
function decoupling_matrix(d::AugmentedUnicycle, x::AbstractVector{Float64}, p0_jet::Vector{Jet4}, r::Int)
    r == 2 || return invoke(decoupling_matrix, Tuple{AbstractDynamics,AbstractVector{Float64},Vector{Jet4},Int}, d, x, p0_jet, r)
    s, c = sincos(x[3])
    v = x[4]
    [-v * s  c; v * c  s]
end
