"""
Fixed-wing point mass, Beard & McLain 2012 eq. (9.24) in NED with thrust along the body
axis, zero wind, cruise flight. The inputs `(T, α, φ)` of the model enter
nonlinearly, so each is integrated twice (relative degree 4 across all position channels):
state `x = [p_n, p_e, p_d, V, ψ, γ, T, α, φ, Ṫ, α̇, φ̇]`, input `u = [T̈, α̈, φ̈]`.

Lift `q̄ S (CL0 + CLa α)`, drag `q̄ S (CD0 + K C_L²)`, `q̄ = ρ(h) V² / 2` with ISA density.
The admissible set is a `Polytope`. Hard rows: the second-order CBFs (both poles at `-k_lim`)
of `0 ≤ T ≤ P / V`, `|α| ≤ alpha_stall`, `|φ| ≤ phi_max`, one input each (`box`). Chain
conditions, relaxed only when the set is empty: airspeed in `[V_min, V_max]`
(relative degree 3, `kappa_V`), flight-path angle `γ ≥ gamma_min` (3, `kappa_gamma`; `-Inf`
for none), upward acceleration in `[az_min, az_max]` (2, `kappa_az`; `Inf` for none).
`P` is `η_p P_max` [W]; angles in rad. `V_init` is the airspeed `initial_state` trims to.
"""
Base.@kwdef struct FixedWing <: AbstractDynamics
    m::Float64
    S::Float64
    AR::Float64               # drawn by viewers only
    CL0::Float64
    CLa::Float64
    CD0::Float64
    K::Float64
    P::Float64
    alpha_stall::Float64
    phi_max::Float64
    V_min::Float64
    V_max::Float64
    gamma_min::Float64 = -Inf
    az_min::Float64           # upward acceleration bounds [m/s²]
    az_max::Float64 = Inf
    k_lim::Float64 = 2.0
    weighting::String = "flown"   # synthesis weights: "flown", "stall" (α over the stall range), "unity" (W = I)
    kappa_V::Float64
    kappa_gamma::Float64
    kappa_az::Float64
    V_init::Float64
    g::Float64 = 9.81
end
register!(FixedWing)

nx(::FixedWing) = 12
nu(::FixedWing) = 3
position(::FixedWing, x) = x[1:3]
goal_tolerance(::FixedWing) = 50.0

"ISA troposphere density at altitude `h` [m]."
isa_density(h) = 1.225 * (1 - 0.0065h / 288.15)^4.2559

"Lift, drag, and dynamic pressure at state `x`."
function aero(d::FixedWing, x)
    V, α = x[4], x[8]
    q = isa_density(-x[3]) * V^2 / 2
    CL = d.CL0 + d.CLa * α
    q * d.S * CL, q * d.S * (d.CD0 + d.K * CL^2), q
end

function f(d::FixedWing, x)
    V, ψ, γ, T, α, φ = x[4], x[5], x[6], x[7], x[8], x[9]
    L, D, _ = aero(d, x)
    N = L + T * sin(α)
    z = zero(V)
    [V * cos(ψ) * cos(γ), V * sin(ψ) * cos(γ), -V * sin(γ),
     (T * cos(α) - D) / d.m - d.g * sin(γ),
     N * sin(φ) / (d.m * V * cos(γ)),
     (N * cos(φ) - d.m * d.g * cos(γ)) / (d.m * V),
     x[10], x[11], x[12], z, z, z]
end

g(::FixedWing, x) = [zeros(9, 3); Matrix(1.0I, 3, 3)]

function decoupling_matrix(d::FixedWing, x::AbstractVector{Float64}, p0_jet::Vector{Jet4}, r::Int)
    r == 4 || return invoke(decoupling_matrix, Tuple{AbstractDynamics,AbstractVector{Float64},Vector{Jet4},Int}, d, x, p0_jet, r)
    @inbounds begin
        V, ψ, γ, T, α, φ = x[4], x[5], x[6], x[7], x[8], x[9]
        q = isa_density(-x[3]) * V * V * 0.5
        CL = d.CL0 + d.CLa * α
        sψ, cψ = sincos(ψ)
        sγ, cγ = sincos(γ)
        sα, cα = sincos(α)
        sφ, cφ = sincos(φ)
        FN = q * d.S * CL + T * sα
        # Unit tangent t, lift normal n_L = cos φ ∂_γ t + sin φ n_ψ, and ∂_φ n_L
        t1, t2, t3 = cψ * cγ, sψ * cγ, -sγ
        g1, g2, g3 = -cψ * sγ, -sψ * sγ, -cγ
        p1, p2 = -sψ, cψ
        n1, n2, n3 = cφ * g1 + sφ * p1, cφ * g2 + sφ * p2, cφ * g3
        dn1, dn2, dn3 = -sφ * g1 + cφ * p1, -sφ * g2 + cφ * p2, -sφ * g3
        qSLa = q * d.S * d.CLa
        dα_t = -(T * sα + 2.0 * d.K * qSLa * CL)
        dα_n = qSLa + T * cα
        invm = inv(d.m)
        [(cα * t1 + sα * n1) * invm  (dα_t * t1 + dα_n * n1) * invm  (FN * dn1) * invm;
         (cα * t2 + sα * n2) * invm  (dα_t * t2 + dα_n * n2) * invm  (FN * dn2) * invm;
         (cα * t3 + sα * n3) * invm  (dα_t * t3 + dα_n * n3) * invm  (FN * dn3) * invm]
    end
end

"The input box `(lb, ub)` of the hard rows alone, from a precomputed drift jet `X0`."
function box_from_jet(d::FixedWing, x, X0::Vector{Jet4})
    k = d.k_lim
    k2 = k * k
    @inbounds begin
        lb1 = -2.0 * k * x[10] - k2 * x[7]
        ψT, LfT = jet_hocbf(d.P / X0[4] - X0[7], 2, k)
        ub1 = LfT + k * ψT
        lb2 = -2.0 * k * x[11] - k2 * (x[8] + d.alpha_stall)
        ub2 = -2.0 * k * x[11] + k2 * (d.alpha_stall - x[8])
        lb3 = -2.0 * k * x[12] - k2 * (x[9] + d.phi_max)
        ub3 = -2.0 * k * x[12] + k2 * (d.phi_max - x[9])
    end
    [lb1, lb2, lb3], [ub1, ub2, ub3]
end

box(d::FixedWing, x) = box_from_jet(d, x, drift_jet(d, x, 2))

"Upward acceleration `-p̈_d = V̇ sin γ + V γ̇ cos γ`."
function upward_accel(d::FixedWing, x)
    ẋ = f(d, x)
    ẋ[4] * sin(x[6]) + x[4] * ẋ[6] * cos(x[6])
end

function admissible(d::FixedWing, x)
    X0, Xs = flow_jets(d, x, 3)
    lb, ub = box_from_jet(d, x, X0)
    ΔV = d.V_max - d.V_min
    soft = [("V_min", z -> z[4] - d.V_min, 3, d.kappa_V, ΔV), ("V_max", z -> d.V_max - z[4], 3, d.kappa_V, ΔV)]
    isfinite(d.gamma_min) && push!(soft, ("gamma_min", z -> z[6] - d.gamma_min, 3, d.kappa_gamma, -d.gamma_min))
    push!(soft, ("az_min", z -> upward_accel(d, z) - d.az_min, 2, d.kappa_az, -d.az_min))
    isfinite(d.az_max) && push!(soft, ("az_max", z -> d.az_max - upward_accel(d, z), 2, d.kappa_az, d.az_max))
    nsoft = length(soft)
    C = zeros(6 + nsoft, 3)
    rhs = Vector{Float64}(undef, 6 + nsoft)
    @inbounds begin
        C[1, 1] =  1.0; rhs[1] =  lb[1]
        C[2, 1] = -1.0; rhs[2] = -ub[1]
        C[3, 2] =  1.0; rhs[3] =  lb[2]
        C[4, 2] = -1.0; rhs[4] = -ub[2]
        C[5, 3] =  1.0; rhs[5] =  lb[3]
        C[6, 3] = -1.0; rhs[6] = -ub[3]
    end
    w = Vector{Float64}(undef, nsoft)
    names = Vector{String}(undef, nsoft)
    for (idx, (nm, ℓ, r, κ, L)) in enumerate(soft)
        a, b = jet_chain_row(ℓ, X0, Xs, r, κ)
        C[6 + idx, :] .= a
        rhs[6 + idx] = b
        w[idx] = 1.0 / (κ^r * L)
        names[idx] = nm
    end
    # Natural input ranges: k_lim² times each limited state's range, α's being
    # the span it flies rather than its full stall range.
    span = d.weighting == "stall" ? 2.0 * d.alpha_stall : alpha_span(d)
    ρ = d.weighting == "unity" ? ones(3) : d.k_lim^2 .* [d.P / d.V_min, span, 2.0 * d.phi_max]
    Polytope(C, rhs, 6, w, names, ρ)
end

"Flown `α` span: level trim at `V_max` to a turn at 0.9 `phi_max` and `V_min`, at 500 ft."
alpha_span(d::FixedWing) = trim(d, d.V_min, 152.4; φ=0.9d.phi_max)[2] - trim(d, d.V_max, 152.4)[2]

"""
`(T, α)` for steady level flight at airspeed `V`, altitude `h`, bank `φ` (a coordinated
turn when `φ ≠ 0`): `N cos φ = m g` and `T cos α = D`.
"""
function trim(d::FixedWing, V, h; φ=0.0)
    T, α = 0.0, 0.0
    qS = isa_density(h) * V^2 * 0.5 * d.S
    mg_cφ = d.m * d.g / cos(φ)
    for _ in 1:50
        α_prev, T_prev = α, T
        α = ((mg_cφ - T * sin(α)) / qS - d.CL0) / d.CLa
        CL = d.CL0 + d.CLa * α
        T = qS * (d.CD0 + d.K * CL * CL) / cos(α)
        abs(α - α_prev) ≤ 1e-13 && abs(T - T_prev) ≤ 1e-11 && break
    end
    T, α
end

function initial_state(d::FixedWing, p, goal)
    T, α = trim(d, d.V_init, -p[3])
    [p; d.V_init; atan(goal[2] - p[2], goal[1] - p[1]); 0.0; T; α; 0.0; 0.0; 0.0; 0.0]
end

rot_x(a) = [1 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
rot_y(a) = [cos(a) 0 sin(a); 0 1 0; -sin(a) 0 cos(a)]
rot_z(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]
# Body FRD → NED: heading, flight path, bank about the velocity, then α about the body y axis.
attitude(::FixedWing, x) = rot_z(x[5]) * rot_y(x[6]) * rot_x(x[9]) * rot_y(x[8])

state_names(::FixedWing) = ["p_n", "p_e", "p_d", "V", "ψ", "γ", "T", "α", "φ", "Ṫ", "α̇", "φ̇"]
input_names(::FixedWing) = ["T̈", "α̈", "φ̈"]
