"""
Quadrotor, Lee, Leok & McClamroch 2010 eqs. (2)–(5), NED, commanded by total thrust `f` and
body moment `M`, with `f` integrated twice so every position-affecting
channel sits at relative degree 4. State `z = [p; v; vec(R); Ω; f; ḟ]` (20): position and
velocity in NED, attitude `R` (body FRD → NED, column-major), body rates, thrust and its
rate. Input `v = [f̈, M_1, M_2, M_3]`. Rotors at `(a, a), (-a, a), (-a, -a), (a, -a)` in
`(b1, b2)`, diagonal pairs counter-rotating, each `f_min ≤ f_k ≤ f_max` through the "×"
mixer. No drag, no rotor dynamics. `V_init` is the level-flight speed `initial_state` starts
at, toward the goal.

The admissible set (`Polytope`):
8 rotor rows and 2 total-thrust chain rows (gain `kappa_f`; the upper one lowered by
`thrust_reserve`, so moments keep some rotor authority at full thrust) are hard; tilt `θ ≤ tilt_max`
(`kappa_tilt`), upward acceleration in `[az_min, az_max]` (`kappa_az`; `az_max = Inf` for
none) and speed `|v| ≤ V_max` (`kappa_V`) are chain conditions, relaxed only when the set
is empty.
"""
Base.@kwdef struct Quadrotor <: AbstractDynamics
    m::Float64
    J::Vector{Float64}        # principal inertias (products of inertia are zero for both classes)
    a::Float64                # hub offset along each body axis
    c_tauf::Float64           # rotor reaction torque / thrust
    f_max::Float64            # per-rotor thrust limit
    f_min::Float64 = 0.0
    thrust_reserve::Float64 = 0.0   # fraction of the rotor range kept for moments: total thrust ≤ 4 (f_max - r (f_max - f_min))
    V_max::Float64
    tilt_max::Float64         # total tilt of the thrust axis from vertical [rad]
    az_min::Float64           # upward acceleration bounds [m/s²]
    az_max::Float64 = Inf
    kappa_f::Float64
    kappa_tilt::Float64
    kappa_az::Float64
    kappa_V::Float64
    R_rotor::Float64 = 0.0    # rotor radius, drawn by viewers only
    V_init::Float64 = 0.0
    g::Float64 = 9.81
end
register!(Quadrotor)

nx(::Quadrotor) = 20
nu(::Quadrotor) = 4
position(::Quadrotor, x) = x[1:3]
attitude(::Quadrotor, x) = reshape(x[7:15], 3, 3)

# [f; M] = mixer * [f1..f4], from a rotor at (x_i, y_i) giving moment (-y_i f_i, x_i f_i)
# and spin torque ±c_tauf f_i about b3.
mixer(d::Quadrotor) = [1.0 1.0 1.0 1.0;
                       -d.a -d.a d.a d.a;
                       d.a -d.a -d.a d.a;
                       d.c_tauf -d.c_tauf d.c_tauf -d.c_tauf]

"Inverse of `mixer(d)` in closed form: `[f1..f4] = inv_mixer(d) * [f; M]`."
function rotors(d::Quadrotor, x, M)
    f4 = 0.25 * x[19]
    m1 = 0.25 * M[1] / d.a
    m2 = 0.25 * M[2] / d.a
    m3 = 0.25 * M[3] / d.c_tauf
    [f4 - m1 + m2 + m3, f4 - m1 - m2 - m3, f4 + m1 - m2 + m3, f4 + m1 + m2 - m3]
end

hat(w) = [0 -w[3] w[2]; w[3] 0 -w[1]; -w[2] w[1] 0]

function f(d::Quadrotor, x)
    @inbounds begin
        v1, v2, v3 = x[4], x[5], x[6]
        R11, R21, R31 = x[7], x[8], x[9]
        R12, R22, R32 = x[10], x[11], x[12]
        R13, R23, R33 = x[13], x[14], x[15]
        w1, w2, w3 = x[16], x[17], x[18]
        fT, df = x[19], x[20]
        J1, J2, J3 = d.J[1], d.J[2], d.J[3]
        fm = fT / d.m
        T = promote_type(eltype(x), Float64)
        dx = Vector{T}(undef, 20)
        dx[1] = v1; dx[2] = v2; dx[3] = v3
        dx[4] = -fm * R13; dx[5] = -fm * R23; dx[6] = d.g - fm * R33
        # R * hat(Ω): col1 = w3*c2 - w2*c3, col2 = -w3*c1 + w1*c3, col3 = w2*c1 - w1*c2
        dx[7]  = w3 * R12 - w2 * R13
        dx[8]  = w3 * R22 - w2 * R23
        dx[9]  = w3 * R32 - w2 * R33
        dx[10] = -w3 * R11 + w1 * R13
        dx[11] = -w3 * R21 + w1 * R23
        dx[12] = -w3 * R31 + w1 * R33
        dx[13] = w2 * R11 - w1 * R12
        dx[14] = w2 * R21 - w1 * R22
        dx[15] = w2 * R31 - w1 * R32
        dx[16] = ((J2 - J3) * w2 * w3) / J1
        dx[17] = ((J3 - J1) * w3 * w1) / J2
        dx[18] = ((J1 - J2) * w1 * w2) / J3
        dx[19] = df
        dx[20] = zero(T)
        dx
    end
end

function g(d::Quadrotor, x)
    G = zeros(eltype(x), 20, 4)
    @inbounds begin
        G[20, 1] = 1
        G[16, 2] = 1 / d.J[1]
        G[17, 3] = 1 / d.J[2]
        G[18, 4] = 1 / d.J[3]
    end
    G
end

function decoupling_matrix(d::Quadrotor, x::AbstractVector{Float64}, p0_jet::Vector{Jet4}, r::Int)
    r == 4 || return invoke(decoupling_matrix, Tuple{AbstractDynamics,AbstractVector{Float64},Vector{Jet4},Int}, d, x, p0_jet, r)
    @inbounds begin
        invm = inv(d.m)
        f1 = x[19] * invm / d.J[1]
        f2 = -x[19] * invm / d.J[2]
        [-invm * x[13]  f1 * x[10]  f2 * x[7]  0.0;
         -invm * x[14]  f1 * x[11]  f2 * x[8]  0.0;
         -invm * x[15]  f1 * x[12]  f2 * x[9]  0.0]
    end
end

upward_accel(d::Quadrotor, x) = x[19] / d.m * x[15] - d.g   # -p̈_d = (f/m) R_33 - g

function admissible(d::Quadrotor, x)
    # The thrust chains keep f in [4 f_min, 4 f_max] in continuous time; a step can overshoot
    # by rounding, which would leave no moment that satisfies every rotor row.
    fT = clamp(x[19], 4d.f_min, 4d.f_max)
    ia = 0.25 / d.a
    ic = 0.25 / d.c_tauf
    f4 = 0.25 * fT
    nsoft = isfinite(d.az_max) ? 4 : 3
    C = zeros(10 + nsoft, 4)
    rhs = Vector{Float64}(undef, 10 + nsoft)
    @inbounds begin
        # 8 rotor rows from closed-form inverse mixer
        s1 = (-ia,  ia,  ic)
        s2 = (-ia, -ia, -ic)
        s3 = ( ia, -ia,  ic)
        s4 = ( ia,  ia, -ic)
        for (k, (m1, m2, m3)) in enumerate((s1, s2, s3, s4))
            rlo, rhi = 2k - 1, 2k
            C[rlo, 2] = m1;  C[rlo, 3] = m2;  C[rlo, 4] = m3;  rhs[rlo] = d.f_min - f4
            C[rhi, 2] = -m1; C[rhi, 3] = -m2; C[rhi, 4] = -m3; rhs[rhi] = f4 - d.f_max
        end
        # 2 total-thrust length-2 chains in closed form
        κf = d.kappa_f
        fbar = 4.0 * (d.f_max - d.thrust_reserve * (d.f_max - d.f_min))
        C[9, 1]  =  1.0; rhs[9]  = -2.0 * κf * x[20] - κf * κf * (x[19] - 4.0 * d.f_min)
        C[10, 1] = -1.0; rhs[10] =  2.0 * κf * x[20] - κf * κf * (fbar - x[19])
    end
    # Soft state-limit chains from one shared Jet4 evaluation
    X0, Xs = flow_jets(d, x, 3)
    soft = [("tilt", z -> z[15] - cos(d.tilt_max), 2, d.kappa_tilt, 1.0 - cos(d.tilt_max)),
            ("az_min", z -> upward_accel(d, z) - d.az_min, 2, d.kappa_az, -d.az_min)]
    isfinite(d.az_max) && push!(soft, ("az_max", z -> d.az_max - upward_accel(d, z), 2, d.kappa_az, d.az_max))
    push!(soft, ("speed", z -> d.V_max^2 - (z[4]^2 + z[5]^2 + z[6]^2), 3, d.kappa_V, d.V_max^2))
    w = Vector{Float64}(undef, length(soft))
    names = Vector{String}(undef, length(soft))
    for (idx, (nm, ℓ, r, κ, L)) in enumerate(soft)
        a, b = jet_chain_row(ℓ, X0, Xs, r, κ)
        C[10 + idx, :] .= a
        rhs[10 + idx] = b
        w[idx] = 1.0 / (κ^r * L)
        names[idx] = nm
    end
    Δf = d.f_max - d.f_min
    Polytope(C, rhs, 10, w, names,
             [4.0 * d.kappa_f^2 * Δf, 2.0 * d.a * Δf, 2.0 * d.a * Δf, 2.0 * d.c_tauf * Δf])
end

# Level flight at V_init toward the goal, thrust balancing weight.
function initial_state(d::Quadrotor, p, goal)
    ψ = atan(goal[2] - p[2], goal[1] - p[1])
    [p; d.V_init * [cos(ψ), sin(ψ), 0.0]; vec(rot_z(ψ)); zeros(3); d.m * d.g; 0.0]
end
function project_state(::Quadrotor, x)
    # Nearest rotation in SO(3): one symmetric Newton-Schulz polar step preserves RK4 order
    # and restores R'R = I to machine precision; fall back to SVD if drift is ever large.
    R = reshape(view(x, 7:15), 3, 3)
    E = R' * R - I
    if norm(E) < 1e-4
        Rproj = R * (I - 0.5 * E)
    else
        F = svd(Matrix(R))
        Rproj = F.U * F.Vt
        if det(Rproj) < 0
            U = copy(F.U)
            U[:, 3] .= .-U[:, 3]
            Rproj = U * F.Vt
        end
    end
    y = copy(x)
    y[7:15] .= vec(Rproj)
    y
end

state_names(::Quadrotor) = ["p_n", "p_e", "p_d", "v_n", "v_e", "v_d",
                            ("R$i$j" for j in 1:3 for i in 1:3)..., "Ω_1", "Ω_2", "Ω_3", "f", "ḟ"]
input_names(::Quadrotor) = ["f̈", "M_1", "M_2", "M_3"]
