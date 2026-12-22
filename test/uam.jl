# Milestone 4: UAM dynamics. Each model is checked against equilibria it must hold,
# conservation laws, published performance numbers, and an independently written
# formulation of the same physics driven by the same inputs.

vehicle(file) = K.construct(K.YAML.load_file(joinpath(pkgdir(Kamaji), "configs", "vehicles", file))["dynamics"])
run_open(d, x, u, dt, T) = (for _ in 1:round(Int, T / dt); x = K.rk4(d, x, u(x), dt); end; x)
const KT = 0.514444
const H500 = 152.4      # 500 ft AGL [m]

@testset "Quadrotor: $file" for file in ("nasa_quad.yaml", "delivery_quad.yaml")
    d = vehicle(file)
    x0 = K.initial_state(d, [10.0, -5.0, -H500], [100.0, 50.0, -H500])
    x0[4:6] .= 0   # from hover
    @test x0[19] ≈ d.m * d.g && x0[20] == 0

    # Hover (f = mg, ḟ = 0, M = 0) is an equilibrium; with no thrust it falls as p_d = p_d0 + g t²/2.
    @test maximum(abs.(run_open(d, x0, _ -> zeros(4), 0.01, 10.0) - x0)) < 1e-9
    xz = copy(x0); xz[19] = 0
    xf = run_open(d, xz, _ -> zeros(4), 0.01, 3.0)
    @test xf[3] ≈ -H500 + d.g * 9 / 2 && xf[6] ≈ 3d.g && xf[1:2] ≈ x0[1:2]
    # f̈ integrates twice into the thrust.
    @test run_open(d, x0, _ -> [100.0, 0, 0, 0], 0.01, 2.0)[19:20] ≈ [d.m * d.g + 200, 200]

    # Mixer against rotor geometry: rotor i at r_i pushes -f_i b3, moment r_i × F_i,
    # spin torque +c f_i about b3 for rotors 1 and 3 (counterclockwise from above).
    r = [[d.a, d.a, 0], [-d.a, d.a, 0], [-d.a, -d.a, 0], [d.a, -d.a, 0]]
    spin = [1, -1, 1, -1]
    for _ in 1:20
        u = d.f_max * rand(4)
        M = sum(r[i] × [0, 0, -u[i]] + [0, 0, spin[i] * d.c_tauf * u[i]] for i in 1:4)
        @test K.mixer(d) * u ≈ [sum(u); M]
        @test K.rotors(d, [zeros(18); sum(u); 0], M) ≈ u
    end
    # Sign checks (FRD body axes): rear rotors up → nose down; left rotors up → right wing
    # down; rotors 1 and 3 up → the body yaws clockwise from above, against their spin.
    Ωdot(Δ) = K.xdot(d, x0, [0; (K.mixer(d) * Δ)[2:4]])[16:18]
    @test Ωdot([0, 1, 1, 0])[2] < 0
    @test Ωdot([0, 0, 1, 1])[1] > 0
    @test Ωdot([1, 0, 1, 0])[3] > 0

    # Torque-free tumbling: rotational energy and inertial angular momentum are conserved
    # and R stays a rotation.
    xt = copy(x0); xt[16:18] = [0.3, -0.2, 0.5]
    E(x) = sum(d.J .* x[16:18] .^ 2) / 2
    Lw(x) = reshape(x[7:15], 3, 3) * (d.J .* x[16:18])
    xe = run_open(d, xt, _ -> zeros(4), 0.005, 20.0)
    Re = reshape(xe[7:15], 3, 3)
    @test abs(E(xe) / E(xt) - 1) < 1e-8
    @test norm(Lw(xe) - Lw(xt)) / norm(Lw(xt)) < 1e-8
    @test norm(Re' * Re - I) < 1e-8

    # Independent formulation: quaternion attitude, thrust and its rate integrated alongside,
    # driven by the same time-varying (f̈, M).
    function quat_rhs(s, u)
        local p, v, q, Ω = s[1:3], s[4:6], s[7:10], s[11:13]
        local w, x, y, z = q
        local R, qdot
        R = [1-2(y^2+z^2) 2(x*y-w*z) 2(x*z+w*y); 2(x*y+w*z) 1-2(x^2+z^2) 2(y*z-w*x); 2(x*z-w*y) 2(y*z+w*x) 1-2(x^2+y^2)]
        qdot = [-x -y -z; w -z y; z w -x; -y x w] * Ω / 2
        [v; R * [0, 0, -s[14]] / d.m + [0, 0, d.g]; qdot; (u[2:4] - Ω × (d.J .* Ω)) ./ d.J; s[15]; u[1]]
    end
    useq(t) = [0.05 * d.m * d.g * sin(1.3t); (K.mixer(d) * (d.m * d.g / 4 .* 0.05 .* sin.([1.1, 1.7, 2.3, 0.7] .* t .+ [0, 1, 2, 3])))[2:4]]
    function gaps(dt)
        ψ0 = atan(55.0, 90.0)
        s = [x0[1:6]; cos(ψ0 / 2); 0; 0; sin(ψ0 / 2); zeros(3); x0[19:20]]
        x = copy(x0)
        for k in 0:round(Int, 8 / dt)-1
            u = useq(k * dt)
            x = K.rk4(d, x, u, dt)
            k1 = quat_rhs(s, u); k2 = quat_rhs(s + dt / 2 * k1, u); k3 = quat_rhs(s + dt / 2 * k2, u); k4 = quat_rhs(s + dt * k3, u)
            s += dt / 6 * (k1 + 2k2 + 2k3 + k4)
        end
        qw, qx, qy, qz = s[7:10] / norm(s[7:10])
        Rq = [1-2(qy^2+qz^2) 2(qx*qy-qw*qz) 2(qx*qz+qw*qy); 2(qx*qy+qw*qz) 1-2(qx^2+qz^2) 2(qy*qz-qw*qx); 2(qx*qz-qw*qy) 2(qy*qz+qw*qx) 1-2(qx^2+qy^2)]
        [norm(x[1:3] - s[1:3]), norm(reshape(x[7:15], 3, 3) - Rq), norm(x[16:18] - s[11:13]), abs(x[19] - s[14])], norm(x[1:3] - x0[1:3])
    end
    # The two agree up to integration error, which falls 16× per halving (RK4) until it
    # reaches rounding.
    g1, moved = gaps(0.002)
    g2, _ = gaps(0.001)
    @test all((g2 .< 1e-11) .| (g1 ./ g2 .> 12))
    @test all(g2 .< 1e-8)
    @test moved > 1   # the inputs did move it

    # Closed loop: the go-to-goal nominal arrives from hover, and every rotor stays in range.
    goal = [300.0, 200.0, -H500 - 30]
    a = K.Agent("q", d, K.QuadGoTo(), goal)
    xs = K.initial_state(d, x0[1:3], goal); xs[4:6] .= 0
    tr = K.simulate([a], [xs], K.NoFilter(), K.SimSettings(dt=0.01, duration=90.0, stop_at_goal=false))
    @test norm(tr.x[1][1:3, end] - goal) < 1.0 && norm(tr.x[1][4:6, end]) < 0.5
    rot = stack(K.rotors(d, tr.x[1][:, k], tr.u[1][2:4, k]) for k in axes(tr.u[1], 2))
    @test all(d.f_min - 1e-6 .≤ rot .≤ d.f_max + 1e-6)
end

@testset "Fixed wing: $file" for (file, Vs_kt, Vmax_kt) in (("lift_cruise.yaml", 75.7, 123.1), ("qbit.yaml", 38.8, 106.4))
    d = vehicle(file)
    zero_u = _ -> zeros(3)

    # Published performance: stall speed at C_L,max
    # and the thrust-limited level speed T(V) = P / V, both at 500 ft.
    CLmax = d.CL0 + d.CLa * d.alpha_stall
    @test sqrt(2d.m * d.g / (K.isa_density(H500) * d.S * CLmax)) / KT ≈ Vs_kt atol = 0.15
    lo, hi = 30.0, 120.0
    for _ in 1:60
        mid = (lo + hi) / 2
        K.trim(d, mid, H500)[1] < d.P / mid ? (lo = mid) : (hi = mid)
    end
    @test lo / KT ≈ Vmax_kt atol = 0.15

    # Trimmed level flight holds: straight, level, constant speed.
    x0 = K.initial_state(d, [0.0, 0.0, -H500], [1000.0, 1000.0, -H500])
    xf = run_open(d, x0, zero_u, 0.01, 60.0)
    @test maximum(abs.(xf[3:12] - x0[3:12])) < 1e-6
    @test xf[1:2] ≈ 60d.V_init * [cos(x0[5]), sin(x0[5])] atol = 1e-4

    # Coordinated turn: trim at 20° bank flies a level circle of radius V²/(g tan φ).
    φ = deg2rad(20)
    T, α = K.trim(d, d.V_init, H500; φ)
    xt = [0.0, 0.0, -H500, d.V_init, 0.0, 0.0, T, α, φ, 0.0, 0.0, 0.0]
    Rturn = d.V_init^2 / (d.g * tan(φ))
    period = 2π * d.V_init / (d.g * tan(φ))
    xs = [xt]
    for _ in 1:400; push!(xs, run_open(d, xs[end], zero_u, period / 4000, period / 400)); end
    @test maximum(abs(norm(x[1:2] - [0, Rturn]) - Rturn) for x in xs) < 1e-4 * Rturn
    @test xs[end][1:3] ≈ xt[1:3] atol = 1e-3 * Rturn
    @test xs[end][5] ≈ 2π atol = 1e-6

    # Independent formulation: Cartesian velocity in NED with lift, drag, and body-axis thrust
    # as vectors, under time-varying (T, α, φ). The inputs (second derivatives) are sinusoids,
    # so the commanded T, α, φ are known in closed form and drive the Cartesian model directly.
    Tc, αc = K.trim(d, d.V_init, H500)
    w = [0.3, 0.5, 0.4]; amp = [0.15Tc, deg2rad(1.5), deg2rad(25)]
    rates(t) = -amp .* w .^ 2 .* sin.(w .* t)
    cmd(t) = [Tc, αc, deg2rad(10)] .+ amp .* sin.(w .* t)
    function cart_rhs(s, t)
        local v, V, ψ, γ, T, α, φ, W, q, CL, F
        v = s[4:6]
        V = norm(v); ψ = atan(v[2], v[1]); γ = asin(-v[3] / V)
        T, α, φ = cmd(t)
        W = K.rot_z(ψ) * K.rot_y(γ) * K.rot_x(φ)              # wind axes in NED
        q = K.isa_density(-s[3]) * V^2 / 2
        CL = d.CL0 + d.CLa * α
        F = T * (cos(α) * W[:, 1] - sin(α) * W[:, 3]) - q * d.S * CL * W[:, 3] -
            q * d.S * (d.CD0 + d.K * CL^2) * W[:, 1] + d.m * d.g * [0, 0, 1]
        [v; F / d.m]
    end
    x = [0.0, 0.0, -H500, d.V_init, 0.0, 0.0, cmd(0.0)..., (amp .* w)...]
    s = [x[1:3]; d.V_init; 0; 0]
    dt = 0.002
    for k in 0:round(Int, 40 / dt)-1
        t = k * dt
        k1 = K.xdot(d, x, rates(t)); k2 = K.xdot(d, x + dt / 2 * k1, rates(t + dt / 2))
        k3 = K.xdot(d, x + dt / 2 * k2, rates(t + dt / 2)); k4 = K.xdot(d, x + dt * k3, rates(t + dt))
        x += dt / 6 * (k1 + 2k2 + 2k3 + k4)
        c1 = cart_rhs(s, t); c2 = cart_rhs(s + dt / 2 * c1, t + dt / 2); c3 = cart_rhs(s + dt / 2 * c2, t + dt / 2); c4 = cart_rhs(s + dt * c3, t + dt)
        s += dt / 6 * (c1 + 2c2 + 2c3 + c4)
    end
    @test x[7:9] ≈ cmd(40.0) rtol = 1e-9         # the inputs integrate twice to the commanded T, α, φ
    @test norm(x[1:3] - s[1:3]) < 1e-6 * norm(s[1:3] - [0, 0, -H500])
    @test x[4] ≈ norm(s[4:6]) rtol = 1e-9
    @test x[5] > deg2rad(45)                     # the inputs did turn it

    # The second-order CBF box keeps T, α, φ inside their limits under full commands.
    # The thrust cap P / V moves with V inside a held step, so T can overshoot it by O(dt)
    # (≤ 7e-4 relative at dt = 0.01 for these vehicles, halving with dt).
    x = K.initial_state(d, [0.0, 0.0, -H500], [1000.0, 0.0, -H500])
    worst_T, worst_angle = -Inf, -Inf
    for _ in 1:3000
        x = K.rk4(d, x, K.box(d, x)[2], 0.01)
        worst_T = max(worst_T, x[7] * x[4] / d.P - 1)
        worst_angle = max(worst_angle, x[8] - d.alpha_stall, x[9] - d.phi_max)
    end
    @test worst_T < 1e-3 && worst_angle < 1e-9

    # Closed loop: the go-to-goal nominal reaches the goal and stays inside its limits.
    goal = [3000.0, -2000.0, -H500 - 60]
    a = K.Agent("w", d, K.WingGoTo(V_cmd=d.V_init), goal)
    tr = K.simulate([a], [K.initial_state(d, [0.0, 0.0, -H500], [1.0, 0.0, -H500])], K.NoFilter(),
                    K.SimSettings(dt=0.02, duration=200.0, stop_at_goal=false))
    X = tr.x[1]
    @test minimum(norm(X[1:3, k] - goal) for k in axes(X, 2)) < 100
    @test abs(X[3, end] - goal[3]) < 2
    @test all(abs.(X[8, :]) .≤ d.alpha_stall) && all(abs.(X[9, :]) .≤ d.phi_max) && all(X[7, :] .≥ -1e-9)
    @test all(X[7, :] .≤ d.P ./ X[4, :] .* (1 + 1e-3))
end
