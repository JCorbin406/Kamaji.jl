# Polytope admissible sets: the quadrotor's rows against closed forms and a finite-difference
# Lie-derivative check, the LP against vertex enumeration, the projection against its
# optimality condition, and the empty-set fallback against its closed form.

function random_quad_state(d, rng)
    ax = normalize(randn(rng, 3))
    θ = 0.4 * rand(rng)
    R = cos(θ) * I + sin(θ) * K.hat(ax) + (1 - cos(θ)) * ax * ax'
    [100randn(rng, 3); 20randn(rng, 3); vec(R); 0.3randn(rng, 3); d.m * d.g * 0.8 + (min(1.2d.m * d.g, 4d.f_max) - 0.8d.m * d.g) * rand(rng); 1000randn(rng)]
end

# Every vertex of {y : C y ≥ d} (n unknowns) by enumerating n-row subsets.
function vertices(C, d)
    m, n = size(C)
    V = Vector{Float64}[]
    for S in Iterators.product(ntuple(_ -> 1:m, n)...)
        issorted(S; lt=≤) || continue
        CS = C[collect(S), :]
        abs(det(CS)) > 1e-10 || continue
        y = CS \ d[collect(S)]
        all(C * y .≥ d .- 1e-7) && push!(V, y)
    end
    V
end

@testset "Quadrotor admissible set: $file" for file in ("nasa_quad.yaml", "delivery_quad.yaml")
    d = vehicle(file)
    rng = Xoshiro(3)
    nsoft = isfinite(d.az_max) ? 4 : 3
    for _ in 1:5
        x = random_quad_state(d, rng)
        R = reshape(x[7:15], 3, 3)
        P = K.admissible(d, x)
        @test size(P.C) == (10 + nsoft, 4) && P.nhard == 10 && length(P.w) == nsoft

        # Rotor rows: margins f_k - f_min and f_max - f_k of each rotor at the state's thrust.
        for _ in 1:20
            M = 2000randn(rng, 3) .* [d.a, d.a, d.c_tauf] ./ 5
            rot = K.rotors(d, x, M)
            @test P.C[1:8, :] * [0; M] - P.d[1:8] ≈ vec([rot .- d.f_min d.f_max .- rot]') rtol = 1e-9
        end
        # Thrust chain in closed form: -2κ ḟ - κ²(f - 4 f_min) ≤ f̈ ≤ -2κ ḟ + κ²(f̄ - f), f̄ the reserved bound.
        κ = d.kappa_f
        @test P.C[9, :] ≈ [1, 0, 0, 0] && P.d[9] ≈ -2κ * x[20] - κ^2 * (x[19] - 4d.f_min)
        @test P.C[10, :] ≈ [-1, 0, 0, 0] && P.d[10] ≈ 2κ * x[20] - κ^2 * (4(d.f_max - d.thrust_reserve * (d.f_max - d.f_min)) - x[19])
        # Input parts in closed form.
        @test P.C[11, :] ≈ [0, -R[3, 2] / d.J[1], R[3, 1] / d.J[2], 0]                              # tilt
        az = [R[3, 3] / d.m, -x[19] * R[3, 2] / (d.m * d.J[1]), x[19] * R[3, 1] / (d.m * d.J[2]), 0]
        @test P.C[12, :] ≈ az                                                                         # az_min
        isfinite(d.az_max) && @test P.C[13, :] ≈ -az                                                  # az_max
        Γ = R * [-[0, 0, 1] x[19] / d.J[1] * [0, 1, 0] -x[19] / d.J[2] * [1, 0, 0] zeros(3)] / d.m
        @test P.C[end, :] ≈ -2 * Γ' * x[4:6]                                                          # speed

        # Each chain row is ψ̇ + κψ ≥ 0 for its top-level ψ: compare with a finite difference
        # of ψ along the flow under a random input.
        v = [500randn(rng); 3000randn(rng, 3)]
        soft = [(z -> z[15] - cos(d.tilt_max), 2, d.kappa_tilt),
                (z -> K.upward_accel(d, z) - d.az_min, 2, d.kappa_az),
                (z -> d.V_max^2 - sum(abs2, z[4:6]), 3, d.kappa_V)]
        for (ℓ, r, κl) in soft
            ψ = K.chain_top(y -> K.f(d, y), ℓ, r, κl)
            ε = 1e-5
            ψdot = (ψ(K.rk4(d, x, v, ε)) - ψ(K.rk4(d, x, v, -ε))) / 2ε
            a, b = K.chain_row(d, ℓ, x, r, κl)
            @test dot(a, v) - b ≈ ψdot + κl * ψ(x) rtol = 1e-5 atol = 1e-6
        end

        # Capacity LP against vertex enumeration, in the scaled coordinates.
        C, dd, ws, y = K.relax(P)
        all(iszero, ws) || continue
        @test all(C * y .≥ dd .- 1e-8)
        V = vertices(C, dd)
        for _ in 1:5
            A = randn(rng, 4) .* [1e-4, 1e-3, 1e-3, 1e-3]
            vnom = P.ρ .* V[1]
            st, Δ, ycap = K.capacity(P, C, dd, A, vnom)
            @test st == :optimal
            @test Δ ≈ maximum(dot(A .* P.ρ, yv) for yv in V) - dot(A, vnom) rtol = 1e-7 atol = 1e-9

            # Projection: feasible and optimal, (y0 - y*) ⋅ (y - y*) ≤ 0 for every vertex y.
            v0 = P.ρ .* (V[1] + 3randn(rng, 4))
            st, vp = K.project_input(P, C, dd, y, v0)
            yp = vp ./ P.ρ
            @test st == :optimal && all(C * yp .≥ dd .- 1e-8)
            @test maximum(dot(v0 ./ P.ρ - yp, yv - yp) for yv in V) ≤ 1e-7

            # Synthesis meets a target up to capacity, inside the set, at minimum weighted change.
            δ = rand(rng) * Δ
            st, vs = K.synthesize(P, C, dd, A, δ, vnom, ycap)
            ys = vs ./ P.ρ
            @test st == :optimal && all(C * ys .≥ dd .- 1e-8) && dot(A, vs - vnom) ≥ δ - 1e-8 * max(1, Δ)
            Vδ = filter(yv -> dot(A .* P.ρ, yv) - dot(A, vnom) ≥ δ, V)
            @test all(norm(yv - vnom ./ P.ρ) ≥ norm(ys - vnom ./ P.ρ) - 1e-7 for yv in Vδ)
        end
    end

    # Rolling through level faster than κ_θ √(1 - cos θ_max) empties 𝒱_i;
    # the fallback relaxes only the tilt row, by exactly the shortfall.
    x = K.initial_state(d, [0.0, 0, -H500], [1.0, 0, -H500])
    Ω1 = 1.5 * d.kappa_tilt * sqrt(1 - cos(d.tilt_max))
    x[16] = Ω1
    P = K.admissible(d, x)
    C, dd, ws, y = K.relax(P)
    @test ws[1] ≈ P.w[1] * (Ω1^2 - d.kappa_tilt^2 * (1 - cos(d.tilt_max))) rtol = 1e-6
    @test all(iszero, ws[2:end])
    @test all(C * y .≥ dd .- 1e-8)
end

@testset "Projection at a degenerate vertex: $file" for file in ("nasa_quad.yaml", "delivery_quad.yaml")
    # At f = 4 f_max every upper rotor row is active at M = 0: more active rows than unknowns.
    # The active-set method must not cycle there (a sweep run hit its iteration limit).
    d = vehicle(file)
    x = K.initial_state(d, [0.0, 0, -H500], [1.0, 0, -H500])
    x[19] = 4d.f_max
    P = K.admissible(d, x)
    C, dd, ws, y = K.relax(P)
    V = vertices(C, dd)
    rng = Xoshiro(7)
    for _ in 1:200
        y0 = y + 2randn(rng, 4)
        st, yp = K.project(y0, C, dd, y)
        @test st == :optimal && all(C * yp .≥ dd .- 1e-8)
        @test maximum(dot(y0 - yp, yv - yp) for yv in V) ≤ 1e-7
    end
end

@testset "Dense LP" begin
    # Box with a cut: max y1 + y2 over 0 ≤ y ≤ 1, y1 + 2 y2 ≤ 2 → (1, 0.5).
    C = [1.0 0; 0 1; -1 0; 0 -1; -1 -2]
    st, y = K.lp([1.0, 1.0], C, [0, 0, -1, -1, -2.0])
    @test st == :optimal && y ≈ [1, 0.5]
    @test K.lp([1.0, 0], [1.0 0; -1 0], [1, -0.5])[1] == :infeasible
    @test K.lp([1.0, 0], [1.0 0], [0.0])[1] == :unbounded
    # Degenerate: three rows through the optimum.
    st, y = K.lp([1.0, 1.0], [-1.0 0; 0 -1; -1 -1; 1 0; 0 1], [-1, -1, -2, 0, 0])
    @test st == :optimal && sum(y) ≈ 2
end

@testset "Fixed-wing admissible set: $file" for file in ("lift_cruise.yaml", "qbit.yaml")
    d = vehicle(file)
    rng = Xoshiro(5)
    soft = [(z -> z[4] - d.V_min, 3, d.kappa_V), (z -> d.V_max - z[4], 3, d.kappa_V)]
    isfinite(d.gamma_min) && push!(soft, (z -> z[6] - d.gamma_min, 3, d.kappa_gamma))
    push!(soft, (z -> K.upward_accel(d, z) - d.az_min, 2, d.kappa_az))
    isfinite(d.az_max) && push!(soft, (z -> d.az_max - K.upward_accel(d, z), 2, d.kappa_az))
    for _ in 1:5
        T, α = K.trim(d, d.V_init, 152.4)
        x = [100randn(rng, 2); -152.4; d.V_init * (0.9 + 0.2rand(rng)); randn(rng); 0.05randn(rng);
             T * (0.8 + 0.4rand(rng)); α + 0.02randn(rng); 0.3randn(rng); 0.1randn(rng, 3) .* [T, 0.1, 1]]
        P = K.admissible(d, x)
        @test size(P.C) == (6 + length(soft), 3) && P.nhard == 6 && length(P.w) == length(soft)
        @test P.C[1:6, :] ≈ [1 0 0; -1 0 0; 0 1 0; 0 -1 0; 0 0 1; 0 0 -1] .* abs.(P.C[1:6, :]) rtol = 1e-9
        lb, ub = K.box(d, x)
        @test lb ≈ [P.d[1] / P.C[1, 1], P.d[3] / P.C[3, 2], P.d[5] / P.C[5, 3]]

        # Upward acceleration against a finite difference of -ṗ_d along the flow.
        ε = 1e-5
        @test K.upward_accel(d, x) ≈ -(K.f(d, K.rk4(d, x, zeros(3), ε))[3] - K.f(d, K.rk4(d, x, zeros(3), -ε))[3]) / 2ε rtol = 1e-5

        # Each chain row is ψ̇ + κψ ≥ 0 for its top-level ψ.
        v = [0.1T, 0.5, 2.0] .* randn(rng, 3)
        for (ℓ, r, κl) in soft
            ψ = K.chain_top(y -> K.f(d, y), ℓ, r, κl)
            ψdot = (ψ(K.rk4(d, x, v, ε)) - ψ(K.rk4(d, x, v, -ε))) / 2ε
            a, b = K.chain_row(d, ℓ, x, r, κl)
            @test dot(a, v) - b ≈ ψdot + κl * ψ(x) rtol = 1e-5 atol = 1e-6
        end
    end
end
