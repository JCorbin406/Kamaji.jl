using Kamaji, Test, Random, LinearAlgebra, NPZ, Dates
import HDF5
const K = Kamaji

@testset "RK4 is exact for constant acceleration" begin
    d = K.DoubleIntegrator(dim=2, a_max=1.0)
    x, u, T = [1.0, -2.0, 0.5, 0.0], [0.3, -0.1], 2.0
    for _ in 1:20
        x = K.rk4(d, x, u, T / 20)
    end
    @test x ≈ [1.0 + 0.5T + 0.15T^2, -2.0 - 0.05T^2, 0.5 + 0.3T, -0.1T]
end

@testset "Seed streams are reproducible and independent" begin
    @test rand(K.stream(7, :angles)) == rand(K.stream(7, :angles))
    @test rand(K.stream(7, :angles)) != rand(K.stream(7, :noise))
    @test rand(K.stream(7, :angles)) != rand(K.stream(8, :angles))
end

@testset "Config errors" begin
    @test_throws Exception K.construct(Dict{String,Any}("type" => "DoubleIntegrator", "dimm" => 2))
    @test_throws Exception K.construct(Dict{String,Any}("type" => "NoSuchType"))
end

const SF = K.TwoStage(barrier=K.Distance(d_safe=0.16), mechanism=K.EvenSurplus(),
                      kappa_pair=1.0, kappa_H=1.0, lambda=60.0)

@testset "Autodiff HOCBF terms match the closed form (cbf_auction pair_terms)" begin
    d, rng = K.AugmentedUnicycle(), Xoshiro(3)
    for _ in 1:50
        xi, xj = [randn(2); 2π * rand(); 0.1rand()], [randn(2); 2π * rand(); 0.1rand()]
        dx, dy = xi[1] - xj[1], xi[2] - xj[2]
        ei, ej = [cos(xi[3]), sin(xi[3])], [cos(xj[3]), sin(xj[3])]
        r = xi[4] * ei - xj[4] * ej
        hh, Lf = dx^2 + dy^2 - 0.16^2, 2(dx * r[1] + dy * r[2])
        a = K.Agent("u", d, K.UnicycleGoTo(), zeros(2))
        ψ, Lfψ, gi, gj = K.pair_terms(SF, a, xi, a, xj)
        @test ψ ≈ Lf + hh
        @test Lfψ ≈ 2sum(abs2, r) + Lf
        @test gi ≈ [2xi[4] * (-dx * ei[2] + dy * ei[1]), 2(dx * ei[1] + dy * ei[2])]
        @test gj ≈ [-2xj[4] * (-dx * ej[2] + dy * ej[1]), -2(dx * ej[1] + dy * ej[2])]
    end
end

stage1_of(sf, agents, x, unom) = K.stage1(sf, agents, K.barrier_terms(sf, agents, K.AbstractBarrier[], x),
                                          [K.prepare(K.admissible(a.dyn, x[i]), unom[i]) for (i, a) in enumerate(agents)])

# D ≤ β, hence the floor sum, holds while H > 0 and ω* is below its cap.
@testset "Floors fit the budget: Σ c_min ≤ N - 1 whenever D > 0 and H > 0" begin
    d, nom, rng = K.AugmentedUnicycle(), K.UnicycleGoTo(), Xoshiro(4)
    hits = 0
    for _ in 1:500
        N = rand(rng, 2:8)
        x = [[0.4randn(rng, 2); 2π * rand(rng); 0.01 + 0.09rand(rng)] for _ in 1:N]
        agents = [K.Agent("u", d, nom, randn(rng, 2)) for _ in 1:N]
        unom = [K.u_nominal(nom, d, x[i], agents[i].goal, 0.0) for i in 1:N]
        s = stage1_of(SF, agents, x, unom)
        s.D > 1e-9 && s.H > 0 && s.ω < 1e3 || continue
        hits += 1
        c_min = max.(0.0, 1 .- s.Δmax ./ s.D)
        @test sum(c_min) ≤ N - 1 + 1e-9
        # Both mechanisms are individually rational, budget balanced, and stay in [0, 1];
        # the capacity split has every agent use the same fraction D/β of its capacity.
        for m in (K.EvenSurplus(), K.CapacitySplit())
            c = K.allocate(m, c_min, s)
            @test all(c .≥ c_min .- 1e-12) && all(c .≤ 1.0 + 1e-12) && sum(c) ≈ N - 1
        end
        burden = (1 .- K.allocate(K.CapacitySplit(), c_min, s)) .* s.D
        @test all(isapprox.(burden, s.Δmax .* s.D ./ s.β; atol=1e-12))
    end
    @test hits > 50
end

# Reference: test/reference/antipodal_reference.py (cbf_auction, even split). Stage 1,
# floors, credit and trigger times must agree to rounding. cvxopt's local QP is loose
# (it misses its own burden target at ~16% of agent-steps), so inputs are checked by
# optimality instead: every target met, at no more cost than any cvxopt answer that meets it.
@testset "Two-stage replays cbf_auction's antipodal N = 8 run step by step" begin
    ref = npzread(joinpath(@__DIR__, "reference", "antipodal_n8_even.npz"))
    d, nom, goals = K.AugmentedUnicycle(), K.UnicycleGoTo(), ref["goals"]
    N, T = size(goals, 2), size(ref["z"], 1)
    agents = [K.Agent("u", d, nom, goals[:, i]) for i in 1:N]
    sf = K.TwoStage(barrier=K.Distance(d_safe=0.16), mechanism=K.EvenSurplus(cap=false),
                    kappa_pair=1.0, kappa_H=1.0, lambda=60.0, entry_low=0.0, entry_high=0.0)
    err, realloc, missed, costlier = 0.0, Int[], 0, 0.0
    for k in 1:T
        x = [ref["z"][k, :, i] for i in 1:N]
        unom = [K.u_nominal(nom, d, x[i], goals[:, i], 0.0) for i in 1:N]
        err = max(err, maximum(maximum(abs.(unom[i] - ref["vnom"][k, :, i])) for i in 1:N))
        boxes = [K.admissible(d, xi) for xi in x]
        A = stage1_of(sf, agents, x, unom).A
        u, dg = K.apply_filter!(sf, agents, K.AbstractBarrier[], [], [], x, unom, 0.0)
        for name in ("H", "D", "beta", "omega_star", "min_psibar")
            err = max(err, abs(dg[name][1] - ref[name][k]) / max(1, abs(ref[name][k])))
        end
        err = max(err, maximum(abs.(dg["Delta_max"] - ref["Delta_max"][k, :])), maximum(abs.(dg["c"] - ref["c"][k, :])))
        dg["realloc"][1] == 1 && push!(realloc, k - 1)
        for i in 1:N
            δ, ur, tol = ref["deltas"][k, i], ref["v"][k, :, i], 1e-9 * max(1, abs(ref["deltas"][k, i]))
            (dg["Delta"][i] < δ - tol || !all(boxes[i][1] .≤ u[i] .≤ boxes[i][2])) && (missed += 1)
            if dot(A[i], ur - unom[i]) ≥ δ - tol
                costlier = max(costlier, sum(abs2, u[i] - unom[i]) - sum(abs2, ur - unom[i]))
            end
        end
    end
    @test err < 1e-12
    @test realloc == Int.(ref["realloc"])
    @test missed == 0
    @test costlier < 1e-6
end

@testset "Campaign round trip" begin
    dir = mktempdir()
    scen = joinpath(pkgdir(Kamaji), "configs", "scenarios", "antipodal_di.yaml")
    path = joinpath(dir, "c.yaml")
    write(path, """
    name: test
    group: tests
    description: round trip
    scenario: $(repr(scen))
    filter: {type: NoFilter}
    sim: {dt: 0.1, duration: 2.0}
    seeds_per_case: 2
    sweep: {scenario.generator.n_agents: [3, 5]}
    trace: all
    """)
    dir = run_campaign(path; note="from the tests", root=joinpath(dir, "runs"))
    @test startswith(basename(dir), Dates.format(now(), "yyyy-mm-dd")) && endswith(dir, "_test")
    @test occursin("status: complete", read(joinpath(dir, "manifest.yaml"), String))
    @test isfile(joinpath(dir, "config", "scenarios", "antipodal_di.yaml"))
    HDF5.h5open(joinpath(dir, "campaign.h5")) do f
        @test length(read(f["summary/run_id"])) == 4
        @test all(==("ok"), read(f["summary/status"]))
        @test read(f["summary/scenario.generator.n_agents"]) == [3.0, 3.0, 5.0, 5.0]
        @test size(read(f["runs/000003/state/di"])) == (4, 5, 21)   # (nx, N, T) in Julia order
        @test read(f["meta/source_texts"])[1] isa String
    end
end

include("uam.jl")
include("polytope.jl")
include("scenario1.jl")

@testset "EvenSurplus caps credits at 1 and avoids over-delivery with bystanders" begin
    # N = 32: 2 active agents (c_min = 0) and 30 bystanders (c_min = 1)
    c_min = [0.0, 0.0, ones(30)...]
    c = K.allocate(K.EvenSurplus(), c_min, nothing)
    @test all(c_min .- 1e-12 .≤ c .≤ 1.0 + 1e-12)
    @test sum(c) ≈ 31.0
    @test c[1] ≈ 0.5 && c[2] ≈ 0.5 && all(c[3:end] .≈ 1.0)
    # Mixed partial floors
    c_min2 = [0.0, 0.2, 0.9, 1.0, 1.0]
    c2 = K.allocate(K.EvenSurplus(), c_min2, nothing)
    @test all(c_min2 .- 1e-12 .≤ c2 .≤ 1.0 + 1e-12)
    @test sum(c2) ≈ 4.0
    @test c2[3] ≈ 1.0 && c2[1] ≈ 0.4 && c2[2] ≈ 0.6
end

@testset "Per-class goal_tolerance and Quadrotor SO(3) projection" begin
    dq = vehicle("nasa_quad.yaml")
    dw = vehicle("lift_cruise.yaml")
    @test K.goal_tolerance(dq) == 5.0
    @test K.goal_tolerance(dw) == 50.0
    aq = K.Agent("nasa_quad", dq, K.QuadGoTo(), zeros(3), "passenger")
    aw = K.Agent("lift_cruise", dw, K.WingGoTo(V_cmd=dw.V_init), zeros(3), "passenger")
    @test K.agent_goal_tol(aq, nothing) == 5.0
    @test K.agent_goal_tol(aw, nothing) == 50.0
    @test K.agent_goal_tol(aw, 12.0) == 12.0
    # SO(3) re-orthonormalization restores orthogonality after perturbation
    x = K.initial_state(dq, [0.0, 0.0, -152.4], [100.0, 0.0, -152.4])
    x[7:15] .+= 1e-3 * [1, -2, 0.5, 0.3, 1.2, -0.7, -0.4, 0.6, 0.8]
    xp = K.project_state(dq, x)
    Rp = reshape(xp[7:15], 3, 3)
    @test norm(Rp' * Rp - I) < 1e-14 && abs(det(Rp) - 1.0) < 1e-14
end

@testset "Jet4 Stage-1 terms match nested ForwardDiff (quad, wing, mixed, obstacles)" begin
    dq = vehicle("nasa_quad.yaml")
    dw = vehicle("lift_cruise.yaml")
    rng = Xoshiro(11)
    sf4 = K.TwoStage(barrier=K.Separation(), mechanism=K.EvenSurplus(),
                     kappa_pair=0.45, kappa_H=0.66, S_nom=20.0, lambda=50.0, relative_degree=4)
    aq = K.Agent("nasa_quad", dq, K.QuadGoTo(), [1000.0, 0.0, -152.4], "passenger")
    aw = K.Agent("lift_cruise", dw, K.WingGoTo(V_cmd=dw.V_init), [1000.0, 0.0, -152.4], "passenger")
    # Reference nested-ForwardDiff pair evaluator
    function fd_pair(ai, xi, aj, xj)
        di, dj = ai.dyn, aj.dyn
        n, X = length(xi), [xi; xj]
        h0(Y) = K.h(sf4.barrier, ai, aj, K.position(di, Y[1:n]), K.position(dj, Y[n+1:end]))
        ψ = K.chain_top(Y -> K.joint_f(di, dj, Y, n), h0, 4, sf4.kappa_pair)
        Gi, Gj = K.g(di, xi), K.g(dj, xj)
        pad(G, first) = first ? [G; zeros(length(xj), size(G, 2))] : [zeros(n, size(G, 2)); G]
        ψ(X), K.along(ψ, X, K.joint_f(di, dj, X, n)),
        [K.along(ψ, X, pad(Gi, true)[:, k]) for k in axes(Gi, 2)],
        [K.along(ψ, X, pad(Gj, false)[:, k]) for k in axes(Gj, 2)]
    end
    T, α = K.trim(dw, dw.V_init, 152.4)
    xq = random_quad_state(dq, rng)
    xq[1:3] = [0.0, 0.0, -152.4]
    xw = [500.0, 120.0, -140.0, dw.V_init * 1.03, 0.4, -0.03, T * 1.05, α + 0.01, 0.25, 10.0, 0.02, -0.05]
    # Mixed quad–wing pair
    ψ_j, Lf_j, gi_j, gj_j = K.pair_terms(sf4, aq, xq, aw, xw)
    ψ_f, Lf_f, gi_f, gj_f = fd_pair(aq, xq, aw, xw)
    @test ψ_j ≈ ψ_f rtol = 1e-10
    @test Lf_j ≈ Lf_f rtol = 1e-10
    @test gi_j ≈ gi_f rtol = 1e-10
    @test gj_j ≈ gj_f rtol = 1e-10
    # Obstacles (NoFlyZone + Wall) on both quad and wing
    obs = K.AbstractBarrier[K.NoFlyZone(center=[100.0, 40.0], radius=45.72),
                            K.Wall(normal=[0.0, -1.0, 0.0], offset=228.6)]
    for (ag, x) in ((aq, xq), (aw, xw))
        ts = K.barrier_terms(sf4, [ag], obs, [x])
        for (k, b) in enumerate(obs)
            ψ_f, Lf_f, Lg_f = K.hocbf(ag.dyn, z -> K.h(b, K.position(ag.dyn, z)), x, 4, sf4.kappa_pair)
            @test ts[k][1] ≈ ψ_f rtol = 1e-10
            @test ts[k][2] ≈ Lf_f rtol = 1e-10
            @test ts[k][3][1][2] ≈ Lg_f rtol = 1e-10
        end
    end
    # Intruder (ConstantVelocity) on fixed-wing
    intr = K.Intruder(dyn=K.ConstantVelocity(velocity=[0.0, 20.6, 0.0]), x0=[700.0, 200.0, -152.4])
    ts_i = K.barrier_terms(sf4, [aw], K.AbstractBarrier[], [xw], [intr], [intr.x0])
    ψ_fi, Lf_fi, gi_fi, _ = fd_pair(aw, xw, intr, intr.x0)
    @test ts_i[1][1] ≈ ψ_fi rtol = 1e-10
    @test ts_i[1][2] ≈ Lf_fi rtol = 1e-10
    @test ts_i[1][3][1][2] ≈ gi_fi rtol = 1e-10
end

@testset "AntipodalFleet spawn enforces HOCBF levels ψ_0..ψ_3 ≥ 0" begin
    c = load_scenario_campaign("scenario1.yaml")
    agents, x0 = K.build_run(c, Dict{String,Any}("scenario.generator.n_agents" => 16,
                                                  "scenario.generator.layout" => "random_annulus",
                                                  "scenario.generator.radius" => 3000.0,
                                                  "scenario.generator.r_min" => 2000.0), UInt32(4))[1:2]
    p_jets = [K.position(a.dyn, K.drift_jet(a.dyn, x, 4)) for (a, x) in zip(agents, x0)]
    b = K.Separation()
    @test all(K.jet_levels_nonneg(K.h(b, agents[i], agents[j], p_jets[i], p_jets[j]), 4, 0.35)
              for i in 1:length(agents) for j in i+1:length(agents))
end

@testset "Pair-type kappa and matched S_k = κ_k^(r-1) * h_sat" begin
    dq = vehicle("nasa_quad.yaml")
    dw = vehicle("lift_cruise.yaml")
    aq1 = K.Agent("nasa_quad", dq, K.QuadGoTo(), [1000.0, 0.0, -152.4], "passenger")
    aq2 = K.Agent("nasa_quad", dq, K.QuadGoTo(), [-1000.0, 0.0, -152.4], "passenger")
    aw1 = K.Agent("lift_cruise", dw, K.WingGoTo(V_cmd=dw.V_init), [1000.0, 0.0, -152.4], "passenger")
    aw2 = K.Agent("lift_cruise", dw, K.WingGoTo(V_cmd=dw.V_init), [-1000.0, 0.0, -152.4], "passenger")
    sf = K.TwoStage(barrier=K.Separation(), mechanism=K.CapacitySplit(),
                    kappa_qq=0.55, kappa_ww=0.30, kappa_wq=0.40, kappa_H=0.25,
                    h_sat=400.0, lambda=100.0, relative_degree=4)
    @test K.barrier_kappa(sf, aq1, aq2) == 0.55
    @test K.barrier_kappa(sf, aw1, aw2) == 0.30
    @test K.barrier_kappa(sf, aq1, aw1) == 0.40
    @test K.barrier_kappa(sf, aw1, aq1) == 0.40
    @test K.barrier_kappa(sf, aq1) == 0.55
    @test K.barrier_kappa(sf, aw1) == 0.30
    xq1 = K.initial_state(dq, [0.0, 0.0, -152.4], aq1.goal)
    xq2 = K.initial_state(dq, [600.0, 0.0, -152.4], aq2.goal)
    xw1 = K.initial_state(dw, [0.0, 600.0, -152.4], aw1.goal)
    xw2 = K.initial_state(dw, [600.0, 600.0, -152.4], aw2.goal)
    obs = K.AbstractBarrier[K.NoFlyZone(center=[300.0, 300.0], radius=45.72)]
    intr = [K.Intruder(dyn=K.ConstantVelocity(velocity=[0.0, 20.6, 0.0]), x0=[300.0, -300.0, -152.4])]
    ts = K.barrier_terms(sf, [aq1, aq2, aw1, aw2], obs, [xq1, xq2, xw1, xw2], intr, [intr[1].x0])
    # 6 pairs: (q1,q2), (q1,w1), (q1,w2), (q2,w1), (q2,w2), (w1,w2); then 4 obs; then 4 intr
    expected_k = [0.55, 0.40, 0.40, 0.40, 0.40, 0.30,  0.55, 0.55, 0.30, 0.30,  0.55, 0.55, 0.30, 0.30]
    @test length(ts) == length(expected_k)
    for (k, κ) in enumerate(expected_k)
        @test ts[k][5] ≈ κ^3 * 400.0
    end
end

@testset "Active-set entry trigger fires on newcomer, not on already-active c_i=1 agent" begin
    # Construct 3 double integrators: (1,2) in active conflict (D > 0, D < β), (3) far away then enters
    d = K.DoubleIntegrator(dim=2, a_max=5.0)
    nom = K.GoalPD()
    ag = [K.Agent("a", d, nom, [10.0, 0.0]),
          K.Agent("b", d, nom, [-10.0, 0.0]),
          K.Agent("c", d, nom, [0.0, -10.0])]
    sf = K.TwoStage(barrier=K.Distance(d_safe=1.0), mechanism=K.CapacitySplit(),
                    kappa_pair=1.0, kappa_H=1.0, S_nom=5.0, lambda=10.0, relative_degree=2,
                    entry_low=0.01, entry_high=0.05)
    # Step 1: (1,2) closing gently with nominal thrust toward each other -> D > 0; agent 3 is 50 m away (inactive)
    x1 = [[-1.1, 0.0, 0.5, 0.0], [1.1, 0.0, -0.5, 0.0], [0.0, 50.0, 0.0, -0.5]]
    unom1 = [[4.0, 0.0], [-4.0, 0.0], [0.0, -4.0]]
    _, dg1 = K.apply_filter!(sf, ag, K.AbstractBarrier[], [], [], x1, unom1, 0.0)
    @test dg1["D"][1] > 0 && dg1["D"][1] < dg1["beta"][1] && dg1["realloc"][1] == 1.0
    @test sf.inactive_at_alloc == BitVector([false, false, true])
    # Step 2: agent 3 moves next to agent 2 (same closing speed as (1,2)) while (1,2) stays feasible -> T4 fires!
    x2 = [[-1.1, 0.0, 0.5, 0.0], [1.1, 0.0, -0.5, 0.0], [1.1, 2.2, 0.0, -1.0]]
    unom2 = [[4.0, 0.0], [-4.0, 0.0], [0.0, -4.0]]
    _, dg2 = K.apply_filter!(sf, ag, K.AbstractBarrier[], [], [], x2, unom2, 0.0)
    @test dg2["D"][1] > 0 && dg2["realloc"][1] == 1.0
    @test !sf.inactive_at_alloc[3]   # agent 3 is now active
    # Step 3: even if a mechanism intentionally gave active agent 3 c_3 = 1, T4 must NOT re-fire!
    sf.held = [0.5, 0.5, 1.0]
    _, dg3 = K.apply_filter!(sf, ag, K.AbstractBarrier[], [], [], x2, unom2, 0.0)
    @test dg3["realloc"][1] == 0.0
end

@testset "Control-envelope interaction graph: instant add, dwell drop, wall isolation" begin
    d = K.DoubleIntegrator(dim=2, a_max=5.0)
    nom = K.GoalPD()
    ag = [K.Agent("a", d, nom, [50.0, 0.0]), K.Agent("b", d, nom, [-50.0, 0.0])]
    wall = K.AbstractBarrier[K.Wall(normal=[0.0, -1.0], offset=2.0)]
    sf = K.TwoStage(barrier=K.Distance(d_safe=1.0), mechanism=K.CapacitySplit(),
                    kappa_pair=1.0, kappa_H=0.5, S_nom=5.0, lambda=10.0, relative_degree=2,
                    edge_rule="envelope", edge_dwell=1.0)
    # 1. Two distant agents sharing the same wall stay in 2 separate components (walls never bridge!)
    x_far = [[-40.0, 1.5, 0.0, 2.0], [40.0, 1.5, 0.0, 2.0]]
    u_nom = [[0.0, 4.0], [0.0, 4.0]]
    u_far, dg_far = K.apply_filter!(sf, ag, wall, [], [], x_far, u_nom, 0.0)
    @test dg_far["n_edges"][1] == 0.0 && dg_far["n_components"][1] == 2.0
    # Both still avoid the wall independently
    @test u_far[1][2] < u_nom[1][2] && u_far[2][2] < u_nom[2][2]
    # 2. Agents move close & closing -> edge added instantly (1 component, 1 edge)
    x_close = [[-1.5, 0.0, 2.0, 0.0], [1.5, 0.0, -2.0, 0.0]]
    _, dg_close = K.apply_filter!(sf, ag, wall, [], [], x_close, [[0.0, 0.0], [0.0, 0.0]], 0.1)
    @test dg_close["n_edges"][1] == 1.0 && dg_close["n_components"][1] == 1.0
    # 3. Agents separate -> edge stays active during dwell (< 1.0 s), then drops at >= 1.0 s!
    _, dg_hold1 = K.apply_filter!(sf, ag, wall, [], [], x_far, [[0.0, 0.0], [0.0, 0.0]], 0.2)
    @test dg_hold1["n_edges"][1] == 1.0
    _, dg_hold2 = K.apply_filter!(sf, ag, wall, [], [], x_far, [[0.0, 0.0], [0.0, 0.0]], 1.1)
    @test dg_hold2["n_edges"][1] == 1.0   # 0.9 s elapsed < 1.0 s dwell
    _, dg_drop = K.apply_filter!(sf, ag, wall, [], [], x_far, [[0.0, 0.0], [0.0, 0.0]], 1.25)
    @test dg_drop["n_edges"][1] == 0.0 && dg_drop["n_components"][1] == 2.0
    # 4. Verify Polytope outer_box on UAM Quadrotor + FixedWing (distant pair stays unconnected)
    dq, dw = vehicle("nasa_quad.yaml"), vehicle("lift_cruise.yaml")
    aq = K.Agent("nasa_quad", dq, K.QuadGoTo(), [10000.0, 0.0, -152.4], "passenger")
    aw = K.Agent("lift_cruise", dw, K.WingGoTo(V_cmd=dw.V_init), [-10000.0, 0.0, -152.4], "passenger")
    xq = K.initial_state(dq, [-8000.0, 0.0, -152.4], aq.goal)
    xw = K.initial_state(dw, [8000.0, 0.0, -152.4], aw.goal)
    sf_uam = K.TwoStage(barrier=K.Separation(), mechanism=K.CapacitySplit(),
                        kappa_qq=0.48, kappa_ww=0.58, kappa_wq=0.50, kappa_H=0.18,
                        h_sat=400.0, lambda=130.0, relative_degree=4,
                        edge_rule="envelope", edge_dwell=1.0)
    unq = K.u_nominal(aq.nominal, dq, xq, aq.goal, 0.0)
    unw = K.u_nominal(aw.nominal, dw, xw, aw.goal, 0.0)
    _, dg_uam = K.apply_filter!(sf_uam, [aq, aw], K.AbstractBarrier[], [], [], [xq, xw], [unq, unw], 0.0)
    @test dg_uam["n_edges"][1] == 0.0 && dg_uam["n_components"][1] == 2.0
end

# Custom extension test verifying public exports and 20-line plugin registration
Base.@kwdef struct TestDampedPoint <: AbstractDynamics
    dim::Int = 2
    damping::Float64 = 0.5
    a_max::Float64 = 2.0
end
register!(TestDampedPoint)
K.nx(d::TestDampedPoint) = 2 * d.dim
K.nu(d::TestDampedPoint) = d.dim
K.position(d::TestDampedPoint, x) = x[1:d.dim]
K.f(d::TestDampedPoint, x) = [x[d.dim+1:end]; -d.damping .* x[d.dim+1:end]]
K.g(d::TestDampedPoint, x) = [zeros(eltype(x), d.dim, d.dim); Matrix{eltype(x)}(I, d.dim, d.dim)]
K.admissible(d::TestDampedPoint, x) = (fill(-d.a_max, d.dim), fill(d.a_max, d.dim))
K.initial_state(d::TestDampedPoint, p, goal) = [p; zeros(d.dim)]
K.u_nominal(n::K.GoalPD, d::TestDampedPoint, x, goal, t) =
    clamp.(n.kp .* (goal - x[1:d.dim]) .- n.kd .* x[d.dim+1:end], -d.a_max, d.a_max)

@testset "Public exports and custom registered dynamics plugin" begin
    d = construct(Dict{String,Any}("type" => "TestDampedPoint", "dim" => 2, "damping" => 0.8, "a_max" => 1.5))
    @test d isa TestDampedPoint && d.damping == 0.8
    nom = K.GoalPD(kp=1.0, kd=1.5)
    ag = [Agent("p", d, nom, [1.0, 0.0]), Agent("p", d, nom, [-1.0, 0.0])]
    x0 = [K.initial_state(d, [-1.0, 0.05], [1.0, 0.0]), K.initial_state(d, [1.0, -0.05], [-1.0, 0.0])]
    sf = K.TwoStage(barrier=K.Distance(d_safe=0.25), mechanism=K.EvenSurplus(), kappa_pair=1.5, kappa_H=1.0, S_nom=1.0, lambda=20.0)
    tr = simulate(ag, x0, sf, SimSettings(dt=0.05, duration=6.0, goal_tol=0.1))
    m = run_metrics(tr, ag; goal_tol=0.1)
    @test m["min_h"] >= -1e-6 && tr.min_separation >= 0.25 - 1e-4
end

@testset "Jet4 elementary math matches 4th-order ForwardDiff" begin
    fd4(φ) = (
        φ(0.0),
        K.ForwardDiff.derivative(φ, 0.0),
        K.ForwardDiff.derivative(t -> K.ForwardDiff.derivative(φ, t), 0.0),
        K.ForwardDiff.derivative(t -> K.ForwardDiff.derivative(s -> K.ForwardDiff.derivative(φ, s), t), 0.0),
        K.ForwardDiff.derivative(t -> K.ForwardDiff.derivative(s -> K.ForwardDiff.derivative(u -> K.ForwardDiff.derivative(φ, u), s), t), 0.0),
    )
    a = K.Jet4(0.35, -0.4, 0.15, -0.08, 0.03)
    b = K.Jet4(-0.62, 0.25, -0.12, 0.05, -0.02)
    poly(j, t) = j.c0 + j.c1 * t + j.c2 * t^2 + j.c3 * t^3 + j.c4 * t^4
    for fn in (tan, sinh, cosh, tanh, atan, asin, acos)
        j = fn(a)
        ref = fd4(t -> fn(poly(a, t)))
        for k in 0:4
            @test K.jet_deriv(j, k) ≈ ref[k + 1] rtol = 1e-10 atol = 1e-12
        end
    end
    for fn2 in (hypot, atan)
        for (ja, jb, fa, fb) in ((a, b, t -> poly(a, t), t -> poly(b, t)),
                                 (a, 0.7, t -> poly(a, t), _ -> 0.7),
                                 (-0.5, b, _ -> -0.5, t -> poly(b, t)))
            j = fn2(ja, jb)
            ref = fd4(t -> fn2(fa(t), fb(t)))
            for k in 0:4
                @test K.jet_deriv(j, k) ≈ ref[k + 1] rtol = 1e-10 atol = 1e-12
            end
        end
    end
end

# Tutorial snippets from docs/tutorials/extending-kamaji.md
Base.@kwdef struct TutorialEllipticCylinder <: AbstractBarrier
    rx::Float64 = 0.30
    ry::Float64 = 0.20
end
register!(TutorialEllipticCylinder)
function K.h(b::TutorialEllipticCylinder, pi, pj)
    dx, dy = pi[1] - pj[1], pi[2] - pj[2]
    s = sqrt((dx / b.rx)^2 + (dy / b.ry)^2 + 1e-12)
    d = hypot(dx, dy)
    d - d / s
end

Base.@kwdef struct TutorialBoxKeepOut <: AbstractBarrier
    center::Vector{Float64} = [0.0, 0.0]
    half_extents::Vector{Float64} = [1.0, 1.0]
    smooth_k::Float64 = 10.0
end
register!(TutorialBoxKeepOut)
function K.h(b::TutorialBoxKeepOut, p)
    q1 = abs(p[1] - b.center[1]) - b.half_extents[1]
    q2 = abs(p[2] - b.center[2]) - b.half_extents[2]
    m = max(q1, q2)
    m + (log(exp(b.smooth_k * (q1 - m)) + exp(b.smooth_k * (q2 - m))) - log(2.0)) / b.smooth_k
end

Base.@kwdef struct TutorialWeightedSurplus <: AbstractMechanism
    weights::Vector{Float64} = Float64[]
end
register!(TutorialWeightedSurplus)
function K.allocate(m::TutorialWeightedSurplus, c_min, ctx)
    N = length(c_min)
    c = clamp.(c_min, 0.0, 1.0)
    w = isempty(m.weights) ? ones(N) : copy(m.weights[1:N])
    rem = (N - 1) - sum(c)
    free = c .< 1.0 - 1e-12
    while rem > 1e-12 && any(free)
        w_sum = sum(w[i] for i in 1:N if free[i])
        shares = [free[i] ? rem * (w[i] / w_sum) : 0.0 for i in 1:N]
        hit_cap = any(i -> free[i] && c[i] + shares[i] >= 1.0, 1:N)
        for i in 1:N
            free[i] || continue
            if hit_cap && c[i] + shares[i] >= 1.0
                rem -= 1.0 - c[i]; c[i] = 1.0; free[i] = false
            elseif !hit_cap
                c[i] += shares[i]
            end
        end
        hit_cap || break
    end
    return c
end

@testset "Tutorial barriers (EllipticCylinder on Jet4, inner-safe BoxKeepOut), mechanisms, and check=true" begin
    box_obs = TutorialBoxKeepOut()
    # Strict inner-safety: every point inside or on the boundary of [-1, 1]^2 has h <= 0
    @test K.h(box_obs, [0.96, 0.96]) < 0.0
    @test K.h(box_obs, [1.0, 0.0]) < 0.0
    @test K.h(box_obs, [1.0, 1.0]) <= 1e-15
    @test K.h(box_obs, [1.2, 0.0]) > 0.0

    # EllipticCylinder + BoxKeepOut run through TwoStage Jet4 HOCBFs without error
    d = K.DoubleIntegrator(dim=2, a_max=2.0)
    nom = K.GoalPD(kp=1.0, kd=1.5)
    ag = [Agent("p", d, nom, [2.0, 0.0]), Agent("p", d, nom, [-2.0, 0.0])]
    x0 = [[-2.0, 0.1, 0.0, 0.0], [2.0, -0.1, 0.0, 0.0]]
    sf = K.TwoStage(barrier=TutorialEllipticCylinder(), mechanism=TutorialWeightedSurplus(weights=[2.0, 1.0]),
                    kappa_pair=1.2, kappa_H=1.0, S_nom=1.0, lambda=20.0)
    obs = AbstractBarrier[TutorialBoxKeepOut(center=[0.0, 1.5], half_extents=[0.3, 0.3])]
    tr = simulate(ag, x0, sf, SimSettings(dt=0.05, duration=4.0); obstacles=obs)
    @test all(isfinite, tr.diag["H"]) && minimum(tr.diag["h"]) > 0.0

    # WeightedSurplus respects floors, cap <= 1, and budget balance
    c = K.allocate(TutorialWeightedSurplus(weights=[3.0, 1.0, 1.0]), [0.1, 0.0, 0.95], nothing)
    @test all([0.1, 0.0, 0.95] .- 1e-12 .<= c .<= 1.0 + 1e-12) && sum(c) ≈ 2.0

    # run_campaign(; check=true) throws after saving artifacts when any run fails
    dir = mktempdir()
    scen = joinpath(pkgdir(Kamaji), "configs", "scenarios", "antipodal_di.yaml")
    bad = joinpath(dir, "bad.yaml")
    write(bad, """
    name: bad
    group: tests
    description: intentional bad integrator
    scenario: $(repr(scen))
    filter: {type: NoFilter}
    sim: {dt: 0.1, duration: 0.2, integrator: no_such_integrator}
    """)
    @test_throws Exception run_campaign(bad; root=joinpath(dir, "runs"), check=true)
end
