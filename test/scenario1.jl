# Ellipsoidal separation barriers and heterogeneous 3D antipodal fleet generator.

function load_scenario_campaign(scen_file::String)
    scen = joinpath(pkgdir(Kamaji), "configs", "scenarios", scen_file)
    tmp = tempname() * ".yaml"
    K.YAML.write_file(tmp, Dict{String,Any}(
        "name" => "scen_test", "group" => "tests", "description" => "scenario loader helper",
        "scenario" => scen, "filter" => Dict{String,Any}("type" => "NoFilter"),
        "sim" => Dict{String,Any}("dt" => 0.02, "duration" => 1.0),
    ))
    c = K.load_campaign(tmp)
    rm(tmp; force=true)
    return c
end

const FT = 0.3048
dummy(cat) = K.Agent("x", K.DoubleIntegrator(dim=3), K.GoalPD(), zeros(3), cat)

@testset "Separation ellipsoids" begin
    b = K.Separation()
    P, D = dummy("passenger"), dummy("delivery")
    @test all(isapprox.(K.semi_axes(b, "passenger", "passenger") ./ FT, (612.4, 173.2); atol=0.1))
    @test all(isapprox.(K.semi_axes(b, "delivery", "delivery") ./ FT, (61.2, 26.0); atol=0.1))
    @test K.semi_axes(b, "passenger", "delivery") == K.semi_axes(b, "passenger", "passenger")
    for (ai, aj, R, H) in ((P, D, 500FT, 100FT), (D, D, 50FT, 15FT))
        rim = [R * cos(0.3), R * sin(0.3), H]
        @test abs(K.h(b, ai, aj, rim, zeros(3))) < 1e-12                  # cylinder rim on the ellipsoid
        @test K.h(b, ai, aj, 0.99 * [R, 0, 0], zeros(3)) < 0              # cylinder inside
        @test K.h(b, ai, aj, 0.99 * [0, 0, H], zeros(3)) < 0
        @test K.h(b, ai, aj, [0, 0, 1.01 * sqrt(3) * H], zeros(3)) > 0     # beyond c, outside
    end
    @test_throws Exception K.h(b, dummy(""), P, zeros(3), ones(3))
end

@testset "AntipodalFleet generator" begin
    c = load_scenario_campaign("scenario1.yaml")
    build(seed; kw...) = K.build_run(c, Dict{String,Any}("scenario.generator.$k" => v for (k, v) in kw), UInt32(seed))[1:2]
    profiles = (Dict("nasa_quad" => 1.0), Dict("nasa_quad" => 0.5, "delivery_quad" => 0.5),
                Dict("nasa_quad" => 0.5, "lift_cruise" => 0.5),
                Dict("nasa_quad" => 0.25, "delivery_quad" => 0.25, "lift_cruise" => 0.25, "qbit" => 0.25),
                Dict("lift_cruise" => 1.0))
    for fleet in profiles, N in (4, 8, 16, 32), layout in ("ring", "even_annulus", "random_annulus"), seed in (1, 2)
        agents, x0 = build(seed; n_agents=N, fleet, layout)
        p0 = [x[1:3] for x in x0]
        @test length(agents) == N
        @test all(count(a -> a.class == k, agents) == f * N for (k, f) in fleet)          # exact counts
        r = [hypot(p[1], p[2]) for p in p0]
        @test layout == "ring" ? all(r .≈ 15000) : all(10000 .≤ r .≤ 15000)
        @test all(abs(p[3] + 152.4) ≤ 1.0 for p in p0)                                      # 500 ft AGL ± noise
        θ = [atan(p[2], p[1]) for p in p0]
        layout == "random_annulus" || @test sort(mod.(θ, 2π)) ≈ 2π .* (0:N-1) ./ N atol = 1e-9
        for (a, p) in zip(agents, p0)                                                        # antipode + δ, own radius
            @test a.goal ≈ [hypot(p[1], p[2]) * cos(atan(p[2], p[1]) + π + 0.001), hypot(p[1], p[2]) * sin(atan(p[2], p[1]) + π + 0.001), -152.4]
        end
        @test all(K.h(K.Separation(), agents[i], agents[j], p0[i], p0[j]) ≥ 0 for i in 1:N for j in i+1:N)
    end

    # Seeded pairing: one seed gives the same slots and noise on every layout, both
    # annuli share their radii, and switching noise off changes only the altitudes.
    ring, ring_x = build(5; layout="ring")
    ann, ann_x = build(5; layout="even_annulus")
    rnd, rnd_x = build(5; layout="random_annulus")
    quiet, quiet_x = build(5; layout="even_annulus", noise=0.0)
    @test [a.class for a in ring] == [a.class for a in ann] == [a.class for a in rnd] == [a.class for a in quiet]
    @test [x[3] for x in ring_x] == [x[3] for x in ann_x] == [x[3] for x in rnd_x]
    @test sort([hypot(x[1], x[2]) for x in ann_x]) ≈ sort([hypot(x[1], x[2]) for x in rnd_x])
    @test all(x[3] == -152.4 for x in quiet_x) && [x[1:2] for x in quiet_x] == [x[1:2] for x in ann_x]
    @test [a.class for a in build(6)[1]] != [a.class for a in ring]                     # another seed, another order

    # Random draws that put a pair inside its ellipsoid are redrawn: 32 vehicles in a 2–3 km
    # annulus average about three overlapping pairs per draw.
    agents, x0 = build(3; n_agents=32, layout="random_annulus", radius=3000.0, r_min=2000.0)
    @test all(K.h(K.Separation(), agents[i], agents[j], x0[i][1:3], x0[j][1:3]) ≥ 0 for i in 1:32 for j in i+1:32)
    @test_throws Exception build(1; n_agents=6)                                          # 6 × 0.25 is not whole
end
