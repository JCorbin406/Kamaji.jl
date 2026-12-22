"""
Heterogeneous 3D antipodal fleet generator: `n_agents` vehicles each fly to the antipodal
point of their start, rotated by `goal_offset` [rad], at `altitude` [m AGL] in NED. `fleet`
maps class name to its fraction of the fleet; the counts must be whole.

`layout`: `ring` (radius `radius`, even angle slots), `even_annulus` (even slots, radius
uniform in `[r_min, radius]`), or `random_annulus` (angle and radius uniform). Each goal is at
its agent's own radius and the nominal altitude. `noise` is the half-width [m] of a uniform
start-altitude perturbation (0 = off). Vehicles take slots by a seeded permutation of the
class list. Random layouts are redrawn until every pair starts outside `spawn_check` (and satisfies
HOCBF chain levels `ψ_1..ψ_{spawn_rd-1} ≥ 0` when `spawn_kappa > 0`).
Seed streams: `:permutation`, `:noise`, `:radii`, `:angles`.
"""
Base.@kwdef struct AntipodalFleet <: AbstractScenario
    n_agents::Int
    fleet::Dict{String,Float64}
    layout::String = "ring"
    radius::Float64 = 15000.0
    r_min::Float64 = 10000.0
    altitude::Float64 = 152.4
    noise::Float64 = 0.0
    goal_offset::Float64 = 0.001
    spawn_check::AbstractBarrier = Separation()
    spawn_kappa::Float64 = 0.35   # > 0 also enforces HOCBF levels ψ_1..ψ_{spawn_rd-1} ≥ 0 at spawn
    spawn_rd::Int = 4
end
register!(AntipodalFleet)

function spawn_valid(s::AntipodalFleet, agents, x0)
    N = length(agents)
    if s.spawn_kappa ≤ 0.0
        return all(h(s.spawn_check, agents[i], agents[j], position(agents[i].dyn, x0[i]), position(agents[j].dyn, x0[j])) ≥ 0.0
                   for i in 1:N for j in i+1:N)
    end
    p_jets = [position(agents[i].dyn, drift_jet(agents[i].dyn, x0[i], s.spawn_rd)) for i in 1:N]
    for i in 1:N, j in i+1:N
        hj = h(s.spawn_check, agents[i], agents[j], p_jets[i], p_jets[j])
        jet_levels_nonneg(hj, s.spawn_rd, s.spawn_kappa) || return false
    end
    true
end

function generate(s::AntipodalFleet, vehicles, seed)
    N = s.n_agents
    s.layout in ("ring", "even_annulus", "random_annulus") || error("layout must be ring, even_annulus or random_annulus; got \"$(s.layout)\"")
    counts = Dict(c => f * N for (c, f) in s.fleet)
    all(isinteger, values(counts)) && sum(values(counts)) == N || error("fleet $(s.fleet) does not give whole counts summing to $N")
    classes = shuffle(stream(seed, :permutation), [c for c in sort(collect(keys(counts))) for _ in 1:Int(counts[c])])
    ε = s.noise > 0 ? s.noise .* (2 .* rand(stream(seed, :noise), N) .- 1) : zeros(N)
    radii, angles = stream(seed, :radii), stream(seed, :angles)
    for _ in 1:1000
        θ = s.layout == "random_annulus" ? 2π .* rand(angles, N) : 2π .* (0:N-1) ./ N
        r = s.layout == "ring" ? fill(s.radius, N) : s.r_min .+ (s.radius - s.r_min) .* rand(radii, N)
        start = [[r[i] * cos(θ[i]), r[i] * sin(θ[i]), -s.altitude + ε[i]] for i in 1:N]
        goal = [[r[i] * cos(θ[i] + π + s.goal_offset), r[i] * sin(θ[i] + π + s.goal_offset), -s.altitude] for i in 1:N]
        agents = [agent(vehicles, classes[i], goal[i]) for i in 1:N]
        x0 = [initial_state(agents[i].dyn, start[i], goal[i]) for i in 1:N]
        spawn_valid(s, agents, x0) && return agents, x0
    end
    error("no spawn with every pair separated after 1000 draws")
end
