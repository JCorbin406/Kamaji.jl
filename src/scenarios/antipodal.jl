"""
`n_agents` evenly spaced on a ring of `radius`, each sent to the antipodal point.
`random_rotation` rotates the whole ring by a seeded angle; `goal_offset` [rad] moves every
goal the same way around the ring, which breaks the head-on symmetry.
"""
Base.@kwdef struct Antipodal <: AbstractScenario
    n_agents::Int
    radius::Float64
    vehicle::String
    random_rotation::Bool = false
    goal_offset::Float64 = 0.0
end
register!(Antipodal)

function generate(s::Antipodal, vehicles, seed)
    d = vehicles[s.vehicle].dyn
    θ0 = s.random_rotation ? 2π * rand(stream(seed, :angles)) : 0.0
    npos = length(position(d, zeros(nx(d))))
    agents, x0 = Agent[], Vector{Float64}[]
    for i in 0:s.n_agents-1
        θ = θ0 + 2π * i / s.n_agents
        p = [s.radius * cos(θ); s.radius * sin(θ); zeros(npos - 2)]
        goal = [s.radius * cos(θ + π + s.goal_offset); s.radius * sin(θ + π + s.goal_offset); zeros(npos - 2)]
        push!(agents, agent(vehicles, s.vehicle, goal))
        push!(x0, initial_state(d, p, goal))
    end
    [a for a in agents], x0
end
