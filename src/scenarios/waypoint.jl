"""One agent of class `vehicle` starting at `start` and sent to `goal`, past any `obstacles`
and `intruders`. It starts heading toward `aim` (default the goal), so a different `aim` makes it turn."""
Base.@kwdef struct Waypoint <: AbstractScenario
    start::Vector{Float64}
    goal::Vector{Float64}
    aim::Vector{Float64} = goal
    vehicle::String
    obstacles::Vector = AbstractBarrier[]
    intruders::Vector = []
end
register!(Waypoint)

obstacles(s::Waypoint) = s.obstacles
intruders(s::Waypoint) = s.intruders

function generate(s::Waypoint, vehicles, seed)
    [agent(vehicles, s.vehicle, s.goal)], [initial_state(vehicles[s.vehicle].dyn, s.start, s.aim)]
end
