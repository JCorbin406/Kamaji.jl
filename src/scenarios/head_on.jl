"""
Two agents head-on along north at `altitude` [m]: `vehicle_a` flies from the origin to
`distance` north, `vehicle_b` the reverse, offset `offset` east so the conflict is not
exactly symmetric.
"""
Base.@kwdef struct HeadOn <: AbstractScenario
    vehicle_a::String
    vehicle_b::String
    distance::Float64
    offset::Float64 = 0.0
    altitude::Float64
    obstacles::Vector = AbstractBarrier[]
    intruders::Vector = []
end
register!(HeadOn)

obstacles(s::HeadOn) = s.obstacles
intruders(s::HeadOn) = s.intruders

function generate(s::HeadOn, vehicles, seed)
    z = -s.altitude
    sa, ga = [0.0, 0.0, z], [s.distance, 0.0, z]
    sb, gb = [s.distance, s.offset, z], [0.0, s.offset, z]
    [agent(vehicles, s.vehicle_a, ga), agent(vehicles, s.vehicle_b, gb)],
    [initial_state(vehicles[s.vehicle_a].dyn, sa, ga), initial_state(vehicles[s.vehicle_b].dyn, sb, gb)]
end

"""
Two agents flying north at `altitude` [m], `vehicle_b` starting `lead` m ahead of `vehicle_a`
and offset `offset` east; both are sent `distance` north of the origin, so a faster
`vehicle_a` has to overtake.
"""
Base.@kwdef struct Overtake <: AbstractScenario
    vehicle_a::String
    vehicle_b::String
    distance::Float64
    lead::Float64
    offset::Float64 = 0.0
    altitude::Float64
    obstacles::Vector = AbstractBarrier[]
    intruders::Vector = []
end
register!(Overtake)

obstacles(s::Overtake) = s.obstacles
intruders(s::Overtake) = s.intruders

function generate(s::Overtake, vehicles, seed)
    z = -s.altitude
    sa, ga = [0.0, 0.0, z], [s.distance, 0.0, z]
    sb, gb = [s.lead, s.offset, z], [s.distance, s.offset, z]
    [agent(vehicles, s.vehicle_a, ga), agent(vehicles, s.vehicle_b, gb)],
    [initial_state(vehicles[s.vehicle_a].dyn, sa, ga), initial_state(vehicles[s.vehicle_b].dyn, sb, gb)]
end
