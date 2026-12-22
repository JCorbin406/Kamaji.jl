"""
Capacity-proportional split: each agent's burden is its share of the collective capacity,
`Δ_i = D Δ_i^max / β`, i.e. credit `c_i = 1 - Δ_i^max / β`, so every agent uses the same
fraction `D/β` of its capacity. Budget-balanced (`Σ c = N - 1`), individually rational
whenever `D ≤ β`, and scale-invariant.
"""
Base.@kwdef struct CapacitySplit <: AbstractMechanism end
register!(CapacitySplit)

allocate(::CapacitySplit, c_min, ctx) = 1 .- ctx.Δmax ./ ctx.β
