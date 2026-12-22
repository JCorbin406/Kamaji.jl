"""
Half-space plane wall on the vehicle centroid: `h = normal ⋅ p + offset`, nonnegative on
the allowed side, with `normal` a unit vector pointing into the allowed region. A single-agent
barrier in metres (`scale` is retained for config backward compatibility and unused by `TwoStage`).
"""
Base.@kwdef struct Wall <: AbstractBarrier
    normal::Vector{Float64}
    offset::Float64
    scale::Float64 = 1.0
end
register!(Wall)

h(b::Wall, p) = dot(b.normal, p) + b.offset
barrier_scale(b::Wall) = b.scale
barrier_grad(b::Wall, ::AbstractVector{Float64}) = b.normal
