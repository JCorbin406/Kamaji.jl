"""
Cylindrical no-fly zone: a vertical cylinder of radius `radius` [m] centered at
`center` = (north, east), spanning every altitude, excluding the vehicle's centroid:

    h = √((p_n - c_n)² + (p_e - c_e)²) - radius

giving horizontal radial clearance in metres (singular only on the cylinder axis). A single-agent barrier.
"""
Base.@kwdef struct NoFlyZone <: AbstractBarrier
    center::Vector{Float64}
    radius::Float64
end
register!(NoFlyZone)

h(b::NoFlyZone, p) = sqrt((p[1] - b.center[1])^2 + (p[2] - b.center[2])^2) - b.radius

function barrier_grad(b::NoFlyZone, p::AbstractVector{Float64})
    dx = p[1] - b.center[1]
    dy = p[2] - b.center[2]
    invr = inv(hypot(dx, dy))
    [dx * invr, dy * invr, 0.0]
end
