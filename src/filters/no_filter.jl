"Pass the nominal inputs through unchanged."
Base.@kwdef struct NoFilter <: AbstractSafetyFilter end
register!(NoFilter)

apply_filter!(::NoFilter, agents, obstacles, intruders, xI, x, unom, t, active=nothing) =(unom, Dict{String,Vector{Float64}}())
