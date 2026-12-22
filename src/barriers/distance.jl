"Pairwise distance barrier `h = |p_i - p_j|² - d_safe²`."
Base.@kwdef struct Distance <: AbstractBarrier
    d_safe::Float64
end
register!(Distance)

h(b::Distance, pi, pj) = sum(abs2, pi - pj) - b.d_safe^2

function barrier_grad(::Distance, ai, aj, pi::AbstractVector{Float64}, pj::AbstractVector{Float64})
    g = 2.0 .* (pi .- pj)
    g, -g
end
