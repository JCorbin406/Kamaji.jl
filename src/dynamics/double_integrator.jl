"""
Double integrator in `dim` dimensions: `x = [p; v]`, `u = a`, `|a_k| ≤ a_max`.
"""
Base.@kwdef struct DoubleIntegrator <: AbstractDynamics
    dim::Int = 2
    a_max::Float64 = 1.0
end
register!(DoubleIntegrator)

nx(d::DoubleIntegrator) = 2d.dim
nu(d::DoubleIntegrator) = d.dim
position(d::DoubleIntegrator, x) = x[1:d.dim]
f(d::DoubleIntegrator, x) = [x[d.dim+1:end]; zeros(d.dim)]
g(d::DoubleIntegrator, x) = [zeros(d.dim, d.dim); I(d.dim)]
admissible(d::DoubleIntegrator, x) = (fill(-d.a_max, d.dim), fill(d.a_max, d.dim))
initial_state(d::DoubleIntegrator, p, goal) = [p; zeros(d.dim)]
decoupling_matrix(d::DoubleIntegrator, x::AbstractVector{Float64}, p0_jet::Vector{Jet4}, r::Int) =
    r == 2 ? Matrix{Float64}(I, d.dim, d.dim) : invoke(decoupling_matrix, Tuple{AbstractDynamics,AbstractVector{Float64},Vector{Jet4},Int}, d, x, p0_jet, r)
