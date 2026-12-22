"""
Uncontrolled vehicle: dynamics `dyn` with no inputs, starting at `x0`. It is
integrated and logged with the agents and meets each of them through the filter's pairwise
barrier on the joint state, so its motion enters only through the drift; it holds no credit
and takes no part in the allocation. `category` selects the separation dimensions.
"""
Base.@kwdef struct Intruder{D<:AbstractDynamics}
    dyn::D
    x0::Vector{Float64}
    category::String = "intruder"
end
register!(Intruder)
