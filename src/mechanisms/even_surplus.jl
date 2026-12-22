"""
Even surplus split: each agent receives its feasibility floor plus an equal share of the surplus
`C_surplus = (N - 1) - Σ c_min`. With `cap = true` (the default), credits are capped at 1
and any excess from capped agents (e.g. distant bystanders with `c_min ≈ 1`) is water-filled
evenly across the remaining uncapped agents, keeping `c ∈ [c_min, 1]` and `Σ c = N - 1` so
active agents do not over-deliver `D` when `N ≥ 3`. `cap = false` reproduces the legacy
uncapped formula for the `cbf_auction` reference replay test.
"""
Base.@kwdef struct EvenSurplus <: AbstractMechanism
    cap::Bool = true
end
register!(EvenSurplus)

function allocate(m::EvenSurplus, c_min, ctx)
    N = length(c_min)
    m.cap || return c_min .+ ((N - 1) - sum(c_min)) / N
    c = clamp.(c_min, 0.0, 1.0)
    rem = (N - 1) - sum(c)
    rem ≤ 0.0 && return c
    free = c .< 1.0 - 1e-12
    while rem > 1e-12 && any(free)
        share = rem / count(free)
        capped = false
        for i in eachindex(c)
            free[i] || continue
            if c[i] + share ≥ 1.0
                rem -= 1.0 - c[i]
                c[i] = 1.0
                free[i] = false
                capped = true
            end
        end
        if !capped
            for i in eachindex(c)
                free[i] && (c[i] += share)
            end
            break
        end
    end
    c
end
