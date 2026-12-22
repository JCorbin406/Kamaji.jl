"""
Scalar metrics of one run, for the campaign summary. Safety: `min_h`, the smallest barrier
value (every barrier term the filter logged, and every scenario obstacle); `min_H`; counts of
steps with `D > β` (`n_D_gt_beta`), an empty admissible set (`n_empty`, agent-steps), a solver
failure (`n_solver_fail`), and admissible rows broken by the applied input (`n_rows_broken`,
row-steps); `max_slack`, the largest weighted fallback slack. Performance, worst agent:
`peak_decel` (deceleration along the velocity), `max_deviation` (horizontal distance from the
start–goal line), `alt_excursion`, `time_to_goal` (first logged time within `goal_tol`, the run's arrival radius; NaN if never), and
`goal_dist` (distance left at the end).
"""
function run_metrics(tr::Trace, agents; goal_tol=nothing)
    d = tr.diag
    # NaN marks agents that have left at their goals.
    get_min(k) = haskey(d, k) ? minimum(filter(!isnan, d[k]); init=Inf) : Inf
    m = Dict{String,Float64}(
        "min_h" => min(get_min("h"), get_min("h_obstacle")),
        "min_H" => get_min("H"),
        "n_D_gt_beta" => haskey(d, "D") ? count(d["D"] .> d["beta"] .+ 1e-9) : 0,
        "n_empty" => haskey(d, "V_empty") ? count(>(0), d["V_empty"]) : 0,
        "n_solver_fail" => haskey(d, "solver_fail") ? count(>(0), d["solver_fail"]) : 0,
        "n_rows_broken" => sum((count(<(-1e-6), v) for (k, v) in d if endswith(k, "/residual")); init=0),
        "max_slack" => maximum((maximum(filter(!isnan, v); init=0.0) for (k, v) in d if endswith(k, "/slack")); init=0.0))
    decel, dev, alt, ttg, gd = 0.0, 0.0, 0.0, 0.0, 0.0
    for (i, a) in enumerate(agents)
        P = stack(position(a.dyn, x) for x in eachcol(tr.x[i]) if !isnan(x[1]))   # up to its arrival
        p0, g = P[:, 1], a.goal
        dt = diff(tr.t[axes(P, 2)])'                 # uneven at an arrival step
        v = diff(P; dims=2) ./ dt
        acc = diff(v; dims=2) ./ ((dt[1:end-1] .+ dt[2:end]) ./ 2)'
        for k in axes(acc, 2)
            vm = (v[:, k] + v[:, k+1]) / 2
            norm(vm) > 0.5 && (decel = max(decel, -dot(acc[:, k], vm) / norm(vm)))
        end
        u = normalize(g[1:2] - p0[1:2])
        dev = max(dev, maximum(abs(u[1] * (q[2] - p0[2]) - u[2] * (q[1] - p0[1])) for q in eachcol(P)))
        size(P, 1) ≥ 3 && (alt = max(alt, maximum(abs.(P[3, :] .- p0[3]))))   # planar models have no altitude
        tol_i = agent_goal_tol(a, goal_tol)
        k = findfirst(q -> norm(q - g) < tol_i, eachcol(P))
        ttg = k === nothing ? NaN : max(ttg, tr.t[k])
        gd = max(gd, norm(P[:, end] - g))
    end
    merge(m, Dict("peak_decel" => decel, "max_deviation" => dev, "alt_excursion" => alt,
                  "time_to_goal" => ttg, "goal_dist" => gd))
end
