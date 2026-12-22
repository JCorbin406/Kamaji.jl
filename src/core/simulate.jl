Base.@kwdef struct SimSettings
    dt::Float64              # control period; u is held over it
    duration::Float64
    substeps::Int = 1        # integration steps per control period
    integrator::String = "rk4"   # rk4 | euler
    log_every::Int = 1       # log every k-th control step
    stop_at_goal::Bool = true    # remove each agent once within goal_tol of its goal; the run ends when none remain
    goal_tol::Union{Float64,Nothing} = nothing   # nothing => per-class default `goal_tolerance(a.dyn)`
end

agent_goal_tol(a, goal_tol) = isnothing(goal_tol) ? goal_tolerance(a.dyn) : Float64(goal_tol)

"""
One run's record: `x[i]`, `u[i]`, `unom[i]` are `(n, T)` matrices for agent `i`, `xI[k]`
for intruder `k`; `diag[name]` is a `(m, T)` matrix.
"""
struct Trace
    t::Vector{Float64}
    x::Vector{Matrix{Float64}}
    u::Vector{Matrix{Float64}}
    unom::Vector{Matrix{Float64}}
    xI::Vector{Matrix{Float64}}
    diag::Dict{String,Matrix{Float64}}
    min_separation::Float64
end

function min_separation(agents, x)
    m = Inf
    for i in eachindex(agents), j in i+1:length(agents)
        m = min(m, norm(position(agents[i].dyn, x[i]) - position(agents[j].dyn, x[j])))
    end
    m
end

"""
Run one simulation. `obstacles` are single-agent barriers every agent sees; their values
are logged as `diag["h_obstacle"]` (agent-major: agent 1's obstacles first) under any filter.
`intruders` are uncontrolled vehicles, integrated alongside the agents. With `stop_at_goal`,
an agent leaves the simulation at the first step within `goal_tol` of its goal (that step is
always logged, so `t` can be uneven there; NaN afterwards), and the run ends once every agent
has left.
"""
function simulate(agents::Vector{<:Agent}, x0, sf::AbstractSafetyFilter, s::SimSettings; obstacles=AbstractBarrier[], intruders=[])
    N = length(agents)
    nsteps = round(Int, s.duration / s.dt)
    x = [copy(xi) for xi in x0]
    xI = [copy(b.x0) for b in intruders]
    xIs = [Vector{Float64}[] for _ in intruders]
    t_log = Float64[]
    xs, us, uns = [Vector{Float64}[] for _ in 1:N], [Vector{Float64}[] for _ in 1:N], [Vector{Float64}[] for _ in 1:N]
    diag_log = Dict{String,Vector{Vector{Float64}}}()
    dmin = Inf
    dt_sub = s.dt / s.substeps
    active = trues(N)
    step = s.integrator == "rk4" ? rk4 : s.integrator == "euler" ? euler :
           error("integrator must be rk4 or euler; got \"$(s.integrator)\"")
    for k in 0:nsteps
        t = k * s.dt
        unom = [active[i] ? u_nominal(a.nominal, a.dyn, x[i], a.goal, t) : fill(NaN, nu(a.dyn)) for (i, a) in enumerate(agents)]
        u, diag = apply_filter!(sf, agents, obstacles, intruders, xI, x, unom, t, active)
        isempty(obstacles) || (diag["h_obstacle"] = [active[i] ? h(b, position(a.dyn, x[i])) : NaN for (i, a) in enumerate(agents) for b in obstacles])
        dmin = min(dmin, min_separation(agents[active], x[active]))
        arriving = [s.stop_at_goal && active[i] && norm(position(a.dyn, x[i]) - a.goal) < agent_goal_tol(a, s.goal_tol) for (i, a) in enumerate(agents)]
        if k % s.log_every == 0 || any(arriving)   # an arrival is always logged

            push!(t_log, t)
            for i in 1:N
                push!(xs[i], active[i] ? copy(x[i]) : fill(NaN, length(x[i]))); push!(us[i], u[i]); push!(uns[i], unom[i])
            end
            foreach((l, xk) -> push!(l, copy(xk)), xIs, xI)
            for (name, v) in diag
                push!(get!(diag_log, name, Vector{Float64}[]), v)
            end
        end
        active .&= .!arriving
        (k == nsteps || !any(active)) && break
        for i in findall(active), _ in 1:s.substeps
            x[i] = step(agents[i].dyn, x[i], u[i], dt_sub)
        end
        for (k, b) in enumerate(intruders), _ in 1:s.substeps
            xI[k] = step(b.dyn, xI[k], Float64[], dt_sub)
        end
    end
    # A removed agent's own diagnostics (agent<i>/...) stop when it leaves; pad them with NaN.
    pad(v) = [v; [fill(NaN, length(v[1])) for _ in length(v)+1:length(t_log)]]
    Trace(t_log, reduce.(hcat, xs), reduce.(hcat, us), reduce.(hcat, uns), reduce.(hcat, xIs),
          Dict(k => reduce(hcat, pad(v)) for (k, v) in diag_log), dmin)
end
