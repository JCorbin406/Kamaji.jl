"""
The two-stage safety filter. All agents still in the simulation form one connected
component, so the third re-allocation trigger (membership change) fires only when an agent
leaves at its goal. Diagnostics keep their full size, NaN for agents that have left.

Stage 1: each pair's `barrier` (agent pairs and agent–intruder pairs, the intruder's motion
entering through the drift), and each agent's single-agent `obstacles`, goes through the
HOCBF recursion up to `relative_degree` with gain `kappa_pair` (or pair-type-specific
`kappa_qq`, `kappa_ww`, `kappa_wq` with single-agent barriers inheriting the agent's own
class gain), is scaled (tanh on the safe side, linear on the unsafe side, by
`S_k = κ_k^(r-1) * h_sat` when `h_sat` is finite or `S_nom` otherwise),
and composed by log-sum-exp with
sharpness `lambda` into `H`, which decays at `α(H) = kappa_H H`. This gives
`A_i = L_{G_i} H`, the optimal decay `ω*`, the deficit `D`, and the capacities `Δ_i^max`.

Stage 2: floors `c_i,min = max(0, 1 - Δ_i^max / D)`, credit `c` from `mechanism` (or the
floors themselves when `D > β` leaves a negative surplus), burden
targets `(1 - c_i) D`, and each agent's local synthesis. The allocation is held and
recomputed when `D` turns positive, when held targets no longer cover `D` feasibly
(one exceeds its capacity, or they sum to less than `D`), when component membership changes, or when an agent that was inactive at `t_alloc` (`Δ_i^max < entry_low * β`) enters
the active conflict (`Δ_i^max > entry_high * β`; `entry_high = 0` disables).

An agent whose `admissible` set is a box keeps the identity-weighted closed form (the
`cbf_auction` replay). A `Polytope` agent is checked for emptiness and relaxed if needed,
its nominal is projected onto the set, its capacity is a linear program, and its
synthesis a `ρ`-weighted QP.
"""
Base.@kwdef mutable struct TwoStage{B<:AbstractBarrier,M<:AbstractMechanism} <: AbstractSafetyFilter
    barrier::B
    mechanism::M
    kappa_pair::Float64 = NaN
    kappa_qq::Float64 = NaN         # quad–quad pairs and quad single-agent barriers
    kappa_ww::Float64 = NaN         # wing–wing pairs and wing single-agent barriers
    kappa_wq::Float64 = NaN         # wing–quad pairs
    kappa_H::Float64
    S_nom::Float64 = 1.0
    h_sat::Float64 = NaN            # when finite, per-barrier S_k = κ_k^(r-1) * h_sat
    lambda::Float64
    relative_degree::Int = 2
    entry_low::Float64 = 0.01       # active-set entry trigger: inactive at t_alloc if Δ_i^max < entry_low * β
    entry_high::Float64 = 0.05      # fires if an inactive agent reaches Δ_i^max > entry_high * β (0 = disabled)
    edge_rule::String = "complete"  # "complete" (K_N) | "envelope" (control-envelope graph)
    edge_dwell::Float64 = 1.0       # safe dwell duration [s] before dropping an active envelope edge
    held::Vector{Float64} = Float64[]               # held allocation (complete mode); empty while D = 0
    inactive_at_alloc::BitVector = BitVector()      # agents below entry_low * β at last allocation (complete mode)
    edge_active::Dict{Tuple{Int,Int},Bool} = Dict{Tuple{Int,Int},Bool}()
    edge_safe_since::Dict{Tuple{Int,Int},Float64} = Dict{Tuple{Int,Int},Float64}()
    comp_held::Dict{Tuple{Vararg{Int}},Vector{Float64}} = Dict{Tuple{Vararg{Int}},Vector{Float64}}()
    comp_inact::Dict{Tuple{Vararg{Int}},BitVector} = Dict{Tuple{Vararg{Int}},BitVector}()
end
register!(TwoStage)

# Barrier-specific HOCBF gain: falls back to kappa_pair whenever pair-type gains are unset.
@inline function barrier_kappa(sf::TwoStage, a)
    a.dyn isa FixedWing && isfinite(sf.kappa_ww) && return sf.kappa_ww
    a.dyn isa Quadrotor && isfinite(sf.kappa_qq) && return sf.kappa_qq
    sf.kappa_pair
end
@inline function barrier_kappa(sf::TwoStage, ai, aj)
    wi, wj = ai.dyn isa FixedWing, aj.dyn isa FixedWing
    qi, qj = ai.dyn isa Quadrotor, aj.dyn isa Quadrotor
    wi && wj && isfinite(sf.kappa_ww) && return sf.kappa_ww
    qi && qj && isfinite(sf.kappa_qq) && return sf.kappa_qq
    ((wi && qj) || (qi && wj)) && isfinite(sf.kappa_wq) && return sf.kappa_wq
    sf.kappa_pair
end
@inline barrier_scale(sf::TwoStage, κ::Float64) = isfinite(sf.h_sat) ? κ^(sf.relative_degree - 1) * sf.h_sat : sf.S_nom

joint_f(di, dj, X, n) = [f(di, X[1:n]); f(dj, X[n+1:end])]

"Final-level `ψ`, `L_F ψ`, and `L_G ψ` split into agent i's and agent j's blocks, on the joint state."
function pair_terms(sf, ai, xi, aj, xj, κ::Float64=barrier_kappa(sf, ai, aj))
    r = sf.relative_degree
    if r ≤ 4
        pi_jet, Γi = position_jet(ai.dyn, xi, r)
        pj_jet, Γj = position_jet(aj.dyn, xj, r)
        hj = h(sf.barrier, ai, aj, pi_jet, pj_jet)
        ψ, Lf = jet_hocbf(hj, r, κ)
        gi, gj = barrier_grad(sf.barrier, ai, aj, position(ai.dyn, xi), position(aj.dyn, xj))
        return ψ, Lf, Γi' * gi, Γj' * gj
    end
    di, dj = ai.dyn, aj.dyn
    n, X = length(xi), [xi; xj]
    h0(Y) = h(sf.barrier, ai, aj, position(di, Y[1:n]), position(dj, Y[n+1:end]))
    ψ = chain_top(Y -> joint_f(di, dj, Y, n), h0, r, κ)
    Gi, Gj = g(di, xi), g(dj, xj)
    pad(G, first) = first ? [G; zeros(length(xj), size(G, 2))] : [zeros(n, size(G, 2)); G]
    ψ(X), along(ψ, X, joint_f(di, dj, X, n)),
    [along(ψ, X, pad(Gi, true)[:, k]) for k in axes(Gi, 2)], [along(ψ, X, pad(Gj, false)[:, k]) for k in axes(Gj, 2)]
end

# Barrier terms (ψ, L_F ψ, [(agent, L_{G_i} ψ)], raw h, scale S_k): pairs first, then each
# agent's obstacles, then each agent–intruder pair (the intruder's input block is empty).
function barrier_terms(sf, agents, obstacles, x, intruders=[], xI=[])
    N = length(agents)
    r = sf.relative_degree
    if r ≤ 4
        # Compute each agent's position jet and decoupling matrix ONCE (O(N) instead of O(N²)).
        p_jets = Vector{Vector{Jet4}}(undef, N)
        Γs = Vector{Matrix{Float64}}(undef, N)
        p0s = Vector{Vector{Float64}}(undef, N)
        for i in 1:N
            p_jets[i], Γs[i] = position_jet(agents[i].dyn, x[i], r)
            p0s[i] = position(agents[i].dyn, x[i])
        end
        n_terms = div(N * (N - 1), 2) + N * length(obstacles) + N * length(intruders)
        terms = Vector{Tuple{Float64,Float64,Vector{Tuple{Int,Vector{Float64}}},Float64,Float64}}(undef, n_terms)
        idx = 0
        for i in 1:N, j in i+1:N
            κ = barrier_kappa(sf, agents[i], agents[j])
            hj = h(sf.barrier, agents[i], agents[j], p_jets[i], p_jets[j])
            ψ, Lf = jet_hocbf(hj, r, κ)
            gi, gj = barrier_grad(sf.barrier, agents[i], agents[j], p0s[i], p0s[j])
            idx += 1
            terms[idx] = (ψ, Lf, [(i, Γs[i]' * gi), (j, Γs[j]' * gj)], hj.c0, barrier_scale(sf, κ))
        end
        for i in 1:N, b in obstacles
            κ = barrier_kappa(sf, agents[i])
            hj = h(b, p_jets[i])
            ψ, Lf = jet_hocbf(hj, r, κ)
            gi = barrier_grad(b, p0s[i])
            idx += 1
            terms[idx] = (ψ, Lf, [(i, Γs[i]' * gi)], hj.c0, barrier_scale(sf, κ))
        end
        if !isempty(intruders)
            pI_jets = [position(b.dyn, drift_jet(b.dyn, xI[k], r)) for (k, b) in enumerate(intruders)]
            pI0s = [position(b.dyn, xI[k]) for (k, b) in enumerate(intruders)]
            for i in 1:N, (k, b) in enumerate(intruders)
                κ = barrier_kappa(sf, agents[i])
                hj = h(sf.barrier, agents[i], b, p_jets[i], pI_jets[k])
                ψ, Lf = jet_hocbf(hj, r, κ)
                gi, _ = barrier_grad(sf.barrier, agents[i], b, p0s[i], pI0s[k])
                idx += 1
                terms[idx] = (ψ, Lf, [(i, Γs[i]' * gi)], hj.c0, barrier_scale(sf, κ))
            end
        end
        return terms
    end
    terms = [(κ = barrier_kappa(sf, agents[i], agents[j]);
              t = pair_terms(sf, agents[i], x[i], agents[j], x[j], κ);
              (t[1], t[2], [(i, t[3]), (j, t[4])],
               h(sf.barrier, agents[i], agents[j], position(agents[i].dyn, x[i]), position(agents[j].dyn, x[j])),
               barrier_scale(sf, κ)))
             for i in 1:N for j in i+1:N]
    for (i, a) in enumerate(agents), b in obstacles
        κ = barrier_kappa(sf, a)
        ψ, Lf, Lg = hocbf(a.dyn, z -> h(b, position(a.dyn, z)), x[i], r, κ)
        push!(terms, (ψ, Lf, [(i, Lg)], h(b, position(a.dyn, x[i])), barrier_scale(sf, κ)))
    end
    for (i, a) in enumerate(agents), (k, b) in enumerate(intruders)
        κ = barrier_kappa(sf, a)
        t = pair_terms(sf, a, x[i], b, xI[k], κ)
        push!(terms, (t[1], t[2], [(i, t[3])], h(sf.barrier, a, b, position(a.dyn, x[i]), position(b.dyn, xI[k])), barrier_scale(sf, κ)))
    end
    terms
end

# Per-agent admissible-set work, done once per step: the relaxed rows, weighted slacks,
# a feasible point, and the projected nominal. A box needs none of it.
function prepare(adm::Tuple, unom)
    (; adm, C=nothing, d=nothing, ws=Float64[], y=nothing, unom=unom, fail=false)
end
function prepare(P::Polytope, unom)
    C, d, nr = scale_and_normalize(P)
    y0 = unom ./ P.ρ
    # Fast path: if unom already satisfies every row of P, 𝒱_i is nonempty and projection is identity.
    if all(i -> dot(view(C, i, :), y0) ≥ d[i] - 1e-9, axes(C, 1))
        keep = [norm(view(C, i, :)) > 1e-9 for i in axes(C, 1)]
        return (; adm=P, C=C[keep, :], d=d[keep], ws=zeros(length(P.soft)), y=y0, unom=copy(unom), fail=false)
    end
    C2, d2, ws, y = relax(P, C, d, nr)
    st, v = project_input(P, C2, d2, y, unom)
    (; adm=P, C=C2, d=d2, ws, y, unom=v, fail=st != :optimal)   # a non-optimal v is still in the set
end

# A_i (v - v_nom) is linear, so over a box its maximum is at a vertex.
capacity_of(p, A) = p.adm isa Tuple ?
    (max(0.0, dot(A, ifelse.(A .≥ 0, p.adm[2], p.adm[1]) .- p.unom)), true, nothing) :
    ((st, Δ, y) = capacity(p.adm, p.C, p.d, A, p.unom); (Δ, st == :optimal, y))

function stage1(sf::TwoStage, agents, terms, prep)
    N = length(agents)
    ψ = Float64[t[1] for t in terms]   # typed, so a lone agent's empty list still sums
    S = Float64[t[5] for t in terms]
    ψbar = [p ≥ 0 ? tanh(p / Sk) : p / Sk for (p, Sk) in zip(ψ, S)]
    slope = [p ≥ 0 ? (1 - tanh(p / Sk)^2) / Sk : 1 / Sk for (p, Sk) in zip(ψ, S)]
    # H = -(1/λ) log Σ exp(-λ ψ̄_k), shifted for stability; e / Σe are its weights.
    z = -sf.lambda .* ψbar
    m = maximum(z; init=-Inf)   # no barriers (a lone agent): H = Inf, so D = 0
    e = exp.(z .- m)
    H = -(m + log(sum(e))) / sf.lambda
    coef = e ./ sum(e) .* slope
    A = [zeros(nu(a.dyn)) for a in agents]
    LfH = 0.0
    for (k, t) in enumerate(terms)
        for (i, Lg) in t[3]
            A[i] .+= coef[k] .* Lg
        end
        LfH += coef[k] * t[2]
    end
    caps = [capacity_of(prep[i], A[i]) for i in 1:N]
    Δmax = first.(caps)
    β = sum(Δmax)
    αH = sf.kappa_H * H
    Av = sum(dot(A[i], prep[i].unom) for i in 1:N)
    # Capped where α(H) ≈ 0, and 1 once H ≤ 0.
    ω = αH ≤ 1e-9 ? 1.0 : min(max(1.0, (-LfH - Av - β) / αH), 1e3)
    D = max(0.0, -LfH - ω * αH - Av)
    (; H, D, β, ω, A, Δmax, LfH, b=-LfH - ω * αH, ψ, ψbar, cap_ok=[c[2] for c in caps],
       ycap=[c[3] for c in caps], min_ψbar=minimum(ψbar; init=Inf))
end

# min |v - v̂|² s.t. A⋅(v - v̂) ≥ δ, lb ≤ v ≤ ub. By KKT, v = clamp(v̂ + λA, lb, ub) for
# the smallest λ ≥ 0 that meets δ, and the burden is nondecreasing in λ, so bisect.
# A δ above capacity returns the capacity vertex.
function synthesize(A, δ, lb, ub, v̂)
    δ ≤ 0 && return copy(v̂)
    v(λ) = clamp.(v̂ .+ λ .* A, lb, ub)
    burden(λ) = dot(A, v(λ) - v̂)
    lo, hi = 0.0, 1.0
    while burden(hi) < δ && hi < 1e12
        lo, hi = hi, 2hi
    end
    for _ in 1:100
        mid = (lo + hi) / 2
        burden(mid) < δ ? (lo = mid) : (hi = mid)
    end
    v(hi)
end

function local_input(p, A, δ, Δmax, ycap)
    p.adm isa Tuple && return synthesize(A, δ, p.adm..., p.unom), true
    st, v = synthesize(p.adm, p.C, p.d, A, min(δ, Δmax), p.unom, ycap)
    v, st == :optimal   # a non-optimal v still meets the target inside the set
end

term_keys(ag, nobs, nint) = [[(:pair, ag[i], ag[j]) for i in eachindex(ag) for j in i+1:length(ag)];
                             [(:obstacle, a, b) for a in ag for b in 1:nobs]; [(:intruder, a, k) for a in ag for k in 1:nint]]

function apply_filter!(sf::TwoStage, agents, obstacles, intruders, xI, x, unom, t, active=trues(length(agents)))
    N, ix = length(agents), findall(active)
    if sf.edge_rule == "envelope"
        if t == 0.0
            empty!(sf.edge_active); empty!(sf.edge_safe_since)
            empty!(sf.comp_held);   empty!(sf.comp_inact)
        end
        u, d = filter_step_envelope(sf, agents[ix], ix, obstacles, intruders, xI, x[ix], unom[ix], t)
    elseif all(active)
        return filter_step(sf, agents, obstacles, intruders, xI, x, unom)
    else
        u, d = filter_step(sf, agents[ix], obstacles, intruders, xI, x[ix], unom[ix])
    end
    all(active) && return u, d
    full(v, n, at) = (w = fill(NaN, n); w[at] = v; w)
    for k in ("c", "c_min", "Delta_max", "delta", "Delta", "V_empty", "solver_fail")
        d[k] = full(d[k], N, ix)
    end
    # Barrier terms in barrier_terms order (pairs, then obstacles, then intruders), all agents.
    slot = Dict(k => n for (n, k) in enumerate(term_keys(1:N, length(obstacles), length(intruders))))
    at = [slot[k] for k in term_keys(ix, length(obstacles), length(intruders))]
    for k in ("h", "psi", "psibar")
        d[k] = full(d[k], length(slot), at)
    end
    d = Dict((m = match(r"^agent(\d+)/(.*)$", k); m === nothing ? k : "agent$(ix[parse(Int, m[1])])/$(m[2])") => v for (k, v) in d)
    uf = [fill(NaN, nu(a.dyn)) for a in agents]
    uf[ix] = u
    uf, d
end

# Exact 3-D bounding box [a_min, a_max] of Γ_i 𝒱_i (6 LPs per agent) for O(N) pair LP skipping
# with zero approximation: min_{v ∈ 𝒱_i} (Γ_i' g)⋅v = min_{a ∈ Γ_i 𝒱_i} g⋅a ≥ box_min_dot(g, a_min, a_max).
function snap_box(d::AbstractDynamics, x, p, r::Int)
    p.adm isa Tuple && return nothing
    _, Γ = position_jet(d, x, r)
    m = size(Γ, 1)
    amin = Vector{Float64}(undef, m)
    amax = Vector{Float64}(undef, m)
    for row in 1:m
        ar = vec(Γ[row, :])
        base = dot(ar, p.unom)
        dpos, ok1, _ = capacity_of(p, ar)
        dneg, ok2, _ = capacity_of(p, -ar)
        (ok1 && ok2) || return nothing
        amax[row] = base + dpos
        amin[row] = base - dneg
    end
    amin, amax
end

@inline function box_min_dot(A::AbstractVector{Float64}, lb::AbstractVector{Float64}, ub::AbstractVector{Float64})
    s = 0.0
    @inbounds for k in eachindex(A)
        a = A[k]
        s += a ≥ 0.0 ? a * lb[k] : a * ub[k]
    end
    s
end

function connected_components(adj::BitMatrix)
    N = size(adj, 1)
    vis = falses(N)
    comps = Vector{Vector{Int}}()
    for s in 1:N
        vis[s] && continue
        comp = Int[s]; vis[s] = true; q = 1
        while q ≤ length(comp)
            u = comp[q]; q += 1
            for v in 1:N
                if adj[u, v] && !vis[v]
                    vis[v] = true; push!(comp, v)
                end
            end
        end
        sort!(comp)
        push!(comps, comp)
    end
    comps
end

"""
Per-component Stage 1 + Stage 2 using the control-envelope interaction graph:
- Agent–agent edge (i, j) is added immediately whenever worst-case margin
  `m_ij = L_F ψ_ij + κ_H ψ_ij + min_{𝒱_i} L_{G_i} ψ_ij v_i + min_{𝒱_j} L_{G_j} ψ_ij v_j < 0`,
  and dropped once `m_ij ≥ 0` has held continuously for `edge_dwell` seconds.
- Single-agent barriers (walls, no-fly zones, intruders) attach only to their owning agent and
  never bridge two agents into one component.
- Each connected component composes only its active agent–agent edges plus its own agents'
  single-agent barriers, running Stage 1 + Stage 2 independently with per-component held credits.
"""
function filter_step_envelope(sf::TwoStage, agents, gids, obstacles, intruders, xI, x, unom, t)
    N = length(agents)
    prep = [prepare(admissible(a.dyn, x[i]), unom[i]) for (i, a) in enumerate(agents)]
    terms = barrier_terms(sf, agents, obstacles, x, intruders, xI)
    n_pairs = div(N * (N - 1), 2)
    use_sbox = sf.relative_degree ≤ 4 && N ≥ 8
    sboxes = use_sbox ? [snap_box(agents[i].dyn, x[i], prep[i], sf.relative_degree) for i in 1:N] : fill(nothing, N)
    p0s = use_sbox ? [position(agents[i].dyn, x[i]) for i in 1:N] : Vector{Vector{Float64}}()

    # 1. Update agent–agent interaction graph via exact worst-case control-envelope test.
    adj = falses(N, N)
    pair_edge_active = falses(n_pairs)
    pidx = 0
    for i in 1:N, j in i+1:N
        pidx += 1
        ψ, Lf, lg_list, _, _ = terms[pidx]
        Ai, Aj = lg_list[1][2], lg_list[2][2]
        key = (gids[i], gids[j])
        # Fast exact 3-D Γ_i 𝒱_i bounding-box lower bound skips pair LPs whenever provably m_ij ≥ 0.
        safe = false
        if use_sbox && sboxes[i] !== nothing && sboxes[j] !== nothing
            gi, gj = barrier_grad(sf.barrier, agents[i], agents[j], p0s[i], p0s[j])
            bi, bj = sboxes[i], sboxes[j]
            if Lf + sf.kappa_H * ψ + box_min_dot(gi, bi[1], bi[2]) + box_min_dot(gj, bj[1], bj[2]) ≥ 0.0
                safe = true
            end
        end
        if !safe
            Δi_neg, _, _ = capacity_of(prep[i], -Ai)
            Δj_neg, _, _ = capacity_of(prep[j], -Aj)
            m_ij = Lf + sf.kappa_H * ψ + (dot(Ai, prep[i].unom) - Δi_neg) + (dot(Aj, prep[j].unom) - Δj_neg)
            safe = m_ij ≥ 0.0
        end
        if !safe
            sf.edge_active[key] = true
            sf.edge_safe_since[key] = NaN
        elseif get(sf.edge_active, key, false)
            ts = get(sf.edge_safe_since, key, NaN)
            if isnan(ts)
                sf.edge_safe_since[key] = t
                sf.edge_dwell ≤ 0.0 && (sf.edge_active[key] = false; delete!(sf.edge_safe_since, key))
            elseif t - ts ≥ sf.edge_dwell - 1e-12
                sf.edge_active[key] = false
                delete!(sf.edge_safe_since, key)
            end
        end
        if get(sf.edge_active, key, false)
            adj[i, j] = adj[j, i] = true
            pair_edge_active[pidx] = true
        end
    end

    # 2. Connected components over agents only (walls/NFZs/intruders never connect two agents).
    comps = connected_components(adj)
    n_edges = count(pair_edge_active)

    # Pre-index pair, obstacle, and intruder terms so each component picks only its own terms.
    n_obs = length(obstacles)
    n_int = length(intruders)
    n_terms = length(terms)
    u = Vector{Vector{Float64}}(undef, N)
    c_out = zeros(N); cmin_out = zeros(N); dmax_out = zeros(N)
    delta_out = zeros(N); Delta_out = zeros(N)
    vemp_out = [Float64(any(>(0), p.ws)) for p in prep]
    sfail_out = [Float64(p.fail) for p in prep]
    A_out = [zeros(nu(a.dyn)) for a in agents]
    psi_out = fill(NaN, n_terms)
    psibar_out = fill(NaN, n_terms)
    h_out = Float64[tm[4] for tm in terms]   # ALL pairwise + obstacle + intruder h always logged

    # Map agent -> component id and local index inside its component
    comp_of = zeros(Int, N)
    loc_of = zeros(Int, N)
    for (cid, comp) in enumerate(comps), (li, ai) in enumerate(comp)
        comp_of[ai] = cid
        loc_of[ai] = li
    end
    comp_term_idx = [Int[] for _ in eachindex(comps)]
    pidx = 0
    for i in 1:N, j in i+1:N
        pidx += 1
        pair_edge_active[pidx] && push!(comp_term_idx[comp_of[i]], pidx)
    end
    base_obs = n_pairs
    for i in 1:N, b in 1:n_obs
        push!(comp_term_idx[comp_of[i]], base_obs + (i - 1) * n_obs + b)
    end
    base_int = n_pairs + N * n_obs
    for i in 1:N, k in 1:n_int
        push!(comp_term_idx[comp_of[i]], base_int + (i - 1) * n_int + k)
    end

    # 3. Solve Stage 1 + Stage 2 independently on each connected component.
    active_keys = Set{Tuple{Vararg{Int}}}()
    any_realloc = false
    min_H = Inf
    min_psibar = Inf
    # Binding-component scalar diagnostics (prioritize largest D - β shortfall, then largest D, then smallest H)
    bind_score = (-Inf, -Inf, -Inf)
    bind_D = 0.0; bind_β = 0.0; bind_ω = 1.0; bind_LfH = 0.0; bind_b = 0.0; bind_Av = 0.0

    for (cid, comp) in enumerate(comps)
        M = length(comp)
        ckey = Tuple(gids[i] for i in comp)
        push!(active_keys, ckey)
        tidxs = comp_term_idx[cid]
        if isempty(tidxs)
            # Isolated agent with no obstacles/intruders: nominal projected onto 𝒱_i
            for i in comp
                u[i] = prep[i].unom
            end
            delete!(sf.comp_held, ckey); delete!(sf.comp_inact, ckey)
            continue
        end
        # Remap global term agent indices to local 1:M
        c_terms = [(tm = terms[ti];
                    (tm[1], tm[2], [(loc_of[a], lg) for (a, lg) in tm[3]], tm[4], tm[5]))
                   for ti in tidxs]
        c_agents = agents[comp]
        c_prep = prep[comp]
        s = stage1(sf, c_agents, c_terms, c_prep)

        held = get!(sf.comp_held, ckey, Float64[])
        inact = get!(sf.comp_inact, ckey, BitVector())
        if s.D ≤ 1e-9
            empty!(held); empty!(inact)
            c_min, c, δ = zeros(M), zeros(M), zeros(M)
        else
            c_min = max.(0.0, 1 .- s.Δmax ./ s.D)
            entry_hit = sf.entry_high > 0 && length(inact) == M && s.β > 1e-12 &&
                        any(k -> inact[k] && s.Δmax[k] > sf.entry_high * s.β, 1:M)
            if isempty(held) || any((1 .- held) .* s.D .- s.Δmax .> 1e-12 * s.D) || sum(held) > M - 1 + 1e-9 || entry_hit
                held = sum(c_min) > M - 1 ? copy(c_min) : allocate(sf.mechanism, c_min, s)
                inact = sf.entry_high > 0 && s.β > 1e-12 ? BitVector(s.Δmax .< sf.entry_low * s.β) : BitVector()
                sf.comp_held[ckey] = held
                sf.comp_inact[ckey] = inact
                any_realloc = true
            end
            c = copy(held)
            δ = (1 .- c) .* s.D
        end
        loc = [local_input(c_prep[k], s.A[k], δ[k], s.Δmax[k], s.ycap[k]) for k in 1:M]
        uc = first.(loc)
        Av_c = sum(dot(s.A[k], uc[k]) for k in 1:M)
        for (k, i) in enumerate(comp)
            u[i] = uc[k]
            c_out[i] = c[k]; cmin_out[i] = c_min[k]
            dmax_out[i] = s.Δmax[k]; delta_out[i] = δ[k]
            Delta_out[i] = dot(s.A[k], uc[k] - c_prep[k].unom)
            sfail_out[i] = Float64(c_prep[k].fail || !s.cap_ok[k] || !loc[k][2])
            A_out[i] = s.A[k]
        end
        for (k, ti) in enumerate(tidxs)
            psi_out[ti] = s.ψ[k]
            psibar_out[ti] = s.ψbar[k]
        end
        s.H < min_H && (min_H = s.H)
        s.min_ψbar < min_psibar && (min_psibar = s.min_ψbar)
        sat_excess = s.D > s.β + 1e-9 ? (s.D - s.β) : -Inf
        sc = (sat_excess, s.D, -s.H)
        if sc > bind_score
            bind_score = sc
            bind_D = s.D; bind_β = s.β; bind_ω = s.ω
            bind_LfH = s.LfH; bind_b = s.b; bind_Av = Av_c
        end
    end
    for kold in collect(keys(sf.comp_held))
        kold in active_keys || (delete!(sf.comp_held, kold); delete!(sf.comp_inact, kold))
    end

    diag = Dict("H" => [min_H], "D" => [bind_D], "beta" => [bind_β], "omega_star" => [bind_ω],
                "LfH" => [bind_LfH], "b" => [bind_b], "Av" => [bind_Av],
                "min_psibar" => [min_psibar], "realloc" => [Float64(any_realloc)],
                "n_edges" => [Float64(n_edges)], "n_components" => [Float64(length(comps))],
                "max_component" => [Float64(maximum(length, comps; init=0))],
                "h" => h_out, "psi" => psi_out, "psibar" => psibar_out,
                "c" => c_out, "c_min" => cmin_out, "Delta_max" => dmax_out, "delta" => delta_out,
                "Delta" => Delta_out, "V_empty" => vemp_out, "solver_fail" => sfail_out)
    for i in 1:N
        diag["agent$i/A"] = A_out[i]
        diag["agent$i/u_nom"] = prep[i].unom
        diag["agent$i/residual"] = residual(prep[i].adm, u[i])
        prep[i].adm isa Polytope && (diag["agent$i/slack"] = prep[i].ws)
    end
    u, diag
end

function filter_step(sf::TwoStage, agents, obstacles, intruders, xI, x, unom)
    N = length(agents)
    length(sf.held) == N || (empty!(sf.held); empty!(sf.inactive_at_alloc))   # an agent has left: re-allocate (membership trigger)
    prep = [prepare(admissible(a.dyn, x[i]), unom[i]) for (i, a) in enumerate(agents)]
    terms = barrier_terms(sf, agents, obstacles, x, intruders, xI)
    s = stage1(sf, agents, terms, prep)
    realloc = false
    if s.D ≤ 1e-9
        empty!(sf.held)
        empty!(sf.inactive_at_alloc)
        c_min, c, δ = zeros(N), zeros(N), zeros(N)
    else
        c_min = max.(0.0, 1 .- s.Δmax ./ s.D)
        # Recompute when D turns positive, when held targets no longer cover D feasibly,
        # or (if enabled) when an agent inactive at t_alloc enters the active conflict set.
        entry_hit = sf.entry_high > 0 && length(sf.inactive_at_alloc) == N && s.β > 1e-12 &&
                    any(i -> sf.inactive_at_alloc[i] && s.Δmax[i] > sf.entry_high * s.β, 1:N)
        if isempty(sf.held) || any((1 .- sf.held) .* s.D .- s.Δmax .> 1e-12 * s.D) || sum(sf.held) > N - 1 + 1e-9 || entry_hit
            # D > β leaves no surplus: every agent gets its floor and delivers its full capacity.
            sf.held = sum(c_min) > N - 1 ? copy(c_min) : allocate(sf.mechanism, c_min, s)
            sf.inactive_at_alloc = sf.entry_high > 0 && s.β > 1e-12 ? BitVector(s.Δmax .< sf.entry_low * s.β) : BitVector()
            realloc = true
        end
        c = copy(sf.held)
        δ = (1 .- c) .* s.D
    end
    loc = [local_input(prep[i], s.A[i], δ[i], s.Δmax[i], s.ycap[i]) for i in 1:N]
    u = first.(loc)
    diag = Dict("H" => [s.H], "D" => [s.D], "beta" => [s.β], "omega_star" => [s.ω],
                "LfH" => [s.LfH], "b" => [s.b], "Av" => [sum(dot(s.A[i], u[i]) for i in 1:N)],
                "min_psibar" => [s.min_ψbar], "realloc" => [Float64(realloc)],
                "n_edges" => [Float64(div(N * (N - 1), 2))], "n_components" => [N > 0 ? 1.0 : 0.0],
                "max_component" => [Float64(N)],
                "h" => [t[4] for t in terms], "psi" => s.ψ, "psibar" => s.ψbar,
                "c" => c, "c_min" => c_min, "Delta_max" => s.Δmax, "delta" => δ,
                "Delta" => [dot(s.A[i], u[i] - prep[i].unom) for i in 1:N],
                "V_empty" => [Float64(any(>(0), p.ws)) for p in prep],
                "solver_fail" => [Float64(prep[i].fail || !s.cap_ok[i] || !loc[i][2]) for i in 1:N])
    for i in 1:N
        diag["agent$i/A"] = s.A[i]
        diag["agent$i/u_nom"] = prep[i].unom          # after projection onto 𝒱_i
        diag["agent$i/residual"] = residual(prep[i].adm, u[i])
        prep[i].adm isa Polytope && (diag["agent$i/slack"] = prep[i].ws)
    end
    u, diag
end
