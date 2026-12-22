"""
State-dependent admissible set `𝒱_i(z) = {v : C v ≥ d}`. The first `nhard` rows are actuator
limits, never relaxed; the rest are state-limit chain conditions named `soft`, with slack
weights `w`. `ρ` is each input's natural range, which scales the weighted
nominal projection and local synthesis.
"""
struct Polytope
    C::Matrix{Float64}
    d::Vector{Float64}
    nhard::Int
    w::Vector{Float64}
    soft::Vector{String}
    ρ::Vector{Float64}
end

# Derivative of `φ` at `y` along `w`. Lie derivatives as directional derivatives keep each
# nesting level at one dual partial; nested full gradients at relative degree 4 blow up
# compile time and memory.
along(φ, y, w) = ForwardDiff.derivative(ε -> φ(y .+ ε .* w), 0.0)

"`ψ_{r-1}` of the chain `ψ_0 = ℓ`, `ψ_k = L_F ψ_{k-1} + κ ψ_{k-1}` for drift `F(y)`."
function chain_top(F, ℓ, r, κ)
    ψ = ℓ
    for _ in 1:r-1
        prev = ψ
        ψ = y -> along(prev, y, F(y)) + κ * prev(y)
    end
    ψ
end

"""
HOCBF chain of `ℓ(z) ≥ 0` with relative degree `r` and gain `κ`: `ψ_0 = ℓ`,
`ψ_k = L_f ψ_{k-1} + κ ψ_{k-1}`. Returns `(ψ_{r-1}, L_f ψ_{r-1}, L_g ψ_{r-1})`; the final
condition `L_f ψ + L_g ψ v + κ ψ ≥ 0` is a half-space in `v`.
"""
function hocbf(d::AbstractDynamics, ℓ, z, r, κ)
    top = chain_top(y -> f(d, y), ℓ, r, κ)
    G = g(d, z)
    top(z), along(top, z, f(d, z)), [along(top, z, G[:, j]) for j in axes(G, 2)]
end

"The chain condition of `ℓ` as a row `(a, b)` of `a ⋅ v ≥ b`."
function chain_row(d, ℓ, z, r, κ)
    ψ, Lf, Lg = hocbf(d, ℓ, z, r, κ)
    Lg, -(Lf + κ * ψ)
end

const LP_TOL = 1e-9

function pivot!(T, i, j)
    T[i, :] ./= T[i, j]
    for r in axes(T, 1)
        r == i || T[r, j] == 0 || (T[r, :] .-= T[r, j] .* T[i, :])
    end
end

# Maximize cost ⋅ x over the canonical tableau T = [A b] (basis columns are unit vectors),
# entering only `allowed` columns. Bland's rule, so degenerate pivots cannot cycle.
function simplex!(T, basis, cost, allowed)
    m, N = size(T, 1), size(T, 2) - 1
    for _ in 1:10_000
        cB = cost[basis]
        j = findfirst(j -> allowed[j] && j ∉ basis && cost[j] - dot(cB, view(T, :, j)) > LP_TOL, 1:N)
        j === nothing && return :optimal
        i, best = 0, Inf
        for r in 1:m
            T[r, j] > LP_TOL || continue
            q = T[r, end] / T[r, j]
            if q < best - LP_TOL || (q ≤ best + LP_TOL && basis[r] < basis[i])
                i, best = r, q
            end
        end
        i == 0 && return :unbounded
        pivot!(T, i, j)
        basis[i] = j
    end
    :iteration_limit
end

"""
`maximize c ⋅ y  s.t.  C y ≥ d`, `y` free, by a dense two-phase simplex. Returns
`(status, y)` with status `:optimal`, `:infeasible`, `:unbounded`, or `:iteration_limit`.
Sized for the per-vehicle problems here (a few unknowns, a few dozen rows).
"""
function lp(c, C, d)
    m, n = size(C)
    # y = y⁺ - y⁻ with surplus s: C y⁺ - C y⁻ - s = d, rows flipped so the right side is
    # ≥ 0, plus one artificial per row for the phase-1 basis.
    sg = ifelse.(d .< 0, -1.0, 1.0)
    T = [sg .* C  -sg .* C  -Matrix(Diagonal(sg))  Matrix(1.0I, m, m)  sg .* d]
    N = 2n + 2m
    art = (2n + m + 1):N
    basis = collect(art)
    st = simplex!(T, basis, [zeros(2n + m); -ones(m)], trues(N))
    st == :optimal || return st, zeros(n)
    sum(T[r, end] for r in 1:m if basis[r] in art; init=0.0) > 1e-7 * max(1.0, maximum(abs, d)) && return :infeasible, zeros(n)
    # Drive zero-level artificials out where a real column can replace them; rows where
    # none can are redundant and keep their artificial at zero.
    for r in 1:m
        basis[r] in art || continue
        j = findfirst(j -> abs(T[r, j]) > LP_TOL, 1:(2n + m))
        j === nothing || (pivot!(T, r, j); basis[r] = j)
    end
    allowed = [trues(2n + m); falses(m)]
    st = simplex!(T, basis, [c; -c; zeros(2m)], allowed)
    x = zeros(N)
    for r in 1:m
        x[basis[r]] = T[r, end]
    end
    st, x[1:n] - x[n+1:2n]
end

"""
Euclidean projection of `y0` onto `{y : C y ≥ d}` by a primal active-set method from the
feasible point `y`. Returns `(status, y)`; every iterate is feasible, so on `:iteration_limit`
`y` is still in the set, only not the closest point.
"""
function project(y0, C, d, y)
    tol = 1e-9
    all(C * y0 .≥ d .- tol) && return :optimal, copy(y0)
    y = copy(y)
    W = findall(C * y .- d .≤ tol)
    # Keep the working set well-conditioned (rows normalized, so 1e-6 is a clear margin).
    keep = Int[]
    for k in W
        rank(C[[keep; k], :]; atol=1e-6) == length(keep) + 1 && push!(keep, k)
    end
    W = keep
    n = length(y0)
    for _ in 1:500
        CW = C[W, :]
        # A full working set is a vertex: no step. Otherwise project onto its null space; the
        # step test is relative, since rounding in nearly dependent rows leaves a residue.
        # pinv, not a solve: a row added at a blocking step can be nearly dependent on the others.
        p = isempty(W) ? y0 - y : length(W) == n ? zero(y) : (I - pinv(CW) * CW) * (y0 - y)
        if norm(p) ≤ 1e-8 * max(1.0, norm(y0 - y))
            isempty(W) && return :optimal, y
            λ = pinv(CW') * (y - y0)
            all(λ .≥ -tol) && return :optimal, y
            # Bland's rule (lowest row index, here and among tied blocking rows) keeps the
            # method from cycling at degenerate vertices, where more rows are active than unknowns.
            deleteat!(W, argmin(i -> λ[i] < -tol ? W[i] : typemax(Int), eachindex(W)))
            continue
        end
        α, block = 1.0, 0
        for k in eachindex(d)
            k in W && continue
            s = dot(view(C, k, :), p)
            if s < -tol
                τ = max((d[k] - dot(view(C, k, :), y)) / s, 0.0)
                τ < α - tol && ((α, block) = (τ, k))
            end
        end
        y .+= α .* p
        block == 0 || push!(W, block)
    end
    :iteration_limit, y
end

"""
Emptiness check and fallback in the scaled input `y = v ./ ρ`: minimize the
weighted slack `Σ w_ℓ s_ℓ` with the actuator rows hard and each soft row relaxed by
`s_ℓ ≥ 0`. Returns `(C, d, ws, y)`: the rows of the set actually used (scaled,
row-normalized, relaxed; rows with no input part, satisfied after relaxation, dropped),
the weighted slacks `w_ℓ s_ℓ` (all zero when `𝒱_i` is nonempty), and a point `y` of the set.
"""
function scale_and_normalize(P::Polytope)
    C = P.C .* P.ρ'
    m = size(C, 1)
    nr = Vector{Float64}(undef, m)
    @inbounds for i in 1:m
        n = norm(view(C, i, :))
        nr[i] = n > 1e-12 ? n : 1.0
    end
    C ./ nr, P.d ./ nr, nr
end

function relax(P::Polytope, C::Matrix{Float64}, d::Vector{Float64}, nr::Vector{Float64})
    nv, ns, nh = length(P.ρ), length(P.soft), P.nhard
    obj = P.w .* nr[nh+1:end]
    # Variables [y; s'], s' = s / nr the slack of the normalized row.
    Cs = [C [zeros(nh, ns); Matrix(1.0I, ns, ns)]; zeros(ns, nv) Matrix(1.0I, ns, ns)]
    st, x = lp([zeros(nv); -obj ./ maximum(obj)], Cs, [d; zeros(ns)])
    st == :optimal || error("actuator limits infeasible ($st); the core of 𝒱_i should never be empty")
    s = max.(x[nv+1:end], 0.0)
    ws = obj .* s
    sum(ws) ≤ 1e-9 && (s .= 0; ws .= 0)
    d2 = copy(d)
    d2[nh+1:end] .-= s
    keep = [norm(view(C, i, :)) > 1e-9 for i in axes(C, 1)]
    C[keep, :], d2[keep], ws, x[1:nv]
end

function relax(P::Polytope)
    C, d, nr = scale_and_normalize(P)
    relax(P, C, d, nr)
end

"Weighted projection of `v0` onto the relaxed set `(C, d)` from its point `y`: `(status, v)`."
function project_input(P::Polytope, C, d, y, v0)
    st, yv = project(v0 ./ P.ρ, C, d, y)
    st, P.ρ .* yv
end

"Capacity `Δ_i^max = max A (v - v_nom)` over the relaxed set: `(status, Δmax, y_at_max)`."
function capacity(P::Polytope, C, d, A, vnom)
    a = A .* P.ρ
    norm(a) ≤ 1e-12 && return :optimal, 0.0, vnom ./ P.ρ
    st, y = lp(a ./ norm(a), C, d)
    st, max(0.0, dot(a, y) - dot(A, vnom)), y
end

"""
Local synthesis: the input closest to `vnom` in the `ρ`-weighted
norm with `A (v - vnom) ≥ δ`, inside the relaxed set, starting from the capacity point `ycap`.
"""
function synthesize(P::Polytope, C, d, A, δ, vnom, ycap)
    δ ≤ 0 && return :optimal, copy(vnom)
    a = A .* P.ρ
    st, y = project(vnom ./ P.ρ, [C; a' ./ norm(a)], [d; (δ + dot(A, vnom)) / norm(a)], ycap)
    st, P.ρ .* y
end

"Row margins `C v - d` of the unrelaxed set (negative where the input breaks a row)."
residual(P::Polytope, v) = P.C * v - P.d
residual(box::Tuple, v) = [v - box[1]; box[2] - v]
