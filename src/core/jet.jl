"""
Order-4 truncated Taylor polynomial `a(t) = c0 + c1 t + c2 t² + c3 t³ + c4 t⁴` (where
`c_k = a^{(k)}(0) / k!`). Stack-allocated (`isbits`), zero heap allocations, supporting
exact HOCBF Lie derivatives up to relative degree 4 without nested ForwardDiff closures.
"""
struct Jet4 <: Real
    c0::Float64
    c1::Float64
    c2::Float64
    c3::Float64
    c4::Float64
end

Jet4(x::Real) = Jet4(Float64(x), 0.0, 0.0, 0.0, 0.0)
Jet4(x::Jet4) = x

Base.promote_rule(::Type{Jet4}, ::Type{<:Real}) = Jet4
Base.convert(::Type{Jet4}, x::Real) = Jet4(x)
Base.convert(::Type{Jet4}, x::Jet4) = x
Base.zero(::Type{Jet4}) = Jet4(0.0, 0.0, 0.0, 0.0, 0.0)
Base.zero(::Jet4) = Jet4(0.0, 0.0, 0.0, 0.0, 0.0)
Base.one(::Type{Jet4}) = Jet4(1.0, 0.0, 0.0, 0.0, 0.0)
Base.one(::Jet4) = Jet4(1.0, 0.0, 0.0, 0.0, 0.0)
Base.float(x::Jet4) = x
Base.conj(x::Jet4) = x
Base.real(x::Jet4) = x

Base.:(==)(a::Jet4, b::Jet4) = a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2 && a.c3 == b.c3 && a.c4 == b.c4
Base.:<(a::Jet4, b::Jet4) = a.c0 < b.c0
Base.isless(a::Jet4, b::Jet4) = isless(a.c0, b.c0)
Base.isfinite(a::Jet4) = isfinite(a.c0) && isfinite(a.c1) && isfinite(a.c2) && isfinite(a.c3) && isfinite(a.c4)

@inline Base.:+(a::Jet4, b::Jet4) = Jet4(a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3, a.c4 + b.c4)
@inline Base.:-(a::Jet4, b::Jet4) = Jet4(a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3, a.c4 - b.c4)
@inline Base.:-(a::Jet4) = Jet4(-a.c0, -a.c1, -a.c2, -a.c3, -a.c4)
@inline Base.abs(a::Jet4) = a.c0 < 0.0 ? -a : a

@inline Base.:+(a::Jet4, s::Float64) = Jet4(a.c0 + s, a.c1, a.c2, a.c3, a.c4)
@inline Base.:+(s::Float64, a::Jet4) = Jet4(s + a.c0, a.c1, a.c2, a.c3, a.c4)
@inline Base.:-(a::Jet4, s::Float64) = Jet4(a.c0 - s, a.c1, a.c2, a.c3, a.c4)
@inline Base.:-(s::Float64, a::Jet4) = Jet4(s - a.c0, -a.c1, -a.c2, -a.c3, -a.c4)
@inline Base.:*(s::Float64, a::Jet4) = Jet4(s * a.c0, s * a.c1, s * a.c2, s * a.c3, s * a.c4)
@inline Base.:*(a::Jet4, s::Float64) = s * a
@inline Base.:/(a::Jet4, s::Float64) = inv(s) * a

@inline function Base.:*(a::Jet4, b::Jet4)
    Jet4(a.c0 * b.c0,
         a.c0 * b.c1 + a.c1 * b.c0,
         a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0,
         a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0,
         a.c0 * b.c4 + a.c1 * b.c3 + a.c2 * b.c2 + a.c3 * b.c1 + a.c4 * b.c0)
end

@inline function Base.:/(a::Jet4, b::Jet4)
    ib = inv(b.c0)
    c0 = a.c0 * ib
    c1 = (a.c1 - c0 * b.c1) * ib
    c2 = (a.c2 - c0 * b.c2 - c1 * b.c1) * ib
    c3 = (a.c3 - c0 * b.c3 - c1 * b.c2 - c2 * b.c1) * ib
    c4 = (a.c4 - c0 * b.c4 - c1 * b.c3 - c2 * b.c2 - c3 * b.c1) * ib
    Jet4(c0, c1, c2, c3, c4)
end

@inline Base.inv(b::Jet4) = one(Jet4) / b

@inline function Base.abs2(a::Jet4)
    Jet4(a.c0 * a.c0,
         2.0 * a.c0 * a.c1,
         2.0 * a.c0 * a.c2 + a.c1 * a.c1,
         2.0 * (a.c0 * a.c3 + a.c1 * a.c2),
         2.0 * (a.c0 * a.c4 + a.c1 * a.c3) + a.c2 * a.c2)
end

@inline function Base.:^(a::Jet4, n::Integer)
    n == 2 && return abs2(a)
    n == 1 && return a
    n == 0 && return one(Jet4)
    n == 3 && return abs2(a) * a
    n == 4 && return abs2(abs2(a))
    n < 0 && return inv(a ^ (-n))
    Base.power_by_squaring(a, n)
end

@inline function Base.:^(a::Jet4, p::Float64)
    y0 = a.c0 ^ p
    ia = inv(a.c0)
    y1 = (p * y0 * a.c1) * ia
    y2 = (p * (2.0 * y0 * a.c2 + y1 * a.c1) - a.c1 * y1) * (0.5 * ia)
    y3 = (p * (3.0 * y0 * a.c3 + 2.0 * y1 * a.c2 + y2 * a.c1) - 2.0 * a.c1 * y2 - a.c2 * y1) * (ia / 3.0)
    y4 = (p * (4.0 * y0 * a.c4 + 3.0 * y1 * a.c3 + 2.0 * y2 * a.c2 + y3 * a.c1) - 3.0 * a.c1 * y3 - 2.0 * a.c2 * y2 - a.c3 * y1) * (0.25 * ia)
    Jet4(y0, y1, y2, y3, y4)
end
@inline Base.:^(a::Jet4, p::Real) = a ^ Float64(p)

@inline function Base.sqrt(a::Jet4)
    c0 = sqrt(a.c0)
    i2 = 0.5 / c0
    c1 = a.c1 * i2
    c2 = (a.c2 - c1 * c1) * i2
    c3 = (a.c3 - 2.0 * c1 * c2) * i2
    c4 = (a.c4 - 2.0 * c1 * c3 - c2 * c2) * i2
    Jet4(c0, c1, c2, c3, c4)
end

@inline function Base.sincos(a::Jet4)
    s0, c0 = sincos(a.c0)
    s1 = c0 * a.c1
    c1 = -s0 * a.c1
    s2 = c0 * a.c2 + 0.5 * c1 * a.c1
    c2 = -s0 * a.c2 - 0.5 * s1 * a.c1
    s3 = (3.0 * c0 * a.c3 + 2.0 * c1 * a.c2 + c2 * a.c1) / 3.0
    c3 = -(3.0 * s0 * a.c3 + 2.0 * s1 * a.c2 + s2 * a.c1) / 3.0
    s4 = 0.25 * (4.0 * c0 * a.c4 + 3.0 * c1 * a.c3 + 2.0 * c2 * a.c2 + c3 * a.c1)
    c4 = -0.25 * (4.0 * s0 * a.c4 + 3.0 * s1 * a.c3 + 2.0 * s2 * a.c2 + s3 * a.c1)
    Jet4(s0, s1, s2, s3, s4), Jet4(c0, c1, c2, c3, c4)
end
@inline Base.sin(a::Jet4) = sincos(a)[1]
@inline Base.cos(a::Jet4) = sincos(a)[2]

@inline function Base.exp(a::Jet4)
    y0 = exp(a.c0)
    y1 = y0 * a.c1
    y2 = 0.5 * (2.0 * y0 * a.c2 + y1 * a.c1)
    y3 = (3.0 * y0 * a.c3 + 2.0 * y1 * a.c2 + y2 * a.c1) / 3.0
    y4 = 0.25 * (4.0 * y0 * a.c4 + 3.0 * y1 * a.c3 + 2.0 * y2 * a.c2 + y3 * a.c1)
    Jet4(y0, y1, y2, y3, y4)
end

@inline function Base.log(a::Jet4)
    ia = inv(a.c0)
    y0 = log(a.c0)
    y1 = a.c1 * ia
    y2 = (2.0 * a.c2 - a.c1 * y1) * (0.5 * ia)
    y3 = (3.0 * a.c3 - 2.0 * a.c1 * y2 - a.c2 * y1) * (ia / 3.0)
    y4 = (4.0 * a.c4 - 3.0 * a.c1 * y3 - 2.0 * a.c2 * y2 - a.c3 * y1) * (0.25 * ia)
    Jet4(y0, y1, y2, y3, y4)
end

@inline jet_prime(a::Jet4) = Jet4(a.c1, 2.0 * a.c2, 3.0 * a.c3, 4.0 * a.c4, 0.0)
@inline jet_antideriv(y0::Float64, d::Jet4) = Jet4(y0, d.c0, 0.5 * d.c1, d.c2 / 3.0, 0.25 * d.c3)

@inline Base.hypot(a::Jet4, b::Jet4) = sqrt(abs2(a) + abs2(b))
@inline Base.hypot(a::Jet4, b::Real) = hypot(a, Jet4(b))
@inline Base.hypot(a::Real, b::Jet4) = hypot(Jet4(a), b)
@inline Base.hypot(a::Jet4, b::Jet4, c::Jet4) = sqrt(abs2(a) + abs2(b) + abs2(c))

@inline function Base.tan(a::Jet4)
    s, c = sincos(a)
    s / c
end

@inline Base.sinh(a::Jet4) = 0.5 * (exp(a) - exp(-a))
@inline Base.cosh(a::Jet4) = 0.5 * (exp(a) + exp(-a))
@inline function Base.tanh(a::Jet4)
    ep, em = exp(a), exp(-a)
    (ep - em) / (ep + em)
end

@inline Base.atan(a::Jet4) = jet_antideriv(atan(a.c0), jet_prime(a) / (1.0 + abs2(a)))
@inline Base.atan(y::Jet4, x::Jet4) =
    jet_antideriv(atan(y.c0, x.c0), (x * jet_prime(y) - y * jet_prime(x)) / (abs2(x) + abs2(y)))
@inline Base.atan(y::Jet4, x::Real) = atan(y, Jet4(x))
@inline Base.atan(y::Real, x::Jet4) = atan(Jet4(y), x)

@inline Base.asin(a::Jet4) = jet_antideriv(asin(a.c0), jet_prime(a) / sqrt(1.0 - abs2(a)))
@inline Base.acos(a::Jet4) = jet_antideriv(acos(a.c0), -jet_prime(a) / sqrt(1.0 - abs2(a)))

@inline jet_deriv(j::Jet4, k::Int) =
    k == 0 ? j.c0 : k == 1 ? j.c1 : k == 2 ? 2.0 * j.c2 : k == 3 ? 6.0 * j.c3 : 24.0 * j.c4

@inline jet_c(j::Jet4, k::Int) = k == 1 ? j.c1 : k == 2 ? j.c2 : j.c3
@inline jet_c(::Real, ::Int) = 0.0

"""
Compute the order-`r` (1 ≤ r ≤ 4) Taylor jet `X(t)` of `ẋ = f(d, x)` starting from `x`.
"""
function drift_jet(d::AbstractDynamics, x::AbstractVector{Float64}, r::Int)
    n = length(x)
    f1 = f(d, x)
    X = Vector{Jet4}(undef, n)
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], 0.0, 0.0, 0.0)
    end
    r ≤ 1 && return X
    F2 = f(d, X)
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], 0.5 * jet_c(F2[i], 1), 0.0, 0.0)
    end
    r ≤ 2 && return X
    F3 = f(d, X)
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], X[i].c2, jet_c(F3[i], 2) / 3.0, 0.0)
    end
    r ≤ 3 && return X
    F4 = f(d, X)
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], X[i].c2, X[i].c3, 0.25 * jet_c(F4[i], 3))
    end
    X
end

"""
Compute the order-`r` Taylor jet `X(t)` of `ẋ = f(d, x) + g(d, x) u` for constant input `u`.
For any output `ℓ(x)` with uniform relative degree `r`, `r! * (ℓ(X_k).c_r - ℓ(X_0).c_r)` is
identically `L_{g_k} L_f^{r-1} ℓ(x)`.
"""
function flow_jet(d::AbstractDynamics, x::AbstractVector{Float64}, u::AbstractVector{Float64}, r::Int)
    n = length(x)
    f1 = f(d, x) + g(d, x) * u
    X = Vector{Jet4}(undef, n)
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], 0.0, 0.0, 0.0)
    end
    r ≤ 1 && return X
    F2 = f(d, X) + g(d, X) * u
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], 0.5 * jet_c(F2[i], 1), 0.0, 0.0)
    end
    r ≤ 2 && return X
    F3 = f(d, X) + g(d, X) * u
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], X[i].c2, jet_c(F3[i], 2) / 3.0, 0.0)
    end
    r ≤ 3 && return X
    F4 = f(d, X) + g(d, X) * u
    @inbounds for i in 1:n
        X[i] = Jet4(x[i], f1[i], X[i].c2, X[i].c3, 0.25 * jet_c(F4[i], 3))
    end
    X
end

"""
All `(X0, [X1, ..., X_nu])` flow jets of order `r` for dynamics `d` at state `x`, computed
once and reusable across every limit row or position barrier on that agent.
"""
function flow_jets(d::AbstractDynamics, x::AbstractVector{Float64}, r::Int)
    X0 = drift_jet(d, x, r)
    m = nu(d)
    Xs = Vector{Vector{Jet4}}(undef, m)
    u = zeros(m)
    for k in 1:m
        u[k] = 1.0
        Xs[k] = flow_jet(d, x, u, r)
        u[k] = 0.0
    end
    X0, Xs
end

"HOCBF `(ψ_{r-1}, L_F ψ_{r-1})` from the barrier's drift jet `hj` at relative degree `r` and gain `κ`."
@inline function jet_hocbf(hj::Jet4, r::Int, κ::Float64)
    h0 = hj.c0
    h1 = hj.c1
    r == 1 && return h0, h1
    h2 = 2.0 * hj.c2
    r == 2 && return h1 + κ * h0, h2 + κ * h1
    h3 = 6.0 * hj.c3
    r == 3 && return h2 + 2.0 * κ * h1 + κ * κ * h0, h3 + 2.0 * κ * h2 + κ * κ * h1
    h4 = 24.0 * hj.c4
    κ2 = κ * κ
    κ3 = κ2 * κ
    h3 + 3.0 * κ * h2 + 3.0 * κ2 * h1 + κ3 * h0, h4 + 3.0 * κ * h3 + 3.0 * κ2 * h2 + κ3 * h1
end

"True iff every HOCBF level `ψ_0, ..., ψ_{r-1}` of `hj` is nonnegative at gain `κ`."
@inline function jet_levels_nonneg(hj::Jet4, r::Int, κ::Float64)
    h0 = hj.c0
    h0 ≥ 0.0 || return false
    r ≤ 1 && return true
    h1 = hj.c1
    h1 + κ * h0 ≥ 0.0 || return false
    r ≤ 2 && return true
    h2 = 2.0 * hj.c2
    h2 + 2.0 * κ * h1 + κ * κ * h0 ≥ 0.0 || return false
    r ≤ 3 && return true
    h3 = 6.0 * hj.c3
    κ2 = κ * κ
    h3 + 3.0 * κ * h2 + 3.0 * κ2 * h1 + κ2 * κ * h0 ≥ 0.0
end

"Chain half-space `(a, b)` of `a ⋅ v ≥ b` for `ℓ(z) ≥ 0` from precomputed `flow_jets`."
function jet_chain_row(ℓ, X0::Vector{Jet4}, Xs::Vector{Vector{Jet4}}, r::Int, κ::Float64)
    j0 = ℓ(X0)
    ψ, Lf = jet_hocbf(j0, r, κ)
    d0 = jet_deriv(j0, r)
    a = Vector{Float64}(undef, length(Xs))
    @inbounds for k in eachindex(Xs)
        a[k] = jet_deriv(ℓ(Xs[k]), r) - d0
    end
    a, -(Lf + κ * ψ)
end

"""
Per-agent position jet `(p_jet, Γ)` at relative degree `r`: `p_jet` is `position(d, X_drift)`
(a vector of `Jet4`) and `Γ` is the `npos × nu` decoupling matrix `∂(p^{(r)})/∂v`.
Generic fallback works for any `AbstractDynamics`; vehicle models may specialize `decoupling_matrix`.
"""
function decoupling_matrix(d::AbstractDynamics, x::AbstractVector{Float64}, p0_jet::Vector{Jet4}, r::Int)
    npos, m = length(p0_jet), nu(d)
    Γ = Matrix{Float64}(undef, npos, m)
    m == 0 && return Γ
    u = zeros(m)
    for k in 1:m
        u[k] = 1.0
        pk = position(d, flow_jet(d, x, u, r))
        @inbounds for i in 1:npos
            Γ[i, k] = jet_deriv(pk[i], r) - jet_deriv(p0_jet[i], r)
        end
        u[k] = 0.0
    end
    Γ
end

function position_jet(d::AbstractDynamics, x::AbstractVector{Float64}, r::Int)
    p0 = position(d, drift_jet(d, x, r))
    p0, decoupling_matrix(d, x, p0, r)
end

"Gradient `(∂h/∂p_i, ∂h/∂p_j)` of a pairwise barrier at scalar positions; generic ForwardDiff fallback."
function barrier_grad(b::AbstractBarrier, ai, aj, pi::AbstractVector{Float64}, pj::AbstractVector{Float64})
    ForwardDiff.gradient(p -> h(b, ai, aj, p, pj), pi), ForwardDiff.gradient(p -> h(b, ai, aj, pi, p), pj)
end

"Gradient `∂h/∂p` of a single-agent barrier at scalar position; generic ForwardDiff fallback."
barrier_grad(b::AbstractBarrier, p::AbstractVector{Float64}) = ForwardDiff.gradient(q -> h(b, q), p)
