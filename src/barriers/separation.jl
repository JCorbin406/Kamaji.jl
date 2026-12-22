"""
Pairwise ellipsoidal separation: the minimum-volume ellipsoid enclosing a cylindrical
protection volume (radius `R`, half-height `H`), `a = √(3/2) R`, `c = √3 H`. With

    s = (Δp_n² + Δp_e²)/a² + Δp_d²/c²

the ellipsoid surface is `s = 1`, and `√s` is how many times further out the pair sits than
that surface along its current direction, so the surface lies at `d/√s` and

    h = d - d/√s,    d = ‖Δp‖

is the radial clearance in metres. For a sphere (`a = c = r`) this reduces to the
standard `h = d - r` (singular only at `Δp = 0`). A pair with a `passenger` vehicle uses the NMAC cylinder (500 ft / ±100 ft,
612 / 173 ft ellipsoid); a pair of `delivery` vehicles uses sNMAC (50 ft / ±15 ft,
61 / 26 ft ellipsoid), as does a delivery vehicle and an `intruder`.
Source: Weinert et al. 2022.
"""
Base.@kwdef struct Separation <: AbstractBarrier
    passenger_R::Float64 = 152.4
    passenger_H::Float64 = 30.48
    delivery_R::Float64 = 15.24
    delivery_H::Float64 = 4.572
end
register!(Separation)

"Ellipsoid semi-axes `(a, c)` [m] for a pair of categories."
function semi_axes(b::Separation, ci, cj)
    all(c -> c in ("passenger", "delivery", "intruder"), (ci, cj)) || error("separation needs categories passenger, delivery or intruder; got \"$ci\", \"$cj\"")
    R, H = "passenger" in (ci, cj) ? (b.passenger_R, b.passenger_H) : (b.delivery_R, b.delivery_H)
    sqrt(1.5) * R, sqrt(3) * H
end

function h(b::Separation, ai, aj, pi, pj)
    a, c = semi_axes(b, ai.category, aj.category)
    d1 = pi[1] - pj[1]
    d2 = pi[2] - pj[2]
    d3 = pi[3] - pj[3]
    s = (d1 * d1 + d2 * d2) / (a * a) + (d3 * d3) / (c * c)
    r = sqrt(d1 * d1 + d2 * d2 + d3 * d3)
    r - r / sqrt(s)
end

function barrier_grad(b::Separation, ai, aj, pi::AbstractVector{Float64}, pj::AbstractVector{Float64})
    a, c = semi_axes(b, ai.category, aj.category)
    d1 = pi[1] - pj[1]
    d2 = pi[2] - pj[2]
    d3 = pi[3] - pj[3]
    inv_a2 = inv(a * a)
    inv_c2 = inv(c * c)
    s = (d1 * d1 + d2 * d2) * inv_a2 + d3 * d3 * inv_c2
    r = sqrt(d1 * d1 + d2 * d2 + d3 * d3)
    isqrt_s = inv(sqrt(s))
    c_rad = (1.0 - isqrt_s) / r
    c_ell = r * isqrt_s * isqrt_s * isqrt_s
    g1 = c_rad * d1 + c_ell * d1 * inv_a2
    g2 = c_rad * d2 + c_ell * d2 * inv_a2
    g3 = c_rad * d3 + c_ell * d3 * inv_c2
    [g1, g2, g3], [-g1, -g2, -g3]
end
