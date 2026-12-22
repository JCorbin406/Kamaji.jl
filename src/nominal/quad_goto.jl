"""
Go-to-goal for the quadrotor: a cascaded P velocity loop and P acceleration loop give the
desired force, which sets the thrust and the desired thrust axis; Lee 2010's geometric
attitude controller (eq. 16, with zero desired rates) gives the moments.

Position: `v_cmd = sat(kp e, v_max)`, `a_cmd = kv (v_cmd - v)` with horizontal part
capped at `g tan(tilt_max)` and vertical part at `az_max`. Attitude: natural frequency
`ω_att`, damping `ζ_att`. Yaw points toward the goal while it is more than `yaw_hold`
away horizontally. Thrust holds the commanded vertical acceleration at the vehicle's actual
tilt, `f = m (g - a_d) / R_33`, so it compensates whenever the vehicle is tilted away from
the desired attitude (e.g. by a safety filter). The commanded thrust is lifted to the augmented input as a critically
damped second-order track, `f̈ = k_f² (f_cmd - f) - 2 k_f ḟ`. The moment is scaled down, if needed, so
every rotor stays in `[f_min, f_max]` at the current thrust.
"""
Base.@kwdef struct QuadGoTo <: AbstractNominal
    kp::Float64 = 0.3
    kv::Float64 = 0.8
    v_max::Float64 = 20.0
    tilt_max::Float64 = deg2rad(20)
    az_max::Float64 = 0.15 * 9.81
    ω_att::Float64 = 1.5
    ζ_att::Float64 = 1.0
    yaw_hold::Float64 = 20.0
    k_f::Float64 = 4.0
end
register!(QuadGoTo)

vee(S) = [S[3, 2], S[1, 3], S[2, 1]]

function u_nominal(n::QuadGoTo, d::Quadrotor, x, goal, t)
    p, v, R, Ω, fT, ḟ = x[1:3], x[4:6], reshape(x[7:15], 3, 3), x[16:18], x[19], x[20]
    e = goal - p
    v_cmd = n.kp * e
    norm(v_cmd) > n.v_max && (v_cmd *= n.v_max / norm(v_cmd))
    a = n.kv * (v_cmd - v)
    ah = norm(a[1:2])
    cap = d.g * tan(n.tilt_max)
    ah > cap && (a[1:2] *= cap / ah)
    a[3] = clamp(a[3], -n.az_max, n.az_max)

    F = d.m * (a - [0, 0, d.g])                 # desired thrust force, -f R e3
    b3 = -F / norm(F)
    ψ = norm(e[1:2]) > n.yaw_hold ? atan(e[2], e[1]) : atan(R[2, 1], R[1, 1])
    b2 = normalize(b3 × [cos(ψ), sin(ψ), 0])
    Rd = [b2 × b3 b2 b3]
    fc = -F[3] / R[3, 3]                        # thrust that gives the commanded vertical accel at the current tilt

    eR = vee(Rd' * R - R' * Rd) / 2
    M = -d.J .* (n.ω_att^2 * eR + 2n.ζ_att * n.ω_att * Ω) + Ω × (d.J .* Ω)

    # Largest s ∈ [0, 1] keeping every rotor fT/4 + s m_k inside [f_min, f_max].
    m1, m2, m3 = 0.25 * M[1] / d.a, 0.25 * M[2] / d.a, 0.25 * M[3] / d.c_tauf
    m = (-m1 + m2 + m3, -m1 - m2 - m3, m1 - m2 + m3, m1 + m2 - m3)
    s = minimum((mk > 0 ? (d.f_max - fT / 4) / mk : mk < 0 ? (d.f_min - fT / 4) / mk : Inf for mk in m); init=1.0)
    [n.k_f^2 * (clamp(fc, 4d.f_min, 4d.f_max) - fT) - 2n.k_f * ḟ; clamp(s, 0.0, 1.0) * M]
end
