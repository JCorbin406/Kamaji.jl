xdot(d::AbstractDynamics, x, u) = f(d, x) + g(d, x) * u

euler(d::AbstractDynamics, x, u, dt) = project_state(d, x + dt * xdot(d, x, u))

# Classical RK4 with u held constant over the step (zero-order hold).
function rk4(d::AbstractDynamics, x, u, dt)
    k1 = xdot(d, x, u)
    k2 = xdot(d, x + dt / 2 * k1, u)
    k3 = xdot(d, x + dt / 2 * k2, u)
    k4 = xdot(d, x + dt * k3, u)
    project_state(d, x + dt / 6 * (k1 + 2k2 + 2k3 + k4))
end
