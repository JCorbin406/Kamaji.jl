"""Animation and summary video/GIF renderer for 2D planar and 3D vehicle runs.
Supports .mp4 (FFmpeg), .gif (Pillow, zero external dependencies), and .png (final-frame summary)."""
import colorsys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from . import models
from .load import GOAL, INTRUDER, NFZ, VIOLATION, class_colors, intruder_positions, load_run, pair_barriers
from .rerun_view import _safety_radius, euler

ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])   # NED → display (east, north, up)


def _make_writer(out, fps):
    s = str(out).lower()
    if s.endswith(".gif"):
        return PillowWriter(fps=fps)
    return FFMpegWriter(fps=fps, bitrate=6000)


def _agent_palette(n):
    return [colorsys.hsv_to_rgb(k / max(n, 1), 0.72, 0.85) for k in range(n)]


def planar(path, run, out, speed=None, fps=25, title=None):
    """2D planar multi-agent renderer: arena trajectories + safety discs (left),
    pairwise distance / barrier margin (top right), and credit allocation or control effort (bottom right)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = run.time
    N = len(run.agent_class)
    P = run.positions()            # (T, N, 2)
    G = run.goals()                # (N, 2)
    gone = run.removed()           # (T, N)
    speed = speed or max(1.0, round((t[-1] - t[0]) / 6.0, 1))
    r_safe = _safety_radius(path, run)
    d_safe = 2.0 * r_safe if r_safe else None
    palette = _agent_palette(N)

    # Extract heading theta when present (e.g. AugmentedUnicycle)
    thetas = np.full((len(t), N), np.nan)
    for cls in set(run.agent_class):
        names = run.info[cls]["names"]
        if "θ" in names or "theta" in names:
            idx_th = names.index("θ") if "θ" in names else names.index("theta")
            for j, gi in enumerate(run.agents_of(cls)):
                thetas[:, gi] = run.state[cls][:, j, idx_th]

    # Compute minimum pairwise distance over active agents at each step
    min_dist = np.full(len(t), np.inf)
    for i in range(N):
        for j in range(i + 1, N):
            d_ij = np.linalg.norm(P[:, i] - P[:, j], axis=1)
            d_ij[gone[:, i] | gone[:, j]] = np.inf
            min_dist = np.minimum(min_dist, d_ij)
    min_dist[~np.isfinite(min_dist)] = np.nan

    fig = plt.figure(figsize=(14, 7.2), dpi=120, facecolor="#f5f6f8")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], left=0.055, right=0.97,
                          top=0.90, bottom=0.09, hspace=0.34, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])
    fig.suptitle(title or f"2D Multi-Agent Simulation (N = {N})", fontsize=14, fontweight="bold", color="#22252b")

    # Arena setup
    all_xy = np.vstack([P.reshape(-1, 2), G])
    pad = max(0.18, 0.12 * float(np.ptp(all_xy, axis=0).max()))
    lo, hi = all_xy.min(0) - pad, all_xy.max(0) + pad
    span = max(hi - lo)
    mid = (lo + hi) / 2
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)

    for o in run.obstacles:
        if o["type"] == "NoFlyZone":
            c_xy, rad = o["center"], float(o["radius"])
            ax.add_patch(Circle((c_xy[0], c_xy[1]), rad, color=NFZ, alpha=0.32, label="obstacle"))

    for i in range(N):
        ax.plot([P[0, i, 0], G[i, 0]], [P[0, i, 1], G[i, 1]], "--", color="#cfd4dc", lw=0.8, zorder=1)
        ax.plot(P[0, i, 0], P[0, i, 1], "o", color=palette[i], ms=4, alpha=0.5, zorder=2)
        ax.plot(G[i, 0], G[i, 1], "x", color=palette[i], ms=8, mew=2.0, zorder=2)

    trails = [ax.plot([], [], color=palette[i], lw=1.8, alpha=0.8, zorder=3)[0] for i in range(N)]
    disc_r = r_safe if r_safe else 0.022 * span
    discs = []
    headings = []
    for i in range(N):
        circ = Circle((P[0, i, 0], P[0, i, 1]), disc_r, facecolor=palette[i], edgecolor="#22252b",
                      lw=1.0, alpha=0.78, zorder=4)
        ax.add_patch(circ)
        discs.append(circ)
        hline, = ax.plot([], [], color="#22252b", lw=1.4, zorder=5)
        headings.append(hline)

    note_r = f"discs drawn at d_safe / 2 = {r_safe:.2f} m (touch at h = 0)" if r_safe else "goals marked ×"
    ax.set_title(f"Trajectories ({note_r})", fontsize=10.5)
    clock = ax.text(0.98, 0.025, "", transform=ax.transAxes, ha="right", fontsize=11,
                    family="monospace", color="#22252b",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d5d9df", alpha=0.9))

    # Top-right: pairwise separation distance
    if N > 1:
        ax_top.plot(t, min_dist, color="#1f77b4", lw=1.6, label="closest pair distance")
        if d_safe is not None:
            ax_top.axhline(d_safe, color="#d62728", ls="--", lw=1.3, label=f"d_safe = {d_safe:g} m")
            ymax = max(np.nanmax(min_dist) * 1.05, d_safe * 1.5)
            ax_top.set_ylim(0.0, ymax)
        ax_top.set_ylabel("distance [m]")
        ax_top.set_title("Minimum Pairwise Separation", fontsize=10.5, loc="left")
        ax_top.legend(loc="upper right", fontsize=8.5)
    else:
        dist_goal = np.linalg.norm(P[:, 0] - G[0], axis=1)
        ax_top.plot(t, dist_goal, color="#1f77b4", lw=1.6, label="distance to goal")
        ax_top.set_ylabel("distance [m]")
        ax_top.set_title("Goal Convergence", fontsize=10.5, loc="left")
    ax_top.grid(alpha=0.3)
    ax_top.set_xlim(t[0], t[-1])

    # Bottom-right: TwoStage avoidance credits c_i or deficit/capacity, else control magnitude
    d = run.diag
    if "c" in d and "D" in d:
        for i in range(N):
            ax_bot.plot(t, d["c"][:, i], color=palette[i], lw=1.2, alpha=0.85)
        ax_bot.set_ylim(-0.05, 1.08)
        ax_bot.set_ylabel("credit c_i")
        ax_bot.set_title("Stage-2 Avoidance Credit Allocation (c_i ∈ [0, 1])", fontsize=10.5, loc="left")
    else:
        for cls in set(run.agent_class):
            U = run.control[cls]
            for j, gi in enumerate(run.agents_of(cls)):
                ax_bot.plot(t, np.linalg.norm(U[:, j], axis=1), color=palette[gi], lw=1.2)
        ax_bot.set_ylabel("‖u_i‖")
        ax_bot.set_title("Applied Control Magnitude", fontsize=10.5, loc="left")
    ax_bot.set_xlabel("time [s]")
    ax_bot.grid(alpha=0.3)
    ax_bot.set_xlim(t[0], t[-1])

    cursors = [a.axvline(t[0], color="#d62728", lw=1.1) for a in (ax_top, ax_bot)]

    def draw_step(k):
        for i in range(N):
            trails[i].set_data(P[:k + 1, i, 0], P[:k + 1, i, 1])
            arrived = bool(gone[k, i])
            x_i, y_i = P[k, i, 0], P[k, i, 1]
            discs[i].set_visible(True)
            discs[i].center = (x_i, y_i)
            discs[i].set_alpha(0.38 if arrived else 0.80)
            if not arrived and np.isfinite(thetas[k, i]):
                th = thetas[k, i]
                headings[i].set_data([x_i, x_i + disc_r * np.cos(th)], [y_i, y_i + disc_r * np.sin(th)])
            else:
                headings[i].set_data([], [])
        clock.set_text(f"t = {t[k]:5.2f} s  ({speed:g}×)")
        for cur in cursors:
            cur.set_xdata([t[k], t[k]])

    if str(out).lower().endswith(".png"):
        draw_step(len(t) - 1)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return str(out)

    frames = np.arange(t[0], t[-1], speed / fps)
    frames = np.append(frames, [t[-1]] * max(1, int(0.8 * fps)))
    writer = _make_writer(out, fps)
    with writer.saving(fig, str(out), dpi=110):
        for tf in frames:
            k = min(int(np.searchsorted(t, tf)), len(t) - 1)
            draw_step(k)
            writer.grab_frame()
    plt.close(fig)
    return str(out)


def quad_rotors(info, X, U):
    """Rotor thrusts (T, 4) from the state's total thrust and the commanded moment, through the mixer."""
    p = {k: float(np.squeeze(v)) for k, v in info["params"].items() if np.size(v) == 1}
    a, c = p["a"], p["c_tauf"]
    Mix = np.array([[1, 1, 1, 1], [-a, -a, a, a], [a, -a, -a, a], [c, -c, c, -c]])
    return np.linalg.solve(Mix, np.vstack([X[:, info["names"].index("f")], U[:, 1:4].T])).T


def filter_panels(run, agent):
    """Safety-filter panels for one agent of a filtered run: barrier values, Stage 1, and the
    admissible-set check (rows broken by the applied input, emptiness, fallback slack)."""
    d, i, out = run.diag, agent, []
    if "h_obstacle" in d:
        k = d["h_obstacle"].shape[1] // len(run.agent_class)
        H = d["h_obstacle"][:, i * k:(i + 1) * k]
        out.append(("obstacle barrier h", [(f"obstacle {j + 1}", H[:, j], "-") for j in range(k)] + [("", 0 * H[:, 0], "r-")]))
    if "D" in d:
        out.append(("deficit D, capacity Δmax", [("D", d["D"][:, 0], "-"), ("Δmax", d["Delta_max"][:, i], "--"), ("target δ", d["delta"][:, i], ":")]))
    r = d.get(f"agent{i + 1}/residual")
    if r is not None:
        lines = [("rows broken", (r < -1e-6).sum(1), "-"), ("rows active", (np.abs(r) <= 1e-6).sum(1), "-")]
        if "V_empty" in d:
            lines.append(("V_i empty", d["V_empty"][:, i], "-"))
        out.append(("admissible set", lines))
    return out


def panels(info, X, U, Ra):
    """[(title, [(label, y, style)])] for the time-series column."""
    n = info["names"]
    s = lambda k: X[:, n.index(k)]
    alt = ("altitude [m]", [("", -s("p_d"), "-")])
    if info["dynamics"] == "Quadrotor":
        p = {k: float(np.squeeze(v)) for k, v in info["params"].items() if np.size(v) == 1}
        ones = np.ones(len(X))
        tilt = np.degrees(np.arccos(np.clip(Ra[:, 2, 2], -1, 1)))
        az = s("f") / p["m"] * Ra[:, 2, 2] - p["g"]
        azl = [("bounds", p["az_min"] * ones, "k--")] + ([("", p["az_max"] * ones, "k--")] if np.isfinite(p["az_max"]) else [])
        return [alt,
                ("speed [m/s]", [("", np.linalg.norm(X[:, 3:6], axis=1), "-"), ("V_max", p["V_max"] * ones, "k--")]),
                ("tilt, yaw [deg]", [("tilt", tilt, "-"), ("yaw", euler(Ra)[:, 2], "-"), ("tilt_max", np.degrees(p["tilt_max"]) * ones, "k--")]),
                ("upward acceleration [m/s²]", [("", az, "-")] + azl),
                ("rotor thrust [kN]", [(f"f{k + 1}", y / 1e3, "-") for k, y in enumerate(quad_rotors(info, X, U).T)]
                 + [("f_max", p["f_max"] / 1e3 * ones, "k--"), ("f_min", p["f_min"] / 1e3 * ones, "k:")])]
    if info["dynamics"] == "FixedWing":
        p = info["params"]
        a, ph = np.degrees(float(p["alpha_stall"])), np.degrees(float(p["phi_max"]))
        return [alt,
                ("airspeed [m/s]", [("", s("V"), "-")]),
                ("bank φ, AoA α [deg]", [("φ", np.degrees(s("φ")), "-"), ("α", np.degrees(s("α")), "-"),
                                         ("±φ_max", np.full(len(X), ph), "k--"), ("", np.full(len(X), -ph), "k--"),
                                         ("α_stall", np.full(len(X), a), "k:")]),
                ("thrust [kN]", [("T", s("T") / 1e3, "-"), ("P/V", float(p["P"]) / s("V") / 1e3, "k--")])]
    return [(k, [("", X[:, i], "-")]) for i, k in enumerate(n[:4])]


def animate(path, run_id, out, agent=None, speed=None, fps=30, trail=20.0, title=None):
    """`agent=None` draws 2D planar runs or the whole 3D fleet when the run has several agents."""
    run = load_run(path, run_id)
    if run.positions().shape[-1] == 2:
        return planar(path, run, out, speed=speed, fps=fps, title=title)
    if agent is None and len(run.agent_class) > 1:
        return fleet(run, out, speed or 60.0, fps, title)
    agent, speed = agent or 0, speed or 1.0
    cls = run.agent_class[agent]
    j = run.agents_of(cls).index(agent)
    info = run.info[cls]
    t = run.time
    P, Ra = run.position[cls][:, j], run.attitude[cls][:, j]
    X, U = run.state[cls][:, j], run.control[cls][:, j]
    goal = run.goal[cls][j]
    v, f, c = models.mesh_for(info)
    L = 1.1 * models.size_of(v)                      # chase-view half width
    col = class_colors(run)[cls]
    PI = intruder_positions(run)                     # (T, K, 3)

    pan = panels(info, X, U, Ra) + filter_panels(run, agent)
    fig = plt.figure(figsize=(16, 9 if len(pan) <= 4 else 12), dpi=100)
    gs = fig.add_gridspec(len(pan) + 1, 2, width_ratios=[1.45, 1], height_ratios=[2.2] + [1] * len(pan), left=0.02, right=0.97,
                          top=0.95, bottom=0.05, hspace=0.6, wspace=0.12)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]"); ax.set_zlabel("up [m]")
    body = Poly3DCollection([], facecolors=c / 255, edgecolors=(0, 0, 0, 0.25), linewidths=0.3)
    ax.add_collection3d(body)
    trail_line, = ax.plot([], [], [], color=col, lw=1.5)
    intr3d, = ax.plot([], [], [], "o", color=INTRUDER, ms=7)
    shadow, = ax.plot([], [], [], color="0.6", lw=1, ls="--")
    title_txt = ax.text2D(0.02, 0.96, "", transform=ax.transAxes, fontsize=13)

    mp = fig.add_subplot(gs[0, 1])
    mp.plot(P[:, 1], P[:, 0], color="0.6", lw=1)
    mp.plot(goal[1], goal[0], "*", color=GOAL, ms=14, label="goal")
    for k in range(PI.shape[1]):
        mp.plot(PI[:, k, 1], PI[:, k, 0], color=INTRUDER, lw=0.8, alpha=0.5, label="intruder" if k == 0 else None)
    intr_map, = mp.plot([], [], "D", color=INTRUDER, ms=6)
    mp.plot(P[0, 1], P[0, 0], "o", color="0.3", ms=6, label="start")
    for o in run.obstacles:
        if o["type"] == "NoFlyZone":
            c_xy, r = o["center"], float(o["radius"])
            mp.add_patch(plt.Circle((c_xy[1], c_xy[0]), r, color=NFZ, alpha=0.3, label="no-fly zone"))
    here, = mp.plot([], [], "o", color=col, ms=8)
    mp.set_aspect("equal", adjustable="box" if any("radius" in o for o in run.obstacles) else "datalim"); mp.set_xlabel("east [m]"); mp.set_ylabel("north [m]")
    mp.legend(loc="best", fontsize=8); mp.set_title("map (north up)", fontsize=10)
    W = 4 * max([float(o["radius"]) for o in run.obstacles if "radius" in o], default=0)
    W and mp.set_title(f"map (north up), {2 * W:.0f} m window following the vehicle", fontsize=10)

    cursors = []
    for k, (name, lines) in enumerate(pan):
        a = fig.add_subplot(gs[k + 1, 1])
        for lbl, y, style in lines:
            a.plot(t, y, style, lw=1.2, label=lbl or None)
        if any(l for l, _, _ in lines):
            a.legend(loc="upper right", fontsize=7, ncol=min(5, len(lines)))
        a.set_title(name, fontsize=10, loc="left"); a.grid(alpha=0.3); a.set_xlim(t[0], t[-1])
        k < len(pan) - 1 and a.tick_params(labelbottom=False)
        cursors.append(a.axvline(t[0], color="tab:red", lw=1))
    a.set_xlabel("time [s]")

    D = P @ ENU.T
    frames = np.arange(0, t[-1], speed / fps)
    writer = _make_writer(out, fps)
    with writer.saving(fig, str(out), dpi=100):
        for tf in frames:
            k = min(np.searchsorted(t, tf), len(t) - 1)
            ctr = D[k]
            body.set_verts(((v @ Ra[k].T + P[k]) @ ENU.T)[f])
            seg = D[max(0, np.searchsorted(t, tf - trail)): k + 1]
            seg = seg[np.all(np.abs(seg - ctr) < L, axis=1)]
            trail_line.set_data_3d(*seg.T)
            gz = ctr[2] - 0.95 * L
            shadow.set_data_3d(seg[:, 0], seg[:, 1], np.full(len(seg), gz))
            ax.set_xlim(ctr[0] - L, ctr[0] + L); ax.set_ylim(ctr[1] - L, ctr[1] + L); ax.set_zlim(ctr[2] - L, ctr[2] + L)
            yaw = euler(Ra[k])[2]
            ax.view_init(elev=28, azim=-yaw - 90 - 35)
            title_txt.set_text(f"{cls}   t = {t[k]:5.1f} s   ({speed:g}× speed)   altitude {-P[k, 2]:6.1f} m   "
                               f"distance to goal {np.linalg.norm(goal - P[k]):7.1f} m")
            here.set_data([P[k, 1]], [P[k, 0]])
            intr_map.set_data(PI[k, :, 1], PI[k, :, 0])
            near = PI[k] @ ENU.T
            near = near[np.all(np.abs(near - ctr) < L, axis=1)]
            intr3d.set_data_3d(*near.T)
            if W:
                mp.set_xlim(P[k, 1] - W, P[k, 1] + W); mp.set_ylim(P[k, 0] - W * 0.6, P[k, 0] + W * 0.6)
            for cur in cursors:
                cur.set_xdata([t[k], t[k]])
            writer.grab_frame()
    plt.close(fig)
    return out


def fleet(run, out, speed, fps, title):
    t, cls = run.time, run.agent_class
    N = len(cls)
    P = run.positions()
    yaw = np.zeros((len(t), N))
    for c in set(cls):
        for j, i in enumerate(run.agents_of(c)):
            Ra = run.attitude[c][:, j]
            yaw[:, i] = np.degrees(np.arctan2(Ra[:, 0, 0], Ra[:, 1, 0]))
    pairs, hs, nmac = pair_barriers(run, P)
    color = class_colors(run)
    PI = intruder_positions(run)
    K = PI.shape[1]

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], left=0.05, right=0.97, top=0.9, bottom=0.07, hspace=0.3, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    axh, axz = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    fig.suptitle(title or f"run {run.run_id}", fontsize=15)

    E, Nn, G = P[..., 1] / 1e3, P[..., 0] / 1e3, run.goals() / 1e3
    ax.set_xlim(E.min() - 1, E.max() + 1); ax.set_ylim(Nn.min() - 1, Nn.max() + 1)
    ax.set_aspect("equal"); ax.set_xlabel("east [km]"); ax.set_ylabel("north [km]"); ax.grid(alpha=0.3)
    for i in range(N):
        ax.plot(G[i, 1], G[i, 0], "x", color=GOAL, ms=8, mew=2)
    trails = [ax.plot([], [], color=color[cls[i]], lw=1, alpha=0.5)[0] for i in range(N)]
    marks = [ax.plot([], [], ls="", ms=11, color=color[cls[i]], mec="k", mew=0.6)[0] for i in range(N)]
    EI, NI = PI[..., 1] / 1e3, PI[..., 0] / 1e3
    itrails = [ax.plot([], [], color=INTRUDER, lw=1, alpha=0.5)[0] for _ in range(K)]
    imarks = [ax.plot([], [], "D", ms=9, color=INTRUDER, mec="k", mew=0.6)[0] for _ in range(K)]
    halos = [ax.plot([], [], "o", ms=26, mfc="none", mec=VIOLATION, mew=2.5)[0] for _ in range(N + K)]
    for c in color:
        ax.plot([], [], "o", color=color[c], label=c)
    K and ax.plot([], [], "D", color=INTRUDER, label="intruder")
    ax.plot([], [], "x", color=GOAL, label="goal")
    ax.plot([], [], "o", ms=12, mfc="none", mec=VIOLATION, mew=2, label="inside a separation ellipsoid (held 1 s)")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    clock = ax.text(0.98, 0.02, "", transform=ax.transAxes, ha="right", fontsize=13, family="monospace")

    tm = t / 60
    for lbl, sel, st in (("pairs with a passenger vehicle (NMAC)", nmac, "-"), ("delivery-only pairs (sNMAC)", ~nmac, "--")):
        if sel.any():
            axh.plot(tm, hs[:, sel].min(1), st, color="k", lw=1.3, label=lbl)
    axh.axhline(0, color="red", lw=1)
    axh.set_ylim(-1, 10); axh.set_ylabel("closest pair  h"); axh.set_title("separation barrier (h < 0: inside the ellipsoid)", fontsize=11)
    axh.legend(fontsize=9, loc="upper right"); axh.grid(alpha=0.3)
    for i in range(N):
        axz.plot(tm, -P[:, i, 2], color=color[cls[i]], lw=1)
    for k in range(K):
        axz.plot(tm, -PI[:, k, 2], "--", color=INTRUDER, lw=1)
    axz.set_ylabel("altitude [m]"); axz.set_xlabel("time [min]"); axz.grid(alpha=0.3)
    cursors = [a.axvline(0, color="0.4", lw=1) for a in (axh, axz)]

    writer = _make_writer(out, fps)
    with writer.saving(fig, str(out), dpi=100):
        for tv in np.arange(0, t[-1], speed / fps):
            k = min(np.searchsorted(t, tv), len(t) - 1)
            for i in range(N):
                trails[i].set_data(E[:k + 1, i], Nn[:k + 1, i])
                marks[i].set_marker("o" if run.info[cls[i]]["dynamics"] == "Quadrotor" else (3, 0, yaw[k, i] - 90))
                marks[i].set_data([E[k, i]], [Nn[k, i]])
            for m in range(K):
                itrails[m].set_data(EI[:k + 1, m], NI[:k + 1, m])
                imarks[m].set_data([EI[k, m]], [NI[k, m]])
            recent = hs[np.searchsorted(t, tv - speed):k + 1].min(0)
            bad = {a for (i, j), h in zip(pairs, recent) if h < 0 for a in (i, j)}
            for i, hl in enumerate(halos):
                e, n = (E[k, i], Nn[k, i]) if i < N else (EI[k, i - N], NI[k, i - N])
                hl.set_data(*(([e], [n]) if i in bad else ([], [])))
            clock.set_text(f"t = {tv / 60:5.1f} min   ({speed:g}× real time)")
            for c in cursors:
                c.set_xdata([tv / 60])
            writer.grab_frame()
    plt.close(fig)
    return out
