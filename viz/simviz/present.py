"""Presentation video of a 3-D run (PyVista): the whole flight from a fixed perspective
camera over a ground grid, shaded vehicles (enlarged), paths revealed as they fly, and a
title and one-line readout. One agent also gets its ground track, a drop line, and start
and goal pins; a fleet gets a goal pin per agent and a magenta shell around any vehicle inside
a separation ellipsoid. Colors follow the scheme in `load.py`; intruders are red spheres."""
import numpy as np
import pyvista as pv

from . import models
from .load import ENLARGE, FT, GOAL, INTRUDER, NFZ, VIOLATION, WALL, bubbles, class_colors, find_font, intruder_positions, label, load_run, merge_runs, pair_barriers

ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])   # NED ↔ (east, north, up); its own inverse
# Background and ground share one tone (no visible ground edge), as in showcase.py.
BG, GROUND, GRID, INK, MUTED = "#f5f6f8", "#f5f6f8", "#d5d9df", "#22252b", "#6b717b"
TRACK, START = "#a9adb4", "#6b7079"
FONT, FONT_BOLD = find_font(False), find_font(True)


def _nice(x):
    """Round a grid spacing to 1, 2 or 5 × 10^k."""
    e = 10 ** np.floor(np.log10(x))
    return e * min((1, 2, 5, 10), key=lambda m: abs(np.log(m * e / x)))


def _pin(base, top, r, color, p):
    p.add_mesh(pv.Cylinder(center=(base + top) / 2, direction=top - base, radius=r, height=np.linalg.norm(top - base)), color=color)
    p.add_mesh(pv.Disc(center=base + [0, 0, 2e-3], inner=0, outer=6 * r, c_res=48), color=color, opacity=0.5, lighting=False)


def _speed(info, X):
    return np.linalg.norm(X[:, 3:6], axis=1) if info["dynamics"] == "Quadrotor" else X[:, info["names"].index("V")]


def present(path, run_id, out, agent=None, speed=4.0, t_end=None, z_scale=1.0, title=None,
            fps=30, elevation=None, azimuth=-25, view_angle=40, volumes=False, encounter=False):
    """`agent=None` draws every agent. A fleet is viewed from higher up (50° vs 30°) so the
    ring does not flatten into a line. A list of run ids overlays those runs in one scene
    (compare mode): each vehicle tinted by class, no separation shells, a speed per vehicle.
    `volumes` draws each vehicle's separation ellipsoids at half size, one per volume its pairs use, so two
    volumes touch exactly when the pair's barrier reaches zero; red while inside.
    `encounter` shows only the closest approach of a multi-vehicle run: the stretch where the
    closest pair is within 5× its minimum distance, plus 5 s each side, framed around it."""
    ids_run = list(run_id) if isinstance(run_id, (list, tuple)) else [run_id]
    compare = len(ids_run) > 1
    raw_runs = [load_run(path, r) for r in ids_run]
    run = merge_runs(raw_runs) if compare else raw_runs[0]
    if run.positions().shape[-1] == 2:
        from .animate import planar
        return planar(path, run, out, speed=speed, fps=fps, title=title)
    ids = list(range(len(run.agent_class))) if agent is None else [agent]
    agent_runs = [r.run_id for r in raw_runs for _ in r.agent_class]
    veh_runs = [agent_runs[idx] for idx in ids]
    run_t_end = {r.run_id: float(r.time[-1]) for r in raw_runs}
    single = len(ids) == 1
    cls = [run.agent_class[i] for i in ids]
    t = run.time
    t_end = min(t_end or t[-1], t[-1])
    keep = t <= t_end
    if encounter:
        Pa = run.positions()[:, ids]
        dt_min = np.min([np.linalg.norm(Pa[:, i] - Pa[:, j], axis=1) for i in range(len(ids)) for j in range(i + 1, len(ids))], axis=0)
        k0 = int(np.argmin(dt_min))
        near = dt_min < 5 * dt_min[k0]
        a0, b0 = k0, k0
        while a0 > 0 and near[a0 - 1]: a0 -= 1
        while b0 < len(t) - 1 and near[b0 + 1]: b0 += 1
        keep = (t >= t[a0] - 5) & (t <= t[b0] + 5)
    t = t[keep]
    P, goals = run.positions()[keep][:, ids], run.goals()[ids]
    Ra = [run.attitude[c][keep, run.agents_of(c).index(i)] for i, c in zip(ids, cls)]
    PI = intruder_positions(run)[keep]
    color = class_colors(run)
    if single:
        info, X = run.info[cls[0]], run.state[cls[0]][keep, run.agents_of(cls[0]).index(ids[0])]
        speeds = _speed(info, X)
    elif compare:
        speeds = [_speed(run.info[c], run.state[c][keep, run.agents_of(c).index(i)]) for i, c in zip(ids, cls)]
    else:
        pairs, hs, pair_nmac = pair_barriers(run, run.positions()[keep], PI, run.removed()[keep])
    gone = run.removed()[keep][:, ids]                               # vehicles that have left at their goals are hidden

    # Scene frame: ENU, height scaled by z_scale, origin on the ground under the middle of the
    # flight, 10 units across. One agent is turned so start → goal runs along +x.
    W = (P @ ENU.T) * [1, 1, z_scale]                                # (T, n, 3)
    G = (goals @ ENU.T) * [1, 1, z_scale]
    # One or two vehicles (or an overlay) are filmed along the first one's track.
    along = single or compare or len(ids) == 2
    a = -np.arctan2(*(G[0, :2] - W[0, 0, :2])[::-1]) if along else 0.0
    Rh = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    pts = np.vstack([W.reshape(-1, 3)] + ([] if encounter else [G])) @ Rh.T
    c = (pts.min(0) + pts.max(0)) / 2 * [1, 1, 0]
    span_m = np.ptp(pts[:, :2], axis=0).max()
    s = 10.0 / span_m
    scene = lambda q: ((q @ Rh.T) - c) * s
    Ws, Gs = scene(W), scene(G)
    WIs = scene((PI @ ENU.T) * [1, 1, z_scale])                       # (T, K, 3) intruders
    r = 0.012                                                        # path tube radius

    p = pv.Plotter(off_screen=True, window_size=(1920, 1080), lighting="none")
    p.set_background(BG)
    p.enable_anti_aliasing("ssaa")
    p.add_light(pv.Light(position=(-4, -6, 12), focal_point=(0, 0, 0), light_type="scene light", intensity=0.8))
    p.add_light(pv.Light(light_type="headlight", intensity=0.45))

    # Ground and a world-aligned grid, so the floor recedes in perspective. It extends well
    # past the flight so its edges stay out of view.
    flat = np.vstack([Ws.reshape(-1, 3), Gs])[:, :2]
    lo, hi = flat.min(0) - 8, flat.max(0) + 8
    p.add_mesh(pv.Plane(center=(*(lo + hi) / 2, 0), i_size=hi[0] - lo[0], j_size=hi[1] - lo[1]), color=GROUND, lighting=False)
    step = _nice(span_m / 8) * s
    gx = np.arange(np.ceil(lo[0] / step), np.floor(hi[0] / step) + 1) * step
    gy = np.arange(np.ceil(lo[1] / step), np.floor(hi[1] / step) + 1) * step
    segs = [((x, lo[1], 1e-3), (x, hi[1], 1e-3)) for x in gx] + [((lo[0], y, 1e-3), (hi[0], y, 1e-3)) for y in gy]
    grid = pv.PolyData(np.array(segs).reshape(-1, 3), lines=np.hstack([[2, 2 * i, 2 * i + 1] for i in range(len(segs))]))
    p.add_mesh(grid, color=GRID, line_width=1.5, lighting=False)

    # No-fly zones: translucent cylinders from the ground to above the highest flight.
    top = 1.3 * Ws[..., 2].max()
    for o in run.obstacles:
        if o["type"] == "NoFlyZone":
            ctr = scene(np.array([[o["center"][1], o["center"][0], 0.0]]))[0]
            p.add_mesh(pv.Cylinder(center=ctr + [0, 0, top / 2], direction=(0, 0, 1), radius=float(o["radius"]) * s,
                                   height=top, resolution=96), color=NFZ, opacity=0.45, smooth_shading=True)

    # Corridor walls (Wall obstacles, NED half-spaces n·p + offset ≥ 0) as translucent panels: side
    # walls between floor and ceiling, floor and ceiling between the side walls, along the flight.
    walls = [o for o in run.obstacles if o["type"] == "Wall"]
    if walls:
        nrt = [float(P[..., 0].min()) - 150, float(P[..., 0].max()) + 150]
        side = [-float(o["offset"]) / float(o["normal"][1]) for o in walls if abs(float(o["normal"][1])) > 0.5]
        level = [-float(o["offset"]) / float(o["normal"][2]) for o in walls if abs(float(o["normal"][2])) > 0.5]   # p_d of floor/ceiling
        east = sorted(side) if len(side) == 2 else [float(P[..., 1].min()) - 150, float(P[..., 1].max()) + 150]
        up = sorted(-pd for pd in level) if len(level) == 2 else [0.0, 1.3 * float(-P[..., 2].min())]
        quad = lambda q: pv.PolyData(scene(np.array(q, float) * [1, 1, z_scale]), faces=[4, 0, 1, 2, 3])
        for e in (side if len(side) == 2 else []):
            p.add_mesh(quad([[e, nrt[0], up[0]], [e, nrt[1], up[0]], [e, nrt[1], up[1]], [e, nrt[0], up[1]]]),
                       color=WALL, opacity=0.10, show_edges=True, edge_color=WALL, line_width=1.5, lighting=False)
        for u in (up if len(level) == 2 else []):
            p.add_mesh(quad([[east[0], nrt[0], u], [east[1], nrt[0], u], [east[1], nrt[1], u], [east[0], nrt[1], u]]),
                       color=WALL, opacity=0.05, show_edges=True, edge_color=WALL, line_width=1, lighting=False)

    if single:
        _pin(Ws[0, 0] * [1, 1, 0], Ws[0, 0], 0.3 * r, START, p)
        _pin(Gs[0] * [1, 1, 0], Gs[0], 0.35 * r, GOAL, p)
        p.add_mesh(pv.Sphere(radius=4 * r, center=Gs[0]), color=GOAL, smooth_shading=True)
        for where, name, col in ((Ws[0, 0], "start", START), (Gs[0], "goal", GOAL)):
            p.add_point_labels([where + [0, 0, 0.35]], [name], font_size=26, text_color=col, font_family="arial",
                               shape=None, show_points=False, always_visible=True)
    else:
        for g in Gs:
            p.add_mesh(pv.Sphere(radius=2.5 * r, center=g), color=GOAL, smooth_shading=True)

    # Moving parts, updated in place each frame. Each class is enlarged by its own factor,
    # so small vehicles stay visible next to large ones.
    frac = 0.07 if single else 0.05
    Pall = P.reshape(len(P), -1, 3)
    dmin = min((np.linalg.norm(Pall[:, i] - Pall[:, j], axis=1).min() for i in range(Pall.shape[1]) for j in range(i + 1, Pall.shape[1])), default=np.inf)
    vehicles, enlarged = [], {}
    for k in cls:
        v_body, faces, colors = models.mesh_for(run.info[k])
        size = models.size_of(v_body)
        # Enlarged for visibility, but never so much that drawn vehicles overlap where the real
        # ones keep their distance (40% of the closest approach to another vehicle).
        cap = 0.4 * dmin / size if not single and not compare else np.inf
        fixed = ENLARGE.get(k.partition(" (run ")[0])   # the same factor in every video
        auto = max(1, int(_nice(min(frac * span_m, cap * size) / size))) if frac * span_m > size else 1
        vk = enlarged.setdefault(k, auto if encounter else fixed or auto)   # a close-up is framed tighter, so it sizes its own
        v_local = (v_body @ ENU.T) * vk * s
        veh = pv.PolyData(v_local.copy(), np.hstack([np.full((len(faces), 1), 3), faces]))
        colors = (0.4 * colors + 0.6 * np.array(pv.Color(color[k]).int_rgb)).astype(np.uint8)   # tint by class
        veh.cell_data["rgb"] = colors
        actor = p.add_mesh(veh, scalars="rgb", rgb=True, ambient=0.25, diffuse=0.8, specular=0.2)
        vehicles.append((veh, v_local, actor))
    trails = []
    for k in cls:
        trail = pv.PolyData(Ws[:2, 0].copy(), lines=[2, 0, 1])
        p.add_mesh(trail, color=color[k], line_width=7 if single else 5, render_lines_as_tubes=True, lighting=False)
        trails.append(trail)
    # Intruders: a red sphere half the drawn size of the smallest vehicle (not to scale) and its
    # path, shown only over the ground.
    rI = 0.25 * min(enlarged[k] * s * models.size_of(models.mesh_for(run.info[k])[0]) for k in cls)
    intruders = []
    for _ in range(WIs.shape[1]):
        ball = pv.Sphere(radius=rI, center=(0, 0, 0))
        actor = p.add_mesh(ball.copy(), color=INTRUDER, smooth_shading=True)
        trail = pv.PolyData(WIs[:2, 0].copy(), lines=[2, 0, 1])
        p.add_mesh(trail, color=INTRUDER, line_width=5, render_lines_as_tubes=True, lighting=False)
        intruders.append((actor, ball, trail))
    over = lambda q: np.all((q[..., :2] > lo) & (q[..., :2] < hi), axis=-1)
    if single:
        track = pv.PolyData(Ws[:2, 0].copy() * [1, 1, 0], lines=[2, 0, 1])
        drop = pv.Line(Ws[0, 0] * [1, 1, 0], Ws[0, 0])
        p.add_mesh(track, color=TRACK, line_width=4, lighting=False)
        p.add_mesh(drop, color=MUTED, line_width=1.5, opacity=0.6, lighting=False)
    elif not compare:
        shells = []
        radii = [0.6 * enlarged[k] * s * models.size_of(models.mesh_for(run.info[k])[0]) for k in cls] + [2.4 * rI] * WIs.shape[1]
        for rad in radii:                                          # agents, then intruders (pair_barriers order)
            sh = pv.Sphere(radius=rad, center=(0, 0, 0))
            actor = p.add_mesh(sh.copy(), color=VIOLATION, opacity=0.35, smooth_shading=True)
            actor.SetVisibility(False)
            shells.append((actor, sh))
        vols = []
        if volumes:
            cat = [run.info[k]["category"] for k in cls] + [i["category"] for i in run.intruders]
            cols = [color[k] for k in cls] + [INTRUDER] * WIs.shape[1]
            for n, nmac in bubbles(cat, len(cls)):
                R, Hh = (500 * FT, 100 * FT) if nmac else (50 * FT, 15 * FT)
                e = pv.ParametricEllipsoid(np.sqrt(1.5) * R / 2 * s, np.sqrt(1.5) * R / 2 * s, np.sqrt(3) * Hh / 2 * s * z_scale)
                vols.append((p.add_mesh(e.copy(), color=cols[n], opacity=0.18, smooth_shading=True), e, cols[n], n, nmac))

    p.add_text(title or label(cls[0]), position=(48, 1080 - 92), font_size=26, color=INK, font_file=FONT_BOLD)
    if single:
        note = f"vehicle drawn {enlarged[cls[0]]}× actual size"
    else:
        base_enlarged = {}
        for k, fac in enlarged.items():
            base_enlarged.setdefault(k.partition(" (run ")[0], (run.info[k]["category"] != "passenger", fac))
        note = "vehicles drawn " + ", ".join(
            f"{label(b)} {fac}×" for b, (_, fac) in sorted(base_enlarged.items(), key=lambda kv: (kv[1][0], kv[0]))
        )
    # Legend: a colored swatch and a neutral label for each kind of object in the scene.
    run_order = list(dict.fromkeys(k.partition(" (run ")[2] for k in cls))
    order = sorted(
        enlarged,
        key=lambda k: (
            run_order.index(k.partition(" (run ")[2]),
            run.info[k]["category"] != "passenger",
            k.partition(" (run ")[0],
        ),
    )
    keys = [("■", color[k], label(k)) for k in order] + ([("●", INTRUDER, "Intruder")] if intruders else []) \
           + ([("■", NFZ, "No-fly zone")] if any(o["type"] == "NoFlyZone" for o in run.obstacles) else []) \
           + ([("■", WALL, "Corridor wall")] if walls else []) + ([] if single else [("●", GOAL, "Goal")])
    for n, (mark, col, text) in enumerate(keys):
        p.add_text(mark, position=(50, 1080 - 140 - 32 * n), font_size=14, color=col, font_file=FONT)
        p.add_text(text, position=(84, 1080 - 140 - 32 * n), font_size=14, color=INK, font_file=FONT)
    if intruders:
        note += "   ·   intruder not to scale"
    note += (f"   ·   height ×{z_scale:g}" if z_scale != 1 else "") + ("   ·   separation volumes at half size" if volumes and not single and not compare else "") + "    "
    p.add_text(note, position="lower_right", font_size=12, color=MUTED, font_file=FONT)
    readout = p.add_text("", position=(48, 40), font_size=16, color=INK, font_file=FONT)

    # Camera: from behind and left of the flight, fitted to the flight (not the ground).
    el, az = np.radians(elevation or (30 if along else 50)), np.radians(azimuth)
    view = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    p.camera.focal_point, p.camera.position, p.camera.up = (0, 0, 0), view, (0, 0, 1)
    p.camera.view_angle = view_angle
    fit = np.vstack([Ws.reshape(-1, 3)] + ([] if encounter else [Gs]))
    fit = np.vstack([fit, fit * [1, 1, 0]])
    p.reset_camera(bounds=np.ravel([fit.min(0) - 0.4, fit.max(0) + 0.4], order="F"))
    p.camera.focal_point = (fit.min(0) + fit.max(0)) / 2 + [0, 0, 0.35 * np.ptp(fit[:, 2])]
    p.camera.zoom(1.5 if along else 1.6)

    # Real time / speed, with a short lead-in and a hold at the end.
    out_str = str(out)
    is_png = out_str.lower().endswith(".png")
    is_gif = out_str.lower().endswith(".gif")
    if is_png:
        tf = np.array([t[-1]])
    else:
        n_frames = max(2, int(round((t[-1] - t[0]) / speed * fps)))
        tf = np.concatenate([np.full(fps // 2, t[0]), np.linspace(t[0], t[-1], n_frames), np.full(int(1.2 * fps), t[-1])])
        if is_gif:
            p.open_gif(out_str, fps=fps)
        else:
            p.open_movie(out_str, framerate=fps, quality=9, macro_block_size=8)
    for tv in tf:
        k = int(np.clip(np.searchsorted(t, tv), 1, len(t) - 1))
        w = np.clip((tv - t[k - 1]) / (t[k] - t[k - 1]), 0, 1)
        here = (1 - w) * Ws[k - 1] + w * Ws[k]                         # (n, 3)
        i = k if w > 0.5 else k - 1
        for n, ((veh, v_local, actor), trail) in enumerate(zip(vehicles, trails)):
            veh.points = v_local @ (Rh @ ENU @ Ra[n][i] @ ENU).T + here[n]
            actor.SetVisibility(not gone[i, n])
            line = np.vstack([Ws[:k, n], here[n]])
            trail.points, trail.lines = line, np.hstack([[len(line)], np.arange(len(line))])
        hereI = (1 - w) * WIs[k - 1] + w * WIs[k]                      # (K, 3)
        for m, (actor, ball, itrail) in enumerate(intruders):
            actor.SetVisibility(bool(over(hereI[m])))
            actor.mapper.dataset.points = ball.points + hereI[m]
            seg = np.vstack([WIs[:k, m], hereI[m]])
            seg = seg[over(seg)]
            if len(seg) >= 2:
                itrail.points, itrail.lines = seg, np.hstack([[len(seg)], np.arange(len(seg))])
            else:
                itrail.lines = np.empty(0, dtype=int)
        if single:
            track.points, track.lines = line * [1, 1, 0] + [0, 0, 2e-3], trail.lines
            drop.points = np.array([here[0] * [1, 1, 0], here[0]])
            readout.input = f"t = {tv:.0f} s   ·   {speeds[i]:.1f} m/s   ·   altitude {-P[i, 0, 2]:.0f} m"
        elif compare:
            if len(cls) <= 2:
                readout.input = f"t = {tv:.0f} s" + "".join(f"   ·   {label(c)} {sp[i]:.1f} m/s" for c, sp in zip(cls, speeds))
            else:
                parts = []
                for rid in ids_run:
                    idxs = [n for n, vr in enumerate(veh_runs) if vr == rid]
                    act = [n for n in idxs if not gone[i, n]]
                    if act:
                        if len(ids_run) <= 3:
                            vm = float(np.mean([speeds[n][i] for n in act]))
                            parts.append(f"run {rid}: {len(act)}/{len(idxs)} active ({vm:.1f} m/s)")
                        else:
                            parts.append(f"run {rid}: {len(act)}/{len(idxs)} active")
                    else:
                        parts.append(f"run {rid}: arrived ({run_t_end[rid]:.0f} s)")
                readout.input = f"t = {tv:.0f} s" + "".join(f"   ·   {pt}" for pt in parts)
        else:
            # A head-on conflict lasts seconds, so hold the shell for one second of video.
            recent = hs[np.searchsorted(t, tv - speed):k + 1].min(0)
            bad = {a for (m, j), h in zip(pairs, recent) if h < 0 for a in (m, j)}
            badv = {(a, nm) for (m, j), h, nm in zip(pairs, recent, pair_nmac) if h < 0 for a in (m, j)}
            pos = np.vstack([here, hereI])
            for n, (actor, sh) in enumerate(shells):
                actor.SetVisibility(n in bad)
                actor.mapper.dataset.points = sh.points + pos[n]
            for actor, e, col, n, nm in vols:
                actor.SetVisibility(n >= len(cls) or not gone[i, n])
                actor.mapper.dataset.points = e.points + pos[n]
                actor.prop.color = VIOLATION if (n, nm) in badv else col
            lost = int((hs[:i + 1].min(0) < 0).sum())
            clock = f"t = {tv:.0f} s" if t[-1] - t[0] < 300 else f"t = {tv / 60:.1f} min"
            readout.input = f"{clock}   ·   pairs that have lost separation: {lost}"
        if is_png:
            p.screenshot(out_str)
        else:
            p.write_frame()
    p.close()
    return out
