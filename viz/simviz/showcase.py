"""Slide-ready videos (PyVista, 1920×1080). `montage` tiles several runs on one common clock
with a short title each and one shared legend; `multiview` shows one run from several views
(3-D overview, plan with a scale bar, side elevation with the altitude band, and a
true-scale close-up of the closest approach). Colors follow the scheme in `load.py`: NASA
passenger blue, delivery green, intruders red."""
import numpy as np
import pyvista as pv

from . import models
from .load import CATEGORY_COLORS, ENLARGE as CLASS_ENLARGE, FT, GOAL, INTRUDER, LABELS, NFZ, WALL, bubbles, class_colors, find_font, intruder_positions, label, load_run, merge_runs

ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])     # NED ↔ (east, north, up)
M = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])       # ENU → scene: north to +x, east to -y, up to +z
# Background and ground share one tone, so the ground has no visible edge; the grid alone carries the floor.
BG, GROUND, GRID, INK, MUTED = "#f5f6f8", "#f5f6f8", "#d5d9df", "#22252b", "#6b717b"
STYLE = {"nasa_quad": (LABELS["nasa_quad"], CATEGORY_COLORS["passenger"]), "delivery_quad": (LABELS["delivery_quad"], CATEGORY_COLORS["delivery"]),
         "lift_cruise": (LABELS["lift_cruise"], CATEGORY_COLORS["passenger"]), "qbit": (LABELS["qbit"], CATEGORY_COLORS["delivery"])}
ENLARGE = {**CLASS_ENLARGE, "intruder": 80}             # same factors in every view and video
R_INTRUDER = 0.5                                        # drawn intruder radius before enlarging [m], a small drone
FONT, FONT_BOLD = find_font(False), find_font(True)


def _nice(x):
    e = 10 ** np.floor(np.log10(x))
    return e * min((1, 2, 5, 10), key=lambda m: abs(np.log(m * e / x)))


def _poly_lines(segs):
    pts = np.array(segs, float).reshape(-1, 3)
    return pv.PolyData(pts, lines=np.hstack([[2, 2 * i, 2 * i + 1] for i in range(len(segs))]))


class Scene:
    """One run (or an overlay of runs) in scene units: north along +x, metres × `s`, height
    × `z`. Static geometry and the moving datasets are built once; `attach` adds them to any
    subplot, so every view of the scene moves together."""

    def __init__(self, path, ids, z=3.0, volumes=False, width=10.0):
        ids = list(ids)
        run = merge_runs([load_run(path, i) for i in ids]) if len(ids) > 1 else load_run(path, ids[0])
        self.t = run.time
        self.cls = list(run.agent_class)
        self.color = class_colors(run)
        self.P = run.positions()                                          # (T, n, 3) NED
        self.gone = run.removed()                                         # (T, n) left at their goals
        self.R = [run.attitude[c][:, run.agents_of(c).index(i)] for i, c in enumerate(self.cls)]
        self.info = [run.info[c] for c in self.cls]
        self.goals, self.obstacles, self.z = run.goals(), run.obstacles, z
        self.PI, self.icat = intruder_positions(run), [i["category"] for i in run.intruders]
        W = self.world(self.P.reshape(-1, 3))
        G = self.world(self.goals)
        pts = np.vstack([W, G])
        self.c = (pts.min(0) + pts.max(0)) / 2 * [1, 1, 0]
        self.span = float(np.ptp(pts[:, :2], axis=0).max())
        self.s = width / self.span
        self.Ws = self.scene_m(self.world(self.P.reshape(-1, 3))).reshape(self.P.shape)
        self.Gs = self.scene_m(G)
        n = len(self.cls)
        self.trails = [pv.PolyData(self.Ws[:2, i].copy(), lines=[2, 0, 1]) for i in range(n)]
        self.big, self.true = [], []                                      # enlarged and true-scale meshes
        for i, c in enumerate(self.cls):
            vb, faces, rgb = models.mesh_for(self.info[i])
            rgb = (0.35 * rgb + 0.65 * np.array(pv.Color(self.color[c]).int_rgb)).astype(np.uint8)
            fac = ENLARGE.get(c.partition(" (run ")[0], 1)
            for store, k in ((self.big, fac), (self.true, 1)):
                vl = (vb @ ENU.T) * k * self.s
                mesh = pv.PolyData(vl.copy(), np.hstack([np.full((len(faces), 1), 3), faces]))
                mesh.cell_data["rgb"] = rgb
                store.append((mesh, vl))
        # Intruders: red spheres and paths, shown only over the ground (they fly in from far out).
        self.WIs = self.scene_m(self.world(self.PI.reshape(-1, 3))).reshape(self.PI.shape)
        self.lo = self.Ws[..., :2].reshape(-1, 2).min(0) - 2.5
        self.hi = self.Ws[..., :2].reshape(-1, 2).max(0) + 2.5
        self.ibig, self.itrue, self.itrails = [], [], []
        for _ in self.icat:
            self.ibig.append(pv.Sphere(radius=R_INTRUDER * ENLARGE["intruder"] * self.s))
            self.itrue.append(pv.Sphere(radius=R_INTRUDER * self.s))
            self.itrails.append(pv.PolyData(self.WIs[:2, 0].copy(), lines=[2, 0, 1]))
        self.ibig0, self.itrue0 = [m.points.copy() for m in self.ibig], [m.points.copy() for m in self.itrue]
        self.vols, self.vol_of = [], []
        if volumes:                      # half-size separation ellipsoids, one per vehicle per pair volume
            for n, nmac in bubbles([inf["category"] for inf in self.info] + self.icat, len(self.info)):
                Rc, Hc = (500 * FT, 100 * FT) if nmac else (50 * FT, 15 * FT)
                a, cz = np.sqrt(1.5) * Rc / 2 * self.s, np.sqrt(3) * Hc / 2 * self.s * z
                self.vols.append(pv.ParametricEllipsoid(a, a, cz))
                self.vol_of.append(n)
            self.vol0 = [v.points.copy() for v in self.vols]
        self.here = self.Ws[0].copy()
        self.hereI = self.WIs[0].copy()

    def world(self, ned):
        return (np.asarray(ned) @ ENU.T) * [1, 1, self.z]

    def scene_m(self, w):
        return (np.asarray(w) @ M.T - self.c @ M.T) * self.s

    def side_walls(self):
        "East positions [m] of the side walls."
        return sorted(-float(o["offset"]) / float(o["normal"][1]) for o in self.obstacles
                      if o["type"] == "Wall" and abs(float(o["normal"][1])) > 0.5)

    def band(self):
        "Altitudes [m] of the floor and ceiling."
        return sorted(float(o["offset"]) / float(o["normal"][2]) for o in self.obstacles
                      if o["type"] == "Wall" and abs(float(o["normal"][2])) > 0.5)

    def attach(self, p, true_scale=False, ground=True, volumes=True):
        s = self.s
        band = self.band()
        # No-fly zones span the altitude band, or rise above the flight without one.
        bot, top = (band[0] * self.z * s, band[1] * self.z * s) if len(band) == 2 else (0.0, 1.25 * max(self.Ws[..., 2].max(), 0.5))
        lo, hi = self.lo, self.hi
        if ground:
            p.add_mesh(pv.Plane(center=(*(lo + hi) / 2, 0), i_size=hi[0] - lo[0], j_size=hi[1] - lo[1]), color=GROUND, lighting=False)
            step = _nice(self.span / 6) * s
            gx = np.arange(np.ceil(lo[0] / step), np.floor(hi[0] / step) + 1) * step
            gy = np.arange(np.ceil(lo[1] / step), np.floor(hi[1] / step) + 1) * step
            p.add_mesh(_poly_lines([((x, lo[1], 1e-3), (x, hi[1], 1e-3)) for x in gx] + [((lo[0], y, 1e-3), (hi[0], y, 1e-3)) for y in gy]),
                       color=GRID, line_width=1, lighting=False)
        for o in self.obstacles:
            if o["type"] == "NoFlyZone":
                ctr = self.scene_m(self.world([[o["center"][0], o["center"][1], 0.0]]))[0]
                p.add_mesh(pv.Cylinder(center=ctr + [0, 0, (bot + top) / 2], direction=(0, 0, 1), radius=float(o["radius"]) * s, height=top - bot, resolution=96),
                           color=NFZ, opacity=0.45, smooth_shading=True)
        side = self.side_walls()
        if side or band:
            n0, n1 = self.P[..., 0].min() - 120, self.P[..., 0].max() + 120
            east = side if len(side) == 2 else [self.P[..., 1].min() - 120, self.P[..., 1].max() + 120]
            up = band if len(band) == 2 else [0.0, 1.25 * float(-self.P[..., 2].min())]
            quad = lambda q: pv.PolyData(self.scene_m(self.world([[qn, qe, -qu] for qn, qe, qu in q])), faces=[4, 0, 1, 2, 3])
            # Side walls tinted with bold edges; the floor faintly filled; the ceiling as an outline only,
            # so the corridor reads as a box above the ground that can be seen into from above.
            for e in side:
                p.add_mesh(quad([(n0, e, up[0]), (n1, e, up[0]), (n1, e, up[1]), (n0, e, up[1])]),
                           color=WALL, opacity=0.16, show_edges=True, edge_color=WALL, line_width=2.5, lighting=False)
            if band:
                p.add_mesh(quad([(n0, east[0], up[0]), (n1, east[0], up[0]), (n1, east[1], up[0]), (n0, east[1], up[0])]),
                           color=WALL, opacity=0.07, show_edges=True, edge_color=WALL, line_width=2.5, lighting=False)
                p.add_mesh(quad([(n0, east[0], up[1]), (n1, east[0], up[1]), (n1, east[1], up[1]), (n0, east[1], up[1])]).extract_feature_edges(),
                           color=WALL, line_width=2.5, lighting=False)
        for g in self.Gs:
            p.add_mesh(pv.Sphere(radius=0.05, center=g), color=GOAL, smooth_shading=True)
        for i, c in enumerate(self.cls):
            p.add_mesh(self.trails[i], color=self.color[c], line_width=4, render_lines_as_tubes=True, lighting=False)
            mesh = (self.true if true_scale else self.big)[i][0]
            p.add_mesh(mesh, scalars="rgb", rgb=True, ambient=0.3, diffuse=0.8, specular=0.2)
        for k in range(len(self.icat)):
            p.add_mesh(self.itrails[k], color=INTRUDER, line_width=4, render_lines_as_tubes=True, lighting=False)
            p.add_mesh((self.itrue if true_scale else self.ibig)[k], color=INTRUDER, smooth_shading=True)
        cols = [self.color[c] for c in self.cls] + [INTRUDER] * len(self.icat)
        for n, v in zip(self.vol_of, self.vols if volumes else []):
            p.add_mesh(v, color=cols[n], opacity=0.16, smooth_shading=True)

    def update(self, tv):
        t = self.t
        tv = min(max(tv, t[0]), t[-1])
        k = int(np.clip(np.searchsorted(t, tv), 1, len(t) - 1))
        w = np.clip((tv - t[k - 1]) / (t[k] - t[k - 1]), 0, 1)
        self.here = (1 - w) * self.Ws[k - 1] + w * self.Ws[k]
        i = k if w > 0.5 else k - 1
        # A vehicle that has left at its goal is hidden by collapsing its meshes, as an intruder below.
        on = ~self.gone[i]
        for n in range(len(self.cls)):
            rot = (M @ ENU @ self.R[n][i] @ ENU).T
            for mesh, vl in (self.big[n], self.true[n]):
                mesh.points = vl @ rot * on[n] + self.here[n]
            line = np.vstack([self.Ws[:k, n], self.here[n]])
            self.trails[n].points, self.trails[n].lines = line, np.hstack([[len(line)], np.arange(len(line))])
        self.hereI = (1 - w) * self.WIs[k - 1] + w * self.WIs[k]
        over = lambda q: np.all((q[..., :2] > self.lo + 1.3) & (q[..., :2] < self.hi - 1.3), axis=-1)   # 1.2 units past the flight
        # An intruder off the ground area is hidden by collapsing its meshes (sphere, volume, trail) to a point.
        shown = [over(h) for h in self.hereI]
        for m, h in enumerate(self.hereI):
            self.ibig[m].points, self.itrue[m].points = self.ibig0[m] * shown[m] + h, self.itrue0[m] * shown[m] + h
            seg = np.vstack([self.WIs[:k, m], h])
            seg = seg[over(seg)]                                                  # the path stays once it has left
            if len(seg) >= 2:
                self.itrails[m].points, self.itrails[m].lines = seg, np.hstack([[len(seg)], np.arange(len(seg))])
            else:
                self.itrails[m].lines = np.empty(0, dtype=int)
        pos = np.vstack([self.here, self.hereI])
        vis = list(on) + shown
        for m, (n, v) in enumerate(zip(self.vol_of, self.vols)):
            v.points = self.vol0[m] * vis[n] + pos[n]
        return tv


def _persp(p, sc, el=48, az=-18, zoom=1.3):
    e, a = np.radians(el), np.radians(az)
    p.camera.position = (np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))
    p.camera.focal_point, p.camera.up, p.camera.view_angle = (0, 0, 0), (0, 0, 1), 35
    fit = np.vstack([sc.Ws.reshape(-1, 3), sc.Gs])
    fit = np.vstack([fit, fit * [1, 1, 0]])
    p.reset_camera(bounds=np.ravel([fit.min(0) - 0.3, fit.max(0) + 0.3], order="F"))
    p.camera.focal_point = (fit.min(0) + fit.max(0)) / 2 + [0, 0, 0.3 * np.ptp(fit[:, 2])]
    p.camera.zoom(zoom)


def _legend(p, scenes, classes, notes, fs=13):
    """One line of keys (colored swatch, neutral label) for what the scenes contain, and the notes beneath."""
    has = lambda kind: any(o["type"] == kind for sc in scenes for o in sc.obstacles)
    cmap = {c: col for sc in scenes for c, col in sc.color.items()}
    items = [("■", cmap.get(c, STYLE.get(c, ("", INK))[1]), STYLE[c][0] if c in STYLE else label(c)) for c in classes] \
            + ([("●", INTRUDER, "Intruder")] if any(sc.icat for sc in scenes) else []) \
            + ([("■", NFZ, "No-fly zone")] if has("NoFlyZone") else []) + ([("■", WALL, "Corridor wall")] if has("Wall") else []) + [("●", GOAL, "Goal")]
    x = 0.015
    for mark, col, text in items:
        p.add_text(mark, position=(x, 0.55), viewport=True, font_size=fs, color=col, font_file=FONT_BOLD)
        p.add_text(text, position=(x + 0.016, 0.55), viewport=True, font_size=fs, color=INK, font_file=FONT)
        x += 0.0068 * len(text) + 0.04
    return p.add_text(notes, position=(0.015, 0.1), viewport=True, font_size=fs - 3, color=MUTED, font_file=FONT)


def montage(panels, out, cols=3, z=3.0, speed=6.0, fps=30):
    """`panels` = [(title, run folder, run ids, volumes)]; tiled on one clock that runs at
    `speed`× real time; each panel holds its last frame once its run has ended. `cols=1` stacks
    wide panels, which suits long straight flights."""
    rows = int(np.ceil(len(panels) / cols))
    scenes = [Scene(f, ids, z=z, volumes=v) for _, f, ids, v in panels]
    p = pv.Plotter(off_screen=True, window_size=(1920, 1080), shape=(rows + 1, cols),
                   row_weights=[1] * rows + [0.08 * rows], groups=[(rows, np.s_[:])], border=False, lighting="none")   # legend strip ~80 px
    for k, ((title, *_), sc) in enumerate(zip(panels, scenes)):
        p.subplot(k // cols, k % cols)
        p.set_background(BG)
        p.add_light(pv.Light(position=(-4, -6, 12), focal_point=(0, 0, 0), light_type="scene light", intensity=0.8), only_active=True)
        p.add_light(pv.Light(light_type="headlight", intensity=0.45), only_active=True)
        sc.attach(p)
        p.add_text(title, position=(0.015 if cols == 1 else 0.03, 0.85 if cols == 1 else 0.88), viewport=True, font_size=13, color=INK, font_file=FONT_BOLD)
        _persp(p, sc, el=30 if cols == 1 else 48, az=-8 if cols == 1 else -18, zoom=3.3 if cols == 1 else 1.3)   # the camera fits a bounding sphere, so a wide panel needs more zoom
    p.subplot(rows, 0)
    p.set_background(BG)
    seen = {c for sc in scenes for c in sc.cls}
    classes = [c for c in STYLE if c in seen] + [c for sc in scenes for c in dict.fromkeys(sc.cls) if c not in STYLE]
    classes = list(dict.fromkeys(classes))
    note = f"vehicles drawn NASA {ENLARGE['nasa_quad']}×, delivery {ENLARGE['delivery_quad']}× · height ×{z:g} · separation volumes at half size"
    clock = _legend(p, scenes, classes, note)
    T = max(sc.t[-1] for sc in scenes)
    tf = np.concatenate([np.zeros(fps // 2), np.linspace(0, T, int(T / speed * fps)), np.full(2 * fps, T)])
    p.open_movie(str(out), framerate=fps, quality=9, macro_block_size=8)
    for tv in tf:
        for sc in scenes:
            sc.update(tv)
        clock.input = f"{note}   ·   t = {tv:3.0f} s ({speed:g}× real time)"
        p.write_frame()
    p.close()
    return out


def multiview(path, run_id, out, title, z=3.0, speed=4.0, fps=30, close_width=600.0):
    """One run from four views on one clock: 3-D overview (left), true-scale close-up that
    follows the closest pair (top right), plan view with a scale bar (middle right), and a side
    elevation with the altitude band in feet (bottom strip)."""
    ids = run_id if isinstance(run_id, (list, tuple)) else [run_id]
    sc = Scene(path, ids, z=z, volumes=True)
    p = pv.Plotter(off_screen=True, window_size=(1920, 1080), shape=(4, 3), row_weights=[1, 1, 0.75, 0.16],
                   col_weights=[1, 1, 0.95], groups=[(np.s_[0:2], np.s_[0:2]), (2, np.s_[:]), (3, np.s_[:])],
                   border=False, lighting="none")

    def light():
        p.set_background(BG)
        p.add_light(pv.Light(position=(-4, -6, 12), focal_point=(0, 0, 0), light_type="scene light", intensity=0.8), only_active=True)
        p.add_light(pv.Light(light_type="headlight", intensity=0.45), only_active=True)

    # Overview.
    p.subplot(0, 0); light(); sc.attach(p)
    p.add_text(title, position=(0.02, 0.93), viewport=True, font_size=18, color=INK, font_file=FONT_BOLD)
    p.add_text("3-D overview", position=(0.02, 0.88), viewport=True, font_size=11, color=MUTED, font_file=FONT)
    _persp(p, sc, zoom=1.4)
    # True-scale close-up following the midpoint of the closest pair.
    p.subplot(0, 2); light(); sc.attach(p, true_scale=True)
    p.add_text("Close-up, true scale", position=(0.03, 0.9), viewport=True, font_size=12, color=INK, font_file=FONT_BOLD)
    p.add_text(f"follows the {label(sc.cls[0])}, about {close_width:.0f} m across", position=(0.03, 0.83), viewport=True, font_size=9, color=MUTED, font_file=FONT)
    rings = [pv.Circle(radius=12 * sc.s, resolution=48) for _ in sc.cls]
    ring0 = [r.points.copy() for r in rings]
    for r, c in zip(rings, sc.cls):
        p.add_mesh(r.extract_feature_edges(), color=sc.color[c], line_width=2, lighting=False)
    close_cam = p.camera
    # Plan view, north to the right, with a scale bar.
    p.subplot(1, 2); light(); sc.attach(p)
    p.add_text("Plan view (north →)", position=(0.03, 0.9), viewport=True, font_size=12, color=INK, font_file=FONT_BOLD)
    p.enable_parallel_projection()
    lo, hi = sc.Ws[..., :2].reshape(-1, 2).min(0), sc.Ws[..., :2].reshape(-1, 2).max(0)
    ctr = (lo + hi) / 2
    p.camera.position, p.camera.focal_point, p.camera.up = (*ctr, 50), (*ctr, 0), (0, 1, 0)
    aspect = (1920 * 0.95 / 2.95) / (1080 / 2.91)                    # plan subplot width / height
    p.camera.parallel_scale = 0.55 * max((hi[0] - lo[0] + 0.6) / aspect, hi[1] - lo[1] + 1.2)
    L = _nice(sc.span / 5)
    x0, y0 = lo[0], lo[1] - 0.35 * p.camera.parallel_scale
    p.add_mesh(_poly_lines([((x0, y0, 0.05), (x0 + L * sc.s, y0, 0.05))]), color=INK, line_width=4, lighting=False)
    p.add_point_labels([(x0 + L * sc.s / 2, y0 - 0.12 * p.camera.parallel_scale, 0.05)], [f"{L:.0f} m"], font_size=14,
                       text_color=INK, shape=None, show_points=False, always_visible=True)
    # Side elevation, from the east, with the altitude band labelled in feet.
    p.subplot(2, 0); light(); sc.attach(p, ground=False, volumes=False)
    p.add_text(f"Side view from the east (height ×{z:g})", position=(0.01, 0.82), viewport=True, font_size=12, color=INK, font_file=FONT_BOLD)
    p.enable_parallel_projection()
    zs = sc.Ws[..., 2]
    band = sc.band()
    zl = [b * z * sc.s for b in band] or [zs.min(), zs.max()]
    xm = (sc.Ws[..., 0].min() + sc.Ws[..., 0].max()) / 2
    p.camera.position, p.camera.focal_point, p.camera.up = (xm, -50, np.mean(zl)), (xm, 0, np.mean(zl)), (0, 0, 1)
    aspect = 1920 / (1080 * 0.75 / 2.91)                               # side strip width / height
    p.camera.parallel_scale = max(0.8 * (zl[-1] - zl[0]) + 0.05, 1.05 * (np.ptp(sc.Ws[..., 0]) + 0.6) / (2 * aspect))
    for alt_m in band:
        p.add_point_labels([(sc.Ws[..., 0].min() - 0.05, -1, alt_m * z * sc.s)], [f"{alt_m / FT:.0f} ft AGL"], font_size=16,
                           text_color=WALL, shape=None, show_points=False, always_visible=True)
    # Legend strip.
    p.subplot(3, 0); p.set_background(BG)
    note = f"overview, plan and side: vehicles drawn NASA {ENLARGE['nasa_quad']}×, delivery {ENLARGE['delivery_quad']}×"
    clock = _legend(p, [sc], list(dict.fromkeys(sc.cls)), note, fs=12)

    view_dir = np.array([-0.35, -0.55, 0.45]) / np.linalg.norm([-0.35, -0.55, 0.45])
    T = sc.t[-1]
    tf = np.concatenate([np.zeros(fps // 2), np.linspace(0, T, int(T / speed * fps)), np.full(2 * fps, T)])
    p.open_movie(str(out), framerate=fps, quality=9, macro_block_size=8)
    for tv in tf:
        sc.update(tv)
        mid = sc.here[0]
        for r, r0, h in zip(rings, ring0, sc.here):
            r.points = r0 + h + [0, 0, 0.002]
        close_cam.focal_point = mid
        close_cam.position = mid + view_dir * 1.37 * close_width * sc.s       # 40° view angle: about close_width across
        close_cam.view_angle = 40
        clock.input = f"{note}   ·   t = {tv:3.0f} s ({speed:g}× real time)"
        p.write_frame()
    p.close()
    return out
