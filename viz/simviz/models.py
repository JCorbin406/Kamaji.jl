"""Low-poly vehicle meshes in the body FRD frame (x forward, y right, z down), sized from
the model parameters stored in the run. Each builder returns (vertices (V, 3),
triangles (F, 3), face colors (F, 3) in 0..255)."""
import numpy as np


class _Mesh:
    def __init__(self):
        self.v, self.f, self.c = [], [], []

    def add(self, verts, tris, color):
        n = sum(len(v) for v in self.v)
        self.v.append(np.asarray(verts, float))
        self.f.append(np.asarray(tris) + n)
        self.c += [color] * len(tris)

    def box(self, center, half, color, R=np.eye(3)):
        s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        self.add(s @ R.T + center, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], color)

    def beam(self, p0, p1, w, h, color):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        x = (p1 - p0) / np.linalg.norm(p1 - p0)
        y = np.cross([0, 0, 1], x)
        y /= np.linalg.norm(y)
        self.box((p0 + p1) / 2, [np.linalg.norm(p1 - p0) / 2, w / 2, h / 2], color, np.column_stack([x, y, np.cross(x, y)]))

    def disc(self, center, r, color, n=32):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n)]) + center
        tris = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
        self.add(np.vstack([center, ring]), tris + [(a, c, b) for a, b, c in tris], color)   # both sides

    def plate(self, outline, z, t, color):
        """Extrude a convex polygon in the x-y plane between z - t/2 and z + t/2."""
        o = np.asarray(outline, float)
        n = len(o)
        top = np.column_stack([o, np.full(n, z - t / 2)])
        bot = np.column_stack([o, np.full(n, z + t / 2)])
        tris = [(0, k, k + 1) for k in range(1, n - 1)]
        tris += [(n, n + k + 1, n + k) for k in range(1, n - 1)]
        tris += [t for k in range(n) for t in ((k, (k + 1) % n, n + k), ((k + 1) % n, n + (k + 1) % n, n + k))]
        self.add(np.vstack([top, bot]), tris, color)

    def loft(self, xs, radii, color, n=12, z0=0.0):
        """Body of revolution along x with the given section radii."""
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rings = [np.column_stack([np.full(n, x), r * np.cos(a), z0 + r * np.sin(a)]) for x, r in zip(xs, radii)]
        tris = [t for i in range(len(xs) - 1) for k in range(n)
                for t in ((i * n + k, i * n + (k + 1) % n, (i + 1) * n + k),
                          (i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k))]
        self.add(np.vstack(rings), tris, color)

    def done(self):
        return np.vstack(self.v), np.vstack(self.f), np.array(self.c, np.uint8)


# Front light, rear dark: heading stays readable under any class tint, and neither is a palette color.
BODY, DARK, FRONT, REAR, WING = (220, 220, 225), (70, 75, 85), (250, 250, 250), (45, 48, 56), (200, 205, 215)


def quadrotor(a, R_rotor, **_):
    """"×" quadrotor: rotors at (±a, ±a), front rotors light, rear dark."""
    m = _Mesh()
    m.box([0, 0, 0], [0.45 * a, 0.3 * a, 0.18 * a], BODY)
    m.box([0.4 * a, 0, -0.05 * a], [0.08 * a, 0.22 * a, 0.1 * a], DARK)          # windshield, marks the front
    hubs = [(a, a), (-a, a), (-a, -a), (a, -a)]
    for k, (x, y) in enumerate(hubs):
        m.beam([0, 0, -0.1 * a], [x, y, -0.1 * a], 0.08 * a, 0.06 * a, DARK)
        m.box([x, y, -0.15 * a], [0.06 * a, 0.06 * a, 0.08 * a], DARK)
        m.disc(np.array([x, y, -0.25 * a]), R_rotor or 0.7 * a, FRONT if x > 0 else REAR)
    return m.done()


def fixed_wing(S, AR, **_):
    """High-wing aircraft with span sqrt(S AR), mean chord S / span, conventional tail, pusher prop."""
    b = np.sqrt(S * AR)
    c = S / b
    L = 0.8 * b
    r = 0.05 * b
    m = _Mesh()
    m.loft(L * np.array([0.3, 0.27, 0.2, 0.05, -0.25, -0.55, -0.62]),
           r * np.array([0.05, 0.55, 0.9, 1.0, 0.85, 0.35, 0.2]), BODY)
    m.box([0.24 * L, 0, -0.45 * r], [0.04 * L, 0.5 * r, 0.25 * r], DARK)          # canopy
    root, tip = 1.25 * c, 0.75 * c
    m.plate([(0.25 * root, 0), (0.25 * tip, b / 2), (-0.75 * tip, b / 2), (-0.75 * root, 0)], -0.7 * r, 0.1 * c, WING)
    m.plate([(0.25 * root, 0), (-0.75 * root, 0), (-0.75 * tip, -b / 2), (0.25 * tip, -b / 2)], -0.7 * r, 0.1 * c, WING)
    for s in (1, -1):                                                            # wingtips
        m.box([-0.25 * tip, s * b / 2, -0.7 * r], [0.5 * tip, 0.01 * b, 0.06 * c], FRONT if s > 0 else REAR)
    xt = -0.58 * L
    m.plate([(xt + 0.3 * c, 0.17 * b), (xt - 0.3 * c, 0.17 * b), (xt - 0.3 * c, -0.17 * b), (xt + 0.3 * c, -0.17 * b)], -0.2 * r, 0.06 * c, WING)
    vt = np.array([[xt + 0.35 * c, 0, 0], [xt - 0.35 * c, 0, 0], [xt - 0.45 * c, 0, -0.16 * b], [xt - 0.05 * c, 0, -0.16 * b]])
    m.add(vt, [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)], WING)
    m.add(np.array([[xt - 0.1 * L, 0, 0]]) + _disc_yz(0.09 * b), _fan(24), DARK)   # pusher prop
    return m.done()


def _disc_yz(r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.vstack([[0, 0, 0], np.column_stack([np.zeros(n), r * np.cos(a), r * np.sin(a)])])


def _fan(n):
    t = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
    return t + [(a, c, b) for a, b, c in t]


BUILDERS = {"Quadrotor": quadrotor, "FixedWing": fixed_wing}


def mesh_for(info):
    """Mesh for a class's run info (`Run.info[cls]`), or None for models without one."""
    build = BUILDERS.get(info["dynamics"])
    return build(**{k: float(np.squeeze(v)) for k, v in info["params"].items() if np.size(v) == 1}) if build else None


def size_of(verts):
    return float(np.ptp(verts, axis=0).max())
