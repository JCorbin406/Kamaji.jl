"""Single-run viewer: agents in 3-D (vehicle models where the run has attitudes) and every
state, input and safety-filter diagnostic as time series, all on one timeline. 3-D runs
are NED; planar runs are drawn at z = 0."""
import colorsys
import shutil
import sysconfig
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import yaml

from . import models
from .load import _str, h5_path, load_run

# Diagnostics drawn one series per agent; every other diag is a scalar series.
PER_AGENT = ("c", "c_min", "Delta", "Delta_max")
ANGLES = {"θ", "ψ", "γ", "α", "φ", "ω", "α̇", "φ̇"}   # plotted in degrees


def _colors(n):
    return [[int(255 * c) for c in colorsys.hsv_to_rgb(k / max(n, 1), 0.75, 0.95)] for k in range(n)]


def _safety_radius(path, run):
    """Half of `d_safe` (spheres touch when h = 0), from the run's sweep value or the campaign file."""
    if "sweep:filter.barrier.d_safe" in run.attrs:
        return float(run.attrs["sweep:filter.barrier.d_safe"]) / 2
    with h5py.File(h5_path(path), "r") as f:
        paths = [_str(p) for p in f["meta/source_paths"][()]]
        texts = [_str(t) for t in f["meta/source_texts"][()]]
        campaign = _str(f["meta"].attrs["campaign"])
    cfg = yaml.safe_load(texts[paths.index(campaign)])
    d = ((cfg.get("filter") or {}).get("barrier") or {}).get("d_safe")
    return d / 2 if d else None


def _quat_xyzw(R):
    """Rotation matrices (..., 3, 3) to quaternions (..., 4) in rerun's x, y, z, w order."""
    w = np.sqrt(np.maximum(0, 1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2])) / 2
    x = np.copysign(np.sqrt(np.maximum(0, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2])) / 2, R[..., 2, 1] - R[..., 1, 2])
    y = np.copysign(np.sqrt(np.maximum(0, 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2])) / 2, R[..., 0, 2] - R[..., 2, 0])
    z = np.copysign(np.sqrt(np.maximum(0, 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2])) / 2, R[..., 1, 0] - R[..., 0, 1])
    return np.stack([x, y, z, w], axis=-1)


def euler(R):
    """Roll, pitch, yaw [deg] (aerospace z-y-x) of body → NED rotations (..., 3, 3)."""
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    pitch = -np.arcsin(np.clip(R[..., 2, 0], -1, 1))
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.degrees(np.stack([roll, pitch, yaw], axis=-1))


def limits(info, X):
    """Limit lines {plot group: {name: (T,) values}} for one agent of a model with known limits."""
    p, names = info["params"], info["names"]
    if info["dynamics"] == "Quadrotor":
        return {"f": {"4 f_max": np.full(len(X), 4 * float(p["f_max"]))}}
    if info["dynamics"] == "FixedWing":
        a, ph = np.degrees(float(p["alpha_stall"])), np.degrees(float(p["phi_max"]))
        return {"T": {"P/V": float(p["P"]) / X[:, names.index("V")]},
                "α": {"+α_stall": np.full(len(X), a), "-α_stall": np.full(len(X), -a)},
                "φ": {"+φ_max": np.full(len(X), ph), "-φ_max": np.full(len(X), -ph)}}
    return {}


def _group(name):
    """Names that differ only after an underscore share a plot (p_n, p_e, p_d)."""
    return name.split("_")[0]


def view(path, run_id, save=None):
    run = load_run(path, run_id)
    t = run.time
    rr.init("simviz")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        rr.save(save)
    else:   # the viewer ships in the environment's scripts folder, which may not be on PATH
        rr.spawn(executable_path=shutil.which("rerun") or str(next(Path(sysconfig.get_path("scripts")).glob("rerun*"))))
    time = [rr.TimeColumn("time", duration=t)]
    plots = defaultdict(list)   # view name -> entity paths

    def series(group, entity, data, name, color=None):
        rr.log(entity, rr.SeriesLines(names=[name], colors=[color] if color else None), static=True)
        rr.send_columns(entity, indexes=time, columns=rr.Scalars.columns(scalars=data))
        plots[group].append(entity)

    # Agents in global order, so per-agent series line up with them.
    N = len(run.agent_class)
    labels = [f"{run.agent_class[i]} {i}" for i in range(N)]
    colors = _colors(N)
    dim = max(P.shape[2] for P in run.position.values())
    rr.log("world", rr.ViewCoordinates.FRD if dim == 3 else rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    pos = np.zeros((len(t), N, 3))
    for cls, P in run.position.items():
        pos[:, run.agents_of(cls), : P.shape[2]] = P
    for i in range(N):
        rr.log(f"world/paths/{i}", rr.LineStrips3D([pos[:, i]], colors=[colors[i]], radii=[0.003 if dim == 2 else 0.5]), static=True)
    for cls, G in run.goal.items():
        G3 = np.zeros((G.shape[0], 3))
        G3[:, : G.shape[1]] = G
        rr.log(f"world/goals/{cls}", rr.Points3D(G3, colors=[[255, 255, 255]], radii=[0.01 if dim == 2 else 3.0]), static=True)

    track = None
    for cls in run.position:
        idx = run.agents_of(cls)
        info = run.info[cls]
        mesh = models.mesh_for(info) if cls in run.attitude else None
        if mesh is None:
            r = _safety_radius(path, run)
            rr.send_columns(f"world/agents/{cls}", indexes=time,
                            columns=rr.Points3D.columns(positions=pos[:, idx].reshape(-1, 3),
                                                        colors=np.tile([colors[i] for i in idx], (len(t), 1)),
                                                        radii=np.full(len(t) * len(idx), r or 0.02)).partition([len(idx)] * len(t)))
        else:
            v, f, c = mesh
            for j, i in enumerate(idx):
                e = f"world/vehicles/{i}"
                rr.log(f"{e}/model", rr.Mesh3D(vertex_positions=v[f].reshape(-1, 3), vertex_colors=np.repeat(c, 3, axis=0)), static=True)
                rr.send_columns(e, indexes=time, columns=rr.Transform3D.columns(
                    translation=pos[:, i], quaternion=_quat_xyzw(run.attitude[cls][:, j])))
                track = track or e

        X, U = run.state[cls], run.control[cls]
        name = lambda i, n: f"{labels[i]} {n}" if N > 1 else n
        for k, n in enumerate(info["names"]):
            if n[0] == "R" and n[1:].isdigit():
                continue                                    # rotation entries: shown as Euler angles
            for j, i in enumerate(idx):
                series(_group(n), f"plots/state/{k}/{i}", X[:, j, k] * (np.degrees(1) if n in ANGLES else 1), name(i, n))
        for k, n in enumerate(info["inputs"]):
            for j, i in enumerate(idx):
                series(_group(n), f"plots/input/{k}/{i}", U[:, j, k] * (np.degrees(1) if n in ANGLES else 1), name(i, n))
        if len(idx) == 1:
            for g, (grp, lines) in enumerate(limits(info, X[:, 0]).items()):
                for m, (n, y) in enumerate(lines.items()):
                    series(grp, f"plots/limit/{cls}/{g}_{m}", y, n, [150, 150, 150])
        if dim == 3:
            for j, i in enumerate(idx):
                series("altitude", f"plots/altitude/{i}", -run.position[cls][:, j, 2], name(i, "altitude"))
        if cls in run.attitude:
            E = euler(run.attitude[cls])
            for j, i in enumerate(idx):
                for k, n in enumerate(("roll", "pitch", "yaw")):
                    series("attitude", f"plots/attitude/{k}/{i}", E[:, j, k], name(i, n))

    for n, D in run.diag.items():
        wide = n not in PER_AGENT and D.shape[1] > 1          # vector diags, e.g. agent1/residual, get their own view
        names = labels if n in PER_AGENT else [f"{n}[{k}]" for k in range(D.shape[1])] if wide else [n]
        rr.log(f"plots/diag/{n}", rr.SeriesLines(names=names), static=True)
        rr.send_columns(f"plots/diag/{n}", indexes=time, columns=rr.Scalars.columns(scalars=D))
        plots[n if n in PER_AGENT or wide else "Stage 1"].append(f"plots/diag/{n}") if n != "realloc" else None

    views = [rrb.TimeSeriesView(origin="/", contents=c, name=n) for n, c in plots.items()]
    eye = rrb.EyeControls3D(tracking_entity=track) if track else None
    rr.send_blueprint(rrb.Horizontal(rrb.Spatial3DView(origin="world", name="world", eye_controls=eye),
                                     rrb.Grid(*views), column_shares=[3, 2]))
