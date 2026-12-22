"""Read Kamaji.jl campaign files. Layout: docs/data-format.md."""
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml


def h5_path(path):
    """A run folder (`runs/<group>/<date>_<name>/`) or its `campaign.h5`."""
    p = Path(path)
    return p / "campaign.h5" if p.is_dir() else p


def list_runs(root="runs"):
    """One row per campaign execution under `root`, newest first, from each folder's manifest."""
    rows = []
    for m in Path(root).rglob("manifest.yaml"):   # runs/<project>/<group>/<run>/ or runs/<group>/<run>/
        d = yaml.safe_load(m.read_text(encoding="utf-8"))
        rows.append({"started": d.get("started"), "group": d.get("group"), "name": d.get("name"),
                     "ok": f'{d.get("runs_ok", "?")}/{d.get("runs", "?")}', "status": d.get("status"),
                     "description": d.get("description"), "note": d.get("note"), "folder": m.parent.relative_to(root).as_posix()})
    return pd.DataFrame(rows).sort_values("started", ascending=False, ignore_index=True) if rows else pd.DataFrame()


def _str(v):
    return v.decode() if isinstance(v, bytes) else v


def load_summary(path) -> pd.DataFrame:
    """One row per run: run_id, case, seed, status, wall_time, metrics, sweep values."""
    with h5py.File(h5_path(path), "r") as f:
        s = f["summary"]
        df = pd.DataFrame({k: s[k][()] for k in s})
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_str)
    return df.set_index("run_id")


@dataclass
class Run:
    run_id: int
    attrs: dict
    time: np.ndarray                   # (T,)
    agent_class: list                  # class of each agent, in agent order
    state: dict                        # class -> (T, N_c, nx)
    position: dict                     # class -> (T, N_c, npos)
    goal: dict                         # class -> (N_c, npos)
    attitude: dict                     # class -> (T, N_c, 3, 3) body -> world, models with attitude only
    info: dict                         # class -> {"dynamics", "names", "inputs", "params"}
    control: dict                      # class -> (T, N_c, nu)
    nominal: dict                      # class -> (T, N_c, nu)
    diag: dict                         # name -> (T, m); per-agent groups flattened to "agent1/residual"
    obstacles: list                    # [{"type": ..., parameters...}] single-agent barriers
    intruders: list = field(default_factory=list)   # [{"dynamics", "category", "names", "params", "state" (T, nx), "position" (T, npos)}]
    gone: dict = field(default_factory=dict)        # class -> (T, N_c) bool, True once the agent has left at its goal

    def agents_of(self, cls):
        """Global agent indices of class `cls`, in the order of its arrays."""
        return [i for i, c in enumerate(self.agent_class) if c == cls]

    def positions(self):
        """(T, N, npos) for every agent, in agent order."""
        first = next(iter(self.position.values()))
        P = np.zeros((len(self.time), len(self.agent_class), first.shape[-1]))
        for c, A in self.position.items():
            P[:, self.agents_of(c)] = A
        return P

    def removed(self):
        """(T, N) True where an agent has left the simulation at its goal, in agent order."""
        G = np.zeros((len(self.time), len(self.agent_class)), bool)
        for c, A in self.gone.items():
            G[:, self.agents_of(c)] = A
        return G

    def goals(self):
        """(N, npos) in agent order."""
        return np.array([self.goal[c][self.agents_of(c).index(i)] for i, c in enumerate(self.agent_class)])


FT = 0.3048
# One color scheme for every viewer: vehicles by category (NASA passenger blue, delivery green,
# intruder red), and the scene elements chosen not to clash with them.
CATEGORY_COLORS = {"passenger": "#1f77b4", "delivery": "#2ca02c", "intruder": "#d62728"}
RUN_CATEGORY_COLORS = [
    CATEGORY_COLORS,
    {"passenger": "#9467bd", "delivery": "#d95f02", "intruder": "#d62728"},
    {"passenger": "#17becf", "delivery": "#bcbd22", "intruder": "#d62728"},
    {"passenger": "#e377c2", "delivery": "#8c564b", "intruder": "#d62728"},
]
INTRUDER, NFZ, WALL, GOAL, VIOLATION = "#d62728", "#f28e2b", "#5f6b7a", "#22252b", "#c51b7d"
CLASS_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#bcbd22"]   # models without a category


# Display names and drawing enlargement per vehicle class, the same in every video.
LABELS = {"nasa_quad": "NASA passenger quad", "delivery_quad": "Delivery quad",
          "lift_cruise": "NASA Lift+Cruise", "qbit": "Delivery"}
ENLARGE = {"nasa_quad": 8, "delivery_quad": 80, "lift_cruise": 8, "qbit": 80}


def find_font(bold: bool = False) -> str:
    """Return a sans-serif TTF path: Segoe UI on Windows when available, else Matplotlib's bundled sans-serif."""
    for candidate in (
        ("C:/Windows/Fonts/seguisb.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold else
        ("C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    ):
        if Path(candidate).is_file():
            return candidate
    import matplotlib.font_manager as fm
    return fm.findfont(fm.FontProperties(family="sans-serif", weight="bold" if bold else "normal"))


def label(cls):
    """Display name of a class (also of a merged run's "<class> (run <id>)")."""
    base, _, run = cls.partition(" (run ")
    return LABELS.get(base, base.replace("_", " ")) + (f" (run {run}" if run else "")


def class_colors(run):
    run_tags = list(dict.fromkeys(c.partition(" (run ")[2] for c in run.agent_class))
    out = {}
    for k, c in enumerate(sorted(set(run.agent_class))):
        _, _, rtag = c.partition(" (run ")
        r_idx = run_tags.index(rtag) if rtag in run_tags else 0
        palette = RUN_CATEGORY_COLORS[r_idx % len(RUN_CATEGORY_COLORS)]
        out[c] = palette.get(run.info[c]["category"], CLASS_COLORS[k % len(CLASS_COLORS)])
    return out


def intruder_positions(run):
    """(T, K, 3) NED positions of the intruders, in their order."""
    return np.stack([i["position"] for i in run.intruders], axis=1) if run.intruders else np.zeros((len(run.time), 0, 3))


def bubbles(cat, N):
    """Half-size separation ellipsoids to draw, as (vehicle, nmac): one per vehicle for each
    volume its pairs use, so two bubbles of the same volume touch exactly when
    that pair's h = 0. The first N categories are agents; intruders follow."""
    pairs = [(i, j) for i in range(N) for j in range(i + 1, len(cat))]   # no intruder–intruder pairs
    return sorted({(a, "passenger" in (cat[i], cat[j])) for i, j in pairs for a in (i, j)})


def pair_barriers(run, P=None, PI=None, gone=None):
    """Pairs (i, j), their Separation barrier h over time (T, n_pairs), and whether each pair
    uses the NMAC ellipsoid (from the categories). Agent pairs first, then each
    agent with each intruder; intruder k is index N + k. `P`, `PI` (intruder positions) and
    `gone` (`run.removed()`) are given together when a viewer trims the time range. A pair is
    +inf once either agent has left at its goal."""
    P = run.positions() if P is None else P
    PI = intruder_positions(run) if PI is None else PI
    gone = run.removed() if gone is None else gone
    N = P.shape[1]
    cat = [run.info[c]["category"] for c in run.agent_class] + [i["category"] for i in run.intruders]
    P = np.concatenate([P, PI], axis=1)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, len(cat))]   # no intruder–intruder pairs
    nmac = np.array(["passenger" in (cat[i], cat[j]) for i, j in pairs])
    hs = np.empty((len(P), len(pairs)))
    for k, (i, j) in enumerate(pairs):
        R, H = (500 * FT, 100 * FT) if nmac[k] else (50 * FT, 15 * FT)
        d = P[:, i] - P[:, j]
        hs[:, k] = (d[:, 0] ** 2 + d[:, 1] ** 2) / (1.5 * R ** 2) + d[:, 2] ** 2 / (3 * H ** 2) - 1
        hs[gone[:, i] | (gone[:, j] if j < N else False), k] = np.inf
    return pairs, hs, nmac


def _hold_last(A):
    """Fill NaN rows (an agent after it left) with its last logged value, along time (axis 0)."""
    A = A.copy()
    for k in range(1, len(A)):
        m = np.isnan(A[k])
        A[k][m] = A[k - 1][m]
    return A


def load_run(path, run_id: int) -> Run:
    with h5py.File(h5_path(path), "r") as f:
        name = f"runs/{run_id:06d}"
        if name not in f:
            raise KeyError(f"run {run_id} has no trace (trace policy or failed run)")
        g = f[name]
        group = lambda key: {k: g[key][k][()] for k in g[key]} if key in g else {}

        def flat(grp, prefix=""):
            out = {}
            for k, v in grp.items():
                out.update(flat(v, f"{prefix}{k}/") if isinstance(v, h5py.Group) else {prefix + k: v[()]})
            return out
        # An agent that has left at its goal is logged as NaN; viewers get its last state held
        # there and `gone` to hide it.
        held = lambda key: {k: _hold_last(v) for k, v in group(key).items()}
        return Run(
            run_id=run_id,
            attrs={k: _str(v) for k, v in g.attrs.items()},
            time=g["time"][()],
            agent_class=[_str(c) for c in g["agent_class"][()]],
            state=held("state"),
            position=held("position"),
            goal=group("goal"),
            attitude={k: v.reshape(*v.shape[:2], 3, 3, order="F") for k, v in held("attitude").items()},
            gone={k: np.isnan(v[..., 0]) for k, v in group("position").items()},
            info={c: {"dynamics": _str(g["state"][c].attrs.get("dynamics", "")),
                      "category": _str(g["state"][c].attrs.get("category", "")),
                      "names": [_str(n) for n in g["state"][c].attrs.get("names", [])],
                      "inputs": [_str(n) for n in g["control"][c].attrs.get("names", [])],
                      "params": {k[6:]: v for k, v in g["state"][c].attrs.items() if k.startswith("param:")}}
                  for c in g["state"]},
            control=held("control"),
            nominal=held("nominal"),
            diag=flat(g["diag"]) if "diag" in g else {},
            obstacles=[{k: _str(v) for k, v in g["obstacles"][k].attrs.items()} for k in sorted(g["obstacles"], key=int)]
                      if "obstacles" in g else [],
            intruders=[{"dynamics": _str(i.attrs["dynamics"]), "category": _str(i.attrs["category"]),
                        "names": [_str(n) for n in i.attrs["names"]],
                        "params": {k[6:]: v for k, v in i.attrs.items() if k.startswith("param:")},
                        "state": i["state"][()], "position": i["position"][()]}
                       for i in (g["intruders"][k] for k in sorted(g["intruders"], key=int))] if "intruders" in g else [],
        )


def merge_runs(runs):
    """Several runs of one scene (same time base, e.g. one campaign's sweep) as one Run, for
    side-by-side viewing. Classes shared across multiple runs are renamed "<class> (run <id>)"
    so each overlaid run gets distinct legend labels and colors. Diagnostics are dropped; obstacles
    and intruders come from the first run. Runs that end early hold their last state until the longest one ends."""
    longest = max(runs, key=lambda r: len(r.time))
    T = len(longest.time)
    hold = lambda A: np.concatenate([A, np.repeat(A[-1:], T - len(A), axis=0)]) if len(A) < T else A[:T]
    pad_gone = lambda A: np.concatenate([A, np.ones((T - len(A), *A.shape[1:]), dtype=bool)]) if len(A) < T else A[:T]
    shared = {c for c in {a for r in runs for a in r.agent_class}
              if sum(c in r.agent_class for r in runs) > 1}
    m = Run(run_id=runs[0].run_id, attrs={}, time=longest.time, agent_class=[], state={}, position={}, goal={},
            attitude={}, info={}, control={}, nominal={}, diag={}, obstacles=runs[0].obstacles,
            intruders=[{**i, "state": hold(i["state"]), "position": hold(i["position"])} for i in runs[0].intruders])
    for r in runs:
        for c in dict.fromkeys(r.agent_class):
            k = f"{c} (run {r.run_id})" if (c in shared or c in m.info) else c
            for field in ("state", "position", "attitude", "control", "nominal"):
                if c in getattr(r, field):
                    getattr(m, field)[k] = hold(getattr(r, field)[c])
            if c in r.gone:
                m.gone[k] = pad_gone(r.gone[c])
            m.goal[k], m.info[k] = r.goal[c], r.info[c]
            m.agent_class += [k] * r.agent_class.count(c)
    return m
