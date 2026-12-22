"""Reference traces for validation: cbf_auction's antipodal two-stage run, N = 8,
with the even surplus split in place of PSP.

Run in an environment with rps (Robotarium Python Simulator) and cvxopt:

    python test/reference/antipodal_reference.py <path/to/cbf_auction/code> test/reference/antipodal_n8_even.npz

Soft park is off (capture_radius = 0): it is antipodal-specific nominal logic, not
part of the two-stage filter. Robotarium initialization is skipped so the run
starts exactly at the ring.
"""
import sys

import numpy as np

code, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)
from rps import robotarium
from cbf_auction import stage1, stage2, runners_antipodal as runners
from cbf_auction.dynamics import Params
from cbf_auction.scenarios import antipodal_ring

N, ITERS = 8, 2000
log = {k: [] for k in ("z", "vnom", "lb", "ub", "H", "D", "beta", "omega_star", "min_psibar",
                       "Delta_max", "deltas", "v", "realloc")}


def even_split(D, Delta_max, *_):
    c_min = np.maximum(0.0, 1.0 - Delta_max / D)
    c = c_min + ((N - 1) - c_min.sum()) / N
    log["realloc"].append(len(log["H"]) - 1)
    return {"c_star": c, "payments": np.zeros(N)}


_compose = stage1.compose


def compose(poses, v_state, p, vnom, box, pairs=None):
    s1 = _compose(poses, v_state, p, vnom, box, pairs)
    log["z"].append(np.vstack([poses, v_state]))
    log["vnom"].append(vnom.copy())
    log["lb"].append(box[0].copy())
    log["ub"].append(box[1].copy())
    for k in ("H", "D", "beta", "omega_star", "min_psibar", "Delta_max"):
        log[k].append(s1[k])
    return s1


_synth = runners.allocation_synthesis


def synth(A, deltas, box, vnom):
    v = _synth(A, deltas, box, vnom)
    log["deltas"].append(np.asarray(deltas, dtype=float).copy())
    log["v"].append(v.copy())
    return v


stage2.allocate = even_split
stage1.compose = compose
runners.allocation_synthesis = synth

p = Params()
p.capture_radius = 0.0
ic, goals = antipodal_ring(N, radius=0.85, goal_offset=0.05)
r = robotarium.Robotarium(number_of_robots=N, show_figure=False, sim_in_real_time=False,
                          initial_conditions=ic, skip_initialization=True)
logs, _ = runners.run_auction(r, goals, ITERS, p, np.zeros(N), (1.0, 0.5, 2.0))

# Python arrays are (T, rows, N); Julia's NPZ reader keeps that shape.
np.savez_compressed(out, **{k: np.array(v, dtype=float) for k, v in log.items()},
         c=np.array([e["c"] for e in logs["extra"]]), goals=goals, ic=ic,
         dt=r.TIME_STEP, step_time=logs["step_time"],
         params=np.array([p.d_safe, p.v_min, p.v_max, p.omega_max, p.k1, p.k2, p.alpha_v,
                          p.S_nom, p.kappa, p.k_vel, p.k_theta, p.k_accel]))
print(f"{len(log['H'])} steps, {len(log['realloc'])} reallocations, "
      f"min separation {logs['min_distance'].min():.4f} m, mean step {1e3 * logs['step_time'].mean():.2f} ms")
