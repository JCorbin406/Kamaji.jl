# HDF5 Data Format

Every campaign execution writes **one compressed HDF5 file** (`campaign.h5`). Dataset shapes below are shown in **Python (`h5py` / row-major) order**; Julia (`HDF5.jl` / column-major) reads the dimensions in reverse order.

---

## File Hierarchy

```text
/meta                          attrs: kamaji_version, git_commit, git_dirty, julia_version, created, campaign
                                      (plus config_git_commit, config_git_dirty when the campaign lives in a separate git repo)
  source_paths [F]             paths of every YAML config file used (campaign, scenario, vehicles)
  source_texts [F]             verbatim text contents of each config file
/summary                       one entry per run, ordered by run_id (1..M)
  run_id, case, seed, status, wall_time, min_separation
  metric:<name> ...            scalar run metrics (src/core/metrics.jl):
                               min_h, min_H, n_D_gt_beta, n_empty, n_solver_fail, n_rows_broken,
                               max_slack, peak_decel, max_deviation, alt_excursion,
                               time_to_goal, goal_dist  (NaN on failed runs)
  <sweep.path> ...             parameter value of each swept axis (e.g. "scenario.generator.n_agents")
/runs/000001                   present for runs retained by the `trace` policy (all | failures | none)
  attrs: case, seed, "sweep:<path>" for each swept axis
  time [T]
  agent_class [N]              class name of each agent, in global agent order (1..N)
  state/<class>    [T, N_c, nx]
  position/<class> [T, N_c, npos]   position(dyn, x) pre-extracted for viewers
  goal/<class>     [N_c, npos]      goal position of each agent in class
  attitude/<class> [T, N_c, 9]      body → world 3×3 rotation, column-major (present only if attitude(dyn, x) !== nothing)
  control/<class>  [T, N_c, nu]     applied control input
  nominal/<class>  [T, N_c, nu]     unfiltered nominal control input
  diag/<name>      [T, m]           global and per-agent safety-filter diagnostics
  diag/agent<i>/<name> [T, m]       detailed per-agent filter arrays
  obstacles/<k>                     attrs: type and numeric fields of each scenario obstacle
  intruders/<k>/state, /position    [T, nx], [T, npos] per uncontrolled vehicle; attrs: dynamics, category, names, param:*
```

---

## `TwoStage` Diagnostics Reference (`/runs/<id>/diag/`)

- **Global scalar series (`[T, 1]`):**
  - `H`: Composed smooth log-sum-exp global barrier value (minimum across components when `edge_rule = "envelope"`).
  - `D`: Required collective safety intervention deficit.
  - `beta`: Total available collective safety authority $\beta = \sum_i \Delta_i^{\max}$.
  - `omega_star`: Optimal feasibility-preserving barrier decay multiplier $\omega^* \ge 1$.
  - `LfH`: Drift Lie derivative $L_F H$.
  - `b`, `Av`: Right-hand side and achieved left-hand side of the enforced safety inequality $\sum_i A_i u_i \ge b$.
  - `min_psibar`: Smallest scaled HOCBF barrier term (upper-bounded by $H$ up to log-sum-exp smoothing).
  - `realloc`: `1.0` on steps where any component recomputed its credit allocation, else `0.0`.
  - `n_edges`, `n_components`, `max_component`: Interaction-graph edge count, active connected-component count, and largest component size.
- **Per-barrier-term series (`[T, n_terms]`):**
  - `h` (raw clearance), `psi` (top HOCBF level $\psi_{r-1}$), `psibar` (saturation-scaled value), ordered as: active agent pairs $(i < j)$ first, then agent obstacles, then agent–intruder pairs.
- **Per-agent series (`[T, N]`):**
  - `c` (assigned avoidance credit), `c_min` (feasibility floor), `delta` (burden target $(1 - c_i)D$), `Delta` (delivered safety effort $A_i(u_i - u_{\text{nom},i})$), `Delta_max` (capacity $\Delta_i^{\max}$), `V_empty` (`1.0` if $\mathcal{V}_i$ required soft-row relaxation), `solver_fail` (`1.0` on LP/QP numerical failure).
- **Per-agent detail groups (`diag/agent<i>/...`):**
  - `A` (sensitivity vector $A_i$), `u_nom` (nominal control after projection onto $\mathcal{V}_i$), `residual` (unrelaxed polytope/box row margins $C u_i - d$; negative indicates a relaxed soft row), and `slack` (weighted soft-row slacks $w_\ell s_\ell$ for `Polytope` models).

---

## Storage & Reproducibility Notes

- **Goal arrivals (`stop_at_goal`):** An agent's arrival step is always logged even when `log_every > 1`. From the following step onward, its entries in `state`, `position`, `attitude`, `control`, `nominal`, and per-agent diagnostics are recorded as `NaN` (`simviz` holds the final pose in `Run` and marks `Run.gone` so viewers hide departed vehicles cleanly).
- **Obstacle clearance under any filter:** Whenever a scenario defines `obstacles`, `diag/h_obstacle` (`[T, N × n_obstacles]`, agent-major) is logged automatically—even under `NoFilter`.
- **Model attributes:** `state/<class>` stores HDF5 attributes `names`, `dynamics`, `category`, and `param:<field>` for every numeric field of the dynamics struct; `control/<class>` stores `names`.
- **Compression:** All trace datasets are stored as `Float32`, chunked, and `deflate`-compressed (level 4).
- **Exact reproduction:** Every `campaign.h5` embeds `meta/source_texts` and `git_commit` (`git_dirty = 0` indicates a clean commit), allowing any historical campaign to be reconstructed verbatim from the HDF5 file alone.
