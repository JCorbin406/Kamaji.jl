# Examples Walkthrough

Kamaji ships with **four self-contained runnable examples** under `examples/`, spanning 2D ground robotics, 3D rigid-body rotorcraft obstacle avoidance, heterogeneous 3D Urban Air Mobility (UAM) fleets, and a ~20-line custom dynamics extension. In an active Julia session (`using Kamaji; run_campaign(...)`), each simulation completes in **< 1 s to ~15 s** (a cold `julia` CLI invocation adds ~15–20 s of one-time Julia startup and JIT compilation).

| Example | Domain | Agents & Dynamics | Safety Filter & Features | Warm REPL / Cold CLI Runtime |
|---|---|---|---|---|
| [`01_planar_swap`](#example-1-2d-multi-robot-antipodal-swap) | 2D Ground Robotics | 8 × `AugmentedUnicycle` | Relative-degree-2 `TwoStage`, `Distance` barrier, `EvenSurplus` | **< 1 s** / ~15–20 s |
| [`02_quadrotor_nfz`](#example-2-3d-quadrotor-navigation-with-no-fly-zones) | 3D Rotorcraft | 1 × `Quadrotor` (20-state $\mathrm{SO}(3)$) | Relative-degree-4 `TwoStage`, 3 × `NoFlyZone`, `Polytope` actuator/envelope limits | **~4–5 s** / ~20–25 s |
| [`03_heterogeneous_uam`](#example-3-heterogeneous-3d-uam-fleet) | 3D Aerospace / UAM | 2 × `Quadrotor` + 2 × `FixedWing` | Relative-degree-4 `TwoStage`, ellipsoidal `Separation`, `envelope` interaction graph, 2-case mechanism sweep | **~12–18 s** / ~30–40 s |
| [`04_custom_extension`](#example-4-custom-underwater-rov-plugin-in-20-lines) | 2D Marine Robotics | 6 × custom `UnderwaterROV` | Custom quadratic-drag dynamics + custom `ROVGoTo` registered externally via `register!` | **< 1 s** / ~10–15 s |

---

## Example 1: 2D Multi-Robot Antipodal Swap

**Directory:** `examples/01_planar_swap/`

Eight differential-drive ground robots (`AugmentedUnicycle`, matching Georgia Tech Robotarium GRITSbot limits: $v \in [0.01, 0.10]\,\text{m/s}$, $|\omega| \le 1.82\,\text{rad/s}$) start on a $0.85\,\text{m}$ circle and travel through the center to antipodal goals while maintaining $d_{\text{safe}} = 0.16\,\text{m}$ pairwise clearance.

![2D Planar Swap](../assets/planar_swap.gif)

### Run & Visualize

```bash
julia --project -t auto bin/sim.jl run examples/01_planar_swap/campaign.yaml
simviz animate runs/examples/<timestamp>_planar_swap 1 planar_swap.gif
```

### Key Takeaways

- **Zero aerospace boilerplate:** State is simply $[p_x, p_y, \theta, v]$ with angular velocity and longitudinal acceleration inputs $[\omega, a]$.
- **Closed-form box synthesis:** Because `admissible(::AugmentedUnicycle, x)` returns a box `(lb, ub)`, Stage 2 solves each robot's local QP in closed form in microseconds.
- **Physical safety discs:** In `planar_swap.gif`, each robot's disc has radius $d_{\text{safe}} / 2 = 0.08\,\text{m}$, so two discs touch precisely at the safety boundary $h = 0$.

---

## Example 2: 3D Quadrotor Navigation with No-Fly Zones

**Directory:** `examples/02_quadrotor_nfz/`

A 6-passenger rigid-body `Quadrotor` (20 states: NED position & velocity, full rotation matrix $R \in \mathrm{SO}(3)$, body angular rates $\Omega$, total thrust $f$, and thrust rate $\dot{f}$) flies a $1.8\,\text{km}$ cruise course at $152.4\,\text{m}$ ($500\,\text{ft}$) AGL past three cylindrical `NoFlyZone` obstacles ($r = 45.72\,\text{m}$).

![3D Quadrotor No-Fly-Zone Avoidance](../assets/quadrotor_nfz.gif)

### Run & Visualize

```bash
julia --project -t auto bin/sim.jl run examples/02_quadrotor_nfz/campaign.yaml
simviz present runs/examples/<timestamp>_quadrotor_nfz 1 --speed 6 --z-scale 2 --title "3D Quadrotor No-Fly-Zone Avoidance" --out quadrotor_nfz.gif
```

### Key Takeaways

- **Relative-degree-4 HOCBFs:** Position depends on attitude $R$ and thrust $f$; with $\ddot{f}$ and body moments $M$ as inputs, all three translational axes have relative degree 4. Kamaji propagates order-4 Taylor jets (`Jet4`) automatically through `f(d, x)`.
- **Polytope admissible input sets:** At every step, `admissible(d, x)` builds a 14-row `Polytope` enforcing 8 individual rotor thrust bounds through the "×" mixer, 2 total-thrust CBF rows (with 10% moment reserve), and 4 state-envelope CBF chains (30° max tilt, $\pm 0.25g$ vertical comfort acceleration, and max airspeed).
- **Manifold preservation:** `project_state(::Quadrotor, x)` applies a symmetric Newton-Schulz polar projection after each RK4 step so $R^\top R = I$ holds to machine precision.

---

## Example 3: Heterogeneous 3D UAM Fleet

**Directory:** `examples/03_heterogeneous_uam/`

Four distinct aircraft classes—a $2{,}593\,\text{kg}$ passenger `Quadrotor` ($50.4\,\text{m/s}$), a $20\,\text{kg}$ delivery `Quadrotor` ($20.6\,\text{m/s}$), a $3{,}724\,\text{kg}$ `FixedWing` Lift+Cruise aircraft ($57.6\,\text{m/s}$), and a $20\,\text{kg}$ `FixedWing` tailsitter ($28.3\,\text{m/s}$)—cross a $1.5\,\text{km}$ ring simultaneously.

The campaign sweeps **two resource-allocation mechanisms** in parallel (`CapacitySplit` in Run 1 vs. `EvenSurplus` in Run 2):

```yaml
sweep:
  filter.mechanism.type: [CapacitySplit, EvenSurplus]
```

![Heterogeneous 3D UAM Fleet](../assets/heterogeneous_uam.gif)

### Run & Visualize

```bash
julia --project -t auto bin/sim.jl run examples/03_heterogeneous_uam/campaign.yaml
simviz present runs/examples/<timestamp>_heterogeneous_uam 1 --volumes --speed 18 --z-scale 3 --title "Heterogeneous 3D UAM Fleet" --out heterogeneous_uam.gif
```

### Key Takeaways

- **Category-aware ellipsoidal barriers:** `Separation` automatically enforces larger NMAC ellipsoids whenever a `passenger` aircraft is involved in a pair and tighter sNMAC ellipsoids between `delivery`-only pairs. Passing `--volumes` to `simviz present` draws half-size ellipsoids around each vehicle so touching shells indicate $h = 0$.
- **Pair-type HOCBF gains & matched scaling:** `TwoStage` supports distinct decay rates (`kappa_qq`, `kappa_ww`, `kappa_wq`) and matched saturation scales $S_k = \kappa_k^{r-1} h_{\text{sat}}$ across heterogeneous vehicle pairs.
- **Control-envelope interaction graph:** With `edge_rule: envelope`, aircraft only couple into a joint allocation component when their worst-case pairwise control margin becomes negative, and decouple cleanly after `edge_dwell` seconds of positive margin.

---

## Example 4: Custom Underwater ROV Plugin in ~20 Lines

**Directory:** `examples/04_custom_extension/`

Shows how an external researcher can define a new nonlinear dynamics model (`UnderwaterROV` with quadratic hydrodynamic drag $-\frac{c_d}{m}\|v\|v$) and nominal controller (`ROVGoTo`) in a standalone script—**without modifying `Kamaji.jl`**—and immediately run a 6-agent YAML campaign.

### Run & Visualize

```bash
julia --project -t auto examples/04_custom_extension/run.jl
simviz animate runs/examples/<timestamp>_custom_rov_swap 1 custom_rov.gif
```

See **[Extend Kamaji in 20 Lines](extending-kamaji.md)** for the full line-by-line breakdown and templates for all 6 plugin interfaces.
