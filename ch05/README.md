# Lecture 5: Manipulation and Model Predictive Control
[한국어](README.ko.md)

Example code for Lecture 5. Each script matches one or more slides. All scripts use the
Franka Panda from MuJoCo Menagerie (downloaded by `robot_descriptions`) with a 5 cm, 100 g box.

| Script | Slides | What it shows |
|---|---|---|
| `pick_place_scene.xml` | 18, 37 | Scene: Menagerie Panda (`<include>`d at load time) + box + goal marker, elliptic cone, impratio 10 |
| `mocap_scene.xml` | 16, 17 | The same scene with a mocap target and a weld to the hand |
| `panda_scene.py` | – | Shared helpers: load a scene (adds a `tcp` site, sets pad condim/friction), `solve_ik`, `solve_ik_pose`, `interpolate`, finger contact forces, video |
| `01_jacobian.py` | 7, 8 | FK vs IK (two IK answers for one target, saved as `outputs/ik_two_answers.png`), `mj_jacSite`/`mj_jacBody`/`mj_jac`, check dx ≈ J dq, a stale Jacobian without `mj_forward`. **Window:** the 7 Jacobian columns as arrows at the tcp; one joint swings at a time, white arrow = J dq, orange trace = true path; panels with J and dx vs J dq, plots of \|dx\|, \|J dq\| and their difference; keys 1–7 joint, A amplitude, I the two IK answers as ghosts |
| `02_ik_dls.py` | 10, 12 | The slide-12 `solve_ik`, why its clip line breaks with a free-joint object, effect of λ, plan on `d_plan` and track with the servos. **Window:** the IK animated one iteration at a time (red line = error, white arrow = predicted step J dq), log10 error per iteration for each λ tried (keys 1–5), then the servos track the planned pose (green ghost) and the sag shows in the tracking plot; T other target |
| `03_singularity.py` | 11, 13 | Demo: target beyond reach with λ = 0, 0.05, 0.2, adaptive λ, step cap; null-space posture term; `outputs/singularity.mp4` (λ = 0 next to λ = 0.2, one iteration per frame). **Windows:** viewer animating the iterations per variant (keys 1–5) with the manipulability ellipsoid of J at the tcp (it flattens at the singularity; yellow arrow = the direction the hand cannot move), plots of the smallest singular value and the step size; T target beyond / inside reach, N posture term. Then the saved matplotlib plot Also prints the DLS gain σ/(σ²+λ²) along each singular direction of J (home vs nearly straight) and saves `outputs/dls_gain.png` (slide 11). |
| `04_ik_orientation.py` | 15 | Quaternion orientation error (never subtract angles), 6-D IK, row weights; `outputs/ik_orientation.png`. **Window:** position-only IK (orange ghost) and 6-D IK (solid arm) iterate side by side; coordinate frames at the target and both tcps, approach axes as lines; plots of angle and position error per iteration; W changes the row weight |
| `05_mocap_teleop.py` | 16, 37 (run 3) | Mocap + weld: the `relpose` pitfall, tracking lag, pick-and-place by moving the target. **Window:** drag the target yourself or press P for the scripted pick-and-place; red line = hand-target lag, yellow dot = where the target puts the tcp; panels with gap, box height, finger forces; rolling plots of gap and box height |
| `06_pick_and_place.py` | 18, 21, 22, 37 (run 1) | Demo: the state machine of slide 22, contact forces during close and lift, success check, MP4. **Windows:** viewer in real time (`--speed`) with the waypoints as spheres, a state list with the current state marked, live height and finger-force plots and the check result at the end; then the matplotlib plot of the run |
| `07_grasp_settings.py` | 18, 37 (run 2) | The same task with condim 3 / pyramidal cone / impratio 1, centred and off-centre grasps; what sets the grip force. **Windows:** replay of the recorded runs, baseline (left) next to the settings picked with keys 1–6 (right), G centred / off-centre grasp, panels with each run's table row, plots of box rotation and height; then the saved plot |
| `08_mpc_budget.py` | 26 | The 160,000 steps/s budget, measured on the Panda with 1–16 threads (`mujoco.rollout`). **Window:** matplotlib plot of steps/s and time per plan vs threads against the slide budget (saved as `outputs/mpc_budget.png`) |
| `09_predictive_sampling.py` | 25, 28, 30, 33, 38 | Predictive sampling in Python on the Panda; the slide-38 experiments (weights, horizon, samples, push); `outputs/predictive_sampling_push.mp4` shows the push with the imagined tcp paths. **Windows:** the planner live in the viewer: all imagined tcp paths of each plan as faint lines, the best in yellow; panels with settings, cost and plan time, plots of distance and plan time; keys 1–5 switch to an experiment's planner, P pushes the hand, T moves the target; then the saved plot Also prints the first planning cycles (nominal vs cheapest cost) and saves `outputs/one_cycle.png` (slide 30). |
| `two_link_arm.xml` | 9 | Scene: a planar two-link arm (links 0.30 m and 0.25 m, hinges about z), kinematics only |
| `10_ik_one_step.py` | 9 | One IK step with every number: e, the 2 × 2 J from `mj_jacSite`, Δq = J⁻¹e, where the tip really lands; the iterations; `outputs/ik_one_step.png`. **Window:** the arm from above, one IK iteration per Right arrow (Space: one per second), ghosts of earlier poses, white = J Δq predicted, orange = real tip path; T new target |
| `11_null_space.py` | 14 | The 6 × 7 arm Jacobian and its one null-space direction; the elbow sweeps while the hand stays (drift with and without the J⁺e correction); joint 1 alone for comparison; `outputs/null_space.mp4`, `outputs/null_space.png`. **Window:** the sweep live, elbow path in orange; C correction on/off |
| `12_weld_softness.py` | 17 | The rows of stage 5 (weld, contacts, finger coupling); a 5 cm target jump and a circling target for weld `solref` timeconst 0.005 / 0.02 / 0.1 s; `outputs/weld_softness.png`. **Window:** the target circles, red line = lag; keys 1–3 timeconst, Up/Down speed |
| `13_grasp_forces.py` | 19, 20 | Normal and tangential finger forces and friction use during lift, hold and move; the hold/drop grid over gripper gain × friction against the line μ kp 0.025 = m g; `outputs/grasp_forces.png`, `outputs/grasp_map.png`. **Window:** the baseline run replayed with force arrows (green normal, orange tangential) |
| `14_joint_vs_cartesian.py` | 23 | The move state as a joint-space line and as a Cartesian line: path length, distance from the straight segment, tilt, IK cost; `outputs/joint_vs_cartesian.png` (+ `_plot.png`). **Window:** the arm walks either path; keys J / C |
| `15_rollout_state.py` | 27 | What is in `mjSTATE_FULLPHYSICS`; array shapes of one MPC cycle; imagined futures from the full state (same model, h = 10 ms model, qpos only) against the real one; the cost of one `mujoco.rollout` call; `outputs/rollout_state.png`. **Window:** the arm with the three imagined tcp paths |
| `16_plan_knots.py` | 29 | Predictive sampling with zero-order vs linear knots and 2 / 4 / 8 knots (3 seeds); `outputs/plan_knots.png` (one plan of joint 1). **Window:** the plot |
| `17_planners.py` | 32, 39 | `SamplingPlanner` (09's cycle with a replaceable update): keep the best, MPPI-style weighted average, cross-entropy elites, same budget (3 seeds); `outputs/planners.png`. **Window:** the plot |
| `18_model_mismatch.py` | 34 | The real servos 10× softer than the planner's model: open loop vs MPC with the wrong model vs MPC with the right model (3 seeds); `outputs/model_mismatch.png`. **Window:** the plot |
| `19_mpc_push_box.py` | 39 | Demo 3: predictive sampling (gripper closed) pushes the box 180 mm to a goal 56° off the line, only a cost, 3 seeds; `outputs/mpc_push_box.mp4`, `outputs/mpc_push_box.png`. **Window:** the planner live with its imagined tcp paths; G another goal |
| `viz.py` | – | Shared viewer helpers: keys, live `MjvFigure` plots, text panels, arrows/lines/frames/ellipsoids/ghost robots in `user_scn` |

Every numbered script prints its results to the terminal first and then opens its window(s).
`--no-window` skips every window (terminal output, PNGs and MP4s only), e.g. for a server or CI.
In every viewer: **Space** pause / resume, **Right arrow** one step while paused (one IK iteration,
one interpolation point or one control step), **Backspace** restart; a key-help panel lists the
script's other keys. Scripts that animate physics accept `--speed` (e.g. `--speed 0.5` for slow motion).

Slides 31 and 38 use MJPC, a C++ application built from source; it is not part of this folder.
`09_predictive_sampling.py` implements its simplest planner so the same experiments run here.

Outputs (videos, plots) go to `outputs/`.

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch05
uv run python 06_pick_and_place.py --no-window
```

With pip:

```bash
pip install mujoco robot_descriptions mediapy matplotlib numpy imageio-ffmpeg
```

The first run downloads MuJoCo Menagerie (about 300 MB) into `~/.cache/robot_descriptions`.

## Running

```bash
python 01_jacobian.py                  # every script: terminal output, then its window(s)
python 02_ik_dls.py
python 03_singularity.py               # viewer, then the plot
python 04_ik_orientation.py
python 05_mocap_teleop.py              # viewer; --no-window: scripted version + MP4
python 06_pick_and_place.py            # viewer; --no-window saves outputs/pick_and_place.mp4
python 07_grasp_settings.py            # replay viewer, then the plot
python 08_mpc_budget.py                # matplotlib plot
python 09_predictive_sampling.py       # live planner viewer, then the plot
python 09_predictive_sampling.py --no-window   # terminal output and files only
python 10_ik_one_step.py ... python 19_mpc_push_box.py   # the scripts added for slides 9-39
```

`--headless` (05, 06) and `--show` (03, 07, 09) from earlier versions still work: `--headless`
means `--no-window`, and showing the plot is now the default.

macOS: use `mjpython` for the scripts that open a viewer (01–07, 09–15, 19).
Linux server without a display: `MUJOCO_GL=egl python 06_pick_and_place.py --no-window`.

In the viewer of 05: double-click the orange sphere, then Ctrl + right-drag to move it; Enter closes/opens the gripper;
P runs the scripted pick-and-place.

## What to look for

Numbers from one run on a 24-thread Windows PC (timings were taken while other jobs were running, so they are noisy).

- **Jacobian (01):** a 1.6e-4 rad joint step moves the hand by J dq to within 0.004 %. J has nv = 15 columns
  (7 arm, 2 fingers, 6 for the box), not nq = 16. Changing qpos without `mj_forward` leaves a Jacobian that is
  off by up to 0.29.
- **IK (02):** the slide-12 code converges in 4 iterations (0.5 ms) on the bare Panda, but raises
  `ValueError: operands could not be broadcast together with shapes (16,) (10,) (10,)` once a box with a
  free joint is in the scene. Tracked by the servos, the hand ends 6 mm low: gravity sag of a pure PD servo.
- **Singularity (03):** for a target 25 cm beyond reach, λ = 0 jumps up to 5.2 rad per iteration and never
  settles; λ = 0.05 still jumps (up to 2.5 rad: the step bound is |e| / 2λ); λ = 0.2 and the adaptive rule
  stretch the arm and stop at the closest point (0.254 m away). The price: for a target just inside reach,
  λ = 0.2 needs 86 iterations instead of 5 (λ = 0), and after 10 iterations still misses by 10 mm.
- **Orientation (04):** across ±180°, angle subtraction says 358°, the quaternion error 2°. Position-only IK
  reaches a low target with the gripper tilted 45°; the 6-D IK reaches it pointing straight down.
- **Mocap (05):** the weld exactly as on slide 16 (no `relpose`) leaves the hand 655 mm from the target; with
  `relpose="0 0 0 1 0 0 0"` it is 0.2 mm away. The hand lags 7 mm behind a target moving at 0.16 m/s and
  26 mm at 0.63 m/s. Scripted teleoperation lifts the box 99.8 mm and places it 4.5 mm from the goal centre.
- **Pick-and-place (06):** the box rises 96 mm with the hand (25 → 121 mm), stays at ≥ 121 mm while carried,
  slips 0.6 mm in the gripper and lands 4.4 mm from the goal centre. Each finger presses with 1.25 N (box weight
  0.98 N). 25.5 s of simulation take about 1.5 s including rendering.
- **Grasp settings (07):** with a centred grasp all settings hold the box; the pyramidal cone with impratio 1
  lets it creep 5–7 mm in 6 s. With a grasp 15 mm off-centre, gravity twists the box: the baseline turns it
  about 8° (4° in the lift, 4° more while carried) but still places it; condim 3 lets it swing 90–105° in the fingers; pyramidal + impratio 1 drops it.
  Grip force: with the Menagerie gripper (kp 100 N/m, limit 100 N) the squeeze is 1.25 N per finger, set by the
  gain; with kp 2000 N/m the limit sets it (20 N limit → 10 N, 6 N limit → 3 N per finger).
- **MPC budget (08):** one thread does 107,000–155,000 Panda steps/s (h = 5 ms, two runs): close to the
  slide's 160,000. With 16 threads, about 1.1 million steps/s, so one 32 × 100 plan takes about 3 ms.
- **Predictive sampling (09):** the baseline reaches within 2 cm in 0.65 s and settles about 11 mm from the
  target, planning in about 3 ms per cycle. Effort weight 0.01 → 10: smoother but stops 63 mm short.
  Task weight 1 → 0.01: does not move. Horizon 0.1 s: wanders, 233 mm off. 2 samples: jerkier, 66 mm off.
  A 150 N push knocks the hand 154 mm away; it is back within 2 cm after 0.38 s.

Numbers for 10–19 from one run on a 2-core Linux machine with MuJoCo 4.1.0 (timings depend on the machine).

- **One IK step (10):** e = (+0.113, −0.160) m, 196 mm; J = [−0.310 −0.250; +0.287 −0.007] m/rad; Δq = (−31.5°, +13.1°)
  lands the tip 48 mm from the target. Then 3.2 mm, 0.018 mm, 0.000001 mm: quadratic convergence.
- **Null space (11):** at a pose with joint 2 = 0.5 rad, J is 6 × 7 with rank 6; the null direction moves the elbow 10.3 cm
  (joint 3 by 43°). Hand drift 0.010 mm with the J⁺e term, 1.9 mm and 0.23° without. Joint 1 alone by the same 37°: 416 mm.
- **Weld (12):** stage 5 solves 19 rows: 6 weld, 12 floor contacts, 1 finger coupling. After a 5 cm jump the hand is within
  1 mm after 38 ms (timeconst 0.005 s) or 250 ms (0.02 s); with 0.1 s never, 6.7 mm off even at rest. Lag at 0.16 m/s:
  1.6 / 7.2 / 39 mm.
- **Grasp forces (13):** while held, normal 1.25 N per finger; tangential 0.79 + 0.19 = 0.98 N = m g (the split is not
  unique); friction use 63 % (left), 71 % at the lift. The hold/drop grid matches μ × kp × 0.025 m ≥ 0.98 N in all 42 runs.
- **Joint vs Cartesian (14):** joint-space line 390 mm, up to 37.4 mm off the straight path; Cartesian 381 mm, 0.03 mm off,
  301 IK solves (40 ms) instead of 2 (3 ms).
- **Rollout (15):** the state is 32 numbers (time 1, qpos 16, qvel 15). Same model: error 0. Planner model h = 10 ms: up to
  16.9 mm off during a 2.2 m/s reach. qpos only: 52 mm off after 52 ms. 33 × 50 steps: 12.6 ms with 2 threads.
- **Knots (16):** baseline 4 linear knots 0.65 s / 11.3 mm; zero-order 0.61 s, jerkiness 0.105 (vs 0.238); 2 knots 0.33 s,
  7.5 mm; 8 knots reaches in 1.07 s, then wanders to 162 mm.
- **Planners (17):** keep best 0.65 s / 11.3 mm; MPPI-style average (T = 0.1 std) 0.51 s / 6.0 mm, jerkiness 0.093;
  T = 1 std 0.79 s; cross-entropy (4 elites) 0.58 s / 14.0 mm.
- **Model mismatch (18):** real servos 10× softer: the hand sags 59 mm (model 6.7 mm). Open loop never within 2 cm, 46.6 mm;
  MPC with the wrong model 2 of 3 runs within 2 cm after 3.1 s, 26.5 mm; with the right model 0.9 s, 2.7 mm.
- **Push (19):** goal 180 mm away, 56° off the line; within 10 mm after 0.54 / 1.36 / 0.74 s (seeds 0–2), final 5.1 / 1.5 /
  0.3 mm; about 40–60 ms per planning cycle on 2 cores (not real time there).
