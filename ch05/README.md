# Lecture 5: Manipulation and Model Predictive Control

Example code for Lecture 5. Each script matches one or more slides. All scripts use the
Franka Panda from MuJoCo Menagerie (downloaded by `robot_descriptions`) with a 5 cm, 100 g box.

| Script | Slides | What it shows |
|---|---|---|
| `pick_place_scene.xml` | 10, 19 | Scene: Menagerie Panda (`<include>`d at load time) + box + goal marker, elliptic cone, impratio 10 |
| `mocap_scene.xml` | 9 | The same scene with a mocap target and a weld to the hand |
| `panda_scene.py` | – | Shared helpers: load a scene (adds a `tcp` site, sets pad condim/friction), `solve_ik`, `solve_ik_pose`, `interpolate`, finger contact forces, video |
| `01_jacobian.py` | 3, 4 | FK vs IK (two IK answers for one target), `mj_jacSite`/`mj_jacBody`/`mj_jac`, check dx ≈ J dq, a stale Jacobian without `mj_forward`. **Window:** the 7 Jacobian columns as arrows at the tcp; one joint swings at a time, white arrow = J dq, orange trace = true path; panels with J and dx vs J dq, plots of \|dx\|, \|J dq\| and their difference; keys 1–7 joint, A amplitude, I the two IK answers as ghosts |
| `02_ik_dls.py` | 5, 6 | The slide-6 `solve_ik`, why its clip line breaks with a free-joint object, effect of λ, plan on `d_plan` and track with the servos. **Window:** the IK animated one iteration at a time (red line = error, white arrow = predicted step J dq), log10 error per iteration for each λ tried (keys 1–5), then the servos track the planned pose (green ghost) and the sag shows in the tracking plot; T other target |
| `03_singularity.py` | 7 | Demo: target beyond reach with λ = 0, 0.05, 0.2, adaptive λ, step cap; null-space posture term. **Windows:** viewer animating the iterations per variant (keys 1–5) with the manipulability ellipsoid of J at the tcp (it flattens at the singularity; yellow arrow = the direction the hand cannot move), plots of the smallest singular value and the step size; T target beyond / inside reach, N posture term. Then the saved matplotlib plot |
| `04_ik_orientation.py` | 8 | Quaternion orientation error (never subtract angles), 6-D IK, row weights. **Window:** position-only IK (orange ghost) and 6-D IK (solid arm) iterate side by side; coordinate frames at the target and both tcps, approach axes as lines; plots of angle and position error per iteration; W changes the row weight |
| `05_mocap_teleop.py` | 9, 19 (run 3) | Mocap + weld: the `relpose` pitfall, tracking lag, pick-and-place by moving the target. **Window:** drag the target yourself or press P for the scripted pick-and-place; red line = hand-target lag, yellow dot = where the target puts the tcp; panels with gap, box height, finger forces; rolling plots of gap and box height |
| `06_pick_and_place.py` | 10–12, 19 (run 1) | Demo: the state machine of slide 12, contact forces during close and lift, success check, MP4. **Windows:** viewer in real time (`--speed`) with the waypoints as spheres, a state list with the current state marked, live height and finger-force plots and the check result at the end; then the matplotlib plot of the run |
| `07_grasp_settings.py` | 10, 19 (run 2) | The same task with condim 3 / pyramidal cone / impratio 1, centred and off-centre grasps; what sets the grip force. **Windows:** replay of the recorded runs, baseline (left) next to the settings picked with keys 1–6 (right), G centred / off-centre grasp, panels with each run's table row, plots of box rotation and height; then the saved plot |
| `08_mpc_budget.py` | 14 | The 160,000 steps/s budget, measured on the Panda with 1–16 threads (`mujoco.rollout`). **Window:** matplotlib plot of steps/s and time per plan vs threads against the slide budget (saved as `outputs/mpc_budget.png`) |
| `09_predictive_sampling.py` | 13, 15, 17, 20 | Predictive sampling in Python on the Panda; the slide-20 experiments (weights, horizon, samples, push). **Windows:** the planner live in the viewer: all imagined tcp paths of each plan as faint lines, the best in yellow; panels with settings, cost and plan time, plots of distance and plan time; keys 1–5 switch to an experiment's planner, P pushes the hand, T moves the target; then the saved plot |
| `viz.py` | – | Shared viewer helpers: keys, live `MjvFigure` plots, text panels, arrows/lines/frames/ellipsoids/ghost robots in `user_scn` |

Every numbered script prints its results to the terminal first and then opens its window(s).
`--no-window` skips every window (terminal output, PNGs and MP4s only), e.g. for a server or CI.
In every viewer: **Space** pause / resume, **Right arrow** one step while paused (one IK iteration,
one interpolation point or one control step), **Backspace** restart; a key-help panel lists the
script's other keys. Scripts that animate physics accept `--speed` (e.g. `--speed 0.5` for slow motion).

Slides 16 and 20 use MJPC, a C++ application built from source; it is not part of this folder.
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
```

`--headless` (05, 06) and `--show` (03, 07, 09) from earlier versions still work: `--headless`
means `--no-window`, and showing the plot is now the default.

macOS: use `mjpython` for the scripts that open a viewer (01–07, 09).
Linux server without a display: `MUJOCO_GL=egl python 06_pick_and_place.py --no-window`.

In the viewer of 05: double-click the orange sphere, then Ctrl + right-drag to move it; Enter closes/opens the gripper;
P runs the scripted pick-and-place.

## What to look for

Numbers from one run on a 24-thread Windows PC (timings were taken while other jobs were running, so they are noisy).

- **Jacobian (01):** a 1.6e-4 rad joint step moves the hand by J dq to within 0.004 %. J has nv = 15 columns
  (7 arm, 2 fingers, 6 for the box), not nq = 16. Changing qpos without `mj_forward` leaves a Jacobian that is
  off by up to 0.29.
- **IK (02):** the slide-6 code converges in 4 iterations (0.5 ms) on the bare Panda, but raises
  `ValueError: operands could not be broadcast together with shapes (16,) (10,) (10,)` once a box with a
  free joint is in the scene. Tracked by the servos, the hand ends 6 mm low: gravity sag of a pure PD servo.
- **Singularity (03):** for a target 25 cm beyond reach, λ = 0 jumps up to 5.2 rad per iteration and never
  settles; λ = 0.05 still jumps (up to 2.5 rad: the step bound is |e| / 2λ); λ = 0.2 and the adaptive rule
  stretch the arm and stop at the closest point (0.254 m away). The price: for a target just inside reach,
  λ = 0.2 needs 86 iterations instead of 5 (λ = 0), and after 10 iterations still misses by 10 mm.
- **Orientation (04):** across ±180°, angle subtraction says 358°, the quaternion error 2°. Position-only IK
  reaches a low target with the gripper tilted 45°; the 6-D IK reaches it pointing straight down.
- **Mocap (05):** the weld exactly as on slide 9 (no `relpose`) leaves the hand 655 mm from the target; with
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
