# Lecture 3: MuJoCo Computation Pipeline and Contact Tuning
[한국어](README.ko.md)

Example code for Lecture 3. Each script matches one or more slides. Run everything from this folder (`ch03`).

## Setup and running

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch03
uv run 08_sinking_vs_timeconst.py
uv run 08_sinking_vs_timeconst.py --no-window   # terminal output only
```

- `uv run` uses the project's `.venv` for you. If you have activated the `.venv` yourself, `python 08_sinking_vs_timeconst.py` works the same.
- macOS: viewer windows need `mjpython` instead of `python` (e.g. `uv run mjpython 11_demo_three_failures.py`).
- Linux server without a display: the slide videos are rendered offscreen; use `--no-window` and `MUJOCO_GL=egl`, e.g. `MUJOCO_GL=egl uv run 15_between_steps.py --no-window`.

With pip instead of uv:

```bash
pip install mujoco matplotlib numpy scipy mediapy imageio-ffmpeg
```

Options shared by every script:

- `--no-window` skips every window (terminal output and saved files only, for testing or headless machines). With `--no-window` every script runs in a few seconds.
- `--speed` sets the playback speed of the viewer (1 = real time; each script has its own default). Not in 07 and 13, which have no viewer.

Every script prints its results to the terminal first, then opens its window(s).
Outputs (plots, the slide videos, the tuned XML) go to `outputs/`. When MuJoCo prints a
`WARNING: Nan, Inf or huge value in QACC` line, it also writes `MUJOCO_LOG.TXT`
in the current folder; scripts 05, 06, 11 and 12 trigger this on purpose.

## Viewer keys

The viewers are built by `viewer_tools.py`; a key-help panel is shown bottom left.

| Key | What it does |
|---|---|
| **Space** | pause / resume |
| **Right arrow** | while paused: one step forward. The size of the step depends on the script: one pipeline stage (01, 14), one time step (02, 03, 04), +0.5 ms (05), +1 ms (11, 12), +2 ms (06, 08, 09, 10). Not used in 15-18 |
| **Backspace** | start again |
| **1 / 2 / 3**, **N** | only in 11 and 12: pick the experiment / page, N = the next one |
| **Tab**, **Shift+Tab** | show MuJoCo's side menus (hidden at start) |
| close the window | continue the script: to the plot window in 05, 06, 08 and 10, otherwise the script ends |

The viewers of scripts 01-04, 08-12, 14 and 17 turn on contact points and contact forces for you (in `python -m mujoco.viewer`:
Rendering tab, "Contact Point" and "Contact Force").

## Scripts

### `01_pipeline_stages.py` · slides 6, 7, 9-11, 15

**Try:** the viewer opens **paused**. Press **Right arrow** to run the next stage, one at a time; press **Space** to run the simulation (`mj_step`). Default speed 0.5x.

- Calls the stages of `mj_forward` one by one and shows what each one fills in.
- Runs stage 2 at rest and at 1x and 3x the speed (the Coriolis/centrifugal part grows with qvel²).
- Saves `outputs/arm_state.png` (slide 7).
- Checks `M qacc + c = tau + J^T f` using the mjData field names.

**Window:** Right arrow runs one stage at a time on the arm; a panel ticks off the stages and shows which fields are filled in (contact points and forces appear after stage 1, the `xfrc_applied` push is an arrow). Space runs `mj_step`, and two plots show every force term of slide 15 for j1 and j2.

### `02_reading_contacts.py` · slides 16-17

**Try:** watch the two extra boxes right after the start (Backspace to see it again). Default speed 0.25x.

- Field sizes, named access, `.copy()`.
- The contact loop from slide 17.
- A model that starts in collision.

**Window:** contact points and force arrows, the slide-17 loop live in a panel, and two extra boxes that start 3 cm inside the floor (solref 0.02 pushed out gently, solref 0.004 thrown up); plots of box height and normal force.

### `03_constraint_solvers.py` · slide 13

**Try:** just run it and compare the three panels; Space + Right arrow to step all three together.

- Newton, CG and PGS find the same constraint forces.
- Iterations and time per step for each solver.

**Window:** the demo scene three times side by side, one per solver, with iterations per step, µs per step and slip live in the panel and plots.

### `04_forward_inverse.py` · slides 18-19

**Try:** pause with Space and press Right arrow to see the stale-vs-fresh sensor reading change step by step. Default speed 0.5x.

- Slide 19 code.
- The forward-inverse check.
- Torques along a trajectory.
- `mj_step1`/`mj_step2`.

**Window:** the arm follows the swing with `mj_inverse` torques, a transparent ghost shows the desired pose, plots of torque and tracking error, and the stale-vs-fresh sensor reading after every step.

### `05_timestep_stability.py` · slides 27, 29

**Try:** the viewer runs at 1/100 speed (`--speed 0.01`); `uv run 05_timestep_stability.py --speed 0.03` gives faster slow motion. Right arrow (paused) = +0.5 ms. **Close the viewer** to see the plot window.

- The 10 g spring with k = 1e4 N/m.
- The h·ω < 2 bound for every integrator.
- The halving test.
- Real-time factor against h.
- Saves `outputs/timestep_stability.png`.

**Window:** six springs side by side at 1/100 speed (Euler 1.9/2.0/2.1 ms, implicitfast, RK4, discrete at 2.1 ms), blown-up ones frozen and marked; then the plot window (now with the halving test).

### `06_integrators.py` · slides 21, 29

**Try:** watch the energy-error plot as the four pendulums drift apart; Right arrow (paused) = +2 ms. **Close the viewer** to see the plot window.

- Implicit damping (Euler vs implicitfast).
- Energy drift (RK4).
- RK4 vs a smaller step with contacts.
- Saves `outputs/integrators.png`.

**Window:** four double pendulums side by side (Euler, implicit, RK4 at 2 ms, and Euler at 0.5 ms) with tip trails and a live energy-error plot; then a plot window of experiments A and C.

### `07_soft_contact.py` · slides 36-38

**Try:** no viewer: read the terminal, then look at the plot window.

- Reads `efc_KBIP` and checks the solref/solimp formulas.
- refsafe, the direct (negative) format, and the d(r) curve.
- Saves `outputs/solimp_impedance.png`.
- Also writes `outputs/solref_drop.mp4` (the slide 37 video: the box dropped with four solref settings).

**Plot window:** d(r) and the reference acceleration a* = -b v - k r against depth, with MuJoCo's own values as dots.

### `08_sinking_vs_timeconst.py` · slide 45 (37-38)

**Try:** watch the red 1000x sink gauges next to the boxes; Right arrow (paused) = +2 ms. Default speed 0.5x. **Close the viewer** to see the plot window.

- Slide 45 code.
- A rest-sink formula that matches to 4 digits.
- Independence of mass, solimp, margin/gap.
- The Lecture 1 impact.
- Saves `outputs/sinking_vs_timeconst.png`.

**Window:** five boxes dropped side by side (timeconst 5/10/20/50 ms, and h = 20 ms) with a 1000x sink gauge, sink vs formula in the panel, impact and rest-sink plots; then the plot window.

### `09_friction_condim.py` · slide 39

**Try:** watch the dots on the balls (they show the spin); Right arrow (paused) = +2 ms.

- condim 1/3/4/6 on a slope, a spinning ball and a rolling ball.
- Friction mixing rules.
- Rows per contact.
- Also writes `outputs/condim.mp4` (the slide 39 video).

**Window:** all seven experiments side by side (dots on the balls show the spin), spin and rolling-speed plots.

### `10_friction_cones.py` · slides 40-41, 44

**Try:** watch the live slip plot; Right arrow (paused) = +2 ms. **Close the viewer** to see the plot window.

- Loads the slide 41 MJCF.
- Experiment 3: the cylinder creeping out of the grasp for each cone setting.
- Saves `outputs/grasp_creep.png`.
- Also writes `outputs/grasp_creep.mp4` (the slide 40 video).

**Window:** the six grasps side by side with a live slip plot; then the plot window.

### `11_demo_three_failures.py` · slides 43-44

**Try:** in the viewer press **1**, **2** or **3** to pick the experiment, **N** for the next one (it starts with experiment 1). Ask the audience to predict first! Right arrow (paused) = +1 ms. Options:

```bash
uv run 11_demo_three_failures.py --exp 3        # only experiment 3 (the viewer starts there)
uv run 11_demo_three_failures.py --seconds 10   # simulated seconds per setting (default: 3 in the terminal, 5 in the viewer)
```

- The live demo.
- Prints all measurements and the slide-43 fixes first.
- Also writes `outputs/three_failures.mp4` (experiment 1: h = 1, 5, 20 ms side by side), unless `--exp 2` or `--exp 3` is given.

**Window:** one experiment at a time with all its settings side by side (contact points and forces, live plot, measurements); keys 1/2/3 pick the experiment, N the next.

### `12_debug_checklist.py` · slide 46 (43)

**Try:** press **1**, **2** or **3** to pick the page, **N** for the next page. Right arrow (paused) = +1 ms.

- The checklist as code: deep initial contacts, `d.warning`, halving test, `mj_saveLastXML`.
- Saves the tuned model as `outputs/demo_scene_tuned.xml`.

**Window:** three pages (keys 1/2/3, N): deep contacts at t = 0 marked red next to the fixed pose, `memory="30K"` with live warning counters, and the halving test side by side.

### `13_four_integrators.py` · slides 22, 24-26, 28

**Try:** no viewer: read the terminal, then look at the plot windows (`--no-window` only saves the files).

Moved from Lecture 1. Four ways to take one time step, written out by hand and checked against MuJoCo:

- the falling box's first steps with h = 0.1 s (explicit, semi-implicit and implicit Euler, RK4);
- a 1 Hz spring where semi-implicit and implicit Euler differ;
- a 10 g body with 20 N·s/m damping where only implicit settles;
- the same damper with smaller h;
- the same braking force from joint damping or a velocity actuator under `Euler` and `implicitfast`.

**Plots only, no viewer** (`outputs/integrator_step_*.png`, `integrators_spring.png`, `integrators_stiff.png`, `integrators_stiff_small_h.png`, `integrators_mujoco_damping.png`).

### `14_one_ball_six_stages.py` · slides 7-12, 14-15

**Try:** the viewer opens **paused**. Press **Right arrow** to run the next stage and see the force it adds; press **Space** to run the simulation (the ball settles on the floor). Default speed 0.25x.

- One 1 kg ball on a vertical rail (one slide joint, so every quantity is one number), frozen as it hits the floor.
- The six stages called one by one with every number (contact depth, gravity, damper, motor, `qacc_smooth`, the contact force from a* and the impedance d, the new state), checked against `mj_step`.
- Also saves `outputs/one_ball.png` (slide 7).

**Window:** Right arrow runs one stage and draws the force it adds (gold: gravity, green: damper, blue: motor, red: contact); the panel shows the numbers. Space runs the simulation.

### `15_between_steps.py` · slides 30-31

**Try:** the viewer runs slowed down (default `--speed 0.04`); Space pauses, Backspace starts again (no Right arrow step here).

What happens between two time steps:

- The overlap at the first step that sees the floor is up to v·h (a 1 kg ball at 1 m/s, h = 0.5/2/10 ms, 20 drop heights).
- A 10 g ball at 3 m/s against a thin wall is missed at h = 20 ms (no step lands in the wall) and pushed through by the default soft contact at h = 0.5 ms; solref 0.004 stops it.
- Saves `outputs/between_steps.mp4` (slide 31).

**Window:** the four wall cases side by side, slowed down.

### `16_rigid_laws.py` · slides 32-33

**Try:** just run it; Space pauses, Backspace starts again (no Right arrow step here).

The rigid laws on a 1 kg box:

- resting (phi = -0.03 mm, f_n = 9.81 N) and held 1 mm above (no contact, no force);
- pushed with 3/5/5.8/7 N against mu m g = 5.886 N (sticks with creep, or slips 558 mm in 1 s as Coulomb predicts);
- on slopes of 20-35 degrees around arctan(0.6) = 30.96.
- Saves `outputs/friction_slope.mp4` (slide 33).

**Window:** the box on four slopes.

### `17_three_supports.py` · slide 34

**Try:** just run it; Space pauses, Backspace starts again (no Right arrow step here).

- A bar on three supports: statics has two equations for three forces.
- MuJoCo's soft contact gives one answer (equal supports: as equal springs), and it changes with the contact (middle support 0.5 mm higher, softer left support).
- Saves `outputs/three_supports.png` (slide 34).

**Window:** the three cases with contact-force arrows.

### `18_soft_vs_penalty.py` · slide 35

**Try:** just run it; Space pauses, Backspace starts again (no Right arrow step here).

- A penalty spring floor (k = 1e5 N/m, applied by hand) against MuJoCo's default contact for balls of 0.1-100 kg.
- The penalty sink grows with the weight and the 0.1 kg ball blows up (h·omega = 2.0).
- MuJoCo sinks 0.367 mm for every mass.
- Saves `outputs/soft_vs_penalty.png` (slide 35).

**Window:** eight balls settling side by side.

## Other files

| File | Slides | What it is |
|---|---|---|
| `viewer_tools.py` | | Shared viewer helpers: extra worlds drawn into one scene, live plots, keys, slide videos (not run on its own) |
| `arm.xml` | 6-19 | Two-link arm with motors, spring, damper, joint limit, `ee` site and sensors, plus a box resting on the floor |
| `demo_scene.xml` | 44 | Demo scene: a stack of three boxes on a table, and a two-finger gripper holding a cylinder. Open it in the viewer with `uv run python -m mujoco.viewer --mjcf=demo_scene.xml` |
| `falling_box.xml` | 27, 37, 45 | The Lecture 1 falling box (a copy of `ch01/falling_box.xml`) |
| (Lecture 1 code) | 14, 23 | Slides 14 and 23 repeat Lecture 1 slides 27 and 28: `ch01/03_reading_state.py` (one `mj_step` checked by hand) and `ch01/12_integrators.py` (the falling box with four integrators, video and viewer) |

## What to look for

Numbers below are from our runs. Timings were measured while other jobs shared the CPU, so treat them as rough.

- **Pipeline (01):** after `mj_fwdPosition` the end-effector position, `M` and the contact rows exist
  (4 contacts, 16 rows + 1 joint-limit row) but `qfrc_bias` is still zero; it appears after `mj_fwdVelocity`.
  The five stages reproduce `mj_forward` bit for bit, and `mj_forward` + `mj_Euler` equals `mj_step`.
  `M qacc + qfrc_bias` matches the sum of the force fields to 1e-15. Note that `xfrc_applied` does not
  appear in `qfrc_applied`; it is added inside `qfrc_smooth`.
- **Contacts (02):** at time zero each of the four box corners reports 2.51 N; after 1 s they add up to m·g = 9.81 N.
  A box started 3 cm inside the floor shows `dist=-0.0300`. With the default solref it is pushed out gently
  (0.57 m/s, no jump). With `solref="0.004 1"` (allowed at h = 2 ms) it is thrown 0.8 m into the air.
- **Solvers (03):** Newton, CG and PGS agree to 1e-9 / 1e-6 N on the same state. With defaults: Newton
  about 2 iterations/step, CG about 13, PGS about 27; about 16, 18 and 49 µs per step.
- **Inverse (04):** `qfrc_inverse` equals `qfrc_actuator + qfrc_applied` to 1e-15. The swing trajectory needs at most
  7.6 N m, within the 20 N m motor limit. After `mj_step` the sensor data is one step old (1.2 mm at 2.9 rad/s);
  `mj_step1` refreshes it.
- **Time step (05):** for ω = 1000 rad/s, Euler stays bounded at h = 1.9 ms (peak 3.2·x0), grows linearly at exactly
  2 ms (201·x0 after 0.2 s), and diverges at 2.1 ms. implicitfast has the **same** bound, because it treats damping
  implicitly but not stiffness. RK4 is stable up to about 2.8 ms. The new `discrete` integrator is stable at any h
  but heavily damped. Halving test on the Lecture 1 box: the peak sink is 32.7, 23.5, 26.2, 27.5, 29.8, 29.3 mm for
  h = 8 ms down to 0.25 ms, so it converges below about 0.5 ms. Real-time factor roughly halves with each halving of h
  (about 1550x, 815x, 370x and 190x).
- **Integrators (06):** b = 50 N s/m on a 10 g slider (h·b/m = 10). As joint damping, Euler handles it; as an actuator
  velocity gain, Euler diverges; implicitfast handles both; RK4 diverges on both. Double pendulum over 10 s:
  energy error 1.14 J (Euler), 0.12 J (Euler with h/4), 0.0004 J (RK4, same cost). With contact, RK4 at 2 ms
  (impact error 0.06 mm) was as good as Euler at 0.5 ms (0.18 mm) for the same cost.
- **Soft contact (07):** MuJoCo's `B = 105.26` and `K = 2770.1` match 2/(dmax·tc) and 1/(dmax²tc²dr²) exactly,
  and d(r) rises from 0.900 to 0.950 over 1 mm. solref 0.001 at h = 2 ms is used as 4 ms (refsafe). Direct
  format: `-10000 -200` gives B = damping/dmax, K = stiffness/dmax².
- **Sinking (08, slide 45):** 0.01, 0.03, 0.11 and 0.49 mm (6.8, 27.3, 107.8 and 491 µm) for timeconst 5, 10, 20 and 50 ms.
  This matches sink = (1−d)·g·dmax²·tc²·dr²/(n·d²) to 4 digits, with n = 4 corner contacts (a sphere has n = 1).
  The sink is the same for an 8 g and an 800 kg box. solimp 0.95/0.99 halves it (108 to 53 µm).
  The Lecture 1 impact: the converged peak sink is about 30 mm (≈ v0·tc·dmax/e); h = 2 ms gives 26.2 mm.
  At h = 20 ms refsafe raises timeconst to 2h = 40 ms, and the contact damping then removes the whole approach
  speed in one step, which is why the box "stops within one step" (6.4 mm, then 1.6 mm).
- **Friction (09):** on a 20° slope, condim 1 slides 1.6 m in 1 s; condim 3 holds (creeps ~1-2 mm/s). A ball
  spinning at 20 rad/s keeps spinning with condim 3 and stops with condim 4 (predicted 0.41 s). The default rolling
  coefficient barely slows a rolling ball (0.995 m/s after 3 s); 0.002 brings it to 0.42 m/s. Friction mixing is
  max by default (MuJoCo 4 also has `fricmix="geometric"` and `"min"`).
- **Grasp (10, experiment 3):** cylinder slip after 5 s: pyramidal 55 mm (11 mm/s), elliptic 28 mm,
  elliptic + impratio 10 2.9 mm, + noslip 0.19 mm, full slide 41 settings 1.3 mm.
- **Demo (11):** experiment 1 with `solref="-30000 -30"`: at 1 ms the stack is still (about 1e-8 m/s), at 5 ms it jitters
  (1.9 m/s peaks, top box stays below 0.652 m), at 20 ms it explodes (13 m high). Experiment 2: the bottom box of the stack sinks
  0.02, 0.08, 0.29 and 0.93 mm (it carries 3 boxes, so about 3x the single box). Experiment 3: 33 mm vs 1.8 mm in 3 s.
  Fixes at 5 ms: implicitfast changes nothing (contact forces are not part of its implicit step), critical damping in
  direct form makes it worse (42 m/s), and h = 2.5 ms, the `discrete` integrator, or the timeconst form
  `solref="0.01 1"` (= 2h) fix it.
- **Checklist (12):** a box placed 4 cm too low shows up as four `dist = -40.0 mm` contacts. `<size memory="30K"/>` triggers
  `mjWARN_CNSTRFULL`, and the boxes fall through the table. The stiff stack stops changing below h = 1.25 ms.
- **Four integrators (13, slides 22, 24-26 and 28):** with h = 0.1 s the first step should drop the box 4.9 cm. Explicit
  Euler moves with the old velocity (zero), so the box does not move; semi-implicit Euler drops 9.8 cm; implicit Euler
  is the same here because gravity does not depend on position; RK4 drops exactly 4.9 cm. After 4 steps: +19.6 cm,
  −19.6 cm, −19.6 cm, exact. Spring (1 Hz, h = 20 ms, 3 s): explicit Euler grows the 10 cm swing to 32 cm
  (energy ×10.5), implicit Euler shrinks it to 4.5 cm (×0.095), semi-implicit keeps it (0.998), RK4 is exact; MuJoCo's
  `Euler` and `implicit` both match our semi-implicit Euler (0.0 m), `RK4` our RK4 (1.4e-16 m). Stiff damper (10 g,
  20 N·s/m, h = 2 ms, h·b/m = 4): per step the velocity is multiplied by −3 (semi-implicit), 5 (RK4), 0.2 (implicit);
  exact 0.018. At h = 0.2 ms: 0.600, 0.714, 0.6704 against the exact 0.6703. MuJoCo's default `Euler` gives 1, 0.2, 0.04
  because it solves joint damping implicitly; with `mjDSBL_EULERDAMP` it gives 1, −3, 9. The same force from a
  velocity actuator (kv = 20) gives 1, −3, 9 under `Euler` and 1, 0.2, 0.04 under `implicitfast`.
- **One ball (14):** stage 1: dist = −0.50 mm, M = 1 kg, 1 row; stage 2: `qfrc_bias` 9.81 N, `qfrc_passive` +1.00 N; stage 3: +2.00 N; stage 4: `qacc_smooth` −6.81; stage 5: a* = 53.91 (52.63 from b·v, 1.28 from k·r), d = 0.925, f = 56.17 N, `qacc` = 49.36 = 0.075 × (−6.81) + 0.925 × 53.91; stage 6: qvel −0.4017 (−0.4013 by hand: Euler treats the joint damper implicitly). At rest: 0.31 mm deep, 7.81 N.
- **Between steps (15):** the first overlap is up to v·h: 0.01-0.51 mm at h = 0.5 ms, 0.06-2.16 mm at 2 ms,
  0.49-10.78 mm at 10 ms (1 m/s). A 10 g ball at 3 m/s: a 2 mm wall is never seen at h = 20 ms and pushed through
  at h = 0.5 ms (5.8 mm deep); even a 20 mm wall is pushed through (14 mm deep); solref 0.004 stops it.
- **Rigid laws (16):** resting phi = -0.03 mm, f_n = 9.81 N; pushes of 3/5/5.8 N stick (creep 1-10 mm in 1 s),
  7 N slides 558 mm (Coulomb: 557 mm); slopes up to 30 deg hold, 31 deg starts to slip, 32 deg slides 110 mm.
- **Three supports (17):** equal supports 9.41/13.07/16.77 N (equal springs: 9.40/13.08/16.76); middle 0.5 mm
  higher 0/31.88/7.36 N; softer left 4.09/23.71/11.44 N; always 39.24 N.
- **Soft vs penalty (18):** penalty k = 1e5 N/m sinks 0.098/0.981/9.81 mm for 1/10/100 kg and blows up at 0.1 kg;
  MuJoCo sinks 0.367 mm for every mass.
