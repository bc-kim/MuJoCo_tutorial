# Lecture 3: MuJoCo Computation Pipeline and Contact Tuning

Example code for Lecture 3. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `arm.xml` | 3-10 | Two-link arm with motors, spring, damper, joint limit, `ee` site and sensors, plus a box resting on the floor |
| `demo_scene.xml` | 21 | Demo scene: a stack of three boxes on a table, and a two-finger gripper holding a cylinder |
| `falling_box.xml` | 11, 15, 22 | The Lecture 1 falling box (a copy of `ch01/falling_box.xml`) |
| `01_pipeline_stages.py` | 3-5 | Calls the stages of `mj_forward` one by one and shows what each one fills in; checks `M qacc + c = tau + J^T f` using the mjData field names. **Viewer:** Right arrow runs one stage at a time on the arm, a panel ticks off the stages and shows which fields are filled in (contact points and forces appear after stage 1, the `xfrc_applied` push is an arrow); Space runs `mj_step`, and two plots show every force term of slide 5 for j1 and j2 |
| `02_reading_contacts.py` | 7-8 | Field sizes, named access, `.copy()`, the contact loop from slide 8, and a model that starts in collision. **Viewer:** contact points and force arrows, the slide-8 loop live in a panel, and two extra boxes that start 3 cm inside the floor (solref 0.02 pushed out gently, solref 0.004 thrown up); plots of box height and normal force |
| `03_constraint_solvers.py` | 6 | Newton, CG and PGS find the same constraint forces; iterations and time per step. **Viewer:** the demo scene three times side by side, one per solver, with iterations per step, µs per step and slip live in the panel and plots |
| `04_forward_inverse.py` | 9-10 | Slide 10 code, the forward-inverse check, torques along a trajectory, `mj_step1`/`mj_step2`. **Viewer:** the arm follows the swing with `mj_inverse` torques, a transparent ghost shows the desired pose, plots of torque and tracking error, and the stale-vs-fresh sensor reading after every step |
| `05_timestep_stability.py` | 11, 13 | The 10 g spring with k = 1e4 N/m: the h·ω < 2 bound for every integrator, the halving test, real-time factor against h. **Viewer:** six springs side by side at 1/100 speed (Euler 1.9/2.0/2.1 ms, implicitfast, RK4, discrete at 2.1 ms), blown-up ones frozen and marked; then the plot window (now with the halving test) |
| `06_integrators.py` | 12-13 | Implicit damping (Euler vs implicitfast), energy drift (RK4), and RK4 vs a smaller step with contacts. **Viewer:** four double pendulums side by side with tip trails and a live energy-error plot; then a plot window of experiments A and C |
| `07_soft_contact.py` | 14-16 | Reads `efc_KBIP` and checks the solref/solimp formulas, refsafe, the direct (negative) format, and the d(r) curve. **Plot window:** d(r) and the reference acceleration a* = -b v - k r against depth, with MuJoCo's own values as dots |
| `08_sinking_vs_timeconst.py` | 22 (15-16) | Slide 22 code, a rest-sink formula that matches to 4 digits, independence of mass, solimp, margin/gap, and the Lecture 1 impact. **Viewer:** five boxes dropped side by side (timeconst 5/10/20/50 ms, and h = 20 ms) with a 1000x sink gauge, sink vs formula in the panel, impact and rest-sink plots; then the plot window |
| `09_friction_condim.py` | 17 | condim 1/3/4/6 on a slope, a spinning ball and a rolling ball; friction mixing rules; rows per contact. **Viewer:** all seven experiments side by side (dots on the balls show the spin), spin and rolling-speed plots |
| `10_friction_cones.py` | 18-19, 21 | Loads the slide 19 MJCF; experiment 3: the cylinder creeping out of the grasp for each cone setting. **Viewer:** the six grasps side by side with a live slip plot; then the plot window |
| `11_demo_three_failures.py` | 20-21 | The live demo. Prints all measurements and the slide-20 fixes first. **Viewer:** one experiment at a time with all its settings side by side (contact points and forces, live plot, measurements); keys 1/2/3 pick the experiment, N the next |
| `12_debug_checklist.py` | 23 (20) | The checklist as code: deep initial contacts, `d.warning`, halving test, `mj_saveLastXML`. **Viewer:** three pages (keys 1/2/3, N): deep contacts at t = 0 marked red next to the fixed pose, `memory="30K"` with live warning counters, and the halving test side by side |
| `viewer_tools.py` | | Shared viewer helpers: extra worlds drawn into one scene, live plots, keys (not run on its own) |

Every script prints its results to the terminal first, then opens its window(s).
`--no-window` skips every window (terminal output only, for testing or headless
machines); `--speed` sets the playback speed of the viewers. In every viewer:
**Space** pauses / resumes, **Right arrow** takes one step while paused (in 01: one
stage), **Backspace** starts again; a key-help panel is shown bottom left. Close the
viewer to continue to the plot window (05, 06, 08, 10). The side menus are hidden;
Tab and Shift+Tab show them. On macOS, run the viewer scripts with `mjpython`.

Outputs (plots, the tuned XML) go to `outputs/`. When MuJoCo prints a
`WARNING: Nan, Inf or huge value in QACC` line, it also writes `MUJOCO_LOG.TXT`
in the current folder; scripts 05, 06, 11 and 12 trigger this on purpose.

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch03
uv run python 08_sinking_vs_timeconst.py
uv run python 08_sinking_vs_timeconst.py --no-window   # terminal output only
```

With pip:

```bash
pip install mujoco matplotlib numpy scipy
```

## Running

```bash
python -m mujoco.viewer --mjcf=demo_scene.xml   # open the demo scene in the viewer
python 01_pipeline_stages.py
python 02_reading_contacts.py
python 03_constraint_solvers.py
python 04_forward_inverse.py
python 05_timestep_stability.py
python 05_timestep_stability.py --speed 0.03    # faster slow motion
python 06_integrators.py
python 07_soft_contact.py
python 08_sinking_vs_timeconst.py
python 09_friction_condim.py
python 10_friction_cones.py
python 11_demo_three_failures.py                # macOS: mjpython 11_demo_three_failures.py
python 11_demo_three_failures.py --exp 3        # only experiment 3 (the viewer starts there)
python 12_debug_checklist.py
python 12_debug_checklist.py --no-window        # any script: no window at all
```

With `--no-window` every script runs in a few seconds. The viewers of scripts 01-04 and
08-12 turn on contact points and contact forces for you (in `python -m mujoco.viewer`:
Rendering tab, "Contact Point" and "Contact Force").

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
- **Sinking (08, slide 22):** 0.01, 0.03, 0.11 and 0.49 mm (6.8, 27.3, 107.8 and 491 µm) for timeconst 5, 10, 20 and 50 ms.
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
  elliptic + impratio 10 2.9 mm, + noslip 0.19 mm, full slide 19 settings 1.3 mm.
- **Demo (11):** experiment 1 with `solref="-30000 -30"`: at 1 ms the stack is still (about 1e-8 m/s), at 5 ms it jitters
  (1.9 m/s peaks, top box stays below 0.652 m), at 20 ms it explodes (13 m high). Experiment 2: the bottom box of the stack sinks
  0.02, 0.08, 0.29 and 0.93 mm (it carries 3 boxes, so about 3x the single box). Experiment 3: 33 mm vs 1.8 mm in 3 s.
  Fixes at 5 ms: implicitfast changes nothing (contact forces are not part of its implicit step), critical damping in
  direct form makes it worse (42 m/s), and h = 2.5 ms, the `discrete` integrator, or the timeconst form
  `solref="0.01 1"` (= 2h) fix it.
- **Checklist (12):** a box placed 4 cm too low shows up as four `dist = -40.0 mm` contacts. `<size memory="30K"/>` triggers
  `mjWARN_CNSTRFULL`, and the boxes fall through the table. The stiff stack stops changing below h = 1.25 ms.
