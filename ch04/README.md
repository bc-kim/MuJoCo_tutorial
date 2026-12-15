# Lecture 4: Actuators, Sensors and Control

Example code for Lecture 4. Each script matches one or more slides.

| Script | Slides | What it shows | Window(s) |
|---|---|---|---|
| `actuators.xml` | 5 | The slide 5 actuators (motor, position, velocity), each on its own joint | |
| `tendons.xml` | 8 | A finger closed by one motor on a fixed tendon, and a cable (spatial tendon) over a pulley | |
| `sensors.xml` | 9, 10 | One of every sensor in the slide 9 table | |
| `panda_torque.py` | 19 | Helper: the Menagerie Panda with 7 `<motor>` actuators (ctrl = joint torque, real 87/12 N·m limits), fingers removed, an `ee` site | |
| `live_view.py` | – | Helper: the passive viewer loop used by 01–12 (keys, text panels, live plots, extra worlds, markers) | |
| `01_actuator_formula.py` | 3, 4, 5 | gain·ctrl + bias by hand vs MuJoCo, `<position>` = `<general>`, gear, silent ctrlrange clamping | Viewer: the three actuators on scripted commands (gold ghost = target); panel recomputes the formula live; plots ctrl vs actuator_force (clamping), target vs q, target vs qdot |
| `02_motor_realism.py` | 6 | Armature from the datasheet; the same high-gain PD with and without armature; forcerange, damping, frictionloss | Viewer (0.2× slow motion): five links side by side, the one without armature diverges and freezes; plots of the step responses, spin-down vs formula, friction stick-slip. Then the matplotlib plot |
| `03_actuator_dynamics.py` | 7 | `dyntype="filter"` step response and `d.act`; a 20 ms lag vs a 20 ms delay in a PD loop | Viewer (0.25×): ideal / lag / delay PD loops side by side; panel shows ctrl → `d.act` and the delayed command; plots q and command vs applied torque. Then the matplotlib plot |
| `04_tendons.py` | 8 | One motor bends two joints; a cable that goes slack and catches; the Panda gripper's tendon | Viewer: finger, cable (red while its limit is active, Enter lifts the weight) and an attached Menagerie Panda gripper in one scene; plots cable length, finger angles vs ctrl/k, gripper fingers. Then the matplotlib plot |
| `05_sensors.py` | 9, 10 | Every sensor checked against physics, named access vs slicing, noise is not applied, add your own | Viewer: every sensor live next to its physics value; accelerometer and wrist-force arrows, rangefinder ray; Enter drops the IMU base (accelerometer reads 0 in free fall); plots q1 exact vs your noise, touch/force, acc/gyro |
| `06_cameras.py` | 11 | Wrist camera on the Panda: RGB, depth in metres (checked with `mj_ray`), a 30 Hz video, render cost | Viewer: replay of the 3 s run with the wrist RGB and depth images inside the window, optical axis as a red line, centre depth vs `mj_ray` per frame. Then the RGB/depth figure |
| `07_where_control_runs.py` | 12 | Own loop vs `mj_step1/mj_step2` vs control callback; the callback in the interactive viewer | Viewer: the three ways side by side on a moving target; B toggles PD / PD + `qfrc_bias` (difference exactly 0 vs ~1e-6 rad); plot of log10 of the difference |
| `08_control_rate.py` | 13 | One controller at 500, 250, 100, 50, 20 Hz with zero-order hold | Viewer: five arms, one per rate, with white reference ghosts; panel with live and RMS error; plot log10 error. Then the matplotlib plot |
| `09_joint_controllers.py` | 14, 15, 16 | PD sag ≈ g(q)/Kp, gravity compensation and `gravcomp`, `mj_fullM`, computed-torque error dynamics | Viewer (0.5×): PD, PD + bias, `gravcomp`, computed torque holding q* (white ghosts); plots joint-2 sag vs g/Kp and the 7 CT errors vs the ideal curve. Then the matplotlib plot |
| `10_compare_controllers.py` | 19, 21 | Demo 1: PD, PD + gravity, computed torque, slow and fast, then a 10 % heavier controller model | Viewer: the four controllers side by side; F slow/fast, M +10 % mass model; panel RMS and peak torque; plot log10 error. Then the matplotlib plot |
| `11_osc_circle.py` | 17, 18, 20 | Demo 2: Jacobian transpose vs full OSC on a circle, trail in the viewer, push test | Viewer: JT and OSC side by side with trails and target circle; Enter Kp 400/50 (ellipse), P push test with measured vs predicted yield; plots hand path and tracking error. Then the matplotlib plot |
| `12_common_mistakes.py` | 21 | ctrlrange, own PD on position actuators, nq ≠ nv indexing | Viewer: row 2 live, three Menagerie Pandas (servo alone, torque law, servo + own PD); plot of joint speed |

Every numbered script prints its results to the terminal first, as before, and then opens its
window(s). `--no-window` skips every window (terminal output and saved files only, also for
headless machines); `--speed` slows down or speeds up the viewer where it applies.
In every viewer: **Space** pauses / resumes, **Right arrow** advances one step while paused,
**Backspace** restarts the experiment; extra keys are listed in the key panel (bottom left).
The side panels are hidden to leave room for the overlays: Tab / Shift+Tab bring them back.
Close the viewer to get to the matplotlib window.

Outputs (plots, PNGs, video) go to `outputs/`.

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch04
uv run python 10_compare_controllers.py
```

With pip:

```bash
pip install mujoco robot_descriptions mediapy matplotlib numpy imageio-ffmpeg
```

The Panda comes from MuJoCo Menagerie through `robot_descriptions` (downloaded on first use).

## Running

```bash
python -m mujoco.viewer --mjcf=actuators.xml     # move the sliders in the Control panel
python -m mujoco.viewer --mjcf=tendons.xml
python -m mujoco.viewer --mjcf=sensors.xml       # watch the Sensor panel
python 01_actuator_formula.py                    # terminal output, then the viewer
python 02_motor_realism.py                       # viewer, then the plot
python 02_motor_realism.py --no-window           # every script: no windows at all
python 03_actuator_dynamics.py --speed 0.1       # slower slow motion
python 04_tendons.py
python 05_sensors.py
python 06_cameras.py                             # Linux server: MUJOCO_GL=egl python 06_cameras.py --no-window
python 07_where_control_runs.py
python 08_control_rate.py
python 09_joint_controllers.py
python 10_compare_controllers.py
python 11_osc_circle.py                          # both controllers; --mode jt / --mode osc for one
python 12_common_mistakes.py
```

The old flags still work: `--show` (windows are now the default) and `--headless` (07, 11;
same as `--no-window`).

macOS: use `mjpython` for every script that opens a viewer (all numbered scripts without `--no-window`).
In the viewer: double-click a body to select it, Ctrl + right-drag to push it. With several worlds
side by side only the first one (leftmost) can be pushed: the others are extra `mjData` that the
script steps and draws into the scene.

Every script runs in a few seconds with `--no-window`. Timings quoted below were measured while other jobs shared the machine, so treat them as rough.

## What to look for

- **One formula (01):** with gear 100, `ctrl = 0.7` gives 70 N·m. Writing `ctrl = 5` to a motor with
  ctrlrange ±1 leaves `d.ctrl` at 5.0 but `actuator_force` at 1.0: MuJoCo clamps inside the force
  computation, so check `d.actuator_force`, not `d.ctrl`.
- **Armature (02):** a 1e-5 kg·m² rotor behind 100:1 adds 0.1 kg·m², more than the 0.083 kg·m² link.
  The same PD (Kp = 2000, Kd = 90, h = 2 ms) settles with armature and diverges within 0.15 s without it
  (Kd·h/I goes from 0.98 to 2.2). A 20 N·m forcerange slows the step from 102 ms to 144 ms (to 90 %).
  Damping spin-down matches 10·exp(−bt/I) (2.58 vs 2.56 rad/s); frictionloss 2 N·m breaks away at ~1.8–2 N·m.
- **Lag vs delay (03):** at t = τ the filter gives 61 N·m (Euler) and 59 N·m (`filterexact`) against
  63 N·m from the formula, because the force uses the state before the update. With Kp = 250, Kd = 12
  the 20 ms lag overshoots 9 %; the 20 ms delay is unstable.
- **Tendons (04):** ctrl 0.2 and 0.4 on the finger tendon bend both joints by about ctrl/k
  (0.43/0.41 rad, 0.85/0.81 rad). The cable is slack for 0.26 s after a 0.3 m lift, then catches at 0.9 m
  (16 mm overstretch at impact, from the soft constraint).
- **Sensors (05):** a resting IMU reads +9.81 m/s² on z; the touch pad reads the 0.2 kg block's 1.962 N;
  the wrist force sensor reads 4.905 N, the weight of hand + block. `noise="0.01"` changes nothing in
  `sensordata`; adding it yourself gives std 0.0098.
- **Cameras (06):** depth is in metres: the centre pixel (0.3472 m) matches `mj_ray`, and the 8 cm cubes
  read 0.267 m. One 640×480 render took ~1 ms vs ~14 µs for a physics step (roughly 75–110×).
- **Where control runs (07):** a PD law gives bit-identical results in all three places. With `qfrc_bias`,
  the own loop differs by 3e-6 rad after 2 s, because after `mj_step` the computed fields belong to the previous state.
- **Control rate (08):** same PD + gravity gains: RMS error 0.029 rad at 500 and 250 Hz, 0.17 rad at
  100 Hz, 0.44 rad at 50 Hz, 1.08 rad at 20 Hz.
- **Joint controllers (09):** PD with Kp = 200 sags 0.25 rad at joint 2 (g/Kp predicts 0.23); adding
  `qfrc_bias` removes it. `gravcomp="1"` holds the arm with zero ctrl through `qfrc_gravcomp`.
  Computed torque makes all 7 joints follow e0(1+ωt)e^(−ωt) to within 1e-3 rad, but only if it also
  cancels the joint damping (`- qfrc_passive`); the slide formula alone is off by 0.034 rad.
- **Demo 1 (10), RMS error in rad:**

  | Controller | slow (0.2 Hz) | fast (1 Hz) |
  |---|---|---|
  | PD | 0.096 | 0.186 |
  | PD + gravity | 0.011 | 0.121 |
  | Computed torque (slide formula) | 0.011 | 0.051 |
  | Computed torque + passive | 0.0001 | 0.0021 |
  | PD + gravity, model +10 % mass | 0.015 | 0.122 |
  | Computed torque + passive, model +10 % mass | 0.0045 | 0.0083 |

  Peak torques stay under the 87/12 N·m limits. The heavier model makes computed torque 4–45× worse
  but it still beats PD + gravity.
- **Demo 2 (11):** at Kp = 400 both controllers draw the circle (RMS 3.2 mm JT, 1.0 mm OSC). At Kp = 50
  the Jacobian transpose draws a tilted ellipse (half-widths 98 × 109 mm), OSC stays round (96 × 99 mm).
  Pushing with 10 N: the JT hand yields 25.0 mm in x, y and z (stiffness Kp). The OSC hand yields
  8.5, 11.0 and 5.6 mm, i.e. Λ⁻¹F/Kp: its stiffness is Λ·Kp and depends on direction.
- **Mistakes (12):** writing a torque law into the Panda's position servos, or adding your own PD on top,
  leaves the arm oscillating at 1–2 rad/s; the servo alone settles. In `sensors.xml` (nq = 15, nv = 13)
  the hinge's qvel index 6 points to a quaternion component in qpos.
