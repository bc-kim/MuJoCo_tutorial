# Lecture 4: Actuators, Sensors and Control
[한국어](README.ko.md)

Example code for Lecture 4. Each script matches one or more slides; run everything from this folder (`ch04`).

## Setup and running

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch04
uv run 01_actuator_formula.py
```

- Every script runs the same way: `uv run 02_motor_realism.py`, `uv run 10_compare_controllers.py`, ...
- `python 01_actuator_formula.py` also works if you activated the `.venv` first (`uv sync` creates it).
- macOS: use `mjpython` for every script that opens a viewer (all numbered scripts 01–12 without `--no-window`),
  e.g. `uv run mjpython 01_actuator_formula.py`.
- Linux server without a display: `MUJOCO_GL=egl uv run 06_cameras.py --no-window`
  (same for `17_depth_points.py`).

With pip instead of uv:

```bash
pip install mujoco robot_descriptions mediapy matplotlib numpy imageio-ffmpeg
```

The Panda comes from MuJoCo Menagerie through `robot_descriptions` (downloaded on first use, so the first
run of a Panda script takes longer).

Options shared by the numbered scripts:

- Every numbered script prints its results to the terminal first, then opens its window(s).
- `--no-window` skips every window (terminal output and saved files only, also for headless machines).
- `--speed` slows down or speeds up the viewer where it applies (01–05 and 07–12; 06 always replays at 30 Hz).
- The old flags still work: `--show` (windows are now the default; accepted by 02, 03, 04, 08, 09, 10, 11)
  and `--headless` (07, 11; same as `--no-window`).

Every script runs in a few seconds with `--no-window`, except 04, 06, 10 and 11, which also render their
videos (several minutes on a machine without a GPU). Timings quoted below were measured while other jobs
shared the machine, so treat them as rough.

Outputs go to `outputs/`: the plots, and the videos on the slides, `wrist_cam.mp4` (06, slide 20),
`compare_controllers.mp4` (10, slide 35) and `osc_circle.mp4` (11, slide 36), plus `tendons.mp4` (04, slide 15).

## Viewer keys

Scripts 01–12 open a MuJoCo viewer through `live_view.py`. The viewer starts **running** (not paused).

| Key / action | Effect |
|---|---|
| **Space** | pause / resume |
| **Right arrow** | advance one step while paused (2 ms in most scripts; one camera frame in 06) |
| **Backspace** | restart the experiment; when a run has finished (panel says `finished: Backspace to replay`) it replays it |
| Extra keys | listed per script below and in the key panel (bottom left) |
| Tab / Shift+Tab | bring back the side panels (hidden to leave room for the overlays) |
| Double-click a body, then Ctrl + right-drag | push it. With several worlds side by side only the first one (leftmost) can be pushed: the others are extra `mjData` that the script steps and draws into the scene |
| Close the window | the script continues: to the matplotlib window, or it ends |

Most viewers stop stepping at the end of their run (e.g. 8 s in 01, 12 s in 04); 07 and 11 keep running
until you close the window.

## Scripts

### `01_actuator_formula.py` · slides 7, 8, 9
**Try:** `uv run 01_actuator_formula.py`, read the terminal output, then watch the viewer (an 8 s run;
Backspace replays it).
- gain·ctrl + bias computed by hand vs MuJoCo.
- `<position>` = `<general>`; gear.
- Silent ctrlrange clamping.

**Window:** viewer with the three actuators on scripted commands (gold ghost = target). The panel recomputes
the formula live. Plots: ctrl vs actuator_force (clamping), target vs q, target vs qdot.

### `02_motor_realism.py` · slides 10, 11
**Try:** runs in 0.2× slow motion by default; `--speed 0.05` for slower. Close the viewer to get the matplotlib plot.
- Armature from the datasheet.
- The same high-gain PD with and without armature.
- forcerange, damping, frictionloss.

**Window:** viewer (0.2× slow motion): five links side by side, the one without armature diverges and freezes;
plots of the step responses, spin-down vs formula, friction stick-slip. Then the matplotlib plot
(`outputs/motor_realism.png`).

### `03_actuator_dynamics.py` · slide 14
**Try:** runs at 0.25× by default; `--speed 0.1` for slower slow motion. Close the viewer to get the plot.
- `dyntype="filter"` step response and `d.act`.
- A 20 ms lag vs a 20 ms delay in a PD loop.

**Window:** viewer (0.25×): ideal / lag / delay PD loops side by side; the panel shows ctrl → `d.act` and the
delayed command; plots q and command vs applied torque. Then the matplotlib plot (`outputs/actuator_dynamics.png`).

### `04_tendons.py` · slide 15
**Try:** wait while it writes `outputs/tendons.mp4` (the viewer opens after the video). In the viewer press
**Enter** to lift the weight again. Close the viewer to get the plot.
- One motor bends two joints (fixed tendon).
- A cable that goes slack and catches (spatial tendon over a pulley).
- The Panda gripper's tendon.

**Window:** viewer with the finger, the cable (red while its limit is active, Enter lifts the weight) and an
attached Menagerie Panda gripper in one scene, on a 12 s script; plots cable length, finger angles vs ctrl/k,
gripper fingers. Then the matplotlib plot (`outputs/tendon_cable.png`). Also writes `outputs/tendons.mp4`
(the slide 15 video, three cameras).

### `05_sensors.py` · slides 16, 17
**Try:** press **Enter** to drop the IMU base (with a spin) again and watch the accelerometer read 0 in free fall.
- Every sensor checked against physics.
- Named access vs slicing.
- `noise` is not applied; add your own.

**Window:** viewer with every sensor live next to its physics value; accelerometer and wrist-force arrows,
rangefinder ray; Enter drops the IMU base (accelerometer reads 0 in free fall); plots q1 exact vs your noise,
touch/force, acc/gyro.

### `06_cameras.py` · slide 20
**Try:** wait while it renders the images and the 30 Hz video; the viewer then replays the 3 s run.
**Right arrow** (while paused) steps one camera frame. Close the viewer to get the RGB/depth figure.
- Wrist camera on the Panda: RGB, depth in metres (checked with `mj_ray`).
- A 30 Hz video (`outputs/wrist_cam.mp4`) and the render cost.

**Window:** viewer replaying the 3 s run with the wrist RGB and depth images inside the window, optical axis
as a red line, centre depth vs `mj_ray` per frame. Then the RGB/depth figure (`outputs/wrist_cam_rgb_depth.png`).

### `07_where_control_runs.py` · slide 23
**Try:** press **B** to toggle PD / PD + `qfrc_bias` (restarts). Ctrl + right-drag pushes the red (own loop) arm.
- Own loop vs `mj_step1/mj_step2` vs control callback.
- The callback in the interactive viewer.

**Window:** viewer with the three ways side by side on a moving target; B toggles PD / PD + `qfrc_bias`
(difference exactly 0 vs ~1e-6 rad); plot of log10 of the difference.

### `08_control_rate.py` · slide 24
**Try:** close the viewer to get the matplotlib plot.
- One controller at 500, 250, 100, 50, 20 Hz with zero-order hold.

**Window:** viewer with five arms, one per rate, with white reference ghosts; panel with live and RMS error;
plot log10 error. Then the matplotlib plot (`outputs/control_rate.png`).

### `09_joint_controllers.py` · slides 26, 28, 30
**Try:** runs at 0.5× by default (`--speed`). Close the viewer to get the plot.
- PD sag ≈ g(q)/Kp.
- Gravity compensation and `gravcomp`.
- `mj_fullM`, computed-torque error dynamics.

**Window:** viewer (0.5×): PD, PD + bias, `gravcomp`, computed torque holding q* (white ghosts); plots joint-2
sag vs g/Kp and the 7 CT errors vs the ideal curve. Then the matplotlib plot (`outputs/computed_torque_error.png`).

### `10_compare_controllers.py` · slides 25, 30, 35, 39
**Try:** wait while it writes the slide video (the viewer opens after it). In the viewer press **F** for
slow / fast and **M** for the +10 % mass model (both restart).
- Demo 1: PD, PD + gravity, computed torque, slow and fast.
- Then a 10 % heavier controller model.

**Window:** viewer with the four controllers side by side; F slow/fast, M +10 % mass model; panel RMS and peak
torque; plot log10 error. Then the matplotlib plot (`outputs/compare_controllers.png`). Also writes the slide
video (`outputs/compare_controllers.mp4`).

### `11_osc_circle.py` · slides 25, 31, 32, 36
**Try:** wait while it writes the slide video. In the viewer press **Enter** to switch Kp 400 / 50 (ellipse)
and **P** for the push test. `--mode jt` or `--mode osc` shows only one controller (default: both).
- Demo 2: Jacobian transpose vs full OSC on a circle.
- Trail in the viewer, push test.

**Window:** viewer with JT and OSC side by side with trails and target circle; Enter Kp 400/50 (ellipse),
P push test with measured vs predicted yield; plots hand path and tracking error. Then the matplotlib plot
(`outputs/osc_circle.png`). Also writes the slide video (`outputs/osc_circle.mp4`).

### `12_common_mistakes.py` · slide 39
**Try:** read the terminal output (rows 1, 2, 5), then watch row 2 in the viewer.
- ctrlrange.
- Own PD on position actuators.
- nq ≠ nv indexing.

**Window:** viewer with row 2 live, three Menagerie Pandas (servo alone, torque law, servo + own PD); plot of
joint speed.

### `13_dc_motor.py` · slide 12
Terminal output, then a matplotlib window (13–22 all work this way; plot saved as `outputs/13_dc_motor.png`).
- A DC motor as a `<general>` actuator with a velocity bias.
- The torque-speed line, the free-speed time constant.
- A saturated move vs an ideal motor.

**Window:** Matplotlib: steady speed vs load torque on the line; a 1 rad move, DC motor vs forcerange only.

### `14_gear_ratio.py` · slide 13
- Time to turn 0.01-3 rad at full voltage for gear ratios 10-400.
- Inertia matching N* = sqrt(J_load / J_rotor) vs the speed limit.

**Window:** Matplotlib: time vs gear ratio for four distances (`outputs/14_gear_ratio.png`).

### `15_encoder_velocity.py` · slide 18
- 12- and 17-bit encoders: speed from the difference.
- Low-pass 200-10 Hz (noise vs lag).
- Torque chatter of a stiff PD holding still.

**Window:** Matplotlib: noise vs lag; chatter per speed estimate (`outputs/15_encoder_velocity.png`).

### `16_imu_tilt.py` · slide 19
- Tilt of a swinging pendulum from the accelerometer, the gyro (with bias) and a complementary filter.
- Sweep of the filter time constant.

**Window:** Matplotlib: tilt estimates and their errors over 20 s (`outputs/16_imu_tilt.png`).

### `17_depth_points.py` · slide 21
**Try:** on a Linux server without a display: `MUJOCO_GL=egl uv run 17_depth_points.py --no-window`.
- Depth image to 3D points with fovy and the camera pose.
- Depth read along the axis vs as ray length.
- Segmentation.

**Window:** Matplotlib: RGB, depth and the back-projected points (`outputs/17_depth_points.png`).

### `18_pd_gains.py` · slide 27
- Kp, Kd from wn and zeta.
- Overshoot and settling vs the second-order formulas.
- `<position dampratio>`.

**Window:** Matplotlib: step responses for four damping ratios (`outputs/18_pd_gains.png`).

### `19_pid_windup.py` · slide 29
- PD sag vs PID.
- Windup with a 12 N·m motor and the anti-windup fix.

**Window:** Matplotlib: holding level, lifting from hanging (`outputs/19_pid_windup.png`).

### `20_force_estimate.py` · slide 33
- Contact force of the Panda pressing a table, estimated from joint torques.
- With the exact and a 10 % heavier model.

**Window:** Matplotlib: true and estimated force over time (`outputs/20_force_estimate.png`).

### `21_error_budget.py` · slide 37
- Demo 3: computed torque on the 1 Hz sine with one imperfection at a time (rate, encoder, delay, model,
  friction), then all.

**Window:** Matplotlib: RMS error per imperfection (`outputs/21_error_budget.png`).

### `22_friction_comp.py` · slide 38
- Identify joint friction by moving slowly both ways, then compensate it.
- Wrong estimates; the measured speed's sign.

**Window:** Matplotlib: RMS error per compensation (`outputs/22_friction_comp.png`).

## Other files

| File | Slides | What it is |
|---|---|---|
| `live_view.py` | – | Helper, not run directly: the passive viewer loop used by 01–12 (keys, text panels, live plots, extra worlds, markers) |
| `panda_torque.py` | 35 | Helper, not run directly: the Menagerie Panda with 7 `<motor>` actuators (ctrl = joint torque, real 87/12 N·m limits), fingers removed, an `ee` site |
| `actuators.xml` | 9 | The slide 9 actuators (motor, position, velocity), each on its own joint |
| `tendons.xml` | 15 | A finger closed by one motor on a fixed tendon, and a cable (spatial tendon) over a pulley |
| `sensors.xml` | 16, 17 | One of every sensor on slide 16 |

The XML models can be opened on their own in MuJoCo's viewer:

```bash
uv run python -m mujoco.viewer --mjcf=actuators.xml     # move the sliders in the Control panel
uv run python -m mujoco.viewer --mjcf=tendons.xml
uv run python -m mujoco.viewer --mjcf=sensors.xml       # watch the Sensor panel
```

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
  read 0.267 m. A 640×480 render costs far more than a physics step: ~1 ms against ~14 µs in an earlier run, 206 ms against 25 µs on a CPU-only server (software rendering).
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
- **DC motor (13):** steady speeds under 0-45 N·m loads lie exactly on the torque-speed line
  (6.0 rad/s free, 63 % of it in 23 ms against 22 ms from I w0 / (N^2 tau_s)). A saturated 1 rad move
  takes 280 ms with the DC motor, 186 ms with a torque limit only.
- **Gear ratio (14):** N* = sqrt(J_load / J_rotor) = 91. Best ratio: 73 for 0.01 rad, 60 for 0.1 rad,
  38 for 1 rad, 28 for 3 rad; at N = 91 the 3 rad move takes 465 ms instead of 258 ms.
- **Encoder speed (15):** a 12-bit encoder gives 0.57 rad/s of speed noise at 1 kHz (formula 0.63);
  low-pass 200 -> 10 Hz trades it for 1 -> 15 ms of lag. A stiff PD (Kp 2000, Kd 40) holding still
  chatters 55 N·m unfiltered, 3.4 N·m at 10 Hz (but 10 % overshoot), 1.1 N·m with 17 bits.
- **IMU tilt (16):** near the centre of percussion the accelerometer says -4 deg when the tilt is +34 deg;
  the gyro's 0.02 rad/s bias drifts 23 deg in 20 s; the complementary filter (tau 1 s) gets 2.5 deg RMS.
- **Depth to points (17):** read as z-depth the floor is flat and the box tops exact (0.00 mm); read as
  a ray length the floor is off by up to 241 mm.
- **PD gains (18):** wn 20 rad/s: overshoot 37.1 / 4.4 % for zeta 0.3 / 0.7 (formula 37.2 / 4.6 %);
  `dampratio="0.7"` gives kv = 5.133 = 2 zeta sqrt(kp I).
- **PID (19):** PD sags 146 mrad (g/Kp 147), PID 0.01 mrad. Lifting from hanging with a 12 N·m motor,
  plain PID overshoots 627 mrad, with anti-windup 80 mrad.
- **Force from torques (20):** pressing to 20 N the estimate with the exact model is 19.90 N like the
  contact; a 10 % heavier model adds 5.2 N (5.0 N in free air).
- **Error budget (21) and friction (22):** computed torque on the 1 Hz sine: 2.1 mrad perfect; 100 Hz
  3.0, 14-bit encoder 7.4, model +10 % 8.3, 4 ms delay 20.1, friction 1 N·m 28.3, all 27.8 mrad.
  Friction identified at +-0.1 rad/s as 1.000 N·m; compensating it gives 1.7 mrad (half or 1.5x: 14 mrad).
