# Lecture 1: Robot Simulation Overview and MuJoCo Basics
[한국어](README.ko.md)

Example code for Lecture 1. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `06_design_check.py` | 9, 10 | Design verification: three arm designs checked for reach, collisions along the path, and peak shoulder torque (`mj_inverse`); then a static CAD-style check vs the same move at four speeds. Then opens a viewer with the three designs doing the lift side by side (shelf turns red when hit, red ball = motor over its limit, red line = how far the hand stays short), a reach/collision/torque panel with the verdicts, a live torque-vs-limit plot, and the speed bar chart. `--no-window` for files and terminal only |
| `07_controller_tuning.py` | 11 | Controller development: one PD controller with three gains (too soft, tuned, too aggressive), 200 Hz loop with delay and torque limit. Then opens a viewer replaying the three runs side by side (red ghost = target) with live angle and torque plots against the ±12 N m limit and the verdicts, and the angle plot. `--no-window` for files and terminal only |
| `08_data_generation.py` | 12 | Learning data: 16 sliding boxes in one scene, then 2,000 experiments in seconds, checked against d = v²/(2μg) and saved as a dataset. Then opens a viewer running the 16 boxes live from above, with a ghost box at the textbook stop point, speed/friction labels, a sim-vs-formula panel and a live distance-vs-formula plot, and the scatter plot. `--no-window` for files and terminal only |
| `09_sim_to_real_gap.py` | 17 | Why sim and real differ: the same controller on arms with model error, friction, sensor noise and latency. Then opens a viewer replaying the perfect arm, each effect and all four side by side, with live tracking-error and RMS-error plots and an RMS panel (×factor vs simulation), and the error/RMS figure. `--no-window` for files and terminal only |
| `10_contact_is_binary.py` | 18 | Contact is yes or no: the same arm and four effects must press a button at the top of each swing; 5.6° of error turns 20/20 presses into 3/20. Then a viewer runs the six arms side by side: each button and lamp turns green or red per press, a panel counts the presses, and a live plot shows button travel against the 2-9 mm band; then the matplotlib plot. `--no-window` for files and terminal only |
| `11_inside_one_step.py` | 21 | Inside one step: a 1R arm hits a box; prints what collision detection, constraint solving and integration produced in that 2 ms step and renders the contact points and forces. Then a viewer opens paused just before that step: Right arrow runs one stage at a time (contact points and depth, then force arrows in N, then the new qvel and qpos), Space plays the push, live plots show contact forces and arm velocity. `--no-window` for files and terminal only |
| `12_integrators.py` | 28 | The falling box with four integrators: the whole drop with h = 10 ms using MuJoCo's contact (explicit Euler stepped by our own loop with `mj_forward`, the others by MuJoCo's `Euler`, `implicit` and `RK4`) against a reference run with h = 0.1 ms, rendered as a four-lane video. Writes `outputs/integrators_box_drop.mp4` and `integrators_box_drop.png`. Then a viewer drops all four next to the h = 0.1 ms reference with gold boxes at the formula height; panels show error and sink, live plots show the error and the impact, Enter switches h between 10 ms and 0.1 s; then the matplotlib plot. `--no-window` for files and terminal only. The rest of the integrator story (first steps, a spring, strong damping) is in Lecture 3: `ch03/13_four_integrators.py` |
| `falling_box.xml` | 32, 34 | The falling-box model as an MJCF file |
| `01_falling_box_viewer.py` | 33, 34 | First simulation: step the model and watch it in `launch_passive` |
| `02_model_and_data.py` | 24, 25, 26, 29, 30 | mjModel vs mjData, named access, NumPy views and `.copy()` (why: a view onto MuJoCo's memory, plain-NumPy comparison, slice vs single number, restoring a saved state), one model with many data, `mj_saveLastXML`. Then opens a viewer (3 boxes = 3 mjData sharing 1 mjModel, live model/data panels and height plot) and a `.copy()` plot; `--no-window` for terminal only |
| `03_reading_state.py` | 27, 36 | Set options in `m.opt`, read `qpos`/`qvel` each step, check one semi-implicit Euler step by hand. Then opens a viewer (live `m.opt` and state panels, z and vz plots; Space pauses, Right arrow = one `mj_step` checked by hand; 0.25x speed, `--speed 1` for real time) and a z/vz/ncon plot; `--no-window` for terminal only |
| `04_save_video.py` | 33, 35 | Render frames with `mujoco.Renderer` at 30 Hz and write an MP4, no window |
| `05_analytic_check.py` | 37 | Demo: compare with z(t) = z0 − ½gt², change gravity and time step, measure the real-time factor. Then opens a viewer with the three experiments side by side (Earth h = 2 ms, Earth h = 20 ms, Moon) next to gold "formula" ghost boxes, live errors and impact plots; and the comparison plot. `--no-window` for terminal only |

Outputs (video, plot, saved XML) go to `outputs/`.

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync
cd ch01
uv run python 05_analytic_check.py
```

With pip:

```bash
pip install mujoco mediapy matplotlib numpy imageio-ffmpeg
```

## Running

```bash
python -m mujoco.viewer --mjcf=falling_box.xml   # open the model in the viewer
python 01_falling_box_viewer.py                  # macOS: mjpython 01_falling_box_viewer.py
python 02_model_and_data.py
python 03_reading_state.py
python 04_save_video.py                          # Linux server: MUJOCO_GL=egl python 04_save_video.py
python 05_analytic_check.py --show
python 06_design_check.py                        # 1-1 demos: each writes a video and a plot to outputs/
python 07_controller_tuning.py
python 08_data_generation.py
python 09_sim_to_real_gap.py
python 10_contact_is_binary.py
python 11_inside_one_step.py                     # 1-2: one step of a 1R arm hitting a box
python 12_integrators.py                         # 1-2: the falling box with four integrators
```

In the viewer: double-click to select a body, Ctrl + drag to push it, Space to pause.

## What to look for in the demo (05)

- **Gravity:** the simulated fall time matches √(2·0.9/g) on Earth and on the Moon.
- **Time step:** in free fall the default semi-implicit Euler integrator has an error of exactly ½·g·h·t,
  so a 10× larger step gives a 10× larger error (3.9 mm vs 39 mm at t = 0.4 s; slide 28 shows all four integrators on this box; Lecture 3 explains why).
  The impact also changes: with h = 0.002 s the soft contact sinks in about 26 mm and recovers;
  with h = 0.02 s the box stops within one step. Lecture 3 explains and tunes this.
- **Real-time factor:** without rendering, the box runs hundreds to thousands of times faster than real time,
  and the factor scales with h.

## What to look for in the 1-1 demos (06-10)

- **06 Design check:** design A is 9 cm short, B passes with a 15 N·m motor (peak 12.1 N·m),
  C reaches but hits the shelf and needs 20 N·m. Longer links are not automatically better.
  Why not just CAD? A static check (gravity at the worst pose) gives 12.8 N·m for design B; the same
  path done in 0.7 s needs 23.3 N·m and in 0.5 s 45.7 N·m (`outputs/design_check_speed.png`).
- **07 Controller tuning:** too little gain sags 30° under gravity; too much gain with little damping,
  plus one sample of delay, swings against the torque limit. On hardware that run breaks a gearbox.
- **08 Data generation:** 2,000 runs take a few seconds and agree with the textbook formula
  (median difference about 0.4 %), so the data can be trusted for learning.
- **09 Sim-to-real gap:** each effect alone is small; noise and delay hurt most, and all four together
  make the tracking error about 20 times larger than in the model.
- **10 Contact is binary:** the same arm must press a button (2-9 mm of travel counts). Model error and
  joint friction still press it 20/20 times; sensor noise 6/20, latency 4/20 (slams the end stop), all
  four 3/20. 5.6° at the end of a 0.45 m arm is about 44 mm.

## What to look for in the 1-2 demos (11, 12)

- **11 Inside one step:** at the first step of the hit, collision detection finds 6 contacts (tip-box 2,
  box-floor 4); constraint solving gives a 5.8 N push from the tip and 4.9 N of floor friction; integration
  slows the arm from 0.397 to 0.340 rad/s and starts the box moving, all within h = 2 ms.
- **12 Integrators (falling box):** with h = 10 ms and MuJoCo's contact, at t = 0.4 s explicit Euler is 19.6 mm above
  the formula, semi-implicit and implicit Euler 19.6 mm below, RK4 exact. At the impact explicit Euler sinks 71 mm and
  jumps 115 mm; semi-implicit (MuJoCo `Euler`) sinks 28 mm and rebounds 17 mm; MuJoCo `implicit` gives the same numbers
  as `Euler` (gravity only, no velocity-dependent force); RK4 sinks 29.5 mm with no rebound, like the h = 0.1 ms
  reference (30.1 mm). Our own Euler loop with the new velocity matches MuJoCo `Euler` to 0.0 m. The first steps with
  h = 0.1 s, a spring and strong damping are in Lecture 3 (`ch03/13_four_integrators.py`, slides 17-22).
