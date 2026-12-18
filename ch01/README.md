# Lecture 1: Robot Simulation Overview and MuJoCo Basics
[한국어](README.ko.md)

Example code for Lecture 1. Each script matches one or more slides. Run the scripts from this folder (`ch01`).

## Setup and running

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync
cd ch01
uv run 01_falling_box_viewer.py
```

- Run every script the same way: `uv run 02_model_and_data.py`, `uv run 05_analytic_check.py`, ...
- `python 01_falling_box_viewer.py` also works once the `.venv` made by `uv sync` is activated.
- macOS: viewer windows (`launch_passive`) need `mjpython`: `uv run mjpython 01_falling_box_viewer.py`.
- Linux server without a display: `MUJOCO_GL=egl uv run 04_save_video.py` (or a script with `--no-window`, e.g. `MUJOCO_GL=egl uv run 12_integrators.py --no-window`).
- Open the model file on its own in MuJoCo's viewer: `uv run python -m mujoco.viewer --mjcf=falling_box.xml`.

With pip:

```bash
pip install mujoco mediapy matplotlib numpy imageio-ffmpeg
```

Most scripts print their results to the terminal first, then open a MuJoCo viewer window, and after you close it a matplotlib plot. `--no-window` skips the windows (terminal output and saved files only). Outputs (videos, plots, saved XML, dataset) go to `outputs/`.

## Viewer keys

Scripts 02-12 step the physics themselves and handle these keys (the bottom-left panel of each window lists them):

| Key | Action |
|---|---|
| Space | pause / resume |
| Right arrow | one step while paused (03, 05-12; the step size is shown in the panel, in 11 it is one stage) |
| Backspace | reset: drop the boxes again / start again |
| Close window | continue the script (usually: show the matplotlib plot) |

- The side UI panels are hidden to leave room for the overlays; Tab (left) and Shift+Tab (right) show them again.
- Mouse (MuJoCo viewer): double-click to select a body, Ctrl + drag to push it.
- 02 has no Right arrow step. 12 adds Enter (switch h). 01 has no key callback (see its entry).

## Scripts

### `01_falling_box_viewer.py` · slides 33, 34
**Try:** `uv run 01_falling_box_viewer.py` (macOS: `uv run mjpython 01_falling_box_viewer.py`). Double-click the box to select it, Ctrl + drag to push it. Close the window to end.

- First simulation: the model as an MJCF string, compiled into an mjModel, stepped with `mj_step` and watched in `launch_passive`.
- The loop sleeps for the rest of each time step, so the box falls at real-time speed.
- Space does not pause here: the script steps the physics itself and has no key callback.

### `02_model_and_data.py` · slides 24, 25, 26, 29, 30
**Try:** Space pauses / resumes, Backspace drops the boxes again. Close the viewer to see the `.copy()` plot. `--no-window`: terminal output only (no windows).

- mjModel vs mjData, named access.
- NumPy views and `.copy()` (why: a view onto MuJoCo's memory, plain-NumPy comparison, slice vs single number, restoring a saved state).
- One model with many data, `mj_saveLastXML`.
- Writes `outputs/falling_box_saved.xml` and `outputs/copy_vs_view.png`.

**Window:** 3 boxes = 3 mjData sharing 1 mjModel, live model/data panels and a height plot; then the `.copy()` plot.

### `03_reading_state.py` · slides 27, 36
**Try:** press Space to pause, then Right arrow = one `mj_step`, checked by hand in the panel. Backspace drops the box again. Plays at 0.25x speed; `--speed 1` for real time. `--no-window`: terminal output only.

- Set options in `m.opt`, read `qpos`/`qvel` each step.
- Check one semi-implicit Euler step by hand.
- Writes `outputs/reading_state.png`.

**Window:** live `m.opt` and state panels, z and vz plots; then a z/vz/ncon plot.

### `04_save_video.py` · slides 33, 35
**Try:** nothing to press: no window. Linux server: `MUJOCO_GL=egl uv run 04_save_video.py`.

- Render frames with `mujoco.Renderer` at 30 Hz and write an MP4 (physics at 500 Hz, pictures at 30 Hz).
- Writes `outputs/falling_box.mp4`.

### `05_analytic_check.py` · slide 37
**Try:** Space pauses, Right arrow advances 2 ms while paused, Backspace drops the boxes again. Plays at 0.25x speed; `--speed 1` for real time. Close the viewer to see the comparison plot. `--no-window`: terminal output and saved plot only.

- Demo: compare with z(t) = z0 − ½gt².
- Change gravity and time step, measure the real-time factor.
- Writes `outputs/analytic_check.png`.

**Window:** the three experiments side by side (Earth h = 2 ms, Earth h = 20 ms, Moon) next to gold "formula" ghost boxes, live errors and impact plots; then the comparison plot.

### `06_design_check.py` · slides 9, 10
**Try:** Space pauses, Right arrow steps 2 ms while paused, Backspace starts again. Plays at 0.5x speed. Close the viewer to see the speed bar chart. `--no-window` for files and terminal only.

- Design verification: three arm designs checked for reach, collisions along the path, and peak shoulder torque (`mj_inverse`).
- Then a static CAD-style check vs the same move at four speeds.
- Writes `outputs/design_check.mp4`, `design_check.png`, `design_check_speed.png` and prints tables.

**Window:** the three designs doing the lift side by side (shelf turns red when hit, red ball = motor over its limit, red line = how far the hand stays short), a reach/collision/torque panel with the verdicts, a live torque-vs-limit plot; then the speed bar chart.

### `07_controller_tuning.py` · slide 11
**Try:** Space pauses, Right arrow steps 1 ms while paused, Backspace starts again. Close the viewer to see the angle plot. `--no-window` for files and terminal only.

- Controller development: one PD controller with three gains (too soft, tuned, too aggressive).
- 200 Hz loop with delay and torque limit.
- Writes `outputs/controller_tuning.mp4`, `controller_tuning.png`, `controller_tuning_frame.png` and prints a table.

**Window:** the three runs replayed side by side (red ghost = target) with live angle and torque plots against the ±12 N m limit and the verdicts; then the angle plot.

### `08_data_generation.py` · slide 12
**Try:** Space pauses, Right arrow steps 2 ms while paused, Backspace starts again. Close the viewer to see the scatter plot. `--no-window` for files and terminal only.

- Learning data: 16 sliding boxes in one scene.
- Then 2,000 experiments in seconds, checked against d = v²/(2μg) and saved as a dataset.
- Writes `outputs/data_generation.mp4`, `data_generation.png`, `data_generation_frame.png` and `sliding_dataset.npz`.

**Window:** the 16 boxes running live from above, with a ghost box at the textbook stop point, speed/friction labels, a sim-vs-formula panel and a live distance-vs-formula plot; then the scatter plot.

### `09_sim_to_real_gap.py` · slide 17
**Try:** Space pauses, Right arrow steps 1 ms while paused, Backspace starts again. Close the viewer to see the error/RMS figure. `--no-window` for files and terminal only.

- Why sim and real differ: the same controller on arms with model error, friction, sensor noise and latency.
- Writes `outputs/sim_to_real_gap.mp4`, `sim_to_real_gap.png`, `sim_to_real_gap_frame.png` and prints a table.

**Window:** the perfect arm, each effect and all four replayed side by side, with live tracking-error and RMS-error plots and an RMS panel (×factor vs simulation); then the error/RMS figure.

### `10_contact_is_binary.py` · slide 18
**Try:** Space pauses, Right arrow steps 10 ms while paused, Backspace runs again. Plays at 0.5x speed; `--speed 1` for real time. Close the viewer to see the plot. `--no-window` for files and terminal only.

- Contact is yes or no: the same arm and four effects must press a button at the top of each swing.
- 5.6° of error turns 20/20 presses into 3/20.
- Writes `outputs/contact_is_binary.mp4`, `contact_is_binary.png`, `contact_is_binary_frame.png` and prints a table.

**Window:** the six arms side by side; each button and lamp turns green or red per press, a panel counts the presses, and a live plot shows button travel against the 2-9 mm band; then the matplotlib plot.

### `11_inside_one_step.py` · slide 21
**Try:** the viewer opens **paused**. Press **Right arrow** to run one stage at a time (1: contact points, 2: force arrows, 3: new qvel/qpos); press **Space** to play the push at 0.25x (`--speed 1` for real time). Backspace goes back to the step before the hit. Closing the window ends the script (no plot). `--no-window` for terminal and saved PNG only.

- Inside one step: a 1R arm hits a box.
- Prints what collision detection, constraint solving and integration produced in that 2 ms step and renders the contact points and forces.
- Writes `outputs/inside_one_step.png`.

**Window:** opens paused just before that step. Right arrow runs one stage at a time: contact points (yellow) and depth, then force arrows (red) in N, then the new qvel and qpos (the panel shows old -> new). Space plays the push; live plots show contact forces and arm velocity.

### `12_integrators.py` · slide 28
**Try:** **Enter** switches h between 10 ms and 0.1 s and drops again. Space pauses, Right arrow (paused) takes one step of h, Backspace drops again. Plays at 0.25x speed; `--speed 1` for real time. Close the viewer to see the plots. `--no-window` for files and terminal only.

- The falling box with four integrators: the whole drop with h = 10 ms using MuJoCo's contact.
- Explicit Euler is stepped by our own loop with `mj_forward`; the others by MuJoCo's `Euler`, `implicit` and `RK4`.
- Compared against a reference run with h = 0.1 ms, rendered as a four-lane video.
- Writes `outputs/integrators_box_drop.mp4` and `integrators_box_drop.png`.
- The rest of the integrator story (first steps, a spring, strong damping) is in Lecture 3: `ch03/13_four_integrators.py`.

**Window:** all four dropped next to the h = 0.1 ms reference with gold boxes at the formula height; panels show error and sink, live plots show the error and the impact; then the matplotlib plot.

## Other files

| File | Slides | What it is |
|---|---|---|
| `viz.py` | – | Helper module for the viewer windows (not run directly): the `Keys` key callback (Space, Right arrow, Backspace), text panels, live plots, several models in one scene, and a fix so closing the window waits until it is gone. Same file as `ch02/viz.py` |
| `falling_box.xml` | 32, 34 | The falling-box model as an MJCF file (used by 02, 03, 04, 05, 12) |

## What to look for

### Demo (05)

- **Gravity:** the simulated fall time matches √(2·0.9/g) on Earth and on the Moon.
- **Time step:** in free fall the default semi-implicit Euler integrator has an error of exactly ½·g·h·t,
  so a 10× larger step gives a 10× larger error (3.9 mm vs 39 mm at t = 0.4 s; slide 28 shows all four integrators on this box; Lecture 3 explains why).
  The impact also changes: with h = 0.002 s the soft contact sinks in about 26 mm and recovers;
  with h = 0.02 s the box stops within one step. Lecture 3 explains and tunes this.
- **Real-time factor:** without rendering, the box runs hundreds to thousands of times faster than real time,
  and the factor scales with h.

### 1-1 demos (06-10)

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

### 1-2 demos (11, 12)

- **11 Inside one step:** at the first step of the hit, collision detection finds 6 contacts (tip-box 2,
  box-floor 4); constraint solving gives a 5.8 N push from the tip and 4.9 N of floor friction; integration
  slows the arm from 0.397 to 0.340 rad/s and starts the box moving, all within h = 2 ms.
- **12 Integrators (falling box):** with h = 10 ms and MuJoCo's contact, at t = 0.4 s explicit Euler is 19.6 mm above
  the formula, semi-implicit and implicit Euler 19.6 mm below, RK4 exact. At the impact explicit Euler sinks 71 mm and
  jumps 115 mm; semi-implicit (MuJoCo `Euler`) sinks 28 mm and rebounds 17 mm; MuJoCo `implicit` gives the same numbers
  as `Euler` (gravity only, no velocity-dependent force); RK4 sinks 29.5 mm with no rebound, like the h = 0.1 ms
  reference (30.1 mm). Our own Euler loop with the new velocity matches MuJoCo `Euler` to 0.0 m. The first steps with
  h = 0.1 s, a spring and strong damping are in Lecture 3 (`ch03/13_four_integrators.py`, slides 17-22).
