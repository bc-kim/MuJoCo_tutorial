# Lecture 1: Robot Simulation Overview and MuJoCo Basics

Example code for Lecture 1. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `falling_box.xml` | 16, 18 | The falling-box model as an MJCF file |
| `01_falling_box_viewer.py` | 17, 18 | First simulation: step the model and watch it in `launch_passive` |
| `02_model_and_data.py` | 13, 15 | mjModel vs mjData, named access, NumPy views and `.copy()`, one model with many data, `mj_saveLastXML`. Then opens a viewer (3 boxes = 3 mjData sharing 1 mjModel, live model/data panels and height plot) and a `.copy()` plot; `--no-window` for terminal only |
| `03_reading_state.py` | 14, 19 | Set options in `m.opt`, read `qpos`/`qvel` each step, check one semi-implicit Euler step by hand. Then opens a viewer (live `m.opt` and state panels, z and vz plots; Space pauses, Right arrow = one `mj_step` checked by hand; 0.25x speed, `--speed 1` for real time) and a z/vz/ncon plot; `--no-window` for terminal only |
| `04_save_video.py` | 17, 20 | Render frames with `mujoco.Renderer` at 30 Hz and write an MP4, no window |
| `05_analytic_check.py` | 21 | Demo: compare with z(t) = z0 − ½gt², change gravity and time step, measure the real-time factor. Then opens a viewer with the three experiments side by side (Earth h = 2 ms, Earth h = 20 ms, Moon) next to gold "formula" ghost boxes, live errors and impact plots; and the comparison plot. `--no-window` for terminal only |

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
```

In the viewer: double-click to select a body, Ctrl + drag to push it, Space to pause.

## What to look for in the demo (05)

- **Gravity:** the simulated fall time matches √(2·0.9/g) on Earth and on the Moon.
- **Time step:** in free fall the default semi-implicit Euler integrator has an error of exactly ½·g·h·t,
  so a 10× larger step gives a 10× larger error (3.9 mm vs 39 mm at t = 0.4 s).
  The impact also changes: with h = 0.002 s the soft contact sinks in about 26 mm and recovers;
  with h = 0.02 s the box stops within one step. Lecture 3 explains and tunes this.
- **Real-time factor:** without rendering, the box runs hundreds to thousands of times faster than real time,
  and the factor scales with h.
