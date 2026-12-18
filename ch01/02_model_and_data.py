"""Lecture 1, slides 24-26, 29 and 30: mjModel, mjData and the Python bindings.

  mjModel  what the robot is      constant while the simulation runs
  mjData   where the robot is now changes at every step

The script prints everything to the terminal first, then opens two windows:
  1. MuJoCo viewer: three boxes = three mjData sharing ONE mjModel. Text
     panels show the model (constant) and the data (changing) live, and a
     plot shows the height of each box.
     Space pauses / resumes, Backspace drops the boxes again.
  2. Matplotlib: why you must .copy() arrays before storing them.

Run:   python 02_model_and_data.py
       python 02_model_and_data.py --no-window   (terminal output only)
macOS: mjpython 02_model_and_data.py             (the viewer needs mjpython)
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

import viz  # noqa: F401  (closing the viewer window waits until it is gone)

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. mjModel: the constant description (slides 24-25)
# --------------------------------------------------------------------------
print("=== mjModel: what the robot is ===")
print(f"nq (position coordinates) = {m.nq}")  # 7: x, y, z + quaternion
print(f"nv (velocity coordinates) = {m.nv}")  # 6: linear + angular velocity
print(f"nbody = {m.nbody} (body 0 is always the world)")
print(f"body_mass     = {m.body_mass}")
print(f"body_inertia  =\n{m.body_inertia}")
print(f"geom_size     =\n{m.geom_size}")
print(f"geom_friction =\n{m.geom_friction}")
print(f"opt.timestep  = {m.opt.timestep}")
print(f"opt.gravity   = {m.opt.gravity}")

# --------------------------------------------------------------------------
# 2. mjData: the changing state (slides 24 and 26)
# --------------------------------------------------------------------------
print("\n=== mjData: where the robot is now ===")
print(f"time = {d.time}")
print(f"qpos = {d.qpos}   <- 3 positions + unit quaternion (w, x, y, z)")
print(f"qvel = {d.qvel}")
print(f"ctrl = {d.ctrl}   <- empty: this model has no actuators")

# xpos (world position of each body) is computed, not stored in qpos.
# Right after MjData(m) it is still zero; mj_forward computes it.
print(f"xpos before mj_forward =\n{d.xpos}")
mujoco.mj_forward(m, d)
print(f"xpos after  mj_forward =\n{d.xpos}")

# --------------------------------------------------------------------------
# 3. Named access: no index bookkeeping (slide 29)
# --------------------------------------------------------------------------
print("\n=== Named access ===")
print(f'd.body("box").xpos       = {d.body("box").xpos}')
print(f'd.body("box").xquat      = {d.body("box").xquat}')
print(f'd.joint("box_free").qpos = {d.joint("box_free").qpos}')
print(f'm.geom("floor").friction = {m.geom("floor").friction}')
print(f'm.body("box").mass       = {m.body("box").mass}')

# --------------------------------------------------------------------------
# 4. NumPy views share memory with the C engine (slides 29-30)
# --------------------------------------------------------------------------
print("\n=== NumPy views share memory ===")
mujoco.mj_resetData(m, d)

wrong, right = [], []
for _ in range(3):
    mujoco.mj_step(m, d)
    wrong.append(d.qpos)         # stores a view: all entries will be the same
    right.append(d.qpos.copy())  # stores a snapshot of this step

print("Without .copy(), every stored z is the latest one:",
      [f"{q[2]:.6f}" for q in wrong])
print("With    .copy(), each step keeps its own z:       ",
      [f"{q[2]:.6f}" for q in right])
# Each entry is the whole qpos (7 numbers: x, y, z, quaternion), not one number.
# The wrong list holds one array three times: d.qpos itself (slide 30).
print("wrong[0] is wrong[1] is wrong[2] is d.qpos:", wrong[0] is wrong[1] is wrong[2] is d.qpos)
for i in range(3):
    print(f"  wrong[{i}] = {np.round(wrong[i], 6)}    right[{i}] = {np.round(right[i], 6)}")

# Why: d.qpos is not a copy of the numbers. It is a window onto MuJoCo's own
# memory, which mj_step overwrites in place (slide 30).
a = np.array([1.0, 2.0, 3.0])
b = a                            # a second name for the SAME array
c = a.copy()                     # a new array with its own memory
b[0] = 100.0
print(f"plain NumPy: after b[0] = 100 -> a = {a}, b = {b}, c = {c}")

addr = d.qpos.ctypes.data        # where the numbers live
mujoco.mj_step(m, d)
print(f"d.qpos owns its memory: {d.qpos.flags['OWNDATA']}; "
      f"same address after mj_step: {d.qpos.ctypes.data == addr}")

z_one = d.qpos[2]                # one number: copied out as a float
z_slice = d.qpos[0:3]            # a slice: still a window
mujoco.mj_step(m, d)
print(f"one number kept {z_one:.6f}; the slice now shows {z_slice[2]:.6f}")

saved_view, saved_copy = d.qpos, d.qpos.copy()
for _ in range(50):
    mujoco.mj_step(m, d)
d.qpos[:] = saved_view           # same memory: restores nothing
print(f"restore from the view: z = {d.qpos[2]:.4f}")
d.qpos[:] = saved_copy
print(f"restore from the copy: z = {d.qpos[2]:.4f}")

# Writing into the arrays changes the simulation directly.
d.qpos[2] = 2.0                  # lift the box to 2 m
d.qvel[:] = 0.0
mujoco.mj_forward(m, d)
print(f'After writing qpos[2] = 2.0: d.body("box").xpos = {d.body("box").xpos}')

# --------------------------------------------------------------------------
# 5. One model, many data objects (the idea behind parallel simulation)
# --------------------------------------------------------------------------
print("\n=== One mjModel, several mjData ===")
datas = [mujoco.MjData(m) for _ in range(3)]
for i, di in enumerate(datas):
    di.qpos[2] = 1.0 + i         # start each box at a different height
for _ in range(100):
    for di in datas:
        mujoco.mj_step(m, di)
for i, di in enumerate(datas):
    print(f"data {i}: t = {di.time:.3f} s, z = {di.qpos[2]:.4f} m")

# --------------------------------------------------------------------------
# 6. Save what you built (slide 29)
# --------------------------------------------------------------------------
out = OUT / "falling_box_saved.xml"
mujoco.mj_saveLastXML(str(out), m)
print(f"\nSaved the loaded model as MJCF: {out}")


# ==========================================================================
# Windows: the same ideas, visible
# ==========================================================================
# data 0 starts at the model default (x = 0, z = 1), so the viewer's own
# Backspace reset of data 0 puts it exactly where our reset does.
X_OFFSETS = [0.0, 0.45, 0.9]     # place the three boxes side by side
HEIGHTS = [1.0, 2.0, 3.0]        # and drop them from different heights
COLORS = [(0.8, 0.3, 0.2), (0.2, 0.5, 0.9), (0.2, 0.7, 0.3)]  # red/blue/green
RESET_AFTER = 3.0                # length of the height plot's time axis [s]


def reset_boxes(datas):
    for di, x, z in zip(datas, X_OFFSETS, HEIGHTS):
        mujoco.mj_resetData(m, di)
        di.qpos[0] = x
        di.qpos[2] = z
        mujoco.mj_forward(m, di)


def model_panel():
    """Left column labels and right column values for the mjModel box."""
    labels = "\n".join(["mjModel  (constant)", "nq, nv", "nbody",
                        "body_mass[box]", "geom_size[box]", "opt.timestep",
                        "opt.gravity"])
    values = "\n".join(["",
                        f"{m.nq}, {m.nv}",
                        f"{m.nbody}",
                        f"{m.body('box').mass[0]:.2f} kg",
                        np.array2string(m.geom("box_geom").size, precision=2),
                        f"{m.opt.timestep} s",
                        np.array2string(m.opt.gravity, precision=2)])
    return labels, values


def data_panel(datas):
    """mjData box: the full state of the red box, plus z of all three."""
    d0 = datas[0]
    fmt = dict(precision=3, suppress_small=True, floatmode="fixed")
    labels = ["mjData  (changing)", "time", "qpos[0:3]", "qpos[3:7]",
              "qvel[0:3]", "xpos[box]", "ncon"]
    values = ["red box = data 0",
              f"{d0.time:.3f} s",
              np.array2string(d0.qpos[:3], **fmt),
              np.array2string(d0.qpos[3:], **fmt),
              np.array2string(d0.qvel[:3], **fmt),
              np.array2string(d0.body("box").xpos, **fmt),
              f"{d0.ncon}"]
    for i, (di, name) in enumerate(zip(datas, ["red", "blue", "green"])):
        labels.append(f"z  data {i} ({name})")
        values.append(f"{di.qpos[2]:.3f} m")
    return "\n".join(labels), "\n".join(values)


def make_height_figure():
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = "box height z [m]"
    fig.xlabel = "time [s]"
    fig.flg_legend = 1
    fig.gridsize[:] = [4, 4]
    fig.range[0] = [0, RESET_AFTER]   # fixed x axis: one drop
    fig.range[1] = [0, 3]             # fixed y axis; MjvFigure rounds limits out to whole ticks
    fig.figurergba[3] = 0.6           # semi-transparent background
    fig.xformat = "%.1f"              # default "%.0f" rounds the ticks
    fig.yformat = "%.1f"
    for i, (rgb, name) in enumerate(zip(COLORS, ["data 0", "data 1", "data 2"])):
        fig.linergb[i] = rgb
        fig.linename[i] = name
    return fig


def add_point(fig, line, t, z):
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[line, 2 * n] = t
        fig.linedata[line, 2 * n + 1] = z
        fig.linepnt[line] = n + 1


def show_viewer():
    """Three mjData sharing one mjModel, with live model and data panels."""
    import mujoco.viewer

    datas = [mujoco.MjData(m) for _ in range(3)]
    reset_boxes(datas)
    fig = make_height_figure()

    # This script steps the physics itself, so the viewer's own Space (pause)
    # does nothing here. key_callback hands us the key presses instead.
    state = {"paused": False, "reset": False}

    def on_key(keycode):
        if keycode == 32:            # Space: pause / resume
            state["paused"] = not state["paused"]
        elif keycode == 259:         # Backspace: drop the boxes again
            state["reset"] = True

    # The viewer draws datas[0] (the red box). The other two are added to the
    # scene by hand each frame with mjv_addGeoms, in their own colours.
    m.geom_rgba[m.geom("box_geom").id, :3] = COLORS[0]
    # The side UI panels are hidden to leave room for the overlays;
    # Tab and Shift+Tab show them again.
    with mujoco.viewer.launch_passive(m, datas[0], key_callback=on_key,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation = 5.0, -12
        v.cam.lookat[:] = [0.45, 0, 1.2]
        model_text = model_panel()
        step = 0
        while v.is_running():
            frame_start = time.perf_counter()

            if state["reset"]:
                state["reset"] = False
                with v.lock():
                    reset_boxes(datas)
                fig.linepnt[:] = 0
                step = 0

            # Step all three worlds with the SAME model, about 1/60 s each.
            # The boxes fall once and come to rest; nothing restarts by itself.
            if not state["paused"]:
                for _ in range(8):
                    for di in datas:
                        mujoco.mj_step(m, di)
                    step += 1
                    if step % 10 == 0 and datas[0].time <= RESET_AFTER:
                        for i, di in enumerate(datas):
                            add_point(fig, i, di.time, di.qpos[2])

            with v.lock():
                v.user_scn.ngeom = 0
                for di, rgb in zip(datas[1:], COLORS[1:]):
                    start = v.user_scn.ngeom
                    mujoco.mjv_addGeoms(m, di, v.opt, v.perturb,
                                        mujoco.mjtCatBit.mjCAT_DYNAMIC,
                                        v.user_scn)
                    for g in range(start, v.user_scn.ngeom):
                        v.user_scn.geoms[g].rgba[:3] = rgb
            v.sync()

            # Text and figure overlays. These must be called OUTSIDE v.lock():
            # they wait for the render thread, which needs the same lock, so
            # calling them inside it freezes the viewer (deadlock).
            font = mujoco.mjtFontScale.mjFONTSCALE_150
            grid = mujoco.mjtGridPos
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (font, grid.mjGRID_TOPLEFT, *model_text),
                (font, grid.mjGRID_TOPRIGHT, *data_panel(datas)),
                (font, grid.mjGRID_BOTTOMLEFT,
                 "3 boxes = 3 mjData, 1 shared mjModel\n"
                 "Space\nBackspace\nClose window",
                 ("PAUSED" if state["paused"] else "running") + "\n"
                 "pause / resume\ndrop again\nshow the .copy() plot"),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                # vp.left is non-zero when a side UI panel is shown.
                w, h = vp.width // 4, vp.height // 4
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures((mujoco.MjrRect(vp.left + vp.width - w,
                                              vp.bottom, w, h), fig))

            # Run at roughly real time: 8 steps x 2 ms = 16 ms per frame.
            remaining = 8 * m.opt.timestep - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def show_copy_plot(show: bool):
    """Plot what you get when you store d.qpos with and without .copy()."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dd = mujoco.MjData(m)
    times, views, copies = [], [], []
    while dd.time < 0.4:
        mujoco.mj_step(m, dd)
        times.append(dd.time)
        views.append(dd.qpos)          # every entry points at the same memory
        copies.append(dd.qpos.copy())  # independent snapshots
    z_views = [q[2] for q in views]
    z_copies = [q[2] for q in copies]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(times, z_copies, lw=2, label="states.append(d.qpos.copy())")
    ax.plot(times, z_views, "--", lw=2,
            label="states.append(d.qpos)   <- all the same!")
    ax.set(xlabel="time [s]", ylabel="stored z [m]",
           title="NumPy views share memory: copy before storing")
    ax.legend()
    fig.tight_layout()
    png = OUT / "copy_vs_view.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    args = parser.parse_args()

    if not args.no_window:
        print("\nOpening the viewer: close it to see the .copy() plot.")
        show_viewer()
    show_copy_plot(show=not args.no_window)
