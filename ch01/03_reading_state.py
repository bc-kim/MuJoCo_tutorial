"""Lecture 1, slides 27 and 36: one call to mj_step, and reading the state.

Options live in the model (m.opt), results live in the data (d.qpos, ...).

The script prints everything to the terminal first, then opens two windows:
  1. MuJoCo viewer: the falling box with live panels for m.opt and for the
     state in d, and live plots of height z and velocity vz.
     Space pauses; while paused, the Right arrow calls mj_step ONCE and the
     panel compares MuJoCo's result with semi-implicit Euler by hand.
     Backspace drops the box again.
  2. Matplotlib: z, vz and the number of contacts over the first second.

Run:   python 03_reading_state.py
       python 03_reading_state.py --speed 1      (real time; default 0.25x)
       python 03_reading_state.py --no-window    (terminal output only)
macOS: mjpython 03_reading_state.py              (the viewer needs mjpython)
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

m.opt.timestep = 0.002               # h, in seconds
m.opt.gravity[:] = [0, 0, -9.81]

print("A free joint stores position (x, y, z) and a unit quaternion,")
print(f"so the box has {m.nq} numbers in qpos: {d.qpos}\n")

print(f"{'time [s]':>8}  {'z [m]':>7}  {'vz [m/s]':>8}  contacts")
history = {"t": [], "z": [], "vz": [], "ncon": []}   # kept for the plot
step = 0
while d.time < 1.0:
    mujoco.mj_step(m, d)
    step += 1
    z = d.qpos[2]                    # height of the box centre
    vz = d.qvel[2]                   # vertical velocity
    history["t"].append(d.time)
    history["z"].append(z)
    history["vz"].append(vz)
    history["ncon"].append(d.ncon)
    if step % 25 == 0:               # print every 25 steps = every 0.05 s
        print(f"{d.time:8.3f}  {z:7.4f}  {vz:8.4f}  {d.ncon}")

# The box rests on the floor when its centre is at its half-size, 0.1 m.
# A small penetration is expected: MuJoCo contacts are soft (Lecture 3).
print(f"\nFinal height {d.qpos[2]:.5f} m (box half-size 0.1 m)")
print(f"Final quaternion {np.round(d.qpos[3:], 6) + 0.0}  (still upright)")

# --------------------------------------------------------------------------
# Slide 27: what one mj_step does with the default semi-implicit Euler
#   v(t+h) = v(t) + h a(t)
#   q(t+h) = q(t) + h v(t+h)     <- uses the NEW velocity
# --------------------------------------------------------------------------
print("\n=== One step: our own two lines vs mj_step (box in free fall) ===")
mujoco.mj_resetData(m, d)
for _ in range(10):
    mujoco.mj_step(m, d)

h = m.opt.timestep
z0, v0 = d.qpos[2], d.qvel[2]
mujoco.mj_forward(m, d)             # computes the acceleration d.qacc
a0 = d.qacc[2]

v1_pred = v0 + h * a0
z1_pred = z0 + h * v1_pred
z1_explicit = z0 + h * v0          # explicit Euler would use the OLD velocity

mujoco.mj_step(m, d)
print(f"acceleration a      = {a0:.5f} m/s^2 (gravity)")
print(f"predicted  v(t+h)   = {v1_pred:.8f}   simulated = {d.qvel[2]:.8f}")
print(f"predicted  z(t+h)   = {z1_pred:.8f}   simulated = {d.qpos[2]:.8f}")
print(f"explicit Euler z    = {z1_explicit:.8f}   (old velocity: does not match)")


# ==========================================================================
# Windows: the same state, visible
# ==========================================================================
PLOT_T = 1.0          # time axis of the live plots [s]
KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259


def make_figure(title, ymin, ymax, rgb, ygrid=4):
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = "time [s]"
    fig.gridsize[:] = [5, ygrid]       # limits are rounded out to whole ticks
    fig.range[0] = [0, PLOT_T]
    fig.range[1] = [ymin, ymax]
    fig.figurergba[3] = 0.6
    fig.xformat = "%.1f"              # default "%.0f" shows 0, 0, 0, 1, 1
    fig.yformat = "%.1f"
    fig.linergb[0] = rgb
    return fig


def add_point(fig, t, y):
    n = fig.linepnt[0]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[0, 2 * n] = t
        fig.linedata[0, 2 * n + 1] = y
        fig.linepnt[0] = n + 1


def options_panel():
    labels = "m.opt  (options, in the model)\ntimestep  h\ngravity\nintegrator"
    values = "\n".join(["",
                        f"{m.opt.timestep} s",
                        np.array2string(m.opt.gravity, precision=2),
                        mujoco.mjtIntegrator(m.opt.integrator).name])
    return labels, values


def state_panel(dd):
    """Everything slide 36 reads, labelled entry by entry."""
    q, v = dd.qpos, dd.qvel
    fmt = dict(precision=3, suppress_small=True, floatmode="fixed")
    labels = ["d  (state, in the data)", "time",
              "qpos[0:3]  x y z", "qpos[3:7]  quaternion",
              "qvel[0:3]  linear", "qvel[3:6]  angular", "ncon  contacts"]
    values = ["", f"{dd.time:.3f} s",
              np.array2string(q[:3], **fmt), np.array2string(q[3:], **fmt),
              np.array2string(v[:3], **fmt), np.array2string(v[3:], **fmt),
              f"{dd.ncon}"]
    return "\n".join(labels), "\n".join(values)


def step_panel(check):
    """Semi-implicit Euler by hand vs MuJoCo, for the last single step."""
    if check is None:
        return ("one mj_step (slide 27)",
                "pause with Space, then press Right arrow")
    labels = ["one mj_step (slide 27)", "a = qacc[2]",
              "v+ = v + h a", "    MuJoCo qvel[2]",
              "z+ = z + h v+", "    MuJoCo qpos[2]"]
    values = ["", f"{check['a']:.5f} m/s^2",
              f"{check['v_pred']:.8f}", f"{check['v_sim']:.8f}",
              f"{check['z_pred']:.8f}", f"{check['z_sim']:.8f}"]
    return "\n".join(labels), "\n".join(values)


def show_viewer(speed: float):
    import mujoco.viewer

    dd = mujoco.MjData(m)
    fig_z = make_figure("height z [m]", 0.0, 1.0, (0.9, 0.4, 0.2), ygrid=3)
    fig_v = make_figure("velocity vz [m/s]", -5.0, 1.0, (0.2, 0.6, 1.0))
    state = {"paused": False, "single": 0, "reset": False, "check": None}

    # This script steps the physics itself, so the viewer's own Space and
    # Right arrow do nothing here. key_callback hands us the key presses.
    def on_key(keycode):
        if keycode == KEY_SPACE:
            state["paused"] = not state["paused"]
        elif keycode == KEY_RIGHT and state["paused"]:
            state["single"] += 1
        elif keycode == KEY_BACKSPACE:
            state["reset"] = True

    def one_step():
        """mj_step, then check it against semi-implicit Euler by hand.
        After mj_step, d.qacc still holds the acceleration that was used
        for this step, computed at the old state."""
        z_old, v_old = dd.qpos[2], dd.qvel[2]
        mujoco.mj_step(m, dd)
        a = dd.qacc[2]
        v_pred = v_old + m.opt.timestep * a
        state["check"] = dict(a=a, v_pred=v_pred, v_sim=dd.qvel[2],
                              z_pred=z_old + m.opt.timestep * v_pred,
                              z_sim=dd.qpos[2])
        if dd.time <= PLOT_T:
            add_point(fig_z, dd.time, dd.qpos[2])
            add_point(fig_v, dd.time, dd.qvel[2])

    steps_per_frame = 8
    frame_dt = steps_per_frame * m.opt.timestep / speed
    # The side UI panels are hidden to leave room for the overlays;
    # Tab and Shift+Tab show them again.
    with mujoco.viewer.launch_passive(m, dd, key_callback=on_key,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation = 3.0, -8
        v.cam.lookat[:] = [0, 0, 0.55]
        opt_text = options_panel()
        while v.is_running():
            frame_start = time.perf_counter()

            if state["reset"]:
                state["reset"] = False
                with v.lock():
                    mujoco.mj_resetData(m, dd)
                    mujoco.mj_forward(m, dd)
                fig_z.linepnt[0] = fig_v.linepnt[0] = 0
                state["check"] = None

            if not state["paused"]:
                for _ in range(steps_per_frame):
                    one_step()
            while state["single"] > 0:
                state["single"] -= 1
                one_step()
            v.sync()

            # Overlays must be set OUTSIDE v.lock(): they wait for the render
            # thread, which needs the same lock (calling them inside freezes).
            font = mujoco.mjtFontScale.mjFONTSCALE_150
            grid = mujoco.mjtGridPos
            status = "PAUSED" if state["paused"] else f"running {speed:g}x"
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (font, grid.mjGRID_TOPLEFT, *opt_text),
                (font, grid.mjGRID_TOPRIGHT, *state_panel(dd)),
                (font, grid.mjGRID_BOTTOMLEFT,
                 "\n".join([step_panel(state["check"])[0], "",
                            "Space", "Right arrow", "Backspace",
                            "Close window"]),
                 "\n".join([step_panel(state["check"])[1], "",
                            status, "one mj_step (when paused)",
                            "drop again", "show the plot"])),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                # vp.left is non-zero when a side UI panel is shown.
                w, hgt = vp.width // 4, vp.height // 4
                x = vp.left + vp.width - w
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures([
                    (mujoco.MjrRect(x, vp.bottom + hgt, w, hgt), fig_z),
                    (mujoco.MjrRect(x, vp.bottom, w, hgt), fig_v),
                ])

            remaining = frame_dt - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def show_plot(show: bool):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array(history["t"])
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
    axes[0].plot(t, history["z"], color="tab:orange")
    axes[0].axhline(0.1, color="gray", lw=0.8)
    axes[0].text(1.0, 0.12, "box half-size 0.1 m", color="gray", ha="right")
    axes[0].set(ylabel="z = qpos[2] [m]",
                title="Reading the state at every step (h = 2 ms)")
    axes[1].plot(t, history["vz"], color="tab:blue")
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set(ylabel="vz = qvel[2] [m/s]")
    axes[2].step(t, history["ncon"], where="post", color="tab:green")
    axes[2].set(ylabel="d.ncon", xlabel="time [s]")
    axes[2].set_yticks(range(0, max(history["ncon"]) + 1))
    fig.tight_layout()
    png = OUT / "reading_state.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()

    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
    show_plot(show=not args.no_window)
