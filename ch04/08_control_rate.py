"""Lecture 4, slide 24: control rate is not simulation rate.

Physics runs at 500 Hz (h = 2 ms). A real controller runs at its own rate
and holds its command between updates (zero-order hold). The slide's loop:

    n = round(1 / (f_ctrl * h))        # physics steps per control update
    while d.time < T:
        d.ctrl[:] = controller(d)
        mujoco.mj_step(m, d, nstep=n)

The same PD + gravity-compensation controller tracks a joint sine wave on the
torque-controlled Panda at 500, 250, 100, 50 and 20 Hz. Same gains each time.

After the table a MuJoCo viewer runs the five rates side by side (five mjData
of one mjModel), each with a white ghost of the reference pose:
  red 500 Hz, blue 250 Hz, green 100 Hz, gold 50 Hz, purple 20 Hz
The panel shows the live and RMS error per rate, the plot log10 |q* - q|.
Then the matplotlib plot opens. Space pauses, Right arrow steps 2 ms,
Backspace restarts.

Run:   python 08_control_rate.py               (viewer, then the plot)
       python 08_control_rate.py --no-window   (terminal + saved plot only)
macOS: mjpython 08_control_rate.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, load_panda_torque

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

KP = np.array([400, 400, 400, 400, 100, 100, 40], dtype=float)  # N*m/rad
KD = np.array([40, 40, 40, 40, 10, 10, 4], dtype=float)         # N*m*s/rad
AMP = np.array([0.3, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3])              # rad
FREQ = 0.5                                                        # Hz
T = 4.0


def reference(t):
    """Joint-space sine wave around the home pose: q*, qdot*."""
    w = 2 * np.pi * FREQ
    return Q_HOME + AMP * np.sin(w * t), AMP * w * np.cos(w * t)


def controller(d):
    q_des, qd_des = reference(d.time)
    return KP * (q_des - d.qpos) + KD * (qd_des - d.qvel) + d.qfrc_bias


def run(f_ctrl):
    m, d = load_panda_torque()
    h = m.opt.timestep                       # 0.002 s
    n = round(1 / (f_ctrl * h))              # steps per update
    ts, errs = [], []
    # Loop on a step count, not d.time: if the loop goes unstable MuJoCo
    # resets mjData (time back to 0) and `while d.time < T` would never end.
    for _ in range(int(round(T / (n * h)))):
        d.ctrl[:] = controller(d)            # computed once, held for n steps
        mujoco.mj_step(m, d, nstep=n)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return n, np.array(ts), np.array(errs), True
        ts.append(d.time)
        errs.append(np.linalg.norm(reference(d.time)[0] - d.qpos))
    return n, np.array(ts), np.array(errs), False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"PD + gravity compensation, sine {FREQ} Hz, physics at 500 Hz")
    print(f"{'f_ctrl':>7} {'n steps':>7} {'RMS |e| [rad]':>14} {'max |e| [rad]':>14}")
    fig, ax = plt.subplots(figsize=(8, 4))
    for f in [500, 250, 100, 50, 20]:
        n, ts, errs, diverged = run(f)
        if diverged:
            print(f"{f:5d} Hz {n:7d}   diverged at t = {ts[-1] if len(ts) else 0:.2f} s")
            continue
        rms = np.sqrt(np.mean(errs[ts > 1.0] ** 2))
        print(f"{f:5d} Hz {n:7d} {rms:14.4f} {errs.max():14.4f}")
        ax.semilogy(ts, errs, label=f"{f} Hz (n = {n})")
    print("Same gains: slower updates track worse, and at some rate the held")
    print("command makes the loop oscillate. Testing only at 500 Hz would hide it.")

    ax.set(xlabel="time [s]", ylabel="|q* - q| [rad]",
           title="Same controller, different control rates (zero-order hold)")
    ax.legend()
    fig.tight_layout()
    png = OUT / "control_rate.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: the five control rates side by side
# ==========================================================================
RATES = [500, 250, 100, 50, 20]
T_VIEW = 8.0


def show_viewer(speed):
    m, d0 = load_panda_torque()
    h = m.opt.timestep
    worlds = [dict(f=f, n=round(1 / (f * h)), d=d0 if k == 0 else mujoco.MjData(m),
                   off=np.array([0, 0.9 * k, 0]), rgb=lv.COLORS[k], e2=[0.0, 0],
                   diverged=None)
              for k, f in enumerate(RATES)]
    ghost = mujoco.MjData(m)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    clock = {"k": 0}
    paint = [i for i in range(m.ngeom) if m.geom_group[i] < 3 and m.geom_bodyid[i] > 0]
    m.geom_matid[paint] = -1
    m.geom_rgba[paint] = (*lv.COLORS[0], 1)          # the viewer's own arm: red

    f_e = lv.make_figure("log10 |q* - q| [rad]", [0, T_VIEW],
                         [-3, 1], [(f"{w['f']} Hz", w["rgb"]) for w in worlds],
                         yformat="%.0f")

    def reset():
        for w in worlds:
            mujoco.mj_resetData(m, w["d"])
            w["d"].qpos[:] = Q_HOME
            mujoco.mj_forward(m, w["d"])
            w["e2"], w["diverged"] = [0.0, 0], None
        clock["k"] = 0
        lv.clear(f_e)

    def tick():
        k = clock["k"]
        for w in worlds:
            d = w["d"]
            if w["diverged"] is not None:
                continue
            if k % w["n"] == 0:
                d.ctrl[:] = controller(d)              # held for n steps (ZOH)
            mujoco.mj_step(m, d)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                w["diverged"] = (k + 1) * h
            e = np.linalg.norm(reference(d.time)[0] - d.qpos)
            if d.time > 1.0:
                w["e2"][0] += e * e
                w["e2"][1] += 1
            w["e"] = e
        clock["k"] = k + 1
        if (k + 1) % 5 == 0:
            for i, w in enumerate(worlds):
                if w["diverged"] is None:
                    lv.add_point(f_e, i, (k + 1) * h, np.log10(max(w["e"], 1e-3)))

    def draw(scn):
        t = clock["k"] * h
        ghost.qpos[:] = reference(t)[0]
        mujoco.mj_forward(m, ghost)
        for k, w in enumerate(worlds):
            if k > 0:
                lv.add_world(scn, m, w["d"], opt, pert, offset=w["off"], rgba=w["rgb"])
            lv.add_world(scn, m, ghost, opt, pert, offset=w["off"],
                         rgba=(1.0, 1.0, 1.0, 0.3))      # white ghost: reference
            lv.add_label(scn, w["off"] + [0.45, 0.15, 0.0],
                         f"{w['f']} Hz" + ("  DIVERGED" if w["diverged"] else ""))

    def panel():
        labels = [f"t = {clock['k'] * h:.2f} s", *[f"{w['f']:3d} Hz" for w in worlds]]
        values = ["n steps   |e| now   RMS |e| (t > 1 s)"]
        for w in worlds:
            rms = np.sqrt(w["e2"][0] / w["e2"][1]) if w["e2"][1] else float("nan")
            values.append(f"{w['n']:5d}   {w.get('e', 0):8.3f}   {rms:8.3f} rad")
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 4.2, -12, 180
        cam.lookat[:] = [0.3, 2.1, 0.45]

    lv.run(m, d0, tick=tick, reset=reset, sim_dt=h, speed=speed, draw=draw,
           panels=panel, plots=lambda: [f_e], camera=camera,
           finished=lambda: clock["k"] * h >= T_VIEW - 1e-9)


if __name__ == "__main__":
    main()
