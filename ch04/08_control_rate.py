"""Lecture 4, slide 13: control rate is not simulation rate.

Physics runs at 500 Hz (h = 2 ms). A real controller runs at its own rate
and holds its command between updates (zero-order hold). The slide's loop:

    n = round(1 / (f_ctrl * h))        # physics steps per control update
    while d.time < T:
        d.ctrl[:] = controller(d)
        mujoco.mj_step(m, d, nstep=n)

The same PD + gravity-compensation controller tracks a joint sine wave on the
torque-controlled Panda at 500, 250, 100, 50 and 20 Hz. Same gains each time.

Run:   python 08_control_rate.py           (saves a plot to outputs/)
       python 08_control_rate.py --show
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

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
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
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
        plt.show()


if __name__ == "__main__":
    main()
