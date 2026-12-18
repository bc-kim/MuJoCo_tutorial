"""Lecture 4, slide 37: demo 3, an error budget for computed torque.

Demo 1 (slide 35) ran computed torque with everything perfect: the state
read exactly at every 2 ms step, and the controller's model identical to the
robot. A real controller has none of that. Here the same controller and the
same fast (1 Hz) sine run with one imperfection at a time, then all at once:

  rate 100 Hz      ctrl computed every 10 ms and held (slide 24)
  encoder          14-bit encoders (16384 counts per turn); speed from the
                   difference, low-pass 50 Hz (slide 18)
  delay 4 ms       the controller sees the state of two steps ago
  model +10 %      links 10 % heavier in the controller's model (slide 35)
  friction 1 N m   frictionloss on every joint of the robot, not in the model

Each row reports the RMS joint error (norm over the 7 joints, after 1 s).

Printed: the budget. Saved: outputs/21_error_budget.png. Then the plot window.

Run:   python 21_error_budget.py
       python 21_error_budget.py --no-window   (terminal + PNG only)
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

_spec = importlib.util.spec_from_file_location("cmp", HERE / "10_compare_controllers.py")
cmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp)          # reference(), make_models(), gains of demo 1

F_HZ, T, T_SKIP = 1.0, 5.0, 1.0
CASES = {
    "perfect (demo 1)": {},
    "rate 100 Hz": {"hold": 5},
    "14-bit encoder": {"counts": 2 ** 14},
    "delay 4 ms": {"delay": 2},
    "model +10 %": {"mass": 1.1},
    "friction 1 N m": {"friction": 1.0},
    "all of them": {"hold": 5, "counts": 2 ** 14, "delay": 2, "mass": 1.1, "friction": 1.0},
}


def run(hold=1, counts=None, delay=0, mass=1.0, friction=0.0):
    m, mc = cmp.make_models(mass)
    m.dof_frictionloss[:] += friction
    d, dc = mujoco.MjData(m), mujoco.MjData(mc)
    q0, qd0, _ = cmp.reference(0.0, F_HZ)
    d.qpos[:], d.qvel[:] = q0, qd0
    M = np.zeros((m.nv, m.nv))
    h = m.opt.timestep
    alpha = 1 - np.exp(-2 * np.pi * 50.0 * h)
    history = []                          # measured (q, v) per step, for the delay
    q_prev, v_hat = None, qd0.copy()
    errs, k = [], 0
    while d.time < T - 1e-12:
        if counts is None:
            q_meas, v_meas = d.qpos.copy(), d.qvel.copy()
        else:
            step = 2 * np.pi / counts
            q_meas = np.round(d.qpos / step) * step
            if q_prev is not None:
                v_hat = v_hat + alpha * ((q_meas - q_prev) / h - v_hat)
            q_prev = q_meas
            v_meas = v_hat.copy()
        history.append((q_meas, v_meas))
        q_c, v_c = history[max(len(history) - 1 - delay, 0)]
        if k % hold == 0:                 # the controller runs, then the command is held
            t_c = d.time
            q_des, qd_des, qdd_des = cmp.reference(t_c, F_HZ)
            dc.qpos[:], dc.qvel[:] = q_c, v_c
            mujoco.mj_forward(mc, dc)
            mujoco.mj_fullM(mc, dc, M)
            v = qdd_des + cmp.KP_CT * (q_des - q_c) + cmp.KD_CT * (qd_des - v_c)
            d.ctrl[:] = M @ v + dc.qfrc_bias - dc.qfrc_passive
        mujoco.mj_step(m, d)
        k += 1
        if d.time > T_SKIP:
            q_des, _, _ = cmp.reference(d.time, F_HZ)
            errs.append(np.linalg.norm(q_des - d.qpos))
    return np.sqrt(np.mean(np.square(errs)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"Computed torque (+ passive), Panda, 1 Hz sine, gains wn = 20 rad/s, physics 500 Hz\n")
    print("  imperfection        RMS error      x perfect")
    res = {}
    for name, kw in CASES.items():
        res[name] = run(**kw)
        print(f"  {name:18s}  {res[name] * 1e3:8.2f} mrad   {res[name] / res['perfect (demo 1)']:7.1f}x")
    singles = {k: v for k, v in res.items() if k not in ("perfect (demo 1)", "all of them")}
    worst = max(singles, key=singles.get)
    print(f"\n  largest single item: {worst} ({singles[worst] * 1e3:.1f} mrad);"
          f" all together {res['all of them'] * 1e3:.1f} mrad")
    print("  Simulate the imperfections you will have, or the controller looks better than it is.")

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    names = list(res)
    cols = ["#2E4E3F"] + ["#5B8BD0"] * (len(names) - 2) + ["#C0392B"]
    ax.barh(names[::-1], [res[n] * 1e3 for n in names[::-1]], color=cols[::-1])
    for i, n in enumerate(names[::-1]):
        ax.text(res[n] * 1e3 + 0.4, i, f"{res[n] * 1e3:.1f}", va="center", fontsize=8)
    ax.set(xlabel="RMS joint error [mrad]", title="Computed torque, one imperfection at a time",
           xlim=(0, 1.15 * max(res.values()) * 1e3))
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "21_error_budget.png", dpi=150)
    print(f"\nSaved {OUT / '21_error_budget.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
