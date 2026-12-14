"""Lecture 4, slides 19 and 21: demo 1, three controllers on one trajectory.

The torque-controlled Panda (motor actuators, ctrl = joint torque in N*m,
clamped to the real limits 87/12 N*m; see panda_torque.py) follows the same
joint-space sine wave, slow and then fast, with

  PD                tau = Kp e + Kd de
  PD + gravity      tau = Kp e + Kd de + c(q, qdot)
  computed torque   tau = M(q) (qdd* + Kp' e + Kd' de) + c(q, qdot)
  ... + passive     the same, also cancelling the joint damping (qfrc_passive)

Then the model-based controllers get a model with 10 % heavier links than
the simulated robot (slide 19, last line; slide 21, last row). The
controller always evaluates M and c on its OWN copy of the model, so the
perturbed run only needs a different controller model.

Prints RMS error and peak torque, and saves a plot of |e(t)|.

Run:   python 10_compare_controllers.py          (saves a plot to outputs/)
       python 10_compare_controllers.py --show
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from panda_torque import Q_HOME, TORQUE_LIMIT, panda_torque_spec

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

AMP = np.array([0.4, 0.3, 0.4, 0.4, 0.4, 0.4, 0.4])  # rad, per joint
SPEEDS = {"slow": 0.2, "fast": 1.0}                    # Hz
T = 5.0                                                # s per run
T_SKIP = 1.0                                           # ignore the start in RMS

# Joint-space PD gains [N*m/rad, N*m*s/rad], the same for PD and PD + gravity.
KP = np.array([400, 400, 400, 400, 100, 100, 40], dtype=float)
KD = np.array([40, 40, 40, 40, 10, 10, 4], dtype=float)
# Computed-torque gains act on accelerations: wn = 20 rad/s, critically damped.
KP_CT, KD_CT = 400.0, 40.0


def reference(t, f):
    w = 2 * np.pi * f
    s, c = np.sin(w * t), np.cos(w * t)
    return Q_HOME + AMP * s, AMP * w * c, -AMP * w ** 2 * s


def make_models(mass_scale):
    """The plant (true robot) and the controller's model (links scaled)."""
    plant = panda_torque_spec().compile()
    ctrl_model = panda_torque_spec().compile()
    links = [ctrl_model.body(f"link{i}").id for i in range(1, 8)] + \
            [ctrl_model.body("hand").id]
    ctrl_model.body_mass[links] *= mass_scale       # heavier links ...
    ctrl_model.body_inertia[links] *= mass_scale    # ... with scaled inertia
    return plant, ctrl_model


def simulate(name, f, mass_scale=1.0):
    m, mc = make_models(mass_scale)
    d, dc = mujoco.MjData(m), mujoco.MjData(mc)
    q0, qd0, _ = reference(0.0, f)
    d.qpos[:], d.qvel[:] = q0, qd0
    M = np.zeros((m.nv, m.nv))
    ts, errs, taus = [], [], []
    while d.time < T:
        q_des, qd_des, qdd_des = reference(d.time, f)
        e, de = q_des - d.qpos, qd_des - d.qvel
        # The controller's view of the robot: its own model at the measured state.
        dc.qpos[:], dc.qvel[:] = d.qpos, d.qvel
        mujoco.mj_forward(mc, dc)
        if name == "PD":
            tau = KP * e + KD * de
        elif name == "PD + gravity":
            tau = KP * e + KD * de + dc.qfrc_bias
        elif name.startswith("computed torque"):
            mujoco.mj_fullM(mc, dc, M)
            v = qdd_des + KP_CT * e + KD_CT * de
            tau = M @ v + dc.qfrc_bias                  # slide 16, verbatim
            if "passive" in name:
                # qfrc_bias holds gravity + Coriolis only. The Panda joints
                # also have damping = 1 N*m*s/rad (a passive force), which the
                # slide formula leaves uncompensated; on the light wrist joints
                # (M ~ 0.1 kg m^2) that alone causes ~0.01 rad of error.
                tau -= dc.qfrc_passive
        d.ctrl[:] = tau                         # clamped to ctrlrange by MuJoCo
        mujoco.mj_step(m, d)
        ts.append(d.time)
        errs.append(np.linalg.norm(e))
        taus.append(np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT))
    ts, errs, taus = np.array(ts), np.array(errs), np.array(taus)
    keep = ts > T_SKIP
    rms = np.sqrt(np.mean(errs[keep] ** 2))
    sat = np.mean(np.abs(taus[keep]) >= TORQUE_LIMIT - 1e-9) * 100
    return ts, errs, rms, np.abs(taus).max(axis=0), sat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ct = "computed torque + passive"
    runs = [(c, 1.0) for c in ["PD", "PD + gravity", "computed torque", ct]] + \
           [(c, 1.1) for c in ["PD + gravity", ct]]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    print(f"{'controller':44} {'speed':5} {'RMS |e| [rad]':>13} "
          f"{'peak |tau| j1-j7 [N*m]':>40} {'saturated':>9}")
    for k, (speed, f) in enumerate(SPEEDS.items()):
        for name, scale in runs:
            ts, errs, rms, peak, sat = simulate(name, f, scale)
            label = name + (", model +10 % mass" if scale != 1.0 else "")
            print(f"{label:44} {speed:5} {rms:13.4f} "
                  f"{np.array2string(peak, precision=1, max_line_width=200):>40} "
                  f"{sat:8.1f}%")
            axs[k].semilogy(ts, errs, ls="--" if scale != 1.0 else "-", label=label)
        axs[k].set(title=f"{speed}: sine at {f} Hz", xlabel="time [s]")
        print()
    axs[0].set_ylabel("|q* - q| [rad]")
    axs[0].set_ylim(1e-5, 1)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "compare_controllers.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
