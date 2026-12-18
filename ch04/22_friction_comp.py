"""Lecture 4, slide 38: fixing the largest item: identify the friction, then compensate it.

Demo 3 (slide 37) found that 1 N m of unmodelled joint friction costs
computed torque 13x its perfect error. Two steps fix most of it:

  1. Identify: move each joint slowly one way, then the other, and compare
     the torque with what the model explains (gravity, Coriolis, damping):
         f_hat = (r_plus - r_minus) / 2,      r = tau - (c - tau_passive)
  2. Compensate: add a friction torque in the direction of the planned motion
         tau += f_hat * tanh(qd_des / 0.05)       (smooth sign, no chatter)

Test: Demo 3's Panda (friction 1 N m on every joint, frictionloss), computed
torque on the 1 Hz sine. Step 1 runs each joint at +-0.1 rad/s with a stiff
PD. Step 2 compensates with f_hat, with half and with 1.5x of it, and with
the sign of the measured speed instead of the planned one (exact here).

Printed: f_hat per joint and the RMS errors. Saved: outputs/22_friction_comp.png.
Then the plot window.

Run:   python 22_friction_comp.py
       python 22_friction_comp.py --no-window   (terminal + PNG only)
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
_spec.loader.exec_module(cmp)

FRICTION, F_HZ, T, T_SKIP = 1.0, 1.0, 5.0, 1.0


def identify(v=0.1, t_move=1.0):
    """Each joint at +v then -v (stiff PD on the joint, the others held)."""
    f_hat = np.zeros(7)
    for j in range(7):
        m, mc = cmp.make_models(1.0)
        m.dof_frictionloss[:] += FRICTION
        r = {}
        for sgn in (+1, -1):
            d, dc = mujoco.MjData(m), mujoco.MjData(mc)
            d.qpos[:] = cmp.Q_HOME
            mujoco.mj_forward(m, d)
            res = []
            while d.time < t_move:
                q_des = cmp.Q_HOME.copy()
                q_des[j] += sgn * v * d.time
                qd_des = np.zeros(7)
                qd_des[j] = sgn * v
                dc.qpos[:], dc.qvel[:] = d.qpos, d.qvel
                mujoco.mj_forward(mc, dc)
                tau = 2000 * (q_des - d.qpos) + 100 * (qd_des - d.qvel) + dc.qfrc_bias - dc.qfrc_passive
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
                if d.time > 0.5:                      # steady motion only
                    res.append(tau[j] - (dc.qfrc_bias[j] - dc.qfrc_passive[j]))
            r[sgn] = np.mean(res)
        f_hat[j] = (r[+1] - r[-1]) / 2
    return f_hat


def track(f_comp, use_measured=False):
    m, mc = cmp.make_models(1.0)
    m.dof_frictionloss[:] += FRICTION
    d, dc = mujoco.MjData(m), mujoco.MjData(mc)
    q0, qd0, _ = cmp.reference(0.0, F_HZ)
    d.qpos[:], d.qvel[:] = q0, qd0
    M = np.zeros((m.nv, m.nv))
    errs, taus = [], []
    while d.time < T - 1e-12:
        q_des, qd_des, qdd_des = cmp.reference(d.time, F_HZ)
        dc.qpos[:], dc.qvel[:] = d.qpos, d.qvel
        mujoco.mj_forward(mc, dc)
        mujoco.mj_fullM(mc, dc, M)
        v = qdd_des + cmp.KP_CT * (q_des - d.qpos) + cmp.KD_CT * (qd_des - d.qvel)
        tau = M @ v + dc.qfrc_bias - dc.qfrc_passive
        direction = np.sign(d.qvel) if use_measured else np.tanh(qd_des / 0.05)
        tau += f_comp * direction
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        if d.time > T_SKIP:
            q_now, _, _ = cmp.reference(d.time, F_HZ)       # error at the new time
            errs.append(np.linalg.norm(q_now - d.qpos))
            taus.append(tau.copy())
    taus = np.array(taus)
    chatter = np.sqrt(np.mean(np.diff(taus, axis=0) ** 2))   # step-to-step torque change
    return np.sqrt(np.mean(np.square(errs))), chatter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"=== 1. Identify: each joint at +-0.1 rad/s (true frictionloss {FRICTION} N m) ===")
    f_hat = identify()
    print("  f_hat [N m]: " + "  ".join(f"{x:.3f}" for x in f_hat))
    print(f"  mean {f_hat.mean():.3f} N m (true {FRICTION})")

    print("\n=== 2. Compensate, computed torque on the 1 Hz sine ===")
    cases = {"no compensation": (0 * f_hat, False), "f_hat, planned direction": (f_hat, False),
             "0.5 f_hat": (0.5 * f_hat, False), "1.5 f_hat": (1.5 * f_hat, False),
             "f_hat, measured direction": (f_hat, True)}
    res = {}
    for name, (fc, meas) in cases.items():
        res[name] = track(fc, meas)
        print(f"  {name:27s}  RMS error {res[name][0] * 1e3:6.2f} mrad   torque step-to-step {res[name][1]:.3f} N m")
    print(f"\n  perfect robot (no friction, slide 37): 2.12 mrad")
    print("  Compensating the identified friction removes its error; a wrong f_hat (half or 1.5x)")
    print("  leaves half of it. The measured speed's sign works here too, but it flips with every")
    print("  sign change of the speed, and on a robot also with encoder noise (slide 18).")

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    names = list(res)
    cols = ["#C0392B", "#2E4E3F", "#5B8BD0", "#5B8BD0", "#D98A26"]
    ax.barh(names[::-1], [res[n][0] * 1e3 for n in names[::-1]], color=cols[::-1])
    ax.axvline(2.12, color="k", ls=":", lw=1)
    ax.text(2.4, -0.62, "no friction: 2.1", fontsize=8)
    for i, n in enumerate(names[::-1]):
        ax.text(res[n][0] * 1e3 + 0.4, i, f"{res[n][0] * 1e3:.1f}", va="center", fontsize=8)
    ax.set(xlabel="RMS joint error [mrad]", title="Computed torque with 1 N m of joint friction",
           xlim=(0, 1.15 * max(v[0] for v in res.values()) * 1e3))
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "22_friction_comp.png", dpi=150)
    print(f"\nSaved {OUT / '22_friction_comp.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
