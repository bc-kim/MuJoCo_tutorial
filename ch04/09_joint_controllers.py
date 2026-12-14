"""Lecture 4, slides 14-16: three joint-space controllers on the Panda.

  slide 14  PD                     tau = Kp e + Kd de
  slide 15  PD + gravity comp.     tau = Kp e + Kd de + qfrc_bias
            and the gravcomp shortcut <body gravcomp="1">
  slide 16  computed torque        tau = M(q) (qdd* + Kp e + Kd de) + qfrc_bias

The Panda here has motor actuators, so ctrl is the joint torque in N*m
(panda_torque.py). Each section checks a claim from the slides with numbers.

Run:   python 09_joint_controllers.py          (saves a plot to outputs/)
       python 09_joint_controllers.py --show
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from panda_torque import Q_HOME, load_panda_torque, panda_torque_spec

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# A pose that loads the shoulder and elbow: arm reaching forward.
Q_STAR = Q_HOME + np.array([0.0, 0.6, 0.0, 0.6, 0.0, -0.4, 0.0])
KP, KD = 200.0, 30.0            # slides 14-15: N*m/rad and N*m*s/rad


def hold(m, d, law, T=3.0):
    """Start at Q_STAR at rest and run `law` for T seconds."""
    mujoco.mj_resetData(m, d)
    d.qpos[:] = Q_STAR
    mujoco.mj_forward(m, d)
    while d.time < T:
        d.ctrl[:] = law(m, d)
        mujoco.mj_step(m, d)
    return d.qpos.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, d = load_panda_torque()
    q_des, qd_des = Q_STAR, np.zeros(7)

    # ----------------------------------------------------------------------
    # Slide 14: PD sags by about g(q) / Kp
    # ----------------------------------------------------------------------
    print(f"=== Slide 14: joint PD, Kp = {KP:.0f}, Kd = {KD:.0f}, holding q* ===")

    def pd(m, d):
        e, de = q_des - d.qpos, qd_des - d.qvel
        return KP * e + KD * de                       # motor actuators, gear = 1

    q_pd = hold(m, d, pd)
    sag = q_des - q_pd
    # Gravity torque at q*: qfrc_bias with zero velocity is exactly g(q).
    d.qpos[:], d.qvel[:] = Q_STAR, 0
    mujoco.mj_forward(m, d)
    g_star = d.qfrc_bias.copy()
    print(f"gravity torque g(q*)   = {np.array2string(g_star, precision=2)} N*m")
    print(f"measured sag  q* - q   = {np.array2string(sag, precision=4)} rad")
    print(f"predicted     g(q*)/Kp = {np.array2string(g_star / KP, precision=4)} rad")
    print("Close, not exact: g is evaluated at q*, the arm sits at the sagged q.")

    # ----------------------------------------------------------------------
    # Slide 15: add qfrc_bias, and the gravcomp shortcut
    # ----------------------------------------------------------------------
    print("\n=== Slide 15: PD + qfrc_bias ===")

    def pd_grav(m, d):
        e, de = q_des - d.qpos, qd_des - d.qvel
        return KP * e + KD * de + d.qfrc_bias          # gravity + Coriolis

    q_pdg = hold(m, d, pd_grav)
    print(f"max |q* - q| = {np.abs(q_des - q_pdg).max():.2e} rad (no sag, same gains)")

    print("\n--- gravcomp shortcut: <body gravcomp='1'> on every link, ctrl = 0 ---")
    spec = panda_torque_spec()
    for b in spec.bodies:
        if b.name.startswith("link") or b.name == "hand":
            b.gravcomp = 1.0
    mg = spec.compile()
    dg = mujoco.MjData(mg)
    dg.qpos[:] = Q_STAR
    while dg.time < 3.0:
        mujoco.mj_step(mg, dg)                        # d.ctrl stays 0
    print(f"after 3 s with zero torque: max drift {np.abs(dg.qpos - Q_STAR).max():.2e} rad")
    print(f"the force appears in qfrc_gravcomp = "
          f"{np.array2string(dg.qfrc_gravcomp, precision=2)} N*m,")
    print("added to qfrc_passive, not to qfrc_actuator: an ideal force, no motor "
          "limits. Fine for props and mocap targets, not for a robot's motors.")

    # ----------------------------------------------------------------------
    # Slide 16: computed torque
    # ----------------------------------------------------------------------
    print("\n=== Slide 16: computed torque ===")
    M = np.zeros((m.nv, m.nv))
    d.qpos[:], d.qvel[:] = Q_STAR, 0.3
    mujoco.mj_forward(m, d)
    # MuJoCo 4.x: mj_fullM(m, d, M). (MuJoCo 3.x: mj_fullM(m, M, d.qM).)
    mujoco.mj_fullM(m, d, M)                   # dense inertia matrix, armature included
    v = np.linspace(-1, 1, m.nv)
    Mv = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, Mv, v)                # M @ v without forming M
    print(f"|M @ v - mj_mulM| = {np.abs(M @ v - Mv).max():.1e}; "
          f"armature on the diagonal: {m.dof_armature[0]} kg m^2 per joint, "
          f"M[6,6] = {M[6, 6]:.3f}")

    # mj_inverse: with qacc = v it returns the torque that produces v.
    d.qacc[:] = v
    mujoco.mj_inverse(m, d)
    tau_ct = M @ v + d.qfrc_bias
    print(f"|M v + qfrc_bias - qfrc_inverse|          = "
          f"{np.abs(tau_ct - d.qfrc_inverse).max():.3f} N*m")
    print(f"|M v + qfrc_bias - qfrc_passive - qfrc_inverse| = "
          f"{np.abs(tau_ct - d.qfrc_passive - d.qfrc_inverse).max():.1e} N*m")
    print("mj_inverse also cancels passive forces (here the joint damping, 1 N*m*s/rad),")
    print("which qfrc_bias does not contain.")

    # Error dynamics: start 0.2 rad away from q* on every joint, hold q* fixed.
    wn = 10.0                                   # rad/s
    kp_ct, kd_ct = wn ** 2, 2 * wn              # critically damped, 1/s^2 and 1/s
    e0 = 0.2

    def run_ct(include_passive):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = Q_STAR - e0
        mujoco.mj_forward(m, d)
        ts, es = [], []
        while d.time < 1.0:
            e, de = q_des - d.qpos, qd_des - d.qvel
            mujoco.mj_fullM(m, d, M)
            vv = 0.0 + kp_ct * e + kd_ct * de        # qdd* = 0
            tau = M @ vv + d.qfrc_bias
            if include_passive:
                tau -= d.qfrc_passive                 # cancel joint damping too
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            ts.append(d.time)
            es.append(q_des - d.qpos)
        return np.array(ts), np.array(es)

    t_ct, e_ct = run_ct(False)
    t_ct2, e_ct2 = run_ct(True)
    e_ideal = e0 * (1 + wn * t_ct) * np.exp(-wn * t_ct)    # solves e'' + 2wn e' + wn^2 e = 0
    dev1 = np.abs(e_ct - e_ideal[:, None]).max()
    dev2 = np.abs(e_ct2 - e_ideal[:, None]).max()
    spread = np.abs(e_ct2 - e_ct2[:, :1]).max()
    print(f"\nall 7 joints start 0.2 rad off; Kp = {kp_ct:.0f}, Kd = {kd_ct:.0f} "
          "(critically damped)")
    print(f"max difference between joints' errors (passive cancelled): "
          f"{spread:.1e} rad -> decoupled, identical responses")
    print(f"max |e - e_ideal|, slide formula:          {dev1:.1e} rad")
    print(f"max |e - e_ideal|, also cancelling passive: {dev2:.1e} rad")
    print("The remainder comes from the 2 ms discrete step.")

    # ----------------------------------------------------------------------
    # Plot the computed-torque error against the ideal second-order response
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    for j in range(7):
        ax.plot(t_ct2, e_ct2[:, j], lw=1, alpha=0.7, label=f"joint {j + 1}")
    ax.plot(t_ct, e_ideal, "k--", lw=2, label="e0 (1 + wn t) exp(-wn t)")
    ax.set(xlabel="time [s]", ylabel="error [rad]",
           title="Computed torque (passive forces cancelled): one linear ODE")
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "computed_torque_error.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
