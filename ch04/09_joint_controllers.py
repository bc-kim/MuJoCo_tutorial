"""Lecture 4, slides 26, 28 and 30: three joint-space controllers on the Panda.

  slide 26  PD                     tau = Kp e + Kd de
  slide 28  PD + gravity comp.     tau = Kp e + Kd de + qfrc_bias
            and the gravcomp shortcut <body gravcomp="1">
  slide 30  computed torque        tau = M(q) (qdd* + Kp e + Kd de) + qfrc_bias

The Panda here has motor actuators, so ctrl is the joint torque in N*m
(panda_torque.py). Each section checks a claim from the slides with numbers.

After the terminal output a MuJoCo viewer shows four arms holding q* (white
ghosts), in slow motion:
  red    PD: sags by about g(q)/Kp        blue   PD + qfrc_bias: no sag
  green  gravcomp="1", ctrl = 0           purple computed torque, starting
                                                 0.2 rad off on every joint
Plots: the joint 2 error of the first three with the g/Kp prediction, and
the 7 computed-torque joint errors against e0 (1 + wn t) exp(-wn t).
Then the matplotlib plot opens. Space pauses, Right arrow steps 2 ms,
Backspace restarts.

Run:   python 09_joint_controllers.py               (viewer, then the plot)
       python 09_joint_controllers.py --no-window   (terminal + saved plot only)
macOS: mjpython 09_joint_controllers.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, load_panda_torque, panda_torque_spec

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# A pose that loads the shoulder and elbow: arm reaching forward.
Q_STAR = Q_HOME + np.array([0.0, 0.6, 0.0, 0.6, 0.0, -0.4, 0.0])
KP, KD = 200.0, 30.0            # slides 26 and 28: N*m/rad and N*m*s/rad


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
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, d = load_panda_torque()
    q_des, qd_des = Q_STAR, np.zeros(7)

    # ----------------------------------------------------------------------
    # Slide 26: PD sags by about g(q) / Kp
    # ----------------------------------------------------------------------
    print(f"=== Slide 26: joint PD, Kp = {KP:.0f}, Kd = {KD:.0f}, holding q* ===")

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
    # Slide 28: add qfrc_bias, and the gravcomp shortcut
    # ----------------------------------------------------------------------
    print("\n=== Slide 28: PD + qfrc_bias ===")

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
    # Slide 30: computed torque
    # ----------------------------------------------------------------------
    print("\n=== Slide 30: computed torque ===")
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
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed, g_star, mg, kp_ct, kd_ct, wn, e0)
        plt.show()


# ==========================================================================
# Viewer: four ways to hold q*
# ==========================================================================
T_VIEW = 3.0


def show_viewer(speed, g_star, mg, kp_ct, kd_ct, wn, e0):
    m, d0 = load_panda_torque()
    h = m.opt.timestep
    M = np.zeros((m.nv, m.nv))

    def pd(d):
        return KP * (Q_STAR - d.qpos) - KD * d.qvel

    def pd_bias(d):
        return pd(d) + d.qfrc_bias

    def ct(d):
        mujoco.mj_fullM(m, d, M)
        v = kp_ct * (Q_STAR - d.qpos) - kd_ct * d.qvel          # qdd* = 0
        return M @ v + d.qfrc_bias - d.qfrc_passive

    # name, model, law (None: ctrl = 0), start offset, colour
    worlds = [dict(name="PD", m=m, law=pd, start=0.0),
              dict(name="PD + qfrc_bias", m=m, law=pd_bias, start=0.0),
              dict(name="gravcomp, ctrl = 0", m=mg, law=None, start=0.0),
              dict(name="computed torque", m=m, law=ct, start=e0)]
    for k, w in enumerate(worlds):
        w["d"] = d0 if k == 0 else mujoco.MjData(w["m"])
        w["off"] = np.array([0, 0.85 * k, 0])
        w["rgb"] = lv.COLORS[[0, 1, 2, 4][k]]
    ghost = mujoco.MjData(m)
    ghost.qpos[:] = Q_STAR
    mujoco.mj_forward(m, ghost)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    paint = [i for i in range(m.ngeom) if m.geom_group[i] < 3 and m.geom_bodyid[i] > 0]
    m.geom_matid[paint] = -1
    m.geom_rgba[paint] = (*lv.COLORS[0], 1)          # the viewer's own arm: red

    f_sag = lv.make_figure("joint 2: q* - q [rad]; gray g/Kp", [0, T_VIEW],
                           [-0.05, 0.3],
                           [(w["name"], w["rgb"]) for w in worlds[:3]] +
                           [("g(q*)/Kp", (0.7, 0.7, 0.7))], yformat="%.2f")
    f_ct = lv.make_figure("computed torque: 7 errors; white ideal", [0, 1.5],
                          [-0.05, 0.25], yformat="%.2f")
    for j in range(7):
        f_ct.linergb[j] = lv.COLORS[4]
    f_ct.linergb[7] = (1, 1, 1)
    ts = np.linspace(0, 1.5, 300)

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            w["d"].qpos[:] = Q_STAR - w["start"]
            mujoco.mj_forward(w["m"], w["d"])
        lv.clear(f_sag, f_ct)
        lv.set_line(f_sag, 3, [0, T_VIEW], [g_star[1] / KP] * 2)
        lv.set_line(f_ct, 7, ts, e0 * (1 + wn * ts) * np.exp(-wn * ts))

    def tick():
        for w in worlds:
            d = w["d"]
            d.ctrl[:] = w["law"](d) if w["law"] else 0.0
            mujoco.mj_step(w["m"], d)
        t = worlds[0]["d"].time
        if round(t / h) % 5 == 0:
            for i, w in enumerate(worlds[:3]):
                lv.add_point(f_sag, i, t, Q_STAR[1] - w["d"].qpos[1])
            if t <= 1.5:
                for j in range(7):
                    lv.add_point(f_ct, j, t, Q_STAR[j] - worlds[3]["d"].qpos[j])

    def draw(scn):
        for k, w in enumerate(worlds):
            if k > 0:
                lv.add_world(scn, w["m"], w["d"], opt, pert, offset=w["off"],
                             rgba=w["rgb"])
            lv.add_world(scn, m, ghost, opt, pert, offset=w["off"],
                         rgba=(1.0, 1.0, 1.0, 0.3))
            lv.add_label(scn, w["off"] + [0.45, 0.25, 0.0], w["name"])

    def panel():
        fmt = lambda v: np.array2string(v, precision=3, suppress_small=True,
                                        floatmode="fixed")
        labels = [f"t = {worlds[0]['d'].time:.2f} s"]
        values = ["q* - q, joints 1-7 [rad]"]
        for w in worlds:
            labels.append(w["name"])
            values.append(fmt(Q_STAR - w["d"].qpos))
        dg = worlds[2]["d"]
        labels += ["g(q*) / Kp", "gravcomp: qfrc_gravcomp", "        qfrc_actuator"]
        values += [fmt(g_star / KP), fmt(dg.qfrc_gravcomp) + " N*m",
                   fmt(dg.qfrc_actuator) + " N*m (no motor torque)"]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 3.8, -12, 180
        cam.lookat[:] = [0.3, 2.0, 0.5]          # arms left of the plots

    lv.run(m, d0, tick=tick, reset=reset, sim_dt=h, speed=speed, draw=draw,
           panels=panel, plots=lambda: [f_ct, f_sag], camera=camera,
           finished=lambda: worlds[0]["d"].time >= T_VIEW - 1e-9)


if __name__ == "__main__":
    main()
