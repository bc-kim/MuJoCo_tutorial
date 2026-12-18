"""Lecture 4, slides 10-11: making a motor behave like the real one.

Four attributes turn an ideal torque source into something closer to a real
geared motor:

  forcerange    (actuator)  torque saturation
  armature      (joint)     rotor inertia seen through the gearbox: J_rotor * N^2
  damping       (joint)     viscous loss, torque = -damping * qdot
  frictionloss  (joint)     dry friction to overcome before the joint moves

One horizontal link (no gravity torque) on a hinge, driven by a motor, shows
each one. The most important experiment is the first: the same high-gain PD
loop, run with and without armature.

After the terminal output a MuJoCo viewer shows all five experiments side by
side, in slow motion (seen from above, the link turns about a vertical axis):
  red     PD step, armature 0.1          blue    PD step, armature forgotten
  green   PD step, forcerange 20 N*m     gold    damping: spin-down
  purple  frictionloss: torque ramp      gold ghosts: the PD target q = 1 rad
Live plots: the step responses, the spin-down against 10 exp(-b t / I), and
q against the applied torque for the friction ramp. Then the matplotlib
plot opens. Space pauses, Right arrow steps 2 ms, Backspace restarts.

Run:   python 02_motor_realism.py               (viewer, then the plot)
       python 02_motor_realism.py --speed 0.05  (slower; default 0.2x)
       python 02_motor_realism.py --no-window   (terminal + saved plot only)
macOS: mjpython 02_motor_realism.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# A 1 kg, 0.5 m forearm rotating about the vertical z axis (so gravity does
# not load the joint). Link inertia about the hinge: m L^2 / 3 = 0.083 kg m^2.
XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    {scene}
    <body name="link">
      <joint name="j" type="hinge" axis="0 0 1"
             armature="{armature}" damping="{damping}" frictionloss="{frictionloss}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.005" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m" joint="j" gear="1" {forcerange}/>
  </actuator>
</mujoco>
"""


# For the viewer only: a light and a floor well below the link (no contact).
SCENE = """<light pos="2.4 -1 3" dir="0 0.3 -1" directional="true"/>
    <geom type="plane" size="3.5 1.5 0.1" pos="2.6 0 -0.3" rgba="0.85 0.85 0.85 1"
          contype="0" conaffinity="0"/>"""


def make(armature=0.0, damping=0.0, frictionloss=0.0, forcerange=None, scene=""):
    fr = f'forcerange="{-forcerange} {forcerange}"' if forcerange else ""
    m = mujoco.MjModel.from_xml_string(XML.format(
        armature=armature, damping=damping, frictionloss=frictionloss,
        forcerange=fr, scene=scene))
    return m, mujoco.MjData(m)


def pd_step_response(m, d, kp, kd, q_target=1.0, t_end=1.0):
    """Joint PD loop written in Python (motor ctrl = torque). Returns t, q, tau."""
    ts, qs, taus = [], [], []
    # Count steps instead of testing d.time: if the loop goes unstable,
    # MuJoCo resets mjData (time back to 0) and a time-based loop never ends.
    for _ in range(int(round(t_end / m.opt.timestep))):
        d.ctrl[0] = kp * (q_target - d.qpos[0]) - kd * d.qvel[0]
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            break                       # diverged: keep the samples before it
        ts.append(d.time)
        qs.append(d.qpos[0])
        taus.append(d.actuator_force[0])
    return np.array(ts), np.array(qs), np.array(taus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=0.2,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 0. Armature from the datasheet (slide 10 notes)
    # ----------------------------------------------------------------------
    J_rotor, N = 1e-5, 100                       # kg m^2, gear ratio 100:1
    armature = J_rotor * N ** 2
    print("=== 0. armature = rotor inertia x gear ratio^2 ===")
    print(f"{J_rotor:g} kg m^2 x {N}^2 = {armature:g} kg m^2 "
          f"(the link itself: {1 * 0.5 ** 2 / 3:.3f} kg m^2)")

    m, d = make(armature=armature)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_forward(m, d)
    mujoco.mj_fullM(m, d, M)
    print(f"M with armature = {M[0, 0]:.4f} kg m^2 (armature adds to the diagonal)")

    # ----------------------------------------------------------------------
    # 1. Same high-gain PD, with and without armature
    # ----------------------------------------------------------------------
    print("\n=== 1. High-gain PD step (Kp = 2000, Kd = 90), h = 2 ms ===")
    kp, kd = 2000.0, 90.0
    results = {}
    for label, arm in [("with armature 0.1 (the real joint)", armature),
                       ("armature forgotten", 0.0)]:
        m, d = make(armature=arm)
        t, q, tau = pd_step_response(m, d, kp, kd)
        results[label] = (t, q, tau)
        if t[-1] < 0.999:
            print(f"{label:36} oscillation grows, simulation DIVERGES at "
                  f"t = {t[-1] * 1e3:.0f} ms (|q| reached {np.abs(q).max():.2g} rad)")
        else:
            print(f"{label:36} overshoot {100 * (q.max() - 1):5.1f} %, "
                  f"error at 1 s {abs(q[-1] - 1):.1e} rad, "
                  f"peak torque {np.abs(tau).max():5.0f} N*m")
    print("Kd*h/I: with armature 90*0.002/0.184 = 0.98, without 90*0.002/0.083 = 2.2.")
    print("Above about 2 the discrete-time loop (controller sampled every step,")
    print("explicit in the motor torque) rings and then blows up. The real joint")
    print("with its rotor inertia is fine with exactly the same gains.")

    # ----------------------------------------------------------------------
    # 2. forcerange: the same PD with a 20 N*m motor
    # ----------------------------------------------------------------------
    print("\n=== 2. forcerange = 20 N*m: the step is limited by the motor ===")
    m, d = make(armature=armature, forcerange=20)
    t_sat, q_sat, tau_sat = pd_step_response(m, d, kp, kd)
    i90 = np.argmax(q_sat >= 0.9)
    i90_free = np.argmax(results["with armature 0.1 (the real joint)"][1] >= 0.9)
    print(f"time to 90 %: {t_sat[i90] * 1e3:.0f} ms with a 20 N*m limit, "
          f"{results['with armature 0.1 (the real joint)'][0][i90_free] * 1e3:.0f} ms unlimited; "
          f"peak torque {np.abs(tau_sat).max():.1f} N*m")

    # ----------------------------------------------------------------------
    # 3. damping: free spin-down from 10 rad/s
    # ----------------------------------------------------------------------
    print("\n=== 3. damping = 0.5 N*m*s/rad: spin-down from 10 rad/s ===")
    m, d = make(armature=armature, damping=0.5)
    d.qvel[0] = 10.0
    I = 0.5 ** 2 / 3 + armature
    while d.time < 0.5:
        mujoco.mj_step(m, d)
    print(f"qdot after 0.5 s: {d.qvel[0]:.3f} rad/s, "
          f"exponential decay 10 exp(-b t / I) = {10 * np.exp(-0.5 * 0.5 / I):.3f}")

    # ----------------------------------------------------------------------
    # 4. frictionloss: the joint sticks until the torque beats it
    # ----------------------------------------------------------------------
    print("\n=== 4. frictionloss = 2 N*m: slow torque ramp 0 -> 4 N*m over 2 s ===")
    m, d = make(armature=armature, frictionloss=2.0)
    t_ramp, q_ramp, u_ramp = [], [], []
    breakaway = None
    while d.time < 2.0:
        d.ctrl[0] = 2.0 * d.time
        mujoco.mj_step(m, d)
        t_ramp.append(d.time)
        q_ramp.append(d.qpos[0])
        u_ramp.append(d.ctrl[0])
        if breakaway is None and abs(d.qvel[0]) > 0.01:
            breakaway = d.ctrl[0]
    print(f"joint starts moving (|qdot| > 0.01 rad/s) at a torque of {breakaway:.2f} N*m")
    print("MuJoCo's frictionloss is a soft constraint, so a tiny creep below 2 N*m")
    print("is possible; the clear break-away is at the frictionloss value.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for label, (t, q, _) in results.items():
        axs[0].plot(t, q, label=label)
    axs[0].plot(t_sat, q_sat, "--", label="with armature, forcerange 20 N*m")
    axs[0].set(xlabel="time [s]", ylabel="q [rad]",
               title="PD step, Kp = 2000, Kd = 90", ylim=(-0.5, 2.5))
    axs[0].legend(fontsize=8)
    t, _, tau = results["with armature 0.1 (the real joint)"]
    axs[1].plot(t, tau, label="with armature")
    t, _, tau = results["armature forgotten"]
    axs[1].plot(t, tau, label="armature forgotten")
    axs[1].set(xlabel="time [s]", ylabel="motor torque [N*m]",
               title="Commanded torque", xlim=(0, 0.3), ylim=(-3000, 3000))
    axs[1].legend(fontsize=8)
    axs[2].plot(u_ramp, q_ramp)
    axs[2].axvline(2.0, color="gray", lw=0.8, ls="--")
    axs[2].set(xlabel="motor torque [N*m]", ylabel="q [rad]",
               title="frictionloss = 2 N*m: stick, then slip")
    fig.tight_layout()
    png = OUT / "motor_realism.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed, armature)
        plt.show()


# ==========================================================================
# Viewer: the five experiments side by side, on one clock
# ==========================================================================
T_VIEW = 2.0                     # simulated seconds per run
KP, KD = 2000.0, 90.0


def show_viewer(speed, armature):
    # name, model arguments, colour. Each world has its own mjModel (the
    # attributes are compiled into it) and its own mjData; same geometry.
    specs = [  # panel name, label in the scene, model arguments, experiment
        ("PD, armature 0.1", "armature", dict(armature=armature), "pd"),
        ("PD, no armature", "no armature", dict(armature=0.0), "pd"),
        ("PD, forcerange 20", "forcerange", dict(armature=armature, forcerange=20), "pd"),
        ("damping 0.5", "damping", dict(armature=armature, damping=0.5), "spin"),
        ("frictionloss 2", "frictionloss", dict(armature=armature, frictionloss=2.0), "ramp"),
    ]
    worlds = []
    for k, (name, short, kw, kind) in enumerate(specs):
        m, d = make(scene=SCENE if k == 0 else "", **kw)
        link = m.ngeom - 1                     # the link's geom: the last one
        m.geom_size[link, 0] = 0.025           # thicker link: display only
        m.geom_rgba[link, :3] = lv.COLORS[k]
        worlds.append(dict(name=name, short=short, m=m, d=d, kind=kind,
                           rgb=lv.COLORS[k], x=np.array([1.3 * k, 0.0, 0.0]),
                           diverged=None))
    I = 0.5 ** 2 / 3 + armature

    f_pd = lv.make_figure("PD step q [rad], colours as links", [0, 1], [-1, 2.5],
                          [(w["name"], w["rgb"]) for w in worlds[:3]])
    f_spin = lv.make_figure("damping: qdot [rad/s]", [0, T_VIEW], [0, 10],
                            [("simulated", lv.COLORS[3]),
                             ("10 exp(-b t / I)", (0.7, 0.7, 0.7))])
    f_fric = lv.make_figure("frictionloss: q [rad] vs torque", [0, 4], [0, 2],
                            [("q", lv.COLORS[4])], xlabel="motor torque [N*m]")
    ts = np.linspace(0, T_VIEW, 200)
    clock = {"t": 0.0}

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            if w["kind"] == "spin":
                w["d"].qvel[0] = 10.0
            mujoco.mj_forward(w["m"], w["d"])
            w["diverged"] = None
        lv.clear(f_pd, f_spin, f_fric)
        lv.set_line(f_spin, 1, ts, 10 * np.exp(-0.5 * ts / I))
        clock["t"] = 0.0

    def tick():
        clock["t"] += 0.002
        for w in worlds:
            m, d = w["m"], w["d"]
            if w["diverged"] is not None:
                continue                            # frozen where it blew up
            if w["kind"] == "pd":
                d.ctrl[0] = KP * (1.0 - d.qpos[0]) - KD * d.qvel[0]
            elif w["kind"] == "ramp":
                d.ctrl[0] = 2.0 * d.time            # 0 -> 4 N*m over 2 s
            q_prev = d.qpos.copy()
            mujoco.mj_step(m, d)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                # MuJoCo reset this mjData after the bad step: put back the
                # last good angle so the frozen link shows where it was.
                w["diverged"] = clock["t"]
                d.qpos[:] = q_prev
                mujoco.mj_forward(m, d)
        k = int(round(clock["t"] / 0.002))
        t = clock["t"]
        if k % 2 == 0:
            for i, w in enumerate(worlds[:3]):
                if w["diverged"] is None and t <= 1.0:
                    lv.add_point(f_pd, i, t, np.clip(w["d"].qpos[0], -1, 2.5))
            lv.add_point(f_spin, 0, t, worlds[3]["d"].qvel[0])
            wr = worlds[4]["d"]
            lv.add_point(f_fric, 0, wr.ctrl[0], min(wr.qpos[0], 2.0))

    def draw(scn):
        gold = (1.0, 0.8, 0.2, 0.35)
        for k, w in enumerate(worlds):
            if k > 0:
                lv.add_world(scn, w["m"], w["d"], mujoco.MjvOption(),
                             mujoco.MjvPerturb(), offset=w["x"],
                             rgba=(1, 0, 0) if w["diverged"] else None)
            lv.add_sphere(scn, w["x"], 0.04, (0.3, 0.3, 0.3, 1))    # the hub
            if w["kind"] == "pd":                   # target q = 1 rad
                tip = w["x"] + 0.5 * np.array([np.cos(1.0), np.sin(1.0), 0])
                lv.add_segment(scn, w["x"], tip, gold, 0.03)
            label = "DIVERGED" if w["diverged"] else w["short"]
            lv.add_label(scn, w["x"] + [-0.25, -0.7, 0], label)

    def panel():
        labels, values = [f"t = {clock['t']:.3f} s"], ["q [rad]   qdot [rad/s]   torque [N*m]"]
        for w in worlds:
            d = w["d"]
            labels.append(w["name"])
            if w["diverged"]:
                values.append(f"DIVERGED at t = {w['diverged'] * 1e3:.0f} ms (frozen)")
            else:
                values.append(f"{d.qpos[0]:+7.3f}   {d.qvel[0]:+8.2f}   "
                              f"{d.actuator_force[0]:+9.1f}")
        labels += ["Kd h / I", "armature"]
        values += [f"{KD * 0.002 / I:.2f} with, {KD * 0.002 / (0.5 ** 2 / 3):.2f} "
                   "without armature (> ~2: unstable)",
                   f"J_rotor N^2 = 1e-5 * 100^2 = {armature:g} kg m^2"]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 6.5, -55, 90
        cam.lookat[:] = [3.6, 0.4, 0.0]     # worlds left of the plots

    w0 = worlds[0]
    lv.run(w0["m"], w0["d"], tick=tick, reset=reset, sim_dt=0.002, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_fric, f_spin, f_pd],
           camera=camera, finished=lambda: clock["t"] >= T_VIEW - 1e-9)


if __name__ == "__main__":
    main()
