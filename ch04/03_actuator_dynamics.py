"""Lecture 4, slide 14: actuator dynamics, a motor that does not respond instantly.

A <general> actuator with dyntype="filter" carries its own state a in d.act:

    a_dot = (ctrl - a) / tau,      force = gain * a

Part 1 checks the step response against 1 - exp(-t/tau) and prints d.act.
Part 2 compares a 20 ms *lag* (the filter) with a 20 ms *delay* (a buffer of
past commands in Python) inside the same PD loop: they look alike on a step
plot but not in closed loop.

After the terminal output a MuJoCo viewer runs the three PD loops of part 2
side by side in slow motion (seen from above; gold ghosts: target 0.5 rad):
  red  ideal motor     blue  20 ms lag (filter)     green  20 ms delay
The panel shows the filter state d.act next to ctrl, and the delayed command
next to the current one; the plots show q, and command vs applied torque.
Then the matplotlib plot opens. Space pauses, Right arrow steps 2 ms,
Backspace restarts.

Run:   python 03_actuator_dynamics.py               (viewer, then the plot)
       python 03_actuator_dynamics.py --speed 0.1   (slower; default 0.25x)
       python 03_actuator_dynamics.py --no-window   (terminal + saved plot only)
macOS: mjpython 03_actuator_dynamics.py
"""

import argparse
from collections import deque
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TAU = 0.02  # filter time constant [s]

# Slide 14's actuator on a horizontal link (no gravity load). The second
# actuator is the same filter with dyntype="filterexact", which integrates
# the filter exactly instead of with an Euler step. Only one of them is used
# at a time (the other gets ctrl = 0).
XML = f"""
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body>
      <joint name="j1" type="hinge" axis="0 0 1" armature="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="lag"   joint="j1" dyntype="filter"      dynprm="{TAU}" gainprm="100"/>
    <general name="exact" joint="j1" dyntype="filterexact" dynprm="{TAU}" gainprm="100"/>
    <motor   name="ideal" joint="j1" gear="100"/>
  </actuator>
</mujoco>
"""


def step_response(m, act_name, t_end=0.1):
    """Hold the joint (big damping is not needed: we only look at the force)."""
    d = mujoco.MjData(m)
    i = m.actuator(act_name).id
    ts, f, acts = [], [], []
    while d.time < t_end - 1e-9:
        d.ctrl[:] = 0
        d.ctrl[i] = 1.0                    # unit step at t = 0
        mujoco.mj_step(m, d)
        ts.append(d.time)
        f.append(d.actuator_force[i])
        acts.append(d.act.copy())
    return np.array(ts), np.array(f), np.array(acts)


def pd_loop(m, mode, kp, kd, t_end=1.5, q_target=0.5):
    """PD on joint j1 through: 'ideal' motor, 'lag' filter, or 'delay' buffer."""
    d = mujoco.MjData(m)
    h = m.opt.timestep
    n_delay = int(round(TAU / h))          # 10 steps = 20 ms
    buffer = deque([0.0] * n_delay)        # past commands, oldest first
    ts, qs = [], []
    for _ in range(int(round(t_end / h))):
        u = (kp * (q_target - d.qpos[0]) - kd * d.qvel[0]) / 100.0   # gain 100
        d.ctrl[:] = 0
        if mode == "delay":
            buffer.append(u)
            d.ctrl[m.actuator("ideal").id] = buffer.popleft()   # u from 20 ms ago
        else:
            d.ctrl[m.actuator(mode).id] = u
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            break
        ts.append(d.time)
        qs.append(d.qpos[0])
    return np.array(ts), np.array(qs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(XML)
    print(f"na = {m.na} actuator states (one per filter actuator); "
          f"act_adr = {m.actuator_actadr}")

    # ----------------------------------------------------------------------
    # 1. Step response of the filter
    # ----------------------------------------------------------------------
    print(f"\n=== 1. Step ctrl 0 -> 1, tau = {TAU * 1e3:.0f} ms, force = 100 * a ===")
    t, f_lag, acts = step_response(m, "lag")
    _, f_exact, _ = step_response(m, "exact")
    k = int(round(TAU / m.opt.timestep)) - 1      # sample at t = tau
    print(f"at t = tau: force {f_lag[k]:.1f} N*m (filter, Euler), "
          f"{f_exact[k]:.1f} N*m (filterexact), "
          f"formula 100 (1 - e^-1) = {100 * (1 - np.exp(-1)):.1f}")
    print(f"d.act at t = tau: {acts[k]}  <- [lag state, exact state (unused in this run)]")
    # The force at step k uses the state *before* the step's integration, so
    # it trails 1 - exp(-t/tau) by one time step (set actearly="true" on the
    # actuator to use the updated state).
    print(f"after 5 tau = {5 * TAU * 1e3:.0f} ms: {f_lag[5 * (k + 1) - 1]:.1f} N*m")

    # ----------------------------------------------------------------------
    # 2. Lag vs delay inside a PD loop
    # ----------------------------------------------------------------------
    kp, kd = 250.0, 12.0
    print(f"\n=== 2. PD loop, Kp = {kp:.0f}, Kd = {kd:.0f}: ideal, 20 ms lag, 20 ms delay ===")
    loops = {}
    for mode in ["ideal", "lag", "delay"]:
        tt, qq = pd_loop(m, mode, kp, kd)
        loops[mode] = (tt, qq)
        if tt[-1] < 1.49 or np.abs(qq).max() > 10:
            print(f"{mode:6}: UNSTABLE, the oscillation grows (|q| reached "
                  f"{np.abs(qq).max():.2g} rad by t = {tt[-1]:.2f} s)")
            continue
        over = 100 * (qq.max() - 0.5) / 0.5
        late = np.ptp(qq[tt > 1.0])
        print(f"{mode:6}: overshoot {over:6.1f} %, peak-to-peak in the last 0.5 s "
              f"{late * 1e3:8.3f} mrad")
    print("Same time constant, very different loops: a pure delay adds phase lag")
    print("that grows without bound with frequency, a first-order lag at most 90 deg.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    tf = np.linspace(0, 0.1, 300)
    ax1.plot(tf, 100 * (1 - np.exp(-tf / TAU)), "k--", lw=1, label="100 (1 - exp(-t/tau))")
    ax1.plot(t, f_lag, label="dyntype=filter")
    ax1.plot(t, f_exact, label="dyntype=filterexact")
    ax1.step([0, TAU, 0.1], [0, 100, 100], where="post", label="20 ms delay", alpha=0.6)
    ax1.set(xlabel="time [s]", ylabel="actuator force [N*m]",
            title="Step response: lag vs delay")
    ax1.legend(fontsize=8)
    for mode, (tt, qq) in loops.items():
        ax2.plot(tt, qq, label=mode)
    ax2.axhline(0.5, color="gray", lw=0.8)
    ax2.set(xlabel="time [s]", ylabel="q [rad]", ylim=(-0.5, 1.5),
            title=f"PD loop (Kp={kp:.0f}, Kd={kd:.0f}) through each actuator")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "actuator_dynamics.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed, kp, kd)
        plt.show()


# ==========================================================================
# Viewer: ideal, lag and delay PD loops side by side
# ==========================================================================
T_VIEW, Q_TARGET = 1.5, 0.5
# Display only: a light, a floor below the link (no contact), a thicker link.
SCENE = """<light pos="1.3 -1 3" dir="0 0.3 -1" directional="true"/>
      <geom type="plane" size="2.2 1.2 0.1" pos="1.3 0 -0.3" rgba="0.85 0.85 0.85 1"
            contype="0" conaffinity="0"/>"""


def show_viewer(speed, kp, kd):
    m = mujoco.MjModel.from_xml_string(XML.replace("<worldbody>",
                                                   "<worldbody>" + SCENE))
    m.geom_size[m.ngeom - 1, 0] = 0.03
    m.geom_rgba[m.ngeom - 1, :3] = lv.COLORS[0]     # world 0 (ideal) is red
    h = m.opt.timestep
    n_delay = int(round(TAU / h))
    modes = [("ideal", "ideal motor"), ("lag", "20 ms lag"), ("delay", "20 ms delay")]
    worlds = [dict(mode=mode, name=name, d=mujoco.MjData(m), rgb=lv.COLORS[k],
                   x=np.array([1.3 * k, 0.0, 0.0]), u=0.0, buf=None,
                   unstable=None)
              for k, (mode, name) in enumerate(modes)]
    f_q = lv.make_figure("q [rad], colours as links", [0, T_VIEW], [-1, 2],
                         [(w["name"], w["rgb"]) for w in worlds])
    f_lag = lv.make_figure("lag: torque [N*m]", [0, T_VIEW], [-150, 150],
                           [("commanded 100 ctrl", (0.7, 0.7, 0.7)),
                            ("applied 100 act", lv.COLORS[1])], yformat="%.0f")
    f_del = lv.make_figure("delay: torque [N*m]", [0, T_VIEW], [-150, 150],
                           [("commanded now", (0.7, 0.7, 0.7)),
                            ("applied (20 ms old)", lv.COLORS[2])], yformat="%.0f")

    def reset():
        for w in worlds:
            mujoco.mj_resetData(m, w["d"])
            mujoco.mj_forward(m, w["d"])
            w["buf"] = deque([0.0] * n_delay)
            w["u"], w["unstable"] = 0.0, None
        lv.clear(f_q, f_lag, f_del)

    def tick():
        for w in worlds:                     # the same law as pd_loop()
            d = w["d"]
            u = (kp * (Q_TARGET - d.qpos[0]) - kd * d.qvel[0]) / 100.0
            d.ctrl[:] = 0
            if w["mode"] == "delay":
                w["buf"].append(u)
                d.ctrl[m.actuator("ideal").id] = w["buf"].popleft()
            else:
                d.ctrl[m.actuator(w["mode"]).id] = u
            w["u"] = u
            mujoco.mj_step(m, d)
            if w["unstable"] is None and abs(d.qpos[0]) > 3:
                w["unstable"] = d.time
        t = worlds[0]["d"].time
        if round(t / h) % 2 == 0:
            for i, w in enumerate(worlds):
                lv.add_point(f_q, i, t, np.clip(w["d"].qpos[0], -1, 2))
            lag, dl = worlds[1], worlds[2]
            lv.add_point(f_lag, 0, t, np.clip(100 * lag["u"], -150, 150))
            lv.add_point(f_lag, 1, t, np.clip(lag["d"].actuator_force[1], -150, 150))
            lv.add_point(f_del, 0, t, np.clip(100 * dl["u"], -150, 150))
            lv.add_point(f_del, 1, t, np.clip(dl["d"].qfrc_actuator[0], -150, 150))

    def draw(scn):
        gold = (1.0, 0.8, 0.2, 0.35)
        tip = 0.5 * np.array([np.cos(Q_TARGET), np.sin(Q_TARGET), 0])
        for k, w in enumerate(worlds):
            if k > 0:
                lv.add_world(scn, m, w["d"], mujoco.MjvOption(),
                             mujoco.MjvPerturb(), offset=w["x"], rgba=w["rgb"])
            lv.add_sphere(scn, w["x"], 0.05, (0.3, 0.3, 0.3, 1))      # the hub
            lv.add_segment(scn, w["x"], w["x"] + tip, gold, 0.035)
            label = w["name"] + ("  UNSTABLE" if w["unstable"] else "")
            lv.add_label(scn, w["x"] + [-0.3, -0.7, 0], label)

    def panel():
        d0 = worlds[0]["d"]
        lag, dl = worlds[1], worlds[2]
        labels = [f"t = {d0.time:.3f} s", *[w["name"] for w in worlds], "",
                  "lag: ctrl -> d.act", "delay: u now -> u applied"]
        values = ["q [rad]   applied torque [N*m]"]
        for w in worlds:
            values.append(f"{w['d'].qpos[0]:+9.3f}   {w['d'].qfrc_actuator[0]:+9.1f}")
        values += ["",
                   f"{lag['d'].ctrl[1]:+7.3f} -> {lag['d'].act[m.actuator('lag').actadr[0]]:+7.3f}"
                   "   (a' = (ctrl - a) / tau, force = 100 a)",
                   f"{dl['u']:+7.3f} -> {dl['d'].ctrl[2]:+7.3f}"
                   "   (a buffer of 10 past commands)"]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 4.2, -55, 90
        cam.lookat[:] = [1.8, 0.4, 0.0]

    lv.run(m, worlds[0]["d"], tick=tick, reset=reset, sim_dt=h, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_del, f_lag, f_q],
           camera=camera,
           finished=lambda: worlds[0]["d"].time >= T_VIEW - 1e-9)


if __name__ == "__main__":
    main()
