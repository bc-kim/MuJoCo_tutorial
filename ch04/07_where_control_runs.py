"""Lecture 4, slide 23: where the control code runs.

Three places to compute d.ctrl, tested with the same controller on the
torque-controlled Panda (ctrl = joint torque in N*m, see panda_torque.py):

  1. your own loop      write d.ctrl, then mj_step
  2. mj_step1/mj_step2  compute ctrl between the two halves of the step
  3. control callback   mujoco.set_mjcb_control(controller); MuJoCo calls it
                        inside every step (also inside the interactive viewer)

For a PD law that only reads qpos and qvel, all three give identical results.
For a law that also uses a *computed* quantity such as d.qfrc_bias, the own
loop reads a value left over from the previous step; the other two read a
value computed for the current state.

After the comparison a MuJoCo viewer runs all three side by side on a moving
target (gold ghosts), on three mjData of one mjModel:
  red  own loop      blue  mj_step1 / mj_step2      green  control callback
The callback is global, so it is switched on only around the callback
world's mj_step. B toggles the law between PD and PD + qfrc_bias: with PD
the three stay bit-identical (difference exactly 0), with qfrc_bias the own
loop drifts by ~1e-6 rad. The plot shows log10 of the difference.
Ctrl + right-drag pushes the red (own loop) arm. Space pauses, Right arrow
steps 2 ms, Backspace restarts.

Run:   python 07_where_control_runs.py              (comparison + viewer)
       python 07_where_control_runs.py --no-window  (no window: 5 s simulated)
macOS: mjpython 07_where_control_runs.py
"""

import argparse

import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, load_panda_torque

m, d = load_panda_torque()
kp, kd = 200.0, 20.0                     # N*m/rad, N*m*s/rad
q_des = Q_HOME + np.array([0.4, 0.3, 0.0, 0.3, 0.0, 0.0, 0.0])


# The slide's controller: plain joint PD, one motor per joint (nq = nv = nu).
def controller(m, d):
    d.ctrl[:] = kp * (q_des - d.qpos) - kd * d.qvel


# The same PD plus gravity/Coriolis compensation (slide 28): uses qfrc_bias.
def controller_bias(m, d):
    d.ctrl[:] = kp * (q_des - d.qpos) - kd * d.qvel + d.qfrc_bias


def run(way, law, T=2.0):
    """Simulate T seconds with one of the three ways. Returns final qpos."""
    m2, d2 = load_panda_torque()
    n = int(round(T / m2.opt.timestep))
    if way == "own loop":
        for _ in range(n):
            law(m2, d2)
            mujoco.mj_step(m2, d2)
    elif way == "step1/step2":
        for _ in range(n):
            mujoco.mj_step1(m2, d2)   # positions, velocities, qfrc_bias: current
            law(m2, d2)
            mujoco.mj_step2(m2, d2)   # actuation, acceleration, integration
    elif way == "callback":
        mujoco.set_mjcb_control(law)
        try:
            mujoco.mj_step(m2, d2, nstep=n)
        finally:
            mujoco.set_mjcb_control(None)   # the callback is global: unset it
    return d2.qpos.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", dest="no_window",
                        action="store_true",
                        help="no window: run the callback for 5 s of sim time")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()

    # ----------------------------------------------------------------------
    # 1. Compare the three ways
    # ----------------------------------------------------------------------
    for name, law in [("PD (reads qpos, qvel only)", controller),
                      ("PD + qfrc_bias", controller_bias)]:
        print(f"=== {name}: final qpos after 2 s ===")
        ref = run("callback", law)
        for way in ["own loop", "step1/step2", "callback"]:
            q = run(way, law)
            print(f"{way:12} max |q - q_callback| = {np.abs(q - ref).max():.2e} rad, "
                  f"max |q - q_des| = {np.abs(q - q_des).max():.4f} rad")

    # Why the own loop differs: after mj_step, qpos/qvel are the NEW state,
    # but qfrc_bias (and xpos, sensordata, ...) were computed for the OLD one.
    m3, d3 = load_panda_torque()
    d3.qvel[:] = 1.0
    mujoco.mj_step(m3, d3)
    stale = d3.qfrc_bias.copy()
    mujoco.mj_forward(m3, d3)                # recompute for the current state
    print(f"\nafter mj_step: |qfrc_bias(stale) - qfrc_bias(current)| = "
          f"{np.abs(stale - d3.qfrc_bias).max():.3f} N*m (joints moving at 1 rad/s)")
    print("Tiny at h = 2 ms: for most controllers the own loop is fine.")

    # ----------------------------------------------------------------------
    # 2. The callback runs inside mj_step (slide 23 code)
    # ----------------------------------------------------------------------
    mujoco.set_mjcb_control(controller)
    try:
        # Same logic as in an interactive viewer: the callback runs inside mj_step.
        while d.time < 5.0:
            mujoco.mj_step(m, d)
        print(f"\n[callback, 5 s] t = {d.time:.1f} s, q - q_des = "
              f"{np.array2string(d.qpos - q_des, precision=3)} rad")
        print("The PD arm sags under gravity (joints 2 and 4 most): slide 26.")
    finally:
        mujoco.set_mjcb_control(None)

    if not args.no_window:
        print("\nOpening the viewer: the three ways side by side. Close it to end.")
        show_viewer(args.speed)


# ==========================================================================
# Viewer: own loop, step1/step2 and callback side by side
# ==========================================================================
KEY_B = 66
WAYS = ["own loop", "step1/step2", "callback"]


def target(t):
    """A moving target, so that the arms (and qfrc_bias) change."""
    return q_des + np.array([0.4, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0]) * np.sin(np.pi * t)


def show_viewer(speed):
    mv, dv = load_panda_torque()               # dv: the red arm, drawn by the viewer
    datas = [dv, mujoco.MjData(mv), mujoco.MjData(mv)]
    ghost = mujoco.MjData(mv)
    offsets = [np.zeros(3), np.array([0, 1.0, 0]), np.array([0, 2.0, 0])]
    st = {"bias": True}

    def law(m_, d_):
        """PD on the moving target; + qfrc_bias when st['bias'] is on."""
        tau = kp * (target(d_.time) - d_.qpos) - kd * d_.qvel
        if st["bias"]:
            tau = tau + d_.qfrc_bias
        d_.ctrl[:] = tau

    f_diff = lv.make_figure("log10 max|q - q_callback| [rad]", [0, 10], [-12, 0],
                            [("own loop", lv.COLORS[0]), ("step1/step2", lv.COLORS[1])],
                            yformat="%.0f")

    def reset():
        for dd in datas:
            mujoco.mj_resetData(mv, dd)
            dd.qpos[:] = Q_HOME
            mujoco.mj_forward(mv, dd)
        lv.clear(f_diff)
        f_diff.range[0] = [0, 10]

    def tick():
        d0, d1, d2 = datas
        law(mv, d0)                            # 1. own loop
        mujoco.mj_step(mv, d0)
        mujoco.mj_step1(mv, d1)                # 2. between the two halves
        law(mv, d1)
        mujoco.mj_step2(mv, d1)
        mujoco.set_mjcb_control(law)           # 3. callback: global, so on
        try:                                   #    only for this world's step
            mujoco.mj_step(mv, d2)
        finally:
            mujoco.set_mjcb_control(None)
        if round(d0.time / mv.opt.timestep) % 5 == 0:
            lv.page(f_diff, d0.time)               # a new 10 s page when full
            for i in range(2):
                diff = np.abs(datas[i].qpos - d2.qpos).max()
                lv.add_point(f_diff, i, d0.time, np.log10(max(diff, 1e-12)))

    def draw(scn):
        ghost.qpos[:] = target(datas[0].time)
        mujoco.mj_forward(mv, ghost)
        for k, (dd, off, name) in enumerate(zip(datas, offsets, WAYS)):
            if k > 0:
                lv.add_world(scn, mv, dd, lv_opt, lv_pert, offset=off,
                             rgba=lv.COLORS[k])
            lv.add_world(scn, mv, ghost, lv_opt, lv_pert, offset=off,
                         rgba=(1.0, 0.8, 0.2, 0.25))
            lv.add_label(scn, off + [0.45, 0.2, 0.0], name)

    def panel():
        d2 = datas[2]
        labels = ["law", "time", ""] + WAYS
        values = ["PD + qfrc_bias" if st["bias"] else "PD only (reads qpos, qvel)",
                  f"{datas[0].time:.2f} s",
                  "max|q - q_callback|    max|q* - q|"]
        for dd in datas:
            values.append(f"{np.abs(dd.qpos - d2.qpos).max():.1e} rad       "
                          f"{np.abs(dd.qpos - target(dd.time)).max():.3f} rad")
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def toggle_bias():
        st["bias"] = not st["bias"]
        keys.reset = True                      # restart: all three start equal

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 3.0, -10, 180
        cam.lookat[:] = [0.3, 1.2, 0.45]

    # opt / perturb for drawing the extra worlds (geom groups 0-2 visible)
    lv_opt, lv_pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    paint = [i for i in range(mv.ngeom)                # the arm's visual geoms
             if mv.geom_group[i] < 3 and mv.geom_bodyid[i] > 0]
    mv.geom_matid[paint] = -1                        # plain colours, no materials
    mv.geom_rgba[paint] = (*lv.COLORS[0], 1)         # the viewer's arm is red
    keys = lv.Keys({KEY_B: ("B: toggle + qfrc_bias, restart", toggle_bias)})
    lv.run(mv, dv, tick=tick, reset=reset, sim_dt=mv.opt.timestep, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_diff], camera=camera,
           keys=keys)


if __name__ == "__main__":
    main()
