"""Lecture 4, slide 12: where the control code runs.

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

Run:   python 07_where_control_runs.py              (comparison + viewer)
       python 07_where_control_runs.py --headless   (no window: 5 s simulated)
macOS: mjpython 07_where_control_runs.py
"""

import argparse

import mujoco
import mujoco.viewer
import numpy as np

from panda_torque import Q_HOME, load_panda_torque

m, d = load_panda_torque()
kp, kd = 200.0, 20.0                     # N*m/rad, N*m*s/rad
q_des = Q_HOME + np.array([0.4, 0.3, 0.0, 0.3, 0.0, 0.0, 0.0])


# The slide's controller: plain joint PD, one motor per joint (nq = nv = nu).
def controller(m, d):
    d.ctrl[:] = kp * (q_des - d.qpos) - kd * d.qvel


# The same PD plus gravity/Coriolis compensation (slide 15): uses qfrc_bias.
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
    parser.add_argument("--headless", action="store_true",
                        help="no window: run the callback for 5 s of sim time")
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
    # 2. The callback with the interactive viewer (slide 12 code)
    # ----------------------------------------------------------------------
    mujoco.set_mjcb_control(controller)
    try:
        if args.headless:
            # Same logic without a window: the callback runs inside mj_step.
            while d.time < 5.0:
                mujoco.mj_step(m, d)
            print(f"\n[headless] t = {d.time:.1f} s, q - q_des = "
                  f"{np.array2string(d.qpos - q_des, precision=3)} rad")
            print("The PD arm sags under gravity (joints 2 and 4 most): slide 14.")
        else:
            print("\nOpening the viewer: the callback holds the arm at q_des.")
            print("Ctrl + right-drag on a link to push it. Close the window to end.")
            mujoco.viewer.launch(m, d)       # the viewer owns the loop
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
