"""Lecture 2, slide 8: a two-link arm in MJCF (two_link.xml).

Reads the model as a tree, shows what the <default> block filled in, checks
the end-effector site against forward kinematics by hand, then lets the arm
swing in the viewer (both joints start with a velocity; damping="0.1" from
the default class slows it down).

    ee = (0.3 cos q1 + 0.25 cos(q1 + q2),  0.3 sin q1 + 0.25 sin(q1 + q2),  0.1)

Run:   python 04_two_link_arm.py              (opens the viewer)
       python 04_two_link_arm.py --headless   (same run, no window, 5 s)
macOS: mjpython 04_two_link_arm.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "two_link.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. The kinematic tree
# --------------------------------------------------------------------------
print("=== 1. The kinematic tree ===")
for b in range(m.nbody):
    name = m.body(b).name or "world"
    parent = m.body(m.body_parentid[b]).name or "world"
    joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j] == b]
    print(f"body {b}: {name:6s} parent = {parent:6s} pos in parent = "
          f"{m.body_pos[b]}  joints = {joints}")
print(f"nq = {m.nq}, nv = {m.nv}, ngeom = {m.ngeom}, nsite = {m.nsite}")

# --------------------------------------------------------------------------
# 2. What the <default> block filled in
# --------------------------------------------------------------------------
print("\n=== 2. Values from <default> ===")
print(f"joint damping = {m.dof_damping}  (from <joint damping='0.1'/>)")
for g in range(1, m.ngeom):                  # geom 0 is the floor
    print(f"geom {g} on {m.body(m.geom_bodyid[g]).name}: "
          f"type = {mujoco.mjtGeom(m.geom_type[g]).name}, radius = "
          f"{m.geom_size[g, 0]}, half-length = {m.geom_size[g, 1]:.3f}")
print("fromto sets the capsule's length and placement; the radius 0.03 "
      "comes from the default.")
print(f"link masses (capsules, rho = 1000): {m.body_mass[1:].round(4)} kg")


# --------------------------------------------------------------------------
# 3. The end-effector site vs forward kinematics by hand
# --------------------------------------------------------------------------
def ee_by_hand(q1, q2):
    return np.array([0.3 * np.cos(q1) + 0.25 * np.cos(q1 + q2),
                     0.3 * np.sin(q1) + 0.25 * np.sin(q1 + q2),
                     0.1])


print("\n=== 3. Site 'ee' vs forward kinematics ===")
for q in [(0.0, 0.0), (np.pi / 2, 0.0), (0.5, -1.0)]:
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)        # positions only; mj_forward also works
    print(f"q = ({q[0]:5.2f}, {q[1]:5.2f})  site = {d.site('ee').xpos.round(4)}"
          f"  by hand = {ee_by_hand(*q).round(4)}")


# --------------------------------------------------------------------------
# 4. Simulate: the arm swings in the horizontal plane and slows down
# --------------------------------------------------------------------------
def run(headless: bool, duration: float = 5.0):
    mujoco.mj_resetData(m, d)
    d.qvel[:] = [3.0, -6.0]           # rad/s, start both joints moving
    print("\n=== 4. Free swing with joint damping 0.1 ===")
    print(f"t = {d.time:4.1f} s  qvel = {d.qvel.round(3)}")

    def report():
        if abs(d.time - round(d.time)) < m.opt.timestep / 2 and d.time > 0:
            print(f"t = {d.time:4.1f} s  qvel = {d.qvel.round(3)}  "
                  f"ee = {d.site('ee').xpos.round(3)}")

    if headless:
        while d.time < duration:
            mujoco.mj_step(m, d)
            report()
        return

    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            step_start = time.perf_counter()
            mujoco.mj_step(m, d)
            report()
            v.sync()
            remaining = m.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="run 5 s of simulated time without a window")
    run(parser.parse_args().headless)
