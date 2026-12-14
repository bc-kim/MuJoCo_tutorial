"""Lecture 2, slides 5-6: bodies, joints, geoms and sites; joint types and nq/nv.

  free   nq = 7 (position + unit quaternion)   nv = 6
  ball   nq = 4 (unit quaternion)              nv = 3
  slide  nq = 1                                nv = 1
  hinge  nq = 1                                nv = 1

Because rotations are stored as quaternions, nq can be larger than nv.
A velocity is NOT (qpos2 - qpos1) / dt: use mj_differentiatePos, and go the
other way with mj_integratePos.

Run:   python 02_joint_types.py
"""

import mujoco
import numpy as np


def one_joint(jtype: str) -> mujoco.MjModel:
    """A single body with one joint of the given type."""
    joint = "<freejoint/>" if jtype == "free" else f'<joint type="{jtype}"/>'
    xml = f"""<mujoco><worldbody>
      <body pos="0 0 1">{joint}<geom type="box" size=".1 .1 .1"/></body>
    </worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


# --------------------------------------------------------------------------
# 1. The table on slide 6, measured
# --------------------------------------------------------------------------
print("=== 1. nq and nv per joint type ===")
print(f"{'type':6} {'nq':>3} {'nv':>3}   qpos at rest")
for jtype in ["free", "ball", "slide", "hinge"]:
    m = one_joint(jtype)
    d = mujoco.MjData(m)
    print(f"{jtype:6} {m.nq:3d} {m.nv:3d}   {d.qpos}")

# --------------------------------------------------------------------------
# 2. The two examples at the bottom of slide 6
# --------------------------------------------------------------------------
print("\n=== 2. Whole models ===")
seven_hinges = "<mujoco><worldbody>" + "".join(
    f'<body pos="0 0 0.1"><joint type="hinge" axis="0 1 0"/>'
    f'<geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02"/>'
    for _ in range(7)) + "</body>" * 7 + "</worldbody></mujoco>"
m = mujoco.MjModel.from_xml_string(seven_hinges)
print(f"7 hinges:  nq = {m.nq}, nv = {m.nv}")
m = one_joint("free")
print(f"free box:  nq = {m.nq}, nv = {m.nv}")

# A floating-base robot (free joint + hinges) always has nq = nv + 1.
from robot_descriptions import go2_mj_description  # noqa: E402
m = mujoco.MjModel.from_xml_path(go2_mj_description.MJCF_PATH)
print(f"Unitree Go2 (free base + 12 hinges): nq = {m.nq}, nv = {m.nv}")

# A body with no joint is welded to its parent: it adds no coordinates.
welded = """<mujoco><worldbody>
  <body name="base" pos="0 0 1"><joint type="hinge"/><geom size=".05"/>
    <body name="welded" pos="0.2 0 0"><geom size=".05"/></body>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(welded)
print(f"2 bodies, 1 joint (the child body has none): nbody = {m.nbody - 1}, "
      f"nq = {m.nq}, body_weldid = {m.body_weldid}")

# --------------------------------------------------------------------------
# 3. Velocity from two positions: plain difference vs mj_differentiatePos
# --------------------------------------------------------------------------
print("\n=== 3. Never compute a velocity as a plain difference of qpos ===")
m = one_joint("free")
d = mujoco.MjData(m)
d.qvel[:] = [0.5, 0.0, 0.0, 0.0, 0.0, 2.0]   # move along x, spin about z
dt = 0.01
q1 = d.qpos.copy()
mujoco.mj_integratePos(m, d.qpos, d.qvel, dt)   # q2 = q1 "+" qvel * dt
q2 = d.qpos.copy()

naive = (q2 - q1) / dt                           # shape (7,): wrong size!
v = np.zeros(m.nv)
mujoco.mj_differentiatePos(m, v, dt, q1, q2)     # shape (6,): correct
print(f"true qvel                     = {d.qvel}")
print(f"(q2 - q1)/dt          (nq = 7) = {naive.round(4)}")
print(f"mj_differentiatePos   (nv = 6) = {v.round(4)}")
print("The naive difference has 7 entries and the angular part is a")
print("quaternion rate (about half the angular velocity), not rad/s.")

# The ball joint: the same point
m = one_joint("ball")
q1 = np.array([1.0, 0, 0, 0])
angle = 0.3                                    # rotate 0.3 rad about z
q2 = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
v = np.zeros(3)
mujoco.mj_differentiatePos(m, v, 1.0, q1, q2)
print(f"ball joint, 0.3 rad about z in 1 s: mj_differentiatePos = {v.round(4)}, "
      f"plain difference = {(q2 - q1).round(4)}")
