"""Lecture 5, slide 8: adding orientation to the IK target.

  1. "Never subtract angles": an error across +-180 deg, quaternion vs angles.
  2. The slide's quaternion error code, checked against a known rotation.
  3. Position-only IK (slide 6) vs 6-D IK (slide 8) for a grasp pose: the
     position-only answer reaches the point but tilts the gripper.
  4. Weighting the rows: metres vs radians.

Run:   python 04_ik_orientation.py
"""

import mujoco
import numpy as np

from panda_scene import (DOWN, load_model, orientation_error, reset_home,
                         solve_ik, solve_ik_pose)

np.set_printoptions(precision=4, suppress=True, linewidth=100)


def quat_from_axis_angle(axis, angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), angle)
    return q


def angle_between(m, d, ee, q_target):
    return np.linalg.norm(orientation_error(m, d, ee, q_target))


# --------------------------------------------------------------------------
# 1. Never subtract angles
# --------------------------------------------------------------------------
print("=== 1. Error across +-180 deg ===")
yaw_cur, yaw_tgt = np.deg2rad(179.0), np.deg2rad(-179.0)
print(f"Angle subtraction: {np.rad2deg(yaw_tgt - yaw_cur):8.1f} deg")
q_cur = quat_from_axis_angle([0, 0, 1], yaw_cur)
q_tgt = quat_from_axis_angle([0, 0, 1], yaw_tgt)
q_inv, q_err, w = np.zeros(4), np.zeros(4), np.zeros(3)
mujoco.mju_negQuat(q_inv, q_cur)
mujoco.mju_mulQuat(q_err, q_tgt, q_inv)
mujoco.mju_quat2Vel(w, q_err, 1.0)
print(f"Quaternion error:  {np.rad2deg(w[2]):8.1f} deg about z   (w = {w})")
print("Subtracting angles would turn the wrist almost a full circle.")

# --------------------------------------------------------------------------
# 2. Slide-8 code: check the sign and frame of w
# --------------------------------------------------------------------------
print("\n=== 2. Slide-8 error code on the Panda's tcp site ===")
m = load_model()
d = mujoco.MjData(m)
ee = m.site("tcp").id
reset_home(m, d)

q_cur = np.zeros(4)
mujoco.mju_mat2Quat(q_cur, d.site_xmat[ee])
# Target: the current orientation turned by +0.3 rad about the WORLD z axis.
q_turn = quat_from_axis_angle([0, 0, 1], 0.3)
q_target = np.zeros(4)
mujoco.mju_mulQuat(q_target, q_turn, q_cur)
w = orientation_error(m, d, ee, q_target)       # the slide's five lines
print(f"tcp orientation now: {q_cur}")
print(f"w for +0.3 rad about world z: {w}")
print("w is axis * angle in the WORLD frame, the same frame as jacr from")
print("mj_jacSite, so e = [dx, w] and J = [jacp; jacr] match row by row.")

# --------------------------------------------------------------------------
# 3. Position-only vs 6-D IK for a grasp pose
# --------------------------------------------------------------------------
print("\n=== 3. Position-only vs position + orientation ===")
target_pos = np.array([0.30, 0.40, 0.15])       # off to the side, low
d_plan = mujoco.MjData(m)

reset_home(m, d_plan)
solve_ik(m, d_plan, target_pos, ee)
mujoco.mj_forward(m, d_plan)
e_pos = np.linalg.norm(target_pos - d_plan.site_xpos[ee])
e_ang = angle_between(m, d_plan, ee, DOWN)
z_axis = d_plan.site_xmat[ee].reshape(3, 3)[:, 2]
print(f"position only: pos error {e_pos * 1e3:6.3f} mm, "
      f"rotation error {np.rad2deg(e_ang):5.1f} deg, approach axis tilted "
      f"{np.rad2deg(np.arccos(-z_axis[2])):4.1f} deg from straight down")

reset_home(m, d_plan)
_, e_pos, e_ang = solve_ik_pose(m, d_plan, target_pos, DOWN, ee)
z_axis = d_plan.site_xmat[ee].reshape(3, 3)[:, 2]
print(f"6-D:           pos error {e_pos * 1e3:6.3f} mm, "
      f"rotation error {np.rad2deg(e_ang):5.1f} deg, approach axis tilted "
      f"{np.rad2deg(np.arccos(-z_axis[2])):4.1f} deg from straight down")
print("For a top-down grasp the orientation must be part of the target.")

# --------------------------------------------------------------------------
# 4. Weighting the rows
# --------------------------------------------------------------------------
print("\n=== 4. Row weights: 1 rad of orientation error counts as w m ===")
print(f"{'rot weight':>10} {'pos error [mm]':>15} {'angle error [deg]':>18}"
      "   (after 15 iterations)")
for wr in [0.01, 0.1, 0.5, 2.0]:
    reset_home(m, d_plan)
    _, e_pos, e_ang = solve_ik_pose(m, d_plan, target_pos, DOWN, ee,
                                    rot_weight=wr, iters=15)
    print(f"{wr:10.2f} {e_pos * 1e3:15.3f} {np.rad2deg(e_ang):18.3f}")
print("With a small weight the orientation rows are tiny next to the")
print("damping lambda^2, so they are neglected and converge slowly.")
print("Weights of about 0.5-2 (1 rad ~ 0.5-2 m) balance both errors here.")
