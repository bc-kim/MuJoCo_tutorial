"""Lecture 5, slides 3-4: forward kinematics, inverse kinematics and the Jacobian.

  Forward kinematics   q -> x     one answer, computed by mj_forward
  Inverse kinematics   x -> q     none, one or many answers
  Jacobian             dx = J(q) dq     for small steps

The script uses the Menagerie Franka Panda with a box on the floor
(pick_place_scene.xml) and a "tcp" site between the fingertips.

Run:   python 01_jacobian.py
"""

import mujoco
import numpy as np

from panda_scene import load_model, reset_home, solve_ik

np.set_printoptions(precision=4, suppress=True, linewidth=100)

m = load_model()
d = mujoco.MjData(m)
reset_home(m, d)
ee = m.site("tcp").id          # slide code calls the end-effector site "ee"

# --------------------------------------------------------------------------
# 1. Forward kinematics: one q gives exactly one hand pose (slide 3)
# --------------------------------------------------------------------------
print("=== 1. Forward kinematics ===")
print(f"arm q    = {d.qpos[:7]}")
print(f"tcp pos  = {d.site_xpos[ee]}  (computed by mj_forward)")

# --------------------------------------------------------------------------
# 2. Inverse kinematics: one target, many answers (slide 3, notes)
# --------------------------------------------------------------------------
# Solve the same target from two different starting postures. The 7-joint
# arm has one more joint than a 6-D pose needs, and here we only ask for a
# 3-D position, so the solutions differ but both reach the target.
print("\n=== 2. Inverse kinematics: same target, different answers ===")
target = np.array([0.45, 0.15, 0.30])
d_plan = mujoco.MjData(m)      # planning copy, as on slide 6
for start_j1 in (0.0, 1.0):
    reset_home(m, d_plan)
    d_plan.qpos[0] = start_j1          # rotate the base joint first
    q = solve_ik(m, d_plan, target, ee)
    err = np.linalg.norm(target - d_plan.site_xpos[ee])
    print(f"start joint1 = {start_j1:.1f} -> q = {q[:7]}, error = {err * 1e3:.3f} mm")

# --------------------------------------------------------------------------
# 3. The Jacobian (slide 4 code, unchanged)
# --------------------------------------------------------------------------
print("\n=== 3. Jacobian of the tcp site ===")
jacp = np.zeros((3, m.nv))  # position
jacr = np.zeros((3, m.nv))  # rotation
mujoco.mj_jacSite(m, d, jacp, jacr, ee)
J = np.vstack([jacp, jacr])  # 6 x nv
print(f"m.nq = {m.nq}, m.nv = {m.nv}  ->  J has shape {J.shape}")
print("Columns are degrees of freedom (nv), not qpos entries: the box's free")
print("joint has 7 qpos (position + quaternion) but 6 dofs.")
print(f"Column norms per dof: {np.linalg.norm(J, axis=0)}")
print("dofs 0-6: arm joints; 7-8: fingers (do not move the tcp site,")
print("which is fixed to the hand); 9-14: the box (not attached to the arm).")

# Check dx ~ J dq with a small random joint step.
rng = np.random.default_rng(0)
dq = np.zeros(m.nv)
dq[:7] = 1e-4 * rng.standard_normal(7)
x0 = d.site_xpos[ee].copy()
d2 = mujoco.MjData(m)
d2.qpos[:] = d.qpos
mujoco.mj_integratePos(m, d2.qpos, dq, 1.0)
mujoco.mj_forward(m, d2)
dx_true = d2.site_xpos[ee] - x0
dx_lin = jacp @ dq
print(f"\nSmall step |dq| = {np.linalg.norm(dq):.1e} rad")
print(f"  true dx  (two mj_forward calls) = {dx_true * 1e3} mm")
print(f"  linear dx (J dq)                = {dx_lin * 1e3} mm")
print(f"  relative difference             = "
      f"{np.linalg.norm(dx_true - dx_lin) / np.linalg.norm(dx_true):.1e}")

# --------------------------------------------------------------------------
# 4. The three Jacobian functions in the slide table
# --------------------------------------------------------------------------
print("\n=== 4. mj_jacSite, mj_jacBody, mj_jac ===")
hand = m.body("hand").id
jp_body = np.zeros((3, m.nv))
mujoco.mj_jacBody(m, d, jp_body, None, hand)       # origin of the hand frame
jp_point = np.zeros((3, m.nv))
# mj_jac: any world point attached to a body. Using the tcp position on the
# hand body must give the same answer as mj_jacSite.
mujoco.mj_jac(m, d, jp_point, None, d.site_xpos[ee], hand)
print(f"|mj_jac(point = tcp) - mj_jacSite|  = {np.abs(jp_point - jacp).max():.1e}")
print(f"|mj_jacBody(hand) - mj_jacSite|     = {np.abs(jp_body - jacp).max():.3f}"
      "  (different point: hand origin is 10 cm above the tcp)")
print("Rotation part: every point on a rigid body has the same jacr.")

# --------------------------------------------------------------------------
# 5. Why mj_forward first (slide 4, notes)
# --------------------------------------------------------------------------
print("\n=== 5. Stale Jacobian: change qpos without mj_forward ===")
d.qpos[1] += 0.5                      # bend joint 2 by 0.5 rad
stale = np.zeros((3, m.nv))
mujoco.mj_jacSite(m, d, stale, None, ee)     # still uses the old xpos/xmat
mujoco.mj_kinematics(m, d)                   # the minimum the notes mention:
mujoco.mj_comPos(m, d)                       # kinematics + com positions
fresh = np.zeros((3, m.nv))
mujoco.mj_jacSite(m, d, fresh, None, ee)
print(f"max |J_stale - J_fresh| = {np.abs(stale - fresh).max():.3f}")
print("The stale Jacobian belongs to the old pose. Call mj_forward (or at")
print("least mj_kinematics and mj_comPos) after changing qpos.")
