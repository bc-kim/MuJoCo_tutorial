"""Lecture 5, slides 5-6: iterative IK with damped least squares.

    dq = J^T (J J^T + lambda^2 I)^-1 e

  1. The slide-6 function, unchanged, on the bare Panda (panda.xml).
  2. The same function in a scene with a free-joint box: the clip line breaks.
     panda_scene.solve_ik is the fixed version used in the other scripts.
  3. Effect of lambda on the number of iterations and the final error.
  4. Solve on a planning copy d_plan, then let the position actuators of the
     running simulation d track the answer.

Run:   python 02_ik_dls.py
"""

import time

import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

from panda_scene import HOME, load_model, reset_home, solve_ik

np.set_printoptions(precision=4, suppress=True, linewidth=100)


# Slide 6, character for character (plus a counter for the printout).
def solve_ik_slide(m, d, target, ee, lam=0.05, iters=200, tol=1e-4):
    J = np.zeros((3, m.nv))
    for it in range(iters):
        mujoco.mj_forward(m, d)
        e = target - d.site_xpos[ee]
        if np.linalg.norm(e) < tol:
            break
        mujoco.mj_jacSite(m, d, J, None, ee)
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), e)
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)    # safe for quaternions
        d.qpos[:] = np.clip(d.qpos, m.jnt_range[:, 0], m.jnt_range[:, 1])
    solve_ik_slide.iterations = it
    return d.qpos.copy()


def ik_with_count(m, d, target, ee, lam, iters=200, tol=1e-4):
    """Same algorithm as panda_scene.solve_ik, returns (iterations, error)."""
    for it in range(1, iters + 1):
        solve_ik(m, d, target, ee, lam=lam, iters=1, tol=tol)
        mujoco.mj_forward(m, d)
        err = np.linalg.norm(target - d.site_xpos[ee])
        if err < tol:
            break
    return it, err


target = np.array([0.45, 0.20, 0.25])

# --------------------------------------------------------------------------
# 1. Slide code on the bare Panda: 9 qpos, 9 limited joints -> works
# --------------------------------------------------------------------------
print("=== 1. Slide-6 code on the bare Menagerie Panda ===")
spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)
spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])
m0 = spec.compile()
d0 = mujoco.MjData(m0)
d0.qpos[:7] = HOME
t0 = time.perf_counter()
q = solve_ik_slide(m0, d0, target, m0.site("tcp").id)
ms = (time.perf_counter() - t0) * 1e3
print(f"nq = {m0.nq}, jnt_range rows = {m0.njnt}")
print(f"q = {q[:7]}")
print(f"error = {np.linalg.norm(target - d0.site_xpos[m0.site('tcp').id]) * 1e3:.3f} mm"
      f" after {solve_ik_slide.iterations} iterations, {ms:.1f} ms")

# --------------------------------------------------------------------------
# 2. Same code with a box (free joint) in the scene
# --------------------------------------------------------------------------
print("\n=== 2. Slide-6 code with a free-joint box in the scene ===")
m = load_model()
d = mujoco.MjData(m)
ee = m.site("tcp").id
reset_home(m, d)
d_plan = mujoco.MjData(m)
d_plan.qpos[:] = d.qpos
try:
    solve_ik_slide(m, d_plan, target, ee)
except ValueError as err:
    print(f"ValueError: {err}")
    print(f"nq = {m.nq} but jnt_range has {m.njnt} rows (one per joint).")
    print("Fix (panda_scene.solve_ik): clip only the arm joints' qpos entries.")

# --------------------------------------------------------------------------
# 3. Damping: iterations and final error for a reachable target
# --------------------------------------------------------------------------
print("\n=== 3. Effect of lambda (reachable target, start at home) ===")
print(f"{'lambda':>7} {'iterations':>10} {'final error [mm]':>17}")
for lam in [0.0, 0.01, 0.05, 0.2, 0.5]:
    reset_home(m, d_plan)
    it, err = ik_with_count(m, d_plan, target, ee, lam)
    print(f"{lam:7.2f} {it:10d} {err * 1e3:17.4f}")
print("Away from singularities lambda = 0 converges fastest; the damping")
print("only slows it down a little. Slide 7 shows where damping matters.")

# --------------------------------------------------------------------------
# 4. Plan on d_plan, track with the position actuators on d
# --------------------------------------------------------------------------
print("\n=== 4. Plan on d_plan, execute on d ===")
reset_home(m, d)
mujoco.mj_step(m, d, 500)              # let the arm settle under gravity
d_plan.qpos[:] = d.qpos                # copy the current state (slide 12)
q_before = d.qpos.copy()
q_goal = solve_ik(m, d_plan, target, ee)
print(f"d.qpos unchanged by planning: {np.array_equal(d.qpos, q_before)}")

d.ctrl[:7] = q_goal[:7]                # ctrl of a position actuator = angle
for t_check in [0.25, 0.5, 1.0, 2.0]:
    while d.time < 1.0 + t_check:
        mujoco.mj_step(m, d)
    err = np.linalg.norm(target - d.site_xpos[ee])
    print(f"t = {t_check:4.2f} s after the command: tcp error = {err * 1e3:6.2f} mm")
sag = d.site_xpos[ee][2] - target[2]
print(f"Remaining error is mostly a sag of {sag * 1e3:.1f} mm in z: the Menagerie")
print("servos are pure PD (no gravity compensation), so gravity needs a small")
print("steady joint error. Lecture 4's gravity compensation would remove it.")
