"""Lecture 3, slides 9-10: four entry points into the pipeline.

  mj_step              stages 1-6, time moves by h
  mj_forward           stages 1-5, time does not move
  mj_inverse           given q, qdot, qacc: the forces that produce qacc
  mj_step1 / mj_step2  mj_step split before / after actuation

Part 1  slide 10 code: place the arm with mj_forward, then ask mj_inverse what
        torques a desired acceleration needs.
Part 2  slide 9 notes: the forward-inverse sanity check.
Part 3  using mj_inverse along a trajectory (open-loop computed torque), and
        checking the torques against the motor limits.
Part 4  mj_step1 / mj_step2: compute ctrl from the freshly updated state.

Run:   python 04_forward_inverse.py
"""

from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)
HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))
d = mujoco.MjData(m)
arm = [m.joint("j1").dofadr[0], m.joint("j2").dofadr[0]]   # dofs 0 and 1

# Let the box settle first, so its contacts are in a realistic state.
while d.time < 0.5:
    mujoco.mj_step(m, d)
q0 = d.qpos.copy()
q0[[m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]] = [-0.3, 0.8]

# --------------------------------------------------------------------------
# 1. Slide 10: setting a state, then asking questions
# --------------------------------------------------------------------------
print("=== Slide 10 ===")
qacc_des = np.zeros(m.nv)
qacc_des[arm] = [2.0, -1.0]          # desired joint accelerations [rad/s^2]

ee = m.site("ee").id
d.qpos[:] = q0; d.qvel[:] = 0
mujoco.mj_forward(m, d)            # poses, contacts, sensors; time unchanged
print(d.site_xpos[ee], d.ncon)

d.qacc[:] = qacc_des
mujoco.mj_inverse(m, d)
tau = d.qfrc_inverse.copy()        # forces that would produce qacc_des
print(f"time is still {d.time:.3f} s")
print(f"tau for the arm joints = {tau[arm]} N m")
print(f"tau for the box dofs   = {np.delete(tau, arm)}  (~0: the floor holds the box)")

# Check: apply tau as motor torques and run forward dynamics.
d.ctrl[:] = tau[arm]
mujoco.mj_forward(m, d)
print(f"forward with ctrl = tau gives qacc = {d.qacc[arm]}  (wanted {qacc_des[arm]})")

# --------------------------------------------------------------------------
# 2. Slide 9 notes: forward, copy qacc, inverse, compare with applied forces
# --------------------------------------------------------------------------
print("\n=== Slide 9 notes: forward-inverse check ===")
d.qpos[:] = q0
d.qvel[arm] = [0.5, -1.0]
d.ctrl[:] = [3.0, -1.0]
d.qfrc_applied[arm[0]] = 0.4
mujoco.mj_forward(m, d)
qacc = d.qacc.copy()                     # the acceleration forward dynamics found
d.qacc[:] = qacc
mujoco.mj_inverse(m, d)
applied = d.qfrc_actuator + d.qfrc_applied   # (+ J^T xfrc_applied, zero here)
print(f"qfrc_inverse (arm)           = {d.qfrc_inverse[arm]}")
print(f"qfrc_actuator + qfrc_applied = {applied[arm]}")
print(f"max difference over all dofs = {np.abs(d.qfrc_inverse - applied).max():.2e}")

# MuJoCo can run this check for you at every mj_forward:
m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_FWDINV
mujoco.mj_forward(m, d)
print(f"with the fwdinv flag: d.solver_fwdinv = {d.solver_fwdinv}"
      "  (constraint and applied-force mismatch; ~0 is good)")
m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_FWDINV)
d.qfrc_applied[:] = 0

# --------------------------------------------------------------------------
# 3. Torques for a whole trajectory: are the motors strong enough?
# --------------------------------------------------------------------------
print("\n=== Torques along a trajectory (open-loop computed torque) ===")
T, w = 2.0, 2 * np.pi            # 2 s, 1 Hz swing
amp = np.array([0.6, 0.8])


def desired(t):
    """q, qdot, qddot of a sinusoid around q0 for both arm joints."""
    base = q0[[m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]]
    return (base + amp * np.sin(w * t), amp * w * np.cos(w * t),
            -amp * w ** 2 * np.sin(w * t))


dinv = mujoco.MjData(m)          # a second mjData just for inverse dynamics
mujoco.mj_resetData(m, d)
d.qpos[:] = q0
d.qvel[arm] = desired(0.0)[1]
mujoco.mj_forward(m, d)
peak, err = np.zeros(2), 0.0
while d.time < T:
    qd, vd, ad = desired(d.time)
    mujoco.mj_copyData(dinv, m, d)          # same box state, desired arm state
    dinv.qpos[[0, 1]] = qd; dinv.qvel[arm] = vd; dinv.qacc[:] = 0; dinv.qacc[arm] = ad
    mujoco.mj_inverse(m, dinv)
    d.ctrl[:] = dinv.qfrc_inverse[arm]      # feed-forward only, no feedback
    peak = np.maximum(peak, np.abs(d.ctrl))
    mujoco.mj_step(m, d)
    err = max(err, np.abs(d.qpos[[0, 1]] - desired(d.time)[0]).max())
limit = m.actuator_ctrlrange[:, 1]
print(f"peak torque needed: j1 {peak[0]:.2f} N m, j2 {peak[1]:.2f} N m "
      f"(motor limits {limit[0]:.0f}, {limit[1]:.0f} N m) -> strong enough: "
      f"{bool(np.all(peak <= limit))}")
print(f"tracking error with feed-forward torques only: {np.degrees(err):.3f} deg "
      "(Lecture 4 adds feedback)")

# --------------------------------------------------------------------------
# 4. mj_step1 / mj_step2: the controller sees the current state
# --------------------------------------------------------------------------
print("\n=== mj_step1 / mj_step2 ===")
# After mj_step, d.qpos is the new state, but derived quantities such as
# d.site_xpos and d.sensordata are still from the start of that step.
# mj_step1 runs the position and velocity stages (and sensors) on the current
# qpos/qvel; then we compute ctrl; mj_step2 does actuation to integration.
mujoco.mj_resetData(m, d)
d.qpos[:] = q0
d.qvel[arm] = [2.0, -2.0]
mujoco.mj_forward(m, d)
mujoco.mj_step(m, d)
stale = d.sensor("ee_pos").data.copy()      # computed before the integration
mujoco.mj_step1(m, d)                       # stages 1-2 on the new state
fresh = d.sensor("ee_pos").data.copy()
print(f"ee sensor right after mj_step : {stale}  (one step old)")
print(f"ee sensor after mj_step1      : {fresh}  (current)")
print(f"difference: {np.linalg.norm(fresh - stale) * 1000:.3f} mm at "
      f"{np.linalg.norm(d.qvel[arm]):.1f} rad/s joint speed")
d.ctrl[:] = -5.0 * d.sensor("j1_vel").data[0], 0.0   # e.g. damp j1 with fresh data
mujoco.mj_step2(m, d)
print(f"time after mj_step2: {d.time:.3f} s  (one full step, same as mj_step)")
print("Note: the split works with Euler, implicit and implicitfast; with RK4,"
      " mj_step2 falls back to Euler integration.")
