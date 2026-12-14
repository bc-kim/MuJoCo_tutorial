"""Lecture 3, slides 3-5: inside one call to mj_step.

mj_step = mj_forward (stages 1-5) + integration (stage 6). The Python bindings
expose each stage as its own function, so we can call them one at a time and
watch which mjData fields each stage fills in:

  1 Position      mj_fwdPosition      xpos, M, ncon, nefc        (+ mj_sensorPos)
  2 Velocity      mj_fwdVelocity      qfrc_bias, qfrc_passive    (+ mj_sensorVel)
  3 Actuation     mj_fwdActuation     qfrc_actuator
  4 Acceleration  mj_fwdAcceleration  qfrc_smooth, qacc_smooth
  5 Constraint    mj_fwdConstraint    qfrc_constraint, qacc      (+ mj_sensorAcc)
  6 Integration   mj_Euler            qpos, qvel, time

Then we check the equation of motion from slide 5 with the real numbers:
    M(q) qacc + qfrc_bias = qfrc_passive + qfrc_actuator + qfrc_applied
                            + J^T xfrc_applied + qfrc_constraint

Run:   python 01_pipeline_stages.py
"""

from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)
HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))


def set_state(d):
    """A state in which every force term of slide 5 is non-zero."""
    mujoco.mj_resetData(m, d)
    d.joint("j1").qpos = -0.5       # arm raised; the j1 spring pulls it back to 0
    d.joint("j2").qpos = 2.01       # just past the +2 rad limit: a limit row
    d.joint("j1").qvel = 1.0        # moving: damping and Coriolis forces
    d.joint("j2").qvel = 0.5       # moving further into the limit
    d.ctrl[:] = [1.0, -0.5]         # motor torques [N m]
    d.qfrc_applied[m.joint("j1").dofadr[0]] = 0.2    # joint-space push [N m]
    d.body("link2").xfrc_applied[:3] = [0, 0, 5.0]   # 5 N upward on link2


def full_M(d):
    """d.M is stored sparse. Expand it to nv x nv (mj_fullM takes m, d, dst)."""
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    return M


def show(label, **fields):
    print(f"\n--- after {label}")
    for name, value in fields.items():
        print(f"  {name:16} = {value}")


# --------------------------------------------------------------------------
# 1. Run the stages one at a time (slide 3)
# --------------------------------------------------------------------------
d = mujoco.MjData(m)
set_state(d)
arm = slice(0, 2)     # dofs of the arm (j1, j2); dofs 2..7 belong to the box

print("=== Stages of mj_forward, called one by one ===")
show("nothing (fresh state)", site_xpos_ee=d.site("ee").xpos, ncon=d.ncon,
     qfrc_bias=d.qfrc_bias[arm], qacc=d.qacc[arm])

mujoco.mj_fwdPosition(m, d)   # stage 1: needs only qpos
mujoco.mj_sensorPos(m, d)     # position sensors become valid now
show("1 mj_fwdPosition", site_xpos_ee=d.site("ee").xpos,
     M_diag=np.diag(full_M(d)),
     ncon=d.ncon, nefc=d.nefc,
     # One row for the joint limit, 4 rows per contact (pyramidal, condim 3)
     efc_rows={n: int(np.sum(d.efc_type == t)) for n, t in
               [("limit", mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
                ("contact", mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)]},
     sensor_j1_pos=d.sensor("j1_pos").data, sensor_ee_pos=d.sensor("ee_pos").data)

mujoco.mj_fwdVelocity(m, d)   # stage 2: Coriolis/centrifugal/gravity, springs, dampers
mujoco.mj_sensorVel(m, d)
show("2 mj_fwdVelocity", qfrc_bias=d.qfrc_bias[arm],
     qfrc_passive=d.qfrc_passive[arm], sensor_j1_vel=d.sensor("j1_vel").data)

mujoco.mj_fwdActuation(m, d)  # stage 3: ctrl -> actuator forces (gain, gear)
show("3 mj_fwdActuation", actuator_force=d.actuator_force,
     qfrc_actuator=d.qfrc_actuator[arm])

mujoco.mj_fwdAcceleration(m, d)  # stage 4: unconstrained acceleration
show("4 mj_fwdAcceleration", qfrc_smooth=d.qfrc_smooth[arm],
     qacc_smooth=d.qacc_smooth[arm])

mujoco.mj_fwdConstraint(m, d)  # stage 5: the solver finds contact/limit forces
mujoco.mj_sensorAcc(m, d)      # force/acceleration sensors need stage 5
show("5 mj_fwdConstraint", efc_force_limit=d.efc_force[:1],
     qfrc_constraint=d.qfrc_constraint[arm], qacc=d.qacc[arm],
     sensor_ee_acc=d.sensor("ee_acc").data)
print("  The limit row on j2 pushes it back: qacc[j2] differs from qacc_smooth[j2].")

# The stages together are exactly mj_forward.
d_ref = mujoco.MjData(m)
set_state(d_ref)
mujoco.mj_forward(m, d_ref)
same = (np.array_equal(d.qacc, d_ref.qacc)
        and np.array_equal(d.sensordata, d_ref.sensordata))
print(f"\nStages 1-5 give the same qacc and sensordata as mj_forward: {same}")

# --------------------------------------------------------------------------
# 2. Stage 6: integration. mj_step = mj_forward + integrator
# --------------------------------------------------------------------------
print("\n=== Stage 6: integration ===")
mujoco.mj_Euler(m, d)         # default integrator (option integrator="Euler")
d_step = mujoco.MjData(m)
set_state(d_step)
mujoco.mj_step(m, d_step)
print(f"time after mj_Euler: {d.time}   after mj_step: {d_step.time}")
print("qpos identical:", np.array_equal(d.qpos, d_step.qpos),
      "| qvel identical:", np.array_equal(d.qvel, d_step.qvel))

# --------------------------------------------------------------------------
# 3. Every force has a name in mjData (slide 5)
# --------------------------------------------------------------------------
print("\n=== Slide 5: M qacc + c = tau + J^T f, with the field names ===")
d = mujoco.MjData(m)
set_state(d)
mujoco.mj_forward(m, d)

M = full_M(d)                 # joint-space inertia matrix M(q), nv x nv

# xfrc_applied is a Cartesian force on a body. MuJoCo maps it to joint space
# as J^T F. We do the same by hand with mj_applyFT, to show where it goes.
qfrc_xfrc = np.zeros(m.nv)
link2 = m.body("link2").id
mujoco.mj_applyFT(m, d, d.xfrc_applied[link2, :3], d.xfrc_applied[link2, 3:],
                  d.xipos[link2], link2, qfrc_xfrc)

lhs = M @ d.qacc + d.qfrc_bias
rhs = (d.qfrc_passive + d.qfrc_actuator + d.qfrc_applied + qfrc_xfrc
       + d.qfrc_constraint)
print(f"{'dof':>4} {'bias':>9} {'passive':>9} {'actuator':>9} {'applied':>9} "
      f"{'J^T xfrc':>9} {'constr.':>9} | {'M qacc+c':>9} {'sum rhs':>9}")
for i in range(m.nv):
    print(f"{i:4d} {d.qfrc_bias[i]:9.3f} {d.qfrc_passive[i]:9.3f} "
          f"{d.qfrc_actuator[i]:9.3f} {d.qfrc_applied[i]:9.3f} "
          f"{qfrc_xfrc[i]:9.3f} {d.qfrc_constraint[i]:9.3f} | "
          f"{lhs[i]:9.3f} {rhs[i]:9.3f}")
print(f"max |lhs - rhs| = {np.abs(lhs - rhs).max():.2e}  (all vectors have length nv = {m.nv})")
print("Note: xfrc_applied does not show up in qfrc_applied; it is added inside")
print("qfrc_smooth. Check: qfrc_smooth = passive - bias + actuator + applied + J^T xfrc:",
      np.allclose(d.qfrc_smooth, d.qfrc_passive - d.qfrc_bias + d.qfrc_actuator
                  + d.qfrc_applied + qfrc_xfrc))
print("Box dofs 2-7: gravity in qfrc_bias is balanced by the contact force"
      " in qfrc_constraint (the box rests on the floor).")
