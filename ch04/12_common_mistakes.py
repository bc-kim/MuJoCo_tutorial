"""Lecture 4, slide 21: common mistakes when adding control.

Three of the six rows are shown here; the others have their own scripts:

  row 1  writing beyond ctrlrange              -> here (and 01)
  row 2  own PD on top of position actuators   -> here
  row 3  control at every physics step         -> 08_control_rate.py
  row 4  no armature, friction, torque limits  -> 02_motor_realism.py
  row 5  indexing qpos as if nq = nv           -> here
  row 6  controller uses the exact model       -> 10_compare_controllers.py

Run:   python 12_common_mistakes.py
"""

from pathlib import Path

import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

HERE = Path(__file__).parent

# --------------------------------------------------------------------------
# Row 1: writing beyond ctrlrange
# --------------------------------------------------------------------------
print("=== Row 1: commands beyond ctrlrange do nothing ===")
m = mujoco.MjModel.from_xml_path(str(HERE / "actuators.xml"))
d = mujoco.MjData(m)
for u in [0.5, 1.0, 2.0, 10.0]:
    d.actuator("shoulder").ctrl = u
    mujoco.mj_step(m, d)
    print(f"wrote {u:5.1f} -> d.ctrl = {d.ctrl[0]:5.1f}, "
          f"actuator_force = {d.actuator_force[0]:4.1f}, "
          f"joint torque = {d.qfrc_actuator[0]:6.1f} N*m")
# NOTE: the slide says "Print d.ctrl after the step". In MuJoCo 4.1 d.ctrl is
# NOT clamped in place (it still shows what you wrote); the clamping happens
# inside the force computation. Print d.actuator_force instead, or check
# your command against m.actuator_ctrlrange yourself:
lo, hi = m.actuator_ctrlrange[m.actuator("shoulder").id]
print(f"check: 10.0 outside [{lo}, {hi}] -> {not lo <= 10.0 <= hi}")

# --------------------------------------------------------------------------
# Row 2: a torque controller written into position actuators
# --------------------------------------------------------------------------
print("\n=== Row 2: own PD law on the Menagerie Panda's position actuators ===")
pm = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
q_home = pm.key("home").qpos[:7].copy()
q_des = q_home + np.array([0.3, 0.3, 0, 0.3, 0, 0, 0])


def run_panda(law, T=3.0):
    """Run for T s; return max error and max joint speed over the last second."""
    pd_ = mujoco.MjData(pm)
    mujoco.mj_resetDataKeyframe(pm, pd_, pm.key("home").id)
    err = speed = 0.0
    while pd_.time < T:
        pd_.ctrl[:7] = law(pd_)
        mujoco.mj_step(pm, pd_)
        if pd_.time > T - 1.0:
            err = max(err, np.abs(q_des - pd_.qpos[:7]).max())
            speed = max(speed, np.abs(pd_.qvel[:7]).max())
    return err, speed


laws = {
    # Right: these actuators are servos; ctrl is the TARGET ANGLE in rad.
    "ctrl = q_des (as designed)": lambda d_: q_des,
    # Wrong: a PD + gravity torque law (N*m) read as a target angle [rad],
    # clamped to ctrlrange and fed through the servo's own PD loop.
    "ctrl = torque law Kp e + Kd de + c": lambda d_: (
        200 * (q_des - d_.qpos[:7]) - 20 * d_.qvel[:7] + d_.qfrc_bias[:7]),
    # Wrong: servo target plus your own PD correction: two loops in series.
    "ctrl = q_des + own PD (10 e - 1 de)": lambda d_: (
        q_des + 10 * (q_des - d_.qpos[:7]) - 1.0 * d_.qvel[:7]),
}
print(f"{'':38} {'max |e|, last 1 s':>18} {'max |qdot|, last 1 s':>21}")
for name, law in laws.items():
    err, speed = run_panda(law)
    print(f"{name:38} {err:14.4f} rad {speed:15.3f} rad/s")
print("The servo alone settles. Either misuse leaves the arm oscillating:")
print("the two loops fight, and the gains no longer mean what you set.")
print("Fix: replace the actuators with <motor> (panda_torque.py) for your own law.")

# --------------------------------------------------------------------------
# Row 5: nq != nv with free (or ball) joints
# --------------------------------------------------------------------------
print("\n=== Row 5: indexing qpos as if nq = nv ===")
ms = mujoco.MjModel.from_xml_path(str(HERE / "sensors.xml"))
ds = mujoco.MjData(ms)
ds.joint("j1").qpos = 0.7
ds.joint("j1").qvel = -1.5
print(f"sensors.xml: nq = {ms.nq}, nv = {ms.nv} "
      "(free joint: 7 qpos = xyz + quaternion, 6 qvel)")
for j in range(ms.njnt):
    jj = ms.joint(j)
    print(f"  joint {jj.name or '(free)':8} type {mujoco.mjtJoint(jj.type[0]).name:12} "
          f"qposadr {jj.qposadr[0]:2d}  dofadr {jj.dofadr[0]:2d}")
i = ms.joint("j1").dofadr[0]      # 6: the hinge's index in qvel ...
print(f"wrong: d.qpos[{i}] (its qvel index) = {ds.qpos[i]:.3f}  <- a quaternion component of the base")
print(f"right: d.joint('j1').qpos = {ds.joint('j1').qpos[0]:.3f}, "
      f"d.qpos[qposadr={ms.joint('j1').qposadr[0]}] = {ds.qpos[ms.joint('j1').qposadr[0]]:.3f}")
print(f"right: d.joint('j1').qvel = {ds.joint('j1').qvel[0]:.3f}, "
      f"d.qvel[dofadr={i}] = {ds.qvel[i]:.3f}")
