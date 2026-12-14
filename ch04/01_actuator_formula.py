"""Lecture 4, slides 3-5: how an actuator turns ctrl into force.

Every MuJoCo actuator computes the same formula

    force  = gain * ctrl + b0 + b1 * length + b2 * velocity   (clamped to forcerange)
    torque = gear * force                                     (added to qfrc_actuator)

and the shortcut elements <motor>, <position>, <velocity> only fill in
gainprm and biasprm. This script

  1. prints the gain and bias each element writes into the model,
  2. recomputes actuator_force by hand and compares it with MuJoCo,
  3. shows that <position> and an equivalent <general> are the same thing,
  4. shows the silent ctrlrange clamping and named access to ctrl.

Run:   python 01_actuator_formula.py
       python -m mujoco.viewer --mjcf=actuators.xml   (move the sliders)
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "actuators.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. What each shortcut element writes into gainprm / biasprm (slides 3-4)
# --------------------------------------------------------------------------
print("=== 1. gain and bias of each actuator (slide 4 table) ===")
print(f"{'name':9} {'gain':>6} {'b0':>6} {'b1':>7} {'b2':>7} {'gear':>5}  ctrlrange")
for i in range(m.nu):
    a = m.actuator(i)
    print(f"{a.name:9} {a.gainprm[0]:6.0f} {a.biasprm[0]:6.0f} {a.biasprm[1]:7.0f} "
          f"{a.biasprm[2]:7.0f} {a.gear[0]:5.0f}  {a.ctrlrange}"
          f"{'' if m.actuator_ctrllimited[i] else '  (not limited)'}")
print("motor:    force = 1 * ctrl")
print("position: force = kp*ctrl - kp*q - kv*qdot = kp (ctrl - q) - kv qdot")
print("velocity: force = kv*ctrl - kv*qdot        = kv (ctrl - qdot)")

# --------------------------------------------------------------------------
# 2. Recompute the force by hand at an arbitrary state
# --------------------------------------------------------------------------
print("\n=== 2. force = gain*ctrl + b0 + b1*length + b2*velocity ===")
d.qpos[:] = [0.3, -0.4, 1.0]
d.qvel[:] = [0.5, 1.5, -2.0]
d.ctrl[:] = [0.7, 0.2, 3.0]           # torque cmd, target angle, target speed
mujoco.mj_forward(m, d)               # computes actuator_length/velocity/force

for i in range(m.nu):
    a = m.actuator(i)
    # length and velocity of the *actuator*: gear * joint position/velocity.
    # With gear = 1 (elbow, wheel) they equal the joint's q and qdot.
    L, V = d.actuator_length[i], d.actuator_velocity[i]
    by_hand = a.gainprm[0] * d.ctrl[i] + a.biasprm[0] + a.biasprm[1] * L + a.biasprm[2] * V
    print(f"{a.name:9} length {L:6.2f}  velocity {V:6.2f}  "
          f"by hand {by_hand:8.3f}  MuJoCo {d.actuator_force[i]:8.3f}  "
          f"joint torque {d.qfrc_actuator[i]:8.3f}")
print("joint torque = gear * force: the shoulder motor's 0.7 becomes 70 N*m.")

# --------------------------------------------------------------------------
# 3. <position> is just a <general> with a particular gain and bias
# --------------------------------------------------------------------------
print("\n=== 3. <position> == <general> with an affine bias ===")
pair = """
<mujoco><worldbody><body>
  <joint name="j" axis="0 1 0"/><geom size="0.1" mass="1"/>
</body></worldbody>
<actuator>
  <position name="servo" joint="j" kp="200" kv="20"/>
  <general  name="same"  joint="j" gaintype="fixed" gainprm="200"
            biastype="affine" biasprm="0 -200 -20"/>
</actuator></mujoco>"""
m2 = mujoco.MjModel.from_xml_string(pair)
for i in range(m2.nu):
    print(f"{m2.actuator(i).name:6} gaintype {m2.actuator_gaintype[i]} "
          f"gainprm {m2.actuator_gainprm[i, :3]}  biastype {m2.actuator_biastype[i]} "
          f"biasprm {m2.actuator_biasprm[i, :3]}")
print("Identical numbers: the shortcut only saves typing.")

# --------------------------------------------------------------------------
# 4. ctrlrange clamps silently, every step (slide 5)
# --------------------------------------------------------------------------
print("\n=== 4. ctrl outside ctrlrange is clamped silently ===")
mujoco.mj_resetData(m, d)
d.actuator("shoulder").ctrl = 5.0    # named access; same as d.ctrl[0]
mujoco.mj_step(m, d)
print(f"wrote ctrl = 5.0 -> after mj_step: d.ctrl[0] = {d.ctrl[0]:.1f}, "
      f"actuator_force = {d.actuator_force[0]:.1f}, "
      f"qfrc_actuator = {d.qfrc_actuator[0]:.1f} N*m")
# NOTE (slide 5 notes, slide 21): MuJoCo does NOT overwrite d.ctrl with the
# clamped value; it clamps internally when it computes the force. Printing
# d.ctrl after the step shows 5.0, so it does not reveal the clamping. Look
# at d.actuator_force (or clip yourself with m.actuator_ctrlrange) instead.
lo, hi = m.actuator_ctrlrange[0]
print(f"what the motor really used: clip(5.0, {lo}, {hi}) = {np.clip(5.0, lo, hi)}"
      " -> 100 N*m, not 500 N*m.")

# The order of d.ctrl is the order of <actuator> children in the file.
print("\nd.ctrl order:", [m.actuator(i).name for i in range(m.nu)])
