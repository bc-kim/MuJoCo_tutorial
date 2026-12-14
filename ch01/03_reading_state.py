"""Lecture 1, slides 14 and 19: one call to mj_step, and reading the state.

Options live in the model (m.opt), results live in the data (d.qpos, ...).

Run:   python 03_reading_state.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
d = mujoco.MjData(m)

m.opt.timestep = 0.002               # h, in seconds
m.opt.gravity[:] = [0, 0, -9.81]

print("A free joint stores position (x, y, z) and a unit quaternion,")
print(f"so the box has {m.nq} numbers in qpos: {d.qpos}\n")

print(f"{'time [s]':>8}  {'z [m]':>7}  {'vz [m/s]':>8}  contacts")
step = 0
while d.time < 1.0:
    mujoco.mj_step(m, d)
    step += 1
    z = d.qpos[2]                    # height of the box centre
    vz = d.qvel[2]                   # vertical velocity
    if step % 25 == 0:               # print every 25 steps = every 0.05 s
        print(f"{d.time:8.3f}  {z:7.4f}  {vz:8.4f}  {d.ncon}")

# The box rests on the floor when its centre is at its half-size, 0.1 m.
# A small penetration is expected: MuJoCo contacts are soft (Lecture 3).
print(f"\nFinal height {d.qpos[2]:.5f} m (box half-size 0.1 m)")
print(f"Final quaternion {np.round(d.qpos[3:], 6) + 0.0}  (still upright)")

# --------------------------------------------------------------------------
# Slide 14: what one mj_step does with the default semi-implicit Euler
#   v(t+h) = v(t) + h a(t)
#   q(t+h) = q(t) + h v(t+h)     <- uses the NEW velocity
# --------------------------------------------------------------------------
print("\n=== Checking one step by hand (box in free fall) ===")
mujoco.mj_resetData(m, d)
for _ in range(10):
    mujoco.mj_step(m, d)

h = m.opt.timestep
z0, v0 = d.qpos[2], d.qvel[2]
mujoco.mj_forward(m, d)             # computes the acceleration d.qacc
a0 = d.qacc[2]

v1_pred = v0 + h * a0
z1_pred = z0 + h * v1_pred

mujoco.mj_step(m, d)
print(f"acceleration a      = {a0:.5f} m/s^2 (gravity)")
print(f"predicted  v(t+h)   = {v1_pred:.8f}   simulated = {d.qvel[2]:.8f}")
print(f"predicted  z(t+h)   = {z1_pred:.8f}   simulated = {d.qpos[2]:.8f}")
