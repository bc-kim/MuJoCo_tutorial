"""Lecture 1, slides 13-15: mjModel, mjData and the Python bindings.

  mjModel  what the robot is      constant while the simulation runs
  mjData   where the robot is now changes at every step

Run:   python 02_model_and_data.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. mjModel: the constant description (slide 13, left column)
# --------------------------------------------------------------------------
print("=== mjModel: what the robot is ===")
print(f"nq (position coordinates) = {m.nq}")  # 7: x, y, z + quaternion
print(f"nv (velocity coordinates) = {m.nv}")  # 6: linear + angular velocity
print(f"nbody = {m.nbody} (body 0 is always the world)")
print(f"body_mass     = {m.body_mass}")
print(f"body_inertia  =\n{m.body_inertia}")
print(f"geom_size     =\n{m.geom_size}")
print(f"geom_friction =\n{m.geom_friction}")
print(f"opt.timestep  = {m.opt.timestep}")
print(f"opt.gravity   = {m.opt.gravity}")

# --------------------------------------------------------------------------
# 2. mjData: the changing state (slide 13, right column)
# --------------------------------------------------------------------------
print("\n=== mjData: where the robot is now ===")
print(f"time = {d.time}")
print(f"qpos = {d.qpos}   <- 3 positions + unit quaternion (w, x, y, z)")
print(f"qvel = {d.qvel}")
print(f"ctrl = {d.ctrl}   <- empty: this model has no actuators")

# xpos (world position of each body) is computed, not stored in qpos.
# Right after MjData(m) it is still zero; mj_forward computes it.
print(f"xpos before mj_forward =\n{d.xpos}")
mujoco.mj_forward(m, d)
print(f"xpos after  mj_forward =\n{d.xpos}")

# --------------------------------------------------------------------------
# 3. Named access: no index bookkeeping (slide 15)
# --------------------------------------------------------------------------
print("\n=== Named access ===")
print(f'd.body("box").xpos       = {d.body("box").xpos}')
print(f'd.body("box").xquat      = {d.body("box").xquat}')
print(f'd.joint("box_free").qpos = {d.joint("box_free").qpos}')
print(f'm.geom("floor").friction = {m.geom("floor").friction}')
print(f'm.body("box").mass       = {m.body("box").mass}')

# --------------------------------------------------------------------------
# 4. NumPy views share memory with the C engine (slide 15)
# --------------------------------------------------------------------------
print("\n=== NumPy views share memory ===")
mujoco.mj_resetData(m, d)

wrong, right = [], []
for _ in range(3):
    mujoco.mj_step(m, d)
    wrong.append(d.qpos)         # stores a view: all entries will be the same
    right.append(d.qpos.copy())  # stores a snapshot of this step

print("Without .copy(), every stored z is the latest one:",
      [f"{q[2]:.6f}" for q in wrong])
print("With    .copy(), each step keeps its own z:       ",
      [f"{q[2]:.6f}" for q in right])

# Writing into the arrays changes the simulation directly.
d.qpos[2] = 2.0                  # lift the box to 2 m
d.qvel[:] = 0.0
mujoco.mj_forward(m, d)
print(f'After writing qpos[2] = 2.0: d.body("box").xpos = {d.body("box").xpos}')

# --------------------------------------------------------------------------
# 5. One model, many data objects (the idea behind parallel simulation)
# --------------------------------------------------------------------------
print("\n=== One mjModel, several mjData ===")
datas = [mujoco.MjData(m) for _ in range(3)]
for i, di in enumerate(datas):
    di.qpos[2] = 1.0 + i         # start each box at a different height
for _ in range(100):
    for di in datas:
        mujoco.mj_step(m, di)
for i, di in enumerate(datas):
    print(f"data {i}: t = {di.time:.3f} s, z = {di.qpos[2]:.4f} m")

# --------------------------------------------------------------------------
# 6. Save what you built (slide 15)
# --------------------------------------------------------------------------
out = HERE / "outputs" / "falling_box_saved.xml"
out.parent.mkdir(exist_ok=True)
mujoco.mj_saveLastXML(str(out), m)
print(f"\nSaved the loaded model as MJCF: {out}")
