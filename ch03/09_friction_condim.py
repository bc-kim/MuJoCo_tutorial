"""Lecture 3, slide 17: friction, condim and the friction triple.

  condim 1  normal force only          a box slides down a gentle slope
  condim 3  + sliding friction         the box stays put; but a spinning ball
                                       never stops spinning
  condim 4  + torsional friction       the spinning ball stops
  condim 6  + rolling friction         a rolling ball stops

Also checked:
  - the combination rule: larger friction and larger condim win (default
    option fricmix="max"; MuJoCo 4 adds "geometric" and "min"), unless one
    geom has a higher priority,
  - constraint rows per contact for each condim and cone (solver work).

Run:   python 09_friction_condim.py
"""

import mujoco
import numpy as np

SCENE = """
<mujoco>
  <option cone="{cone}" fricmix="{fricmix}"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" euler="0 {tilt} 0"
          condim="{condim}" friction="{friction}"/>
    <body name="obj" pos="0 0 {z0}">
      <freejoint/>
      <geom name="obj" type="{otype}" size="{size}" mass="1" condim="1"
            friction="0.3 0.005 0.0001" priority="{prio}"/>
    </body>
  </worldbody>
</mujoco>"""


def make(condim, otype="box", size="0.05 0.05 0.05", z0=0.05, tilt=0,
         friction="1 0.005 0.0001", cone="pyramidal", fricmix="max", prio=0):
    xml = SCENE.format(condim=condim, otype=otype, size=size, z0=z0, tilt=tilt,
                       friction=friction, cone=cone, fricmix=fricmix, prio=prio)
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


# The object's own geom has condim 1 and friction 0.3, the ground sets the
# rest. Because the larger condim and the larger friction win, the ground
# decides in all experiments below.

# --------------------------------------------------------------------------
# 1. condim 1 vs 3: a box on a 20 degree slope (tan 20 deg = 0.36 < mu = 1)
# --------------------------------------------------------------------------
print("=== condim 1 vs 3: box on a 20 deg slope, 1 s ===")
for condim, cone in [(1, "pyramidal"), (3, "pyramidal"), (3, "elliptic")]:
    # Tilt the plane and place the box resting on it.
    tilt = 20
    m, d = make(condim, tilt=tilt, cone=cone)
    a = np.radians(tilt)
    d.qpos[:3] = [0.05 * np.sin(a), 0, 0.05 * np.cos(a)]
    d.qpos[3:7] = [np.cos(a / 2), 0, np.sin(a / 2), 0]
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim} ({cone:9}): slid {np.linalg.norm(d.qpos[:2]) * 1000:7.1f} mm"
          f", speed at 1 s {np.linalg.norm(d.qvel[:3]) * 1000:6.2f} mm/s")
print("With friction the box holds, but soft friction still lets it creep"
      " slowly: see slide 18 and 10_friction_cones.py.")

# --------------------------------------------------------------------------
# 2. condim 3 vs 4: a ball spinning about the vertical axis
# --------------------------------------------------------------------------
print("\n=== condim 3 vs 4: ball (r = 5 cm) spinning at 20 rad/s about z ===")
for condim in [3, 4]:
    m, d = make(condim, otype="sphere", size="0.05", z0=0.05)
    d.qvel[5] = 20.0
    while d.time < 2.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim}: spin after 2 s = {d.qvel[5]:5.2f} rad/s")
# Torsional friction torque = mu_torsion * N, with mu_torsion in metres.
# Expected stop time: w0 * I / (mu_t * m * g) with I = 2/5 m r^2
print(f"         expected stop time with condim 4: "
      f"{20 * 0.4 * 0.05 ** 2 / (0.005 * 9.81):.2f} s")

# --------------------------------------------------------------------------
# 3. condim 3 vs 6: a ball rolling at 1 m/s
# --------------------------------------------------------------------------
print("\n=== condim 3 vs 6: ball rolling at 1 m/s, 3 s ===")
for condim, rolling in [(3, 0.0001), (6, 0.0001), (6, 0.002)]:
    m, d = make(condim, otype="sphere", size="0.05", z0=0.05,
                friction=f"1 0.005 {rolling}")
    d.qvel[0] = 1.0                 # forward speed
    d.qvel[4] = 1.0 / 0.05          # matching spin about y: pure rolling
    while d.time < 3.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim}, rolling {rolling}: speed after 3 s = {d.qvel[0]:.3f} m/s")
print("The default rolling coefficient (1e-4 m) is tiny: it barely slows the ball.")

# --------------------------------------------------------------------------
# 4. Combination rule
# --------------------------------------------------------------------------
print("\n=== Combining two geoms: ground friction 1.0 / condim 3, object 0.3 / condim 1 ===")
for fricmix, prio in [("max", 0), ("geometric", 0), ("min", 0), ("max", 1)]:
    m, d = make(3, fricmix=fricmix, prio=prio, z0=0.0499)
    mujoco.mj_forward(m, d)
    c = d.contact[0]
    print(f"fricmix={fricmix:9} object priority={prio}: contact friction "
          f"{c.friction[0]:.3f}, condim {c.dim}")
print("Default (max): the larger friction and the larger condim win."
      " priority=1 on the object makes its values win outright.")

# --------------------------------------------------------------------------
# 5. Rows per contact: higher condim means more solver work
# --------------------------------------------------------------------------
print("\n=== Constraint rows for one sphere contact ===")
for cone in ["pyramidal", "elliptic"]:
    rows = []
    for condim in [1, 3, 4, 6]:
        m, d = make(condim, otype="sphere", size="0.05", z0=0.0499, cone=cone)
        mujoco.mj_forward(m, d)
        rows.append(f"condim {condim}: {d.nefc:2d}")
    print(f"{cone:9}: " + ", ".join(rows))
print("Pyramidal: 2*(condim-1) rows (1 for condim 1); elliptic: condim rows.")
