"""Lecture 2, slides 12-13: mjSpec, building and editing models in Python.

  1. Slide 12: the falling box from Lecture 1, written as code
  2. Load an existing file with MjSpec.from_file and edit it
  3. Generate: an arm with any number of links, a terrain of random blocks
  4. Randomize: new sizes and masses, recompile (Lecture 6)
  5. Attach: mount the Robotiq 2F-85 gripper on the UR5e, with a name prefix
  6. Design: search over link lengths and evaluate each design in simulation

Run:   python 07_mjspec.py        (writes outputs/*.xml and outputs/mjspec.png)
"""

from pathlib import Path

import mediapy
import mujoco
import numpy as np
from robot_descriptions import robotiq_2f85_mj_description, ur5e_mj_description

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Slide 12, as on the slide
# --------------------------------------------------------------------------
print("=== 1. Slide 12: the falling box as code ===")
spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])

box = spec.worldbody.add_body(name="box", pos=[0, 0, 1])
box.add_freejoint()
box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])

m = spec.compile()                # an ordinary mjModel
print(spec.to_xml())              # the same model as MJCF

d = mujoco.MjData(m)
while d.time < 1.0:
    mujoco.mj_step(m, d)
print(f"nq = {m.nq}, nv = {m.nv}; after 1 s the box rests at z = "
      f"{d.body('box').xpos[2]:.4f} m")

# Pitfall: a new MjSpec reads angles in DEGREES, like an MJCF file without
# a compiler line. to_xml() then writes the converted values in radians.
print(f"new MjSpec: compiler.degree = {spec.compiler.degree}")
hinge_spec = mujoco.MjSpec()
b = hinge_spec.worldbody.add_body()
b.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, range=[0, 90])
b.add_geom(size=[0.1, 0, 0])
print(f"add_joint(range=[0, 90]) compiles to jnt_range = "
      f"{hinge_spec.compile().jnt_range[0].round(4)} rad; set "
      f"spec.compiler.degree = False to give radians")

# --------------------------------------------------------------------------
# 2. Load an existing file and edit it
# --------------------------------------------------------------------------
print("\n=== 2. MjSpec.from_file: edit the two-link arm ===")
arm = mujoco.MjSpec.from_file(str(HERE / "two_link.xml"))
link2 = arm.body("link2")
link2.geoms[0].fromto = [0, 0, 0, 0.40, 0, 0]       # longer second link
arm.site("ee").pos = [0.40, 0, 0]                    # move the end effector
arm.delete(arm.geom("floor"))                        # remove an element
m = arm.compile()
d = mujoco.MjData(m)
mujoco.mj_kinematics(m, d)
print(f"ngeom {m.ngeom} (floor deleted), ee at q = 0: {d.site('ee').xpos}")


# --------------------------------------------------------------------------
# 3. Generate: procedural models from a loop
# --------------------------------------------------------------------------
def n_link_arm(n: int, length: float = 0.1) -> mujoco.MjSpec:
    """A planar arm (vertical plane) with n hinge links of equal length."""
    s = mujoco.MjSpec()
    s.compiler.degree = False
    parent = s.worldbody
    for i in range(n):
        body = parent.add_body(name=f"link{i}",
                               pos=[0, 0, 0.5] if i == 0 else [length, 0, 0])
        body.add_joint(name=f"j{i}", type=mujoco.mjtJoint.mjJNT_HINGE,
                       axis=[0, 1, 0], damping=[0.05, 0, 0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.01, 0, 0],
                      fromto=[0, 0, 0, length, 0, 0],
                      rgba=[i / n, 0.4, 1 - i / n, 1])
        parent = body
    parent.add_site(name="tip", pos=[length, 0, 0])
    return s


print("\n=== 3. Generate ===")
for n in [2, 7, 20]:
    m = n_link_arm(n).compile()
    print(f"{n:2d}-link arm: nbody = {m.nbody}, nq = {m.nq}, nv = {m.nv}")

rng = np.random.default_rng(0)
terrain = mujoco.MjSpec()
terrain.worldbody.add_light(pos=[0, 0, 3])
for i in range(10):
    for j in range(10):
        h = rng.uniform(0.01, 0.08)
        terrain.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.1 * i, 0.1 * j, h],
            size=[0.05, 0.05, h], rgba=[0.3, 0.5 + 4 * h, 0.3, 1])
m = terrain.compile()
print(f"random-block terrain: ngeom = {m.ngeom}, heights "
      f"{2 * m.geom_size[:, 2].min():.3f}..{2 * m.geom_size[:, 2].max():.3f} m")
terrain.to_file(str(OUT / "terrain.xml"))

# --------------------------------------------------------------------------
# 4. Randomize: change shape, size and mass, recompile
# --------------------------------------------------------------------------
print("\n=== 4. Randomize between episodes ===")
spec = mujoco.MjSpec.from_string(
    '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
    '<body name="obj" pos="0 0 0.3"><freejoint/>'
    '<geom name="g" type="box" size=".05 .05 .05"/></body>'
    '</worldbody></mujoco>')
shapes = [mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE,
          mujoco.mjtGeom.mjGEOM_CYLINDER]
for episode in range(4):
    g = spec.geom("g")
    g.type = shapes[rng.integers(3)]
    g.size = rng.uniform(0.02, 0.06, 3)
    g.density = rng.uniform(300, 3000)
    m = spec.compile()                    # recompile: a new mjModel
    print(f"episode {episode}: {mujoco.mjtGeom(m.geom_type[1]).name[7:]:8s} "
          f"size {m.geom_size[1].round(3)}  mass {m.body('obj').mass[0]:.3f} kg")

# --------------------------------------------------------------------------
# 5. Attach: a gripper from one file on an arm from another
# --------------------------------------------------------------------------
print("\n=== 5. Attach the Robotiq 2F-85 to the UR5e ===")
ur5e = mujoco.MjSpec.from_file(ur5e_mj_description.MJCF_PATH)
gripper = mujoco.MjSpec.from_file(robotiq_2f85_mj_description.MJCF_PATH)
print(f"UR5e alone: nu = {ur5e.compile().nu}; 2F-85 alone: nu = "
      f"{gripper.compile().nu}")

# Global <option> values are not merged: the parent's are kept (MuJoCo
# prints an "attach conflict" warning). The gripper model asks for
# impratio = 10 and elliptic cones for good grasps, so copy them over.
ur5e.option.impratio = gripper.option.impratio
ur5e.option.cone = gripper.option.cone
ur5e.attach(gripper, site=ur5e.site("attachment_site"), prefix="gripper/")
m = ur5e.compile()
print(f"UR5e + 2F-85: nq = {m.nq}, nu = {m.nu}, nbody = {m.nbody}")
print(f"actuators: {[m.actuator(i).name for i in range(m.nu)]}")
ur5e.to_file(str(OUT / "ur5e_with_2f85.xml"))

d = mujoco.MjData(m)
d.qpos[:6] = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0]  # UR5e "home"
mujoco.mj_forward(m, d)
print(f"gripper base sits at {d.body('gripper/base_mount').xpos.round(3)}")
cam = mujoco.MjvCamera()
cam.lookat[:] = [0.0, 0.25, 0.4]
cam.distance, cam.azimuth, cam.elevation = 1.5, 150, -20
with mujoco.Renderer(m, 400, 400) as r:
    r.update_scene(d, cam)
    img_ur5e = r.render()

# --------------------------------------------------------------------------
# 6. Design: search over link lengths, evaluate each design in simulation
# --------------------------------------------------------------------------
# Task: a 2-link arm in the vertical plane, total length 0.6 m, must
#   (a) hold a 1 kg payload at 0.55 m from the shoulder, and
#   (b) also reach a point only 0.15 m from the shoulder.
# Which split l1 / l2 needs the least shoulder torque for (a)?
# Each design is built with MjSpec, compiled, posed, and checked in MuJoCo.
print("\n=== 6. Design: search over link lengths ===")


def build(l1: float, l2: float) -> mujoco.MjModel:
    s = mujoco.MjSpec()
    s.compiler.degree = False
    b1 = s.worldbody.add_body(name="l1", pos=[0, 0, 0.5])
    b1.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0])
    b1.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.03, 0, 0],
                fromto=[0, 0, 0, l1, 0, 0])
    b2 = b1.add_body(name="l2", pos=[l1, 0, 0])
    b2.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0])
    b2.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.02, 0, 0],
                fromto=[0, 0, 0, l2, 0, 0])
    load = b2.add_body(name="payload", pos=[l2, 0, 0])
    load.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0],
                  mass=1.0)
    return s.compile()


def reach(m, d, l1, l2, x):
    """Pose the arm so the payload is at (x, 0) from the shoulder.
    Returns the error left over [m] (0 when the target is reachable)."""
    c2 = (x**2 - l1**2 - l2**2) / (2 * l1 * l2)
    q2 = np.arccos(np.clip(c2, -1, 1))               # elbow angle
    q1 = np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    d.qpos[:] = [q1, -q2]          # hinge about +y: positive angle = down
    mujoco.mj_forward(m, d)
    return np.linalg.norm(d.body("payload").xpos - [x, 0, 0.5])


results = []
for l1 in np.arange(0.10, 0.51, 0.05):
    l2 = 0.6 - l1
    m = build(l1, l2)
    d = mujoco.MjData(m)
    near_ok = reach(m, d, l1, l2, 0.15) < 1e-6
    reach(m, d, l1, l2, 0.55)
    torque = abs(d.qfrc_bias[0])     # static torque = gravity in qfrc_bias
    if near_ok:
        results.append((torque, l1))
    print(f"l1 = {l1:.2f} m, l2 = {l2:.2f} m: shoulder torque {torque:6.3f}"
          f" N m, reaches 0.15 m: {'yes' if near_ok else 'no'}")
best = min(results)
print(f"best feasible design: l1 = {best[1]:.2f} m, l2 = {0.6 - best[1]:.2f} m"
      f" ({best[0]:.3f} N m)")
print("A real study would add dynamics, limits and many targets, and use an"
      " optimizer\ninstead of a grid, but the loop is the same: edit spec,"
      " compile, simulate, score.")

# Picture of the generated arm and the attached gripper
m = n_link_arm(7).compile()
d = mujoco.MjData(m)
d.qpos[:] = 0.25
mujoco.mj_forward(m, d)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0.3, 0, 0.3]
cam.distance, cam.azimuth, cam.elevation = 1.3, 90, -5
with mujoco.Renderer(m, 400, 400) as r:
    r.update_scene(d, cam)
    img_arm = r.render()
png = OUT / "mjspec.png"
mediapy.write_image(png, np.concatenate([img_arm, img_ur5e], axis=1))
print(f"\nSaved {png} (left: 7-link arm from a loop, right: UR5e + 2F-85)")
