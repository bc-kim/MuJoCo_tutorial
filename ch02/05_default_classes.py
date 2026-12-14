"""Lecture 2, slides 9 and 15: default classes, visual vs collision geoms.

Uses arm_classes.xml (the slide 9 classes on a two-link arm):
  1. which values each joint and geom got from its class
  2. change damping for the whole arm in one line, then recompile
  3. which geoms can collide (the contype/conaffinity rule of slide 15)
  4. render the visual group (2) and the collision group (3) separately,
     as the viewer does when you toggle the groups

Run:   python 05_default_classes.py        (writes outputs/arm_classes.png)
Also:  python -m mujoco.viewer --mjcf=arm_classes.xml
"""

from pathlib import Path

import mediapy
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = HERE / "arm_classes.xml"

m = mujoco.MjModel.from_xml_path(str(XML))

# --------------------------------------------------------------------------
# 0. The slide 9 visual class as printed (without type="mesh")
# --------------------------------------------------------------------------
print("=== 0. Slide version of the visual class ===")
xml_text = XML.read_text(encoding="utf-8")
slide_text = xml_text.replace('<geom type="mesh" contype="0"', '<geom contype="0"')
ms = mujoco.MjModel.from_xml_string(slide_text)
print(f"without type=\"mesh\" (slide): visual geom type = "
      f"{mujoco.mjtGeom(ms.geom_type[1]).name}, size = {ms.geom_size[1].round(4)}")
print(f"with    type=\"mesh\" (fixed): visual geom type = "
      f"{mujoco.mjtGeom(m.geom_type[1]).name}")
print("A geom that names a mesh but keeps the default type is a primitive "
      "fitted to the mesh, not the mesh.\n")

# --------------------------------------------------------------------------
# 1. What each element received from its class
# --------------------------------------------------------------------------
print("=== 1. Values set by the classes ===")
for j in range(m.njnt):
    print(f"joint {m.joint(j).name}: damping = {m.dof_damping[j]}, "
          f"armature = {m.dof_armature[j]}   (class 'arm' via childclass)")
spec = mujoco.MjSpec.from_file(str(XML))
for g, gs in enumerate(spec.geoms):
    print(f"geom {g} {gs.classname.name:10s} type = "
          f"{mujoco.mjtGeom(m.geom_type[g]).name[7:]:8s} group = "
          f"{m.geom_group[g]}  contype = {m.geom_contype[g]}  "
          f"conaffinity = {m.geom_conaffinity[g]}")
print("Classes nest: 'visual' and 'collision' inherit the joint settings "
      "of 'arm'.")

# --------------------------------------------------------------------------
# 2. Change damping for the whole arm in one line (slide 9)
# --------------------------------------------------------------------------
print("\n=== 2. One line changes every joint in the class ===")
# In the XML file: one attribute in the "arm" class.
m2 = mujoco.MjModel.from_xml_string(
    xml_text.replace('<joint damping="1"', '<joint damping="5"'))
print(f"before: dof_damping = {m.dof_damping}")
print(f"after : dof_damping = {m2.dof_damping}   (both joints, one edit)")

# Caution with MjSpec: defaults are applied when an element is created.
# Changing a class in a spec that is already loaded does NOT update the
# joints that already exist. (MuJoCo 4.1: MjsJoint.damping is also a
# 3-vector, so assign a list, not a float.)
spec.find_default("arm").joint.damping = [5.0, 0, 0]
print(f"MjSpec find_default('arm') edit after loading: dof_damping = "
      f"{spec.compile().dof_damping}  (unchanged)")

# --------------------------------------------------------------------------
# 3. Which pairs of geoms are tested for collision (slide 15)
# --------------------------------------------------------------------------
print("\n=== 3. The contype / conaffinity rule ===")
print("A and B collide <=> (contype_A & conaffinity_B) or "
      "(contype_B & conaffinity_A) is non-zero")


def can_collide(a: int, b: int) -> bool:
    return bool((m.geom_contype[a] & m.geom_conaffinity[b])
                or (m.geom_contype[b] & m.geom_conaffinity[a]))


floor = m.geom("floor").id
for g in range(m.ngeom):
    if g != floor:
        print(f"floor vs geom {g} ({spec.geoms[g].classname.name:10s}): "
              f"{'tested' if can_collide(floor, g) else 'never collides'}")

# Check it in simulation: drop a ball on top of the upright arm and
# record which geoms touch it. Only the collision capsule (geom 4) appears;
# the visual mesh of link2 (geom 3) is in the same place but never collides.
ball_spec = mujoco.MjSpec.from_file(str(XML))
ball = ball_spec.worldbody.add_body(name="ball", pos=[0.01, 0, 0.8])
ball.add_freejoint()
ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0])
mb = ball_spec.compile()
d = mujoco.MjData(mb)
seen = set()
while d.time < 1.0:
    mujoco.mj_step(mb, d)
    for c in d.contact[:d.ncon]:
        seen.add((mb.geom(c.geom1).name or f"geom {c.geom1}",
                  mb.geom(c.geom2).name or f"geom {c.geom2}"))
print(f"geom pairs in contact while a ball falls on the arm: {sorted(seen)}")
print("geom 4 is link2's collision capsule; link2's visual mesh (geom 3) "
      "never appears.")
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 4. Render visual and collision groups separately (viewer keys 2 and 3)
# --------------------------------------------------------------------------
mujoco.mj_resetData(m, d)
d.qpos[:] = [0.6, 0.8]
mujoco.mj_forward(m, d)

cam = mujoco.MjvCamera()
cam.lookat[:] = [0.05, 0.0, 0.3]
cam.distance, cam.azimuth, cam.elevation = 1.1, 60, -15

images = []
with mujoco.Renderer(m, 360, 360) as r:
    for groups in ([0, 1, 2], [0, 3], [0, 2, 3]):
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[groups] = 1
        r.update_scene(d, cam, scene_option=opt)
        images.append(r.render())
png = OUT / "arm_classes.png"
mediapy.write_image(png, np.concatenate(images, axis=1))
print(f"\nSaved {png}: left visual group 2, middle collision group 3, "
      f"right both")
