"""Lecture 2, slides 16 and 26: default classes, visual vs collision geoms.

Uses arm_classes.xml (the slide 16 classes on a two-link arm):
  1. which values each joint and geom got from its class
  2. change damping for the whole arm in one line, then recompile
  3. which geoms can collide (the contype/conaffinity rule of slide 26)
  4. render the visual group (2) and the collision group (3) separately,
     as the viewer does when you toggle the groups, and the visual group
     with and without type="mesh" in the class (the pitfall card)

Then a MuJoCo viewer shows three copies of the arm side by side, all
spinning about j1 from the same start:
    left    the visual class without type="mesh": the visual geom is a sphere
    middle  arm_classes.xml (damping 1), with a ball dropped on it
    right   the same file with ONE edit, damping="5" in class "arm"
Visual geoms (group 2) are grey, collision geoms (group 3) red and
translucent; keys 2 and 3 toggle the groups. Panels list each geom's class,
group and contype/conaffinity, and the geom pairs touching the ball. A plot
shows j1's speed for damping 1 and 5.
Space pauses, Right arrow steps once while paused, Backspace restarts.

Run:   python 05_default_classes.py        (writes outputs/arm_classes.png and
                                            outputs/arm_classes_sphere.png)
       python 05_default_classes.py --no-window   (terminal + picture only)
Also:  python -m mujoco.viewer --mjcf=arm_classes.xml
macOS: mjpython 05_default_classes.py      (the viewer needs mjpython)
"""

import argparse
import time
from pathlib import Path

import mediapy
import mujoco
import numpy as np

import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = HERE / "arm_classes.xml"

m = mujoco.MjModel.from_xml_path(str(XML))

# --------------------------------------------------------------------------
# 0. The visual class without type="mesh" (the pitfall card on slide 16)
# --------------------------------------------------------------------------
print("=== 0. The visual class with and without type=\"mesh\" (slide 16) ===")
xml_text = XML.read_text(encoding="utf-8")
slide_text = xml_text.replace('<geom type="mesh" contype="0"', '<geom contype="0"')
ms = mujoco.MjModel.from_xml_string(slide_text)
print(f"without type=\"mesh\"       : visual geom type = "
      f"{mujoco.mjtGeom(ms.geom_type[1]).name}, size = {ms.geom_size[1].round(4)}")
print(f"with    type=\"mesh\"       : visual geom type = "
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
# 2. Change damping for the whole arm in one line (slide 16)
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
# 3. Which pairs of geoms are tested for collision (slide 26)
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

# The pitfall card of slide 16 as a picture: the visual group of the file
# (type="mesh" in the class) next to the same arm without type="mesh".
images = []
for model in (m, ms):
    dd = mujoco.MjData(model)
    dd.qpos[:] = [0.6, 0.8]
    mujoco.mj_forward(model, dd)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[[0, 1, 2]] = 1
    with mujoco.Renderer(model, 400, 360) as r:
        r.update_scene(dd, cam, scene_option=opt)
        images.append(r.render())
png = OUT / "arm_classes_sphere.png"
mediapy.write_image(png, np.concatenate(images, axis=1))
print(f"Saved {png}: visual group 2, left with type=\"mesh\" in the class, "
      f"right without (spheres of r = {ms.geom_size[1][0] * 1000:.0f} mm)")


# ==========================================================================
# Window: slide version | arm_classes.xml + ball | damping 5, side by side
# ==========================================================================
SPIN = 4.0           # initial j1 speed [rad/s]
PLOT_T = 1.0


def show_viewer():
    import mujoco.viewer

    worlds = [  # label, model, x offset
        dict(label="slide text", m=ms, x=-0.6),
        dict(label="file, damping 1", m=mb, x=0.0),
        dict(label="damping 5", m=m2, x=0.6),
    ]
    for w in worlds:
        w["d"] = mujoco.MjData(w["m"])
    main = worlds[1]
    keys = viz.Keys()
    fig = viz.make_figure("j1 speed [rad/s]", [0, PLOT_T], [0, 4],
                          [("damping 1", (0.95, 0.55, 0.15)),
                           ("damping 5", (0.3, 0.55, 0.95))],
                          grid=(6, 5), yformat="%.0f")
    contacts = set()

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            w["d"].qvel[0] = SPIN
            mujoco.mj_forward(w["m"], w["d"])
        viz.clear(fig)
        contacts.clear()

    def tick():
        for w in worlds:
            mujoco.mj_step(w["m"], w["d"])
        dm = main["d"]
        for c in dm.contact[:dm.ncon]:
            contacts.add(tuple(sorted(
                (main["m"].geom(c.geom1).name or f"geom {c.geom1}",
                 main["m"].geom(c.geom2).name or f"geom {c.geom2}"))))
        t = dm.time
        if t <= PLOT_T and round(t / main["m"].opt.timestep) % 5 == 0:
            viz.add_point(fig, 0, t, dm.qvel[0])
            viz.add_point(fig, 1, t, worlds[2]["d"].qvel[0])

    def class_panel():
        labels = ["geom  class", ""]
        values = ["type       group  contype  conaffinity", ""]
        for g, gs in enumerate(spec.geoms):
            labels.append(f"{g}  {gs.classname.name or 'main'}")
            values.append(f"{mujoco.mjtGeom(m.geom_type[g]).name[7:]:8s}"
                          f"  {m.geom_group[g]}        {m.geom_contype[g]}"
                          f"          {m.geom_conaffinity[g]}")
        labels += ["", "dof_damping"]
        values += ["", f"{m.dof_damping} (middle)   {m2.dof_damping} (right)"]
        return "\n".join(labels), "\n".join(values)

    def contact_panel():
        dm = main["d"]
        now = sorted({tuple(sorted(
            (main["m"].geom(c.geom1).name or f"geom {c.geom1}",
             main["m"].geom(c.geom2).name or f"geom {c.geom2}")))
            for c in dm.contact[:dm.ncon]})
        labels = ["ball contacts now"] + [" - ".join(p) for p in now]
        labels += ["", "seen since start"]
        labels += [" - ".join(p) for p in sorted(contacts)] or ["none"]
        labels += ["", "geom 3 (link2 visual mesh) never appears"]
        return "\n".join(labels), ""

    def decorate(scn):
        for w in worlds:
            if w is not main:
                viz.add_world(scn, w["m"], w["d"], v.opt, v.perturb,
                              offset=[w["x"], 0, 0])
            viz.add_label(scn, [w["x"] - 0.12, -0.3, 0.02], w["label"])

    per_frame = 8
    frame_dt = per_frame * mb.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(mb, main["d"], key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.2, -20, 90
        v.cam.lookat[:] = [0, 0, 0.3]
        with v.lock():
            v.opt.geomgroup[3] = 1            # show the collision geoms too
        cls = class_panel()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *cls),
                (viz.FONT, viz.GRID.mjGRID_TOPRIGHT, *contact_panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="start again",
                                 extra=[("left", "no type=\"mesh\": visual geom "
                                         "is a sphere"),
                                        ("keys 2 / 3", "visual / collision "
                                         "group on or off"),
                                        ("time", f"{main['d'].time:.2f} s")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and picture only, no window")
    args = parser.parse_args()
    if not args.no_window:
        print("\nOpening the viewer: slide version | file | damping 5.")
        show_viewer()
