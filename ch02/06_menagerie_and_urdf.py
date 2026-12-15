"""Lecture 2, slides 10-11: reusing existing models (Menagerie and URDF).

  1. Load the Franka Panda from MuJoCo Menagerie (via robot_descriptions)
     and look at how it is organised: classes, visual vs collision geoms.
  2. Load a Panda URDF (example-robot-data, as shipped for ROS), with a
     <mujoco> block for the mesh directory, and save it as MJCF with
     mj_saveLastXML.
  3. Compare the two: actuators, masses, inertias, joint limits. URDFs from
     CAD exports often carry placeholder values; check before you trust.
  4. Open the Menagerie scene in the viewer (speaker notes), with the
     converted URDF next to it. Both start in the same home pose:
       left   Menagerie: 8 actuators hold the pose
       right  URDF as converted: no actuators, so the arm falls limp
     Panels compare the two models; a plot shows the height of link7.
     Keys 2 and 3 toggle visual and collision geoms. Space pauses,
     Right arrow steps once while paused, Backspace restarts.

Run:   python 06_menagerie_and_urdf.py              (opens the viewer at the end)
       python 06_menagerie_and_urdf.py --no-window  (no window)
Also:  python -m mujoco.viewer --mjcf=<path printed below>
macOS: mjpython 06_menagerie_and_urdf.py
"""

import argparse
import re
import time
from pathlib import Path

import mujoco
import numpy as np
from robot_descriptions import panda_description, panda_mj_description

import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Menagerie: a curated, tested model
# --------------------------------------------------------------------------
print("=== 1. Menagerie Franka Panda ===")
mj_path = Path(panda_mj_description.MJCF_PATH)
scene_path = mj_path.parent / "scene.xml"         # robot + floor + light
print(f"model: {mj_path}")
mm = mujoco.MjModel.from_xml_path(str(mj_path))
print(f"nq = {mm.nq}, nv = {mm.nv}, nu = {mm.nu} actuators, nbody = "
      f"{mm.nbody}, ngeom = {mm.ngeom}, nmesh = {mm.nmesh}")
visual = np.sum(mm.geom_group == 2)
collision = np.sum(mm.geom_group == 3)
print(f"geoms in group 2 (visual) = {visual}, group 3 (collision) = "
      f"{collision}; visual geoms with contype = conaffinity = 0: "
      f"{np.sum((mm.geom_group == 2) & (mm.geom_contype == 0) & (mm.geom_conaffinity == 0))}")
classes = re.findall(r'<default class="([^"]+)"', mj_path.read_text())
print(f"default classes: {classes}")
print(f"total mass = {mm.body_mass.sum():.2f} kg")

# --------------------------------------------------------------------------
# 2. URDF: load it directly, then save as MJCF
# --------------------------------------------------------------------------
print("\n=== 2. Panda URDF (example-robot-data) ===")
urdf_path = Path(panda_description.URDF_PATH)
print(f"URDF: {urdf_path}")
urdf = urdf_path.read_text()
mesh_dir = (urdf_path.parent.parent / "meshes" / "collision").as_posix()

# The URDF refers to meshes as package://example-robot-data/.../link0.stl.
# A <mujoco> block inside <robot> passes compiler settings to MuJoCo:
#   meshdir        where to look for the meshes
#   strippath      drop the package:// path and keep only the file name.
#                  Needed in MuJoCo 4.1: without it the loader tries to open
#                  "package:/example-robot-data/..." and fails.
#   discardvisual  "true" (the URDF default) keeps only the collision meshes.
#                  "false" would keep the visual meshes, but these are .dae
#                  (COLLADA) files, which MuJoCo cannot read.
mujoco_block = (f'<mujoco><compiler meshdir="{mesh_dir}" strippath="true" '
                f'discardvisual="true"/></mujoco>')
urdf_fixed = urdf.replace(
    '<robot name="panda" xmlns:xacro="http://www.ros.org/wiki/xacro">',
    '<robot name="panda">\n' + mujoco_block, 1)

for label, text in [("as shipped", urdf),
                    ("with discardvisual=false", urdf_fixed.replace(
                        'discardvisual="true"', 'discardvisual="false"'))]:
    try:
        mujoco.MjModel.from_xml_string(text)
    except ValueError as e:
        msg = str(e).splitlines()[0]
        print(f"{label:26s}: {msg[:52]}...{msg[-42:]}")

mu = mujoco.MjModel.from_xml_string(urdf_fixed)
print(f"{'with the <mujoco> block':26s}: loads. nq = {mu.nq}, nv = {mu.nv}, "
      f"nu = {mu.nu}, nbody = {mu.nbody}, ngeom = {mu.ngeom}")
saved = OUT / "panda_from_urdf.xml"
mujoco.mj_saveLastXML(str(saved), mu)
print(f"saved as MJCF with mj_saveLastXML: {saved}")
print("Continue editing there: add actuators, sensors, contact settings.")

# --------------------------------------------------------------------------
# 3. Compare the converted URDF with the Menagerie model
# --------------------------------------------------------------------------
print("\n=== 3. Check the converted model (slide 11 notes) ===")
print(f"actuators: URDF {mu.nu}, Menagerie {mm.nu}   "
      f"(URDF has no actuators; its <transmission> tags are ignored)")
print(f"total mass: URDF {mu.body_mass.sum():.2f} kg, Menagerie "
      f"{mm.body_mass.sum():.2f} kg")
print(f"{'body':8s} {'URDF mass':>9s} {'Menag.':>7s}   "
      f"{'URDF max inertia':>16s} {'Menag.':>8s}")
for i in range(1, 8):
    bu = mu.body(f"panda_link{i}")
    bm = mm.body(f"link{i}")
    print(f"link{i:<4d} {bu.mass[0]:9.3f} {bm.mass[0]:7.3f}   "
          f"{bu.inertia.max():16.4f} {bm.inertia.max():8.4f}")
print("link7: the URDF loader fuses the welded hand into link7 (fusestatic), "
      "so its mass grows.")
print("link1: 0.70 kg m^2 for a 5 kg, 0.3 m link is about 20x what a solid "
      f"cylinder gives\n(m L^2 / 12 = {4.97 * 0.3**2 / 12:.3f}). Both models "
      "carry the vendor's value, so even Menagerie\ndoes not guarantee "
      "physically consistent inertias. This quick check is worth doing.")
print("joint ranges (rad), first 3 joints:")
print(f"  URDF      {mu.jnt_range[:3].round(4).tolist()}")
print(f"  Menagerie {mm.jnt_range[:3].round(4).tolist()}")


# --------------------------------------------------------------------------
# 4. Open the Menagerie scene in the viewer (speaker notes)
# --------------------------------------------------------------------------
def run(headless: bool, duration: float = 3.0):
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)   # arm in its home pose
    print(f"\n=== 4. Viewer: {scene_path} ===")
    if headless:
        start = time.perf_counter()
        while d.time < duration:
            mujoco.mj_step(m, d)
        print(f"{duration} s simulated in {time.perf_counter() - start:.2f} s "
              f"wall time; hand at {d.body('hand').xpos.round(3)} "
              f"(holds the home pose: ctrl = keyframe targets)")
        return
    print("Press 3 to show the collision geoms, 2 to hide the visual ones.")
    show_viewer(m, d)


# --------------------------------------------------------------------------
# Viewer: Menagerie (actuated) next to the converted URDF (no actuators)
# --------------------------------------------------------------------------
URDF_Y = -0.9          # the URDF arm stands 0.9 m to the side
PLOT_T = 4.0


def side_by_side():
    """The Menagerie scene with the converted URDF attached next to it.
    One model, so the viewer has the meshes of both robots. The two arms
    are far apart and never touch; each moves as it would on its own."""
    scene = mujoco.MjSpec.from_file(str(scene_path))
    frame = scene.worldbody.add_frame(pos=[0, URDF_Y, 0])
    scene.attach(mujoco.MjSpec.from_string(urdf_fixed), frame=frame,
                 prefix="urdf/")
    return scene.compile()


def show_viewer(m_alone, d_alone):
    import mujoco.viewer

    m = side_by_side()
    d = mujoco.MjData(m)
    home = m_alone.key("home")
    arm = [f"joint{i}" for i in range(1, 8)]
    urdf_arm = [f"urdf/panda_joint{i}" for i in range(1, 8)]
    keys = viz.Keys()
    fig = viz.make_figure("link7 height z [m]", [0, PLOT_T], [0, 1],
                          [("Menagerie", (0.3, 0.6, 0.95)),
                           ("URDF", (0.95, 0.45, 0.2))],
                          grid=(5, 5))

    def reset():
        mujoco.mj_resetData(m, d)
        for j, ju, q in zip(arm, urdf_arm, home.qpos):
            d.joint(j).qpos[0] = q          # Menagerie arm: home pose
            d.joint(ju).qpos[0] = q         # URDF arm: the same pose
        d.ctrl[:] = home.ctrl               # Menagerie actuators hold it
        mujoco.mj_forward(m, d)
        viz.clear(fig)

    def tick():
        mujoco.mj_step(m, d)
        if d.time <= PLOT_T and round(d.time / m.opt.timestep) % 10 == 0:
            viz.add_point(fig, 0, d.time, d.body("link7").xpos[2])
            viz.add_point(fig, 1, d.time, d.body("urdf/panda_link7").xpos[2])

    labels = ["", "actuators nu", "total mass", "link7 mass",
              "link1 max inertia", "classes", "geoms (visual / collision)"]
    left = ["Menagerie (left)", f"{mm.nu}", f"{mm.body_mass.sum():.2f} kg",
            f"{mm.body('link7').mass[0]:.3f} kg",
            f"{mm.body('link1').inertia.max():.4f} kg m^2",
            f"{len(classes)}", f"{visual} / {collision}"]
    right = ["URDF (right)", f"{mu.nu}", f"{mu.body_mass.sum():.2f} kg",
             f"{mu.body('panda_link7').mass[0]:.3f} kg  (hand fused in)",
             f"{mu.body('panda_link1').inertia.max():.4f} kg m^2",
             "none", f"0 / {mu.ngeom}  (.dae visuals dropped)"]
    compare = ("\n".join(labels),
               "\n".join(f"{a:22s}  {b}" for a, b in zip(left, right)))

    def live_panel():
        return ("time\nMenagerie link7 z\nURDF link7 z",
                f"{d.time:.2f} s\n{d.body('link7').xpos[2]:.3f} m  (held)"
                f"\n{d.body('urdf/panda_link7').xpos[2]:.3f} m  "
                "(falls: nothing drives the joints)")

    per_frame = 8
    frame_dt = per_frame * m.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.8, -15, 30
        v.cam.lookat[:] = [0.2, URDF_Y / 2, 0.4]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                viz.add_label(v.user_scn, [0.35, 0, 0.02], "Menagerie")
                viz.add_label(v.user_scn, [0.35, URDF_Y, 0.02], "URDF")
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *compare),
                (viz.FONT, viz.GRID.mjGRID_TOPRIGHT, *live_panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="home pose again",
                                 extra=[("keys 2 / 3", "visual / collision "
                                         "geoms on or off")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", action="store_true",
                        dest="no_window",
                        help="simulate 3 s without opening a window")
    run(parser.parse_args().no_window)
