"""Lecture 2, slide 22: check the model before you trust it.

Numbers: sizes, masses, joint ranges, and mj_printModel, which writes every
field of the compiled model to a text file.
Pictures: collision geoms, inertia boxes, joint axes and body frames, the
four viewer options from the slide, rendered to outputs/check_model.png.
A broken copy of the two-link arm (link2 inertia 100x too large, as from a
unit mistake in a CAD export) shows how an inertia box gives the error away.

The slide's "robot.xml" is the Menagerie Franka Panda here.

The viewer opens the Panda with the same options switched on, and next to
it the good and the broken two-link arm, both started with the same joint
velocities. The broken arm's huge inertia box sweeps around, and its link2
keeps spinning far longer: joint damping slows a 100x inertia 100x more
slowly. A panel lists the inertia box of every Panda link; a plot shows
j2's speed for the good and the broken arm. Space pauses, Right arrow steps once while paused,
Backspace restarts. Viewer keys still work: I = inertia boxes, J = joints,
E = frames (cycles), 0-5 = geom groups.

Run:   python 08_check_model.py              (then opens the viewer with the
                                              same options switched on)
       python 08_check_model.py --no-window  (no window)
macOS: mjpython 08_check_model.py
"""

import argparse
import time
from pathlib import Path

import mediapy
import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
SCENE = Path(panda_mj_description.MJCF_PATH).parent / "scene.xml"

# --------------------------------------------------------------------------
# 1. Numbers (the code on slide 22)
# --------------------------------------------------------------------------
m = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
print("=== 1. Numbers ===")
print(m.nq, m.nv, m.nu)          # sizes
print(m.body_mass)               # one per body
print(m.jnt_range)               # radians
txt = OUT / "model.txt"
mujoco.mj_printModel(m, str(txt))

print(f"\ntotal mass {m.body_mass.sum():.2f} kg; heaviest body "
      f"'{m.body(np.argmax(m.body_mass)).name}' {m.body_mass.max():.2f} kg")
print(f"joint ranges in degrees (plausible?): "
      f"{np.degrees(m.jnt_range[:7, 1]).round(1)}")
print(f"mj_printModel wrote {txt} ({txt.stat().st_size / 1e3:.0f} kB, "
      f"{len(txt.read_text().splitlines())} lines)")


# A quick automatic check: inertia box vs geometry, per body.
def inertia_box(m, b):
    """Full side lengths of the uniform box with body b's mass and inertia
    (this is the box the viewer draws)."""
    I1, I2, I3 = m.body_inertia[b]
    mass = m.body_mass[b]
    return np.sqrt(np.maximum(6 * np.array([I2 + I3 - I1, I1 + I3 - I2,
                                            I1 + I2 - I3]) / mass, 0))


print("\ninertia box size per link [m]:")
for b in range(1, 9):
    print(f"  {m.body(b).name:6s} {inertia_box(m, b).round(3)}")

# --------------------------------------------------------------------------
# 2. A model with a unit mistake in its inertia
# --------------------------------------------------------------------------
print("\n=== 2. A broken model: link2 inertia 100x too large ===")
spec = mujoco.MjSpec.from_file(str(HERE / "two_link.xml"))
link2 = spec.body("link2")
link2.explicitinertial = True
link2.mass = 0.82                                  # the right mass ...
link2.ipos = [0.125, 0, 0]
link2.inertia = np.array([3.7e-4, 5.4e-3, 5.4e-3]) * 100    # ... wrong units
bad = spec.compile()
good = mujoco.MjModel.from_xml_path(str(HERE / "two_link.xml"))
print(f"good link2: mass {good.body_mass[2]:.2f} kg, inertia box "
      f"{inertia_box(good, 2).round(3)} m (the link is 0.31 x 0.06 x 0.06)")
print(f"bad  link2: mass {bad.body_mass[2]:.2f} kg, inertia box "
      f"{inertia_box(bad, 2).round(3)} m  <- far larger than the shape")


# --------------------------------------------------------------------------
# 3. Pictures: the viewer options from slide 22, rendered offscreen
# --------------------------------------------------------------------------
def check_options(collision=True, inertia=True, joints=True, frames=True):
    opt = mujoco.MjvOption()
    if collision:
        opt.geomgroup[:] = 0
        opt.geomgroup[[0, 3]] = 1                       # collision geoms only
    opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = inertia   # inertia boxes
    opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = joints      # joint axes
    if frames:
        opt.frame = mujoco.mjtFrame.mjFRAME_BODY        # body frames
    return opt


def render(model, cam, opt=None, size=360):
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        data.qpos[:] = 0.6
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, size, size) as r:
        r.update_scene(data, cam, scene_option=opt)
        return r.render()


scene = mujoco.MjModel.from_xml_path(str(SCENE))
scene.vis.scale.framelength = 0.6         # smaller frames for the picture
scene.vis.scale.framewidth = 0.04
cam = mujoco.MjvCamera()
cam.lookat[:] = [0.3, 0, 0.4]
cam.distance, cam.azimuth, cam.elevation = 1.6, 135, -20
images = [render(scene, cam),
          render(scene, cam, check_options(joints=False, frames=False)),
          render(scene, cam, check_options(collision=False, inertia=False))]

cam2 = mujoco.MjvCamera()
cam2.lookat[:] = [0.3, 0.3, 0.1]
cam2.distance, cam2.azimuth, cam2.elevation = 5.0, 120, -35
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = True
images.append(render(bad, cam2, opt))
png = OUT / "check_model.png"
mediapy.write_image(png, np.concatenate(images, axis=1))
print(f"\nSaved {png}, left to right:\n  Panda as rendered | collision geoms"
      f" + inertia boxes | joint axes + body frames |\n  the broken two-link "
      f"arm, whose link2 inertia box dwarfs the link")
print("Note the Panda link1 box: 1.3 m long for a 0.3 m link. Its inertia "
      "(from the vendor data)\nis suspicious, which this picture shows at a "
      "glance.")


# --------------------------------------------------------------------------
# 4. The same options in the interactive viewer
# --------------------------------------------------------------------------
def run(headless: bool, duration: float = 3.0):
    d = mujoco.MjData(scene)
    mujoco.mj_resetDataKeyframe(scene, d, 0)
    if headless:
        while d.time < duration:
            mujoco.mj_step(scene, d)
        print(f"\nheadless: {duration} s simulated, hand at "
              f"{d.body('hand').xpos.round(3)}")
        return
    print("\nViewer: the Rendering panel (left) and keys toggle these; "
          "geom groups with 0-5.")
    show_viewer(d)


# --------------------------------------------------------------------------
# Viewer: Panda with the check options, plus the good and the broken arm
# --------------------------------------------------------------------------
ARMS_Y = -2.4            # the two-link arms stand beside the Panda
SPIN = [2.0, 4.0]        # initial joint velocities of both arms [rad/s]
PLOT_T = 3.0


def show_viewer(d):
    import mujoco.viewer

    arms = [dict(name="good", m=good, x=0.0),
            dict(name="link2 inertia x100", m=bad, x=0.9)]
    for a in arms:
        a["d"] = mujoco.MjData(a["m"])
    keys = viz.Keys()
    fig = viz.make_figure("two-link arm: j2 speed [rad/s]", [0, PLOT_T],
                          [0, 4], [("good", (0.3, 0.8, 0.3)),
                                   ("inertia x100", (0.95, 0.3, 0.3))],
                          grid=(4, 5), yformat="%.0f")

    def reset():
        mujoco.mj_resetDataKeyframe(scene, d, 0)
        mujoco.mj_forward(scene, d)
        for a in arms:
            mujoco.mj_resetData(a["m"], a["d"])
            a["d"].qvel[:] = SPIN
            mujoco.mj_forward(a["m"], a["d"])
        viz.clear(fig)

    def tick():
        mujoco.mj_step(scene, d)
        for a in arms:
            mujoco.mj_step(a["m"], a["d"])
        if d.time <= PLOT_T and round(d.time / scene.opt.timestep) % 5 == 0:
            for i, a in enumerate(arms):
                viz.add_point(fig, i, d.time, abs(a["d"].qvel[1]))

    labels = ["inertia box per link [m]", ""]
    values = ["(the uniform box with the same mass and inertia)", ""]
    for b in range(1, 9):
        size = inertia_box(scene, scene.body(m.body(b).name).id)
        labels.append(f"{m.body(b).name}  {m.body_mass[b]:.2f} kg")
        values.append(np.array2string(size, precision=3, floatmode="fixed")
                      + ("   <- 1.3 m for a 0.3 m link?"
                         if size.max() > 1.0 else ""))
    labels += ["", "two-link link2: good", "two-link link2: broken"]
    values += ["", np.array2string(inertia_box(good, 2), precision=3),
               np.array2string(inertia_box(bad, 2), precision=3)
               + "   <- far larger than the link"]
    box_panel = ("\n".join(labels), "\n".join(values))

    def decorate(scn):
        for a in arms:
            viz.add_world(scn, a["m"], a["d"], v.opt, v.perturb,
                          offset=[a["x"], ARMS_Y, 0],
                          cat=mujoco.mjtCatBit.mjCAT_DYNAMIC
                          | mujoco.mjtCatBit.mjCAT_DECOR)
            viz.add_label(scn, [a["x"], ARMS_Y - 0.35, 0.02], a["name"])

    per_frame = 8
    frame_dt = per_frame * scene.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(scene, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        with v.lock():
            o = check_options(frames=False)
            v.opt.geomgroup[:] = o.geomgroup
            v.opt.flags[:] = o.flags
            v.opt.frame = o.frame
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.5, -20, 180
        v.cam.lookat[:] = [0.0, ARMS_Y / 2, 0.4]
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
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *box_panel),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="start again",
                                 extra=[("I / J / E", "inertia, joints, "
                                         "frames on or off"),
                                        ("0 - 5", "geom groups (3 = "
                                         "collision)")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", action="store_true",
                        dest="no_window",
                        help="simulate 3 s without opening a window")
    run(parser.parse_args().no_window)
