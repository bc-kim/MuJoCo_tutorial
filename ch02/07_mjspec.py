"""Lecture 2, slides 20-21: mjSpec, building and editing models in Python.

  1. Slide 20: the falling box from Lecture 1, written as code
  2. Load an existing file with MjSpec.from_file and edit it
  3. Generate: an arm with any number of links, a terrain of random blocks
  4. Randomize: new sizes and masses, recompile (Lecture 6)
  5. Attach: mount the Robotiq 2F-85 gripper on the UR5e, with a name prefix
  6. Design: search over link lengths and evaluate each design in simulation

Then a MuJoCo viewer shows every result in one scene, left to right:
    random terrain (generate) | 7-link arm from a loop, swinging |
    UR5e + 2F-85 (attach), gripper opening and closing |
    best design from the search, alternating its two reach targets |
    a randomized object: a new shape, size and density every 2 s
A plot shows the design search (shoulder torque vs l1), panels the numbers.
Space pauses, Right arrow steps once while paused, Backspace restarts.

It also writes outputs/mjspec_scene.mp4, the video on slide 21: the viewer's scene
seen by four cameras, one per use (no window needed).

Run:   python 07_mjspec.py        (writes outputs/*.xml and outputs/mjspec.png)
       python 07_mjspec.py --no-window   (terminal and files only)
macOS: mjpython 07_mjspec.py      (the viewer needs mjpython)
"""

import argparse
import time
from pathlib import Path

import mediapy
import mujoco
import numpy as np
from robot_descriptions import robotiq_2f85_mj_description, ur5e_mj_description

import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Slide 20, as on the slide
# --------------------------------------------------------------------------
print("=== 1. Slide 20: the falling box as code ===")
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
all_designs = []                     # (l1, torque, feasible) for the plot
for l1 in np.arange(0.10, 0.51, 0.05):
    l2 = 0.6 - l1
    m = build(l1, l2)
    d = mujoco.MjData(m)
    near_ok = reach(m, d, l1, l2, 0.15) < 1e-6
    reach(m, d, l1, l2, 0.55)
    torque = abs(d.qfrc_bias[0])     # static torque = gravity in qfrc_bias
    all_designs.append((l1, torque, near_ok))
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


# ==========================================================================
# Window: everything built above, in one scene
# ==========================================================================
EPISODE = 2.0                   # seconds per randomized object
UR5E_HOME = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0]
X = dict(terrain=-2.3, chain=-1.2, ur5e=0.0, design=0.8, obj=1.8)  # x [m]


def make_scene(sky: bool = False):
    """Everything built above in one scene, for the viewer and the video.
    The viewer draws its own model with that model's meshes, so the one
    model with meshes (UR5e + 2F-85) is the main model; the others are made
    of primitives and are added to the scene each frame (decorate)."""
    scene = ur5e.copy()                  # the attached arm of section 5, plus a light and a floor
    scene.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,
                             size=[3.4 if not sky else 8, 1.4 if not sky else 8, 0.1],
                             rgba=[0.85, 0.85, 0.85, 1])
    if sky:
        viz.studio(scene)
    m_ur = scene.compile()
    d_ur = mujoco.MjData(m_ur)
    rng_w = np.random.default_rng(1)

    m_terrain = terrain.compile()
    d_terrain = mujoco.MjData(m_terrain)
    mujoco.mj_forward(m_terrain, d_terrain)
    m_chain = n_link_arm(7).compile()
    d_chain = mujoco.MjData(m_chain)
    l1_best = best[1]
    m_design = build(l1_best, 0.6 - l1_best)
    d_design = mujoco.MjData(m_design)
    w = dict(obj_m=None, obj_d=None, episode=-1, info="", reach=0.55)

    # design search plot: x = l1, y = shoulder torque
    fig = viz.make_figure("design search: shoulder torque [N m]", [0.1, 0.5],
                          [7, 10], [("reaches 0.15 m", (0.3, 0.8, 0.3)),
                                    ("cannot", (0.9, 0.3, 0.3)),
                                    ("cannot", (0.9, 0.3, 0.3))],
                          xlabel="l1 [m]  (l2 = 0.6 - l1)", grid=(5, 4),
                          yformat="%.0f")
    for l1, tq, ok in all_designs:      # red: too short l1 (1), too long (2)
        viz.add_point(fig, 0 if ok else (1 if l1 < l1_best else 2), l1, tq)

    def new_episode():
        w["episode"] += 1
        g = spec.geom("g")
        g.type = shapes[rng_w.integers(3)]
        g.size = rng_w.uniform(0.02, 0.06, 3)
        g.density = rng_w.uniform(300, 3000)
        w["obj_m"] = spec.compile()                # recompile: new mjModel
        w["obj_d"] = mujoco.MjData(w["obj_m"])
        mo = w["obj_m"]
        w["info"] = (f"{mujoco.mjtGeom(mo.geom_type[1]).name[7:]}, "
                     f"size {np.array2string(mo.geom_size[1], precision=3)}, "
                     f"{mo.body('obj').mass[0]:.3f} kg")

    def reset():
        mujoco.mj_resetData(m_chain, d_chain)
        d_chain.qpos[:] = 0.0                     # start horizontal
        mujoco.mj_resetData(m_ur, d_ur)
        d_ur.qpos[:6] = UR5E_HOME
        d_ur.ctrl[:6] = UR5E_HOME
        mujoco.mj_forward(m_ur, d_ur)
        w["episode"] = -1
        new_episode()

    def tick():
        mujoco.mj_step(m_ur, d_ur)
        t = d_ur.time
        d_ur.ctrl[6] = 127.5 * (1 - np.cos(2 * np.pi * t / 3))   # 0..255
        mujoco.mj_step(m_chain, d_chain)
        if int(t // EPISODE) != w["episode"]:
            new_episode()
        mujoco.mj_step(w["obj_m"], w["obj_d"])
        w["reach"] = 0.55 if int(t // 2) % 2 == 0 else 0.15
        reach(m_design, d_design, l1_best, 0.6 - l1_best, w["reach"])

    def panel():
        labels = ["terrain (generate)", "7-link arm (generate)",
                  "UR5e + 2F-85 (attach)", "", "design (search)",
                  "object (randomize)"]
        values = [f"ngeom = {m_terrain.ngeom}, 10 x 10 random blocks",
                  f"nbody = {m_chain.nbody}, nq = {m_chain.nq}, built in a loop",
                  f"nq = {m_ur.nq}, nu = {m_ur.nu}, prefix gripper/",
                  f"gripper ctrl = {d_ur.ctrl[6]:5.1f} (0 open .. 255 closed)",
                  f"l1 = {l1_best:.2f}, l2 = {0.6 - l1_best:.2f} m, "
                  f"{best[0]:.2f} N m; reaching {w['reach']:.2f} m",
                  f"episode {w['episode']}: {w['info']}"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn, opt, pert, labels=True):
        o = opt, pert
        viz.add_world(scn, m_terrain, d_terrain, *o,
                      offset=[X["terrain"] - 0.45, -0.45, 0],
                      cat=mujoco.mjtCatBit.mjCAT_ALL)
        viz.add_world(scn, m_chain, d_chain, *o,
                      offset=[X["chain"] - 0.35, 0, 0.35])
        viz.add_world(scn, m_design, d_design, *o,
                      offset=[X["design"], 0, 0.1])
        viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05] * 3,
                     [X["design"] + w["reach"], 0, 0.6], (1, 0.8, 0.1, 0.5))
        viz.add_world(scn, w["obj_m"], w["obj_d"], *o,
                      offset=[X["obj"], 0, 0])
        if labels:
            for name, x in X.items():
                viz.add_label(scn, [x - 0.2, -0.6, 0.0], name)

    reset()
    return dict(m=m_ur, d=d_ur, tick=tick, reset=reset, panel=panel, decorate=decorate,
                fig=fig, labels=X)


def show_viewer():
    import mujoco.viewer

    sc = make_scene()
    m_ur, d_ur = sc["m"], sc["d"]
    tick, reset, panel, fig = sc["tick"], sc["reset"], sc["panel"], sc["fig"]
    keys = viz.Keys()

    def decorate(scn):
        sc["decorate"](scn, v.opt, v.perturb)

    per_frame = 8
    frame_dt = per_frame * m_ur.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(m_ur, d_ur, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.0, -18, 90
        v.cam.lookat[:] = [-0.2, 0, 0.35]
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
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="start again",
                                 extra=[("time", f"{d_ur.time:.2f} s"),
                                        ("yellow ball", "design reach target"),
                                        ("plot", "green: reaches 0.15 m, "
                                         "red: cannot")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def scene_video(seconds: float = 8.0, fps: int = 30):
    """The video on slide 21: the viewer's scene seen by four cameras, one per
    use of MjSpec (the four cards on the slide). Saved to outputs/mjspec_scene.mp4."""
    import mediapy
    from PIL import Image, ImageDraw

    sc = make_scene(sky=True)
    m_ur, d_ur = sc["m"], sc["d"]
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    big, small = viz.font(24, bold=True), viz.font(19)
    tiles = [  # title, lookat, distance, azimuth, elevation
        ("Generate: terrain and a 7-link arm from loops", [-1.7, 0, 0.45], 2.35, 90, -14),
        ("Attach: UR5e + Robotiq 2F-85", [-0.1, 0.3, 0.38], 1.15, 150, -14),
        ("Design: best l1 = 0.25 m, l2 = 0.35 m", [X["design"] + 0.28, 0, 0.48], 1.0, 90, -10),
        ("Randomize: new object every 2 s", [X["obj"], 0, 0.07], 0.55, 90, -24)]
    cams = []
    for _, look, dist, az, el in tiles:
        c = mujoco.MjvCamera()
        c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, el
        cams.append(c)
    frames = []
    with mujoco.Renderer(m_ur, 360, 640) as r:
        for k in range(int(seconds * fps) + 1):
            while d_ur.time < k / fps - 1e-9:
                sc["tick"]()
            values = sc["panel"]()[1].split("\n")
            notes = ["", f"gripper ctrl {d_ur.ctrl[6]:5.1f}  (0 open, 255 closed)",
                     "reaching " + values[4].split("reaching ")[1], values[-1]]
            canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
            for t, ((title, *_), cam, note) in enumerate(zip(tiles, cams, notes)):
                r.update_scene(d_ur, cam)
                sc["decorate"](r.scene, opt, pert, labels=False)
                tile = Image.fromarray(r.render())
                draw = ImageDraw.Draw(tile)
                viz.text(draw, (14, 12), title, big)
                if note:
                    viz.text(draw, (14, 346), note, small, fill=(46, 78, 63), anchor="ls")
                canvas.paste(tile, ((t % 2) * 640, (t // 2) * 360))
            ImageDraw.Draw(canvas).line([(640, 0), (640, 720)], fill=(255, 255, 255), width=4)
            ImageDraw.Draw(canvas).line([(0, 360), (1280, 360)], fill=(255, 255, 255), width=4)
            frames.append(np.asarray(canvas))
    frames += [frames[-1]] * fps
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(OUT / "mjspec_scene.mp4", frames, fps=fps)
    print(f"Saved {OUT / 'mjspec_scene.mp4'} ({len(frames)} frames at {fps} Hz)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and files only, no window")
    args = parser.parse_args()
    scene_video()
    if not args.no_window:
        print("\nOpening the viewer: everything built with MjSpec, in one "
              "scene.")
        show_viewer()
