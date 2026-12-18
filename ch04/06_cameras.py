"""Lecture 4, slide 20: cameras, rendering images and depth.

A camera declared inside a body moves with it. We add a "wrist_cam" to the
hand of the (torque-controlled) Panda, put a few objects in front of it, and
  1. render an RGB image and a depth image from the wrist camera,
  2. check that the depth is in metres with a ray cast (mj_ray),
  3. render a short wrist-camera video at 30 Hz while the arm turns,
     and compare the cost of one render with one physics step.

Then a MuJoCo viewer replays the 3 s run at 30 Hz with the wrist camera's
RGB and depth images inside the window (right) and the camera's optical
axis as a red line; the panel compares the centre depth pixel with mj_ray
for every frame. Then the RGB/depth figure opens in matplotlib.
Space pauses, Right arrow steps one camera frame, Backspace restarts.

Run:   python 06_cameras.py              (writes PNGs and an MP4 to outputs/)
       python 06_cameras.py --no-window  (files only, no windows)
Linux server without a display:  MUJOCO_GL=egl python 06_cameras.py --no-window
macOS: mjpython 06_cameras.py
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="write the files only, no windows")
args = parser.parse_args()
if args.no_window:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, panda_torque_spec

# mediapy writes videos with ffmpeg; use the bundled copy if it is not on PATH.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# Build the scene: Panda + wrist camera + objects on the floor
# --------------------------------------------------------------------------
spec = panda_torque_spec()
hand = spec.body("hand")
# Slide 20: <camera name="wrist_cam" pos="0 0 0.05" fovy="60"/> inside a body.
# A MuJoCo camera looks along its own -z axis. The hand's +z axis points out
# of the gripper, so without a rotation the camera would look back into the
# arm. quat = (0, 1, 0, 0) turns it 180 deg about x to look out of the hand.
# On the Panda, pos="0 0 0.05" is inside the hand housing (the camera would
# see the inside of the hand mesh), so we mount it at z = 0.11, just past the
# hand, where the removed fingers would be.
hand.add_camera(name="wrist_cam", pos=[0, 0, 0.11], quat=[0, 1, 0, 0], fovy=60)

world = spec.worldbody
colors = [[0.9, 0.2, 0.2, 1], [0.2, 0.7, 0.2, 1], [0.2, 0.3, 0.9, 1]]
for k, (x, y) in enumerate([(0.55, -0.12), (0.62, 0.08), (0.48, 0.15)]):
    b = world.add_body(name=f"obj{k}", pos=[x, y, 0.04])
    b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.04],
               rgba=colors[k], mass=0.1)

m = spec.compile()
d = mujoco.MjData(m)

# Point the gripper straight down over the objects: home pose with joint 4
# and joint 6 changed so that the hand looks at the floor.
q_view = Q_HOME.copy()
q_view[3], q_view[5] = -2.0, 2.0
d.qpos[:7] = q_view
mujoco.mj_forward(m, d)
cam_id = m.camera("wrist_cam").id
print(f"wrist_cam at {d.cam_xpos[cam_id].round(3)}, viewing direction "
      f"{(-d.cam_xmat[cam_id].reshape(3, 3)[:, 2]).round(3)}")

# --------------------------------------------------------------------------
# 1. RGB and depth (slide 20 code)
# --------------------------------------------------------------------------
renderer = mujoco.Renderer(m, height=480, width=640)
renderer.update_scene(d, camera="wrist_cam")
rgb = renderer.render()                # (480, 640, 3) uint8
renderer.enable_depth_rendering()
renderer.update_scene(d, camera="wrist_cam")
depth = renderer.render()              # (480, 640) float32, metres
renderer.disable_depth_rendering()
print(f"rgb   {rgb.shape} {rgb.dtype}")
print(f"depth {depth.shape} {depth.dtype}, min {depth.min():.3f} m, max {depth.max():.3f} m")

# --------------------------------------------------------------------------
# 2. Is the depth really in metres? Cast a ray along the optical axis.
# --------------------------------------------------------------------------
pnt = d.cam_xpos[cam_id].copy()
axis = -d.cam_xmat[cam_id].reshape(3, 3)[:, 2]
geomid = np.zeros(1, dtype=np.int32)
# Only geom groups 0-2 are drawn by default; the Panda's collision meshes are
# in group 3, so the ray must ignore them to see what the camera sees.
visible = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
ray = mujoco.mj_ray(m, d, pnt, axis, visible, 1, -1, geomid)
print(f"centre pixel depth {depth[240, 320]:.4f} m, mj_ray distance {ray:.4f} m "
      f"(hits geom {m.geom(geomid[0]).name or geomid[0]})")
# Note: depth is the distance along the optical axis (z-depth), not the
# Euclidean distance to the pixel's point; they agree only at the centre.

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.imshow(rgb)
a1.set_title("wrist_cam RGB")
im = a2.imshow(depth, cmap="viridis")
a2.set_title("wrist_cam depth [m]")
fig.colorbar(im, ax=a2)
for a in (a1, a2):
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT / "wrist_cam_rgb_depth.png", dpi=110)
print(f"Saved {OUT / 'wrist_cam_rgb_depth.png'}")

# --------------------------------------------------------------------------
# 3. A wrist-camera video at 30 Hz while joint 1 turns (PD + gravity comp.)
# --------------------------------------------------------------------------
fps, T = 30, 3.0
frames = []
frame_qpos = []                               # the arm pose of each frame (viewer)
t_phys = t_render = 0.0
mujoco.mj_resetData(m, d)
d.qpos[:7] = q_view
mujoco.mj_forward(m, d)
while d.time < T:
    q_des = q_view.copy()
    q_des[0] = 0.5 * np.sin(2 * np.pi * d.time / T)        # pan left-right
    t0 = time.perf_counter()
    d.ctrl[:] = 200 * (q_des - d.qpos[:7]) - 20 * d.qvel[:7] + d.qfrc_bias[:7]
    mujoco.mj_step(m, d)
    t1 = time.perf_counter()
    t_phys += t1 - t0
    if len(frames) < d.time * fps:            # render only at the camera rate
        renderer.update_scene(d, camera="wrist_cam")
        frames.append(renderer.render())
        t_render += time.perf_counter() - t1
        frame_qpos.append(d.qpos.copy())
renderer.close()

video = OUT / "wrist_cam.mp4"
media.write_video(str(video), frames, fps=fps)
n_steps = int(round(T / m.opt.timestep))
print(f"\n{len(frames)} frames at {fps} Hz, {n_steps} physics steps at "
      f"{1 / m.opt.timestep:.0f} Hz -> saved {video}")
print(f"one physics step + control: {1e6 * t_phys / n_steps:7.1f} us")
print(f"one 640x480 render:         {1e6 * t_render / len(frames):7.1f} us "
      f"(~{t_render / len(frames) / (t_phys / n_steps):.0f}x a step; "
      "timings are noisy, other jobs share this machine)")


# ==========================================================================
# Windows: replay with the camera images inside the viewer, then the figure
# ==========================================================================
def depth_to_rgb(depth_img, near=0.25, far=0.40):
    """Colour-map a depth image [m] with viridis (dark = near, yellow = far)."""
    x = np.clip((depth_img - near) / (far - near), 0, 1)
    return (plt.get_cmap("viridis")(x)[..., :3] * 255).astype(np.uint8)


def show_viewer():
    # Depth images for the replay (rendered after the timing above, so they
    # do not change the measured cost), and the mj_ray check for every frame.
    r = mujoco.Renderer(m, height=240, width=320)
    r.enable_depth_rendering()
    depth_frames, checks = [], []
    dd = mujoco.MjData(m)
    for q in frame_qpos:
        dd.qpos[:] = q
        mujoco.mj_forward(m, dd)
        r.update_scene(dd, camera="wrist_cam")
        dep = r.render()
        depth_frames.append(depth_to_rgb(dep))
        p0 = dd.cam_xpos[cam_id].copy()
        ax = -dd.cam_xmat[cam_id].reshape(3, 3)[:, 2]
        dist = mujoco.mj_ray(m, dd, p0, ax, visible, 1, -1, geomid)
        checks.append((dep[120, 160], dist))
    r.close()

    st = {"i": 0}

    def show_frame():
        d.qpos[:] = frame_qpos[st["i"]]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

    def reset():
        st["i"] = 0
        show_frame()

    def tick():
        if st["i"] < len(frames) - 1:
            st["i"] += 1
        show_frame()

    def draw(scn):
        p0 = d.cam_xpos[cam_id]
        ax = -d.cam_xmat[cam_id].reshape(3, 3)[:, 2]
        lv.add_segment(scn, p0, p0 + checks[st["i"]][1] * ax, (0.9, 0.1, 0.1, 1), 0.003)
        lv.add_label(scn, p0 + [0, 0, 0.08], "wrist_cam")

    def panel():
        i = st["i"]
        dep, ray_d = checks[i]
        left = ["frame", "camera time", "centre depth pixel", "mj_ray distance",
                "one 640x480 render", "one physics step"]
        right = [f"{i + 1} / {len(frames)}", f"{i / fps:.3f} s",
                 f"{dep:.4f} m (320x240 depth image)", f"{ray_d:.4f} m",
                 f"{1e6 * t_render / len(frames):.0f} us",
                 f"{1e6 * t_phys / n_steps:.1f} us"]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right)),
                (lv.GRID.mjGRID_TOPRIGHT, "wrist_cam RGB\nbelow: depth",
                 "\n0.25 m dark .. 0.40 m yellow")]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 2.0, -25, 150
        cam.lookat[:] = [0.45, 0.0, 0.35]

    lv.run(m, d, tick=tick, reset=reset, sim_dt=1 / fps, speed=1.0,
           draw=draw, panels=panel, camera=camera,
           plots=lambda: [(depth_frames[st["i"]], 1 / 3), (frames[st["i"]], 1 / 3)],
           finished=lambda: st["i"] >= len(frames) - 1,
           step_label="+1 camera frame (when paused)")


if not args.no_window:
    print("\nOpening the viewer: close it to see the RGB / depth figure.")
    show_viewer()
    plt.show()
