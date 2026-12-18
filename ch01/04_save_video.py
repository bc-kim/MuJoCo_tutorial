"""Lecture 1, slide 35: saving a video without a window.

Physics at 500 Hz, pictures at 30 Hz: render only the frames you need.

Run:   python 04_save_video.py
Linux server without a display:  MUJOCO_GL=egl python 04_save_video.py
"""

import shutil
from pathlib import Path

import mediapy as media
import mujoco

# mediapy writes videos with ffmpeg. If ffmpeg is not on PATH (common on
# Windows), use the copy bundled with the imageio-ffmpeg package.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
d = mujoco.MjData(m)

# Tilt the box a little so it lands on an edge and tumbles: more interesting
# to watch than a flat landing. Quaternion for a 30 deg rotation about x.
mujoco.mju_axisAngle2Quat(d.qpos[3:7], [1, 0, 0], 0.5236)

# Camera looking at the box from the side.
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.4]
cam.distance = 3.0
cam.elevation = -15
cam.azimuth = 90

with mujoco.Renderer(m, height=480, width=640) as renderer:
    frames, fps = [], 30
    while d.time < 2.0:
        mujoco.mj_step(m, d)
        if len(frames) < d.time * fps:  # one frame every 1/30 s
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())

video = OUT / "falling_box.mp4"
media.write_video(str(video), frames, fps=fps)
print(f"{len(frames)} frames, {m.opt.timestep * 1e3:.0f} ms time step "
      f"-> {int(round(d.time / m.opt.timestep))} physics steps")
print(f"Saved {video}")
