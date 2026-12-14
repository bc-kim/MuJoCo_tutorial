"""Lecture 8, slide 10: cables as a one-dimensional flex.

The model in cable.xml is the slide-10 cable: 41 points 2.5 cm apart (1 m),
young = 1e7 Pa, pinned at point 0.

  1. The slide's cable     what it compiles to, and a surprise: it stretches
  2. The fix               add <edge equality="true"/> for stretching
  3. Bending stiffness     clamp one end and compare the sag with beam theory
                           for four values of young (video with four cables)

Run:   python 03_cable.py              (experiments, then the viewer)
       python 03_cable.py --headless   (no window)
"""

import argparse
import shutil
import time
from pathlib import Path

import mediapy as media
import mujoco
import mujoco.viewer
import numpy as np

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = (HERE / "cable.xml").read_text()

SLIDE_PIN = '<pin id="0"/>'
# MuJoCo 4.1: a 1D <elasticity> gives bending and twisting stiffness only.
# Stretching comes from an edge equality constraint. A time constant of
# about 1.5 x timestep keeps the stretch well below 1 %.
EDGE = '<edge equality="true" solref="0.003 1"/>'

L, RADIUS, MASS, SPACING = 1.0, 0.005, 0.05, 0.025


def cable_length(d, adr=0, num=41):
    p = d.flexvert_xpos[adr:adr + num]
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def multi_cable_xml(youngs, damping=0.01):
    """One cable per Young's modulus, side by side, each clamped at x = -0.5.

    <pin id="0 1"/> pins the first two points, which clamps the first edge
    (position and direction). <pin id="0"/> alone is a ball joint.
    """
    flex = []
    for i, E in enumerate(youngs):
        y = 0.15 * (i - (len(youngs) - 1) / 2)
        rgb = ["0.8 0.25 0.15", "0.9 0.6 0.1", "0.3 0.7 0.3", "0.2 0.4 0.9"][i % 4]
        flex.append(f"""
    <flexcomp name="cable{i}" type="grid" dim="1" count="41 1 1"
        spacing=".025 .025 .025" pos="0 {y:.3f} .5" radius=".005" mass=".05"
        rgba="{rgb} 1">
      <elasticity young="{E:g}" poisson="0.3" damping="{damping}"/>
      {EDGE}
      <pin id="0 1"/>
    </flexcomp>""")
    start = XML.index("    <!-- 41 points")
    end = XML.index("</flexcomp>") + len("</flexcomp>")
    return XML[:start] + "".join(flex) + XML[end:]


def record(m, t_end, video, cam):
    d = mujoco.MjData(m)
    frames, fps = [], 30
    with mujoco.Renderer(m, 480, 640) as renderer:
        while d.time < t_end - 1e-12:
            mujoco.mj_step(m, d)
            if len(frames) < d.time * fps:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
    media.write_video(str(video), frames, fps=fps)
    print(f"  saved {video}")
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no viewer")
    args = parser.parse_args()

    # ----------------------------------------------------------------------
    # 1. The slide's cable
    # ----------------------------------------------------------------------
    m = mujoco.MjModel.from_xml_path(str(HERE / "cable.xml"))
    print("=== 1. The slide-10 cable as written ===")
    print(f"points {m.nflexvert}, bodies {m.nbody}, joints {m.njnt}, "
          f"nq {m.nq}, nv {m.nv}")
    print("  = 40 free points x 3 slide joints + 40 twist hinges (one per edge);")
    print("  the 40 twist bodies are the 'small twist bodies' of the notes.")
    d = mujoco.MjData(m)
    for t_check in [0.1, 0.5, 1.0, 3.0]:
        while d.time < t_check - 1e-12:
            mujoco.mj_step(m, d)
        print(f"  t = {t_check:3.1f} s: cable length {cable_length(d):7.3f} m "
              f"(rest length 1.000 m)")
    print("  The cable keeps getting longer: 1D <elasticity> resists bending and")
    print("  twisting only, so nothing holds the points together.")

    # ----------------------------------------------------------------------
    # 2. The fix: edge equality
    # ----------------------------------------------------------------------
    print("\n=== 2. Same cable + " + EDGE + " ===")
    m = mujoco.MjModel.from_xml_string(XML.replace(SLIDE_PIN, EDGE + "\n      " + SLIDE_PIN))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.5, 0, 0]
    cam.distance, cam.elevation, cam.azimuth = 3.2, -5, 90
    start = time.perf_counter()
    d = record(m, 3.0, OUT / "03_cable_pendulum.mp4", cam)
    print(f"  t = 3.0 s: cable length {cable_length(d):.4f} m; "
          f"{3.0 / (time.perf_counter() - start):.1f} x real time incl. rendering")
    print('  <pin id="0"/> is a ball joint: the cable swings down like a pendulum.')

    # ----------------------------------------------------------------------
    # 3. Bending stiffness: clamped cantilever vs beam theory
    # ----------------------------------------------------------------------
    youngs = [1e7, 1e8, 1e9, 1e10]
    print("\n=== 3. Clamped at one end, sag of the free end after 8 s ===")
    m = mujoco.MjModel.from_xml_string(multi_cable_xml(youngs))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.2]
    cam.distance, cam.elevation, cam.azimuth = 2.6, -15, 120
    start = time.perf_counter()
    d = record(m, 8.0, OUT / "03_cable_bending.mp4", cam)
    print(f"  four cables, {8.0 / (time.perf_counter() - start):.1f} x real time "
          "incl. rendering (noisy)")
    # Linear beam theory for a cantilever under its own weight:
    #   sag = q L^4 / (8 E I),  q = weight per length,  I = pi r^4 / 4
    # The clamped first edge is not free, so the free length is L - spacing.
    I = np.pi * RADIUS**4 / 4
    q = MASS * 9.81 / L
    L_free = L - SPACING
    print(f"  {'young [Pa]':>10} | {'sim sag [m]':>11} | {'theory [m]':>10} | note")
    for i, E in enumerate(youngs):
        adr = m.flex_vertadr[i]
        tip_z = d.flexvert_xpos[adr + 40, 2]
        sag = 0.5 - tip_z
        theory = q * L_free**4 / (8 * E * I)
        note = "linear theory valid" if theory < 0.15 else "large deflection: theory invalid"
        print(f"  {E:10.0e} | {sag:11.4f} | {theory:10.4f} | {note}")
    print("  For stiff cables the sag matches beam theory within a few percent;")
    print("  young = 1e7 (the slide's value) gives a floppy cable that hangs down.")
    print("  Tune young until the simulated sag matches the real cable.")

    if not args.headless:
        m = mujoco.MjModel.from_xml_string(multi_cable_xml(youngs))
        d = mujoco.MjData(m)
        with mujoco.viewer.launch_passive(m, d) as viewer:
            while viewer.is_running():
                step_start = time.perf_counter()
                mujoco.mj_step(m, d)
                viewer.sync()
                dt = m.opt.timestep - (time.perf_counter() - step_start)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    main()
