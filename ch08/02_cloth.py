"""Lecture 8, slides 7-9: a cloth with flexcomp.

The model in cloth.xml is the slide-7 cloth (24 x 24 points, edge equality,
no self-collision), dropped onto a sphere.

  1. Drape            the slide's cloth falls onto a ball: how much it stretches
  2. Self-collision   the cost of selfcollide="auto" vs "none"
  3. Pin              hang the cloth by two corners with <pin>; edge solref
  4. Elasticity       a thickness-based <elasticity> instead of edge equality

Run:   python 02_cloth.py              (experiments, then the viewer)
       python 02_cloth.py --headless   (no window)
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
XML = (HERE / "cloth.xml").read_text()

SLIDE_INNER = """<edge equality="true"/>
      <contact selfcollide="none"/>"""


def load(inner=SLIDE_INNER, pos=None, ball=True):
    """cloth.xml with the flexcomp's child elements replaced by `inner`."""
    xml = XML.replace(SLIDE_INNER, inner)
    if pos is not None:
        xml = xml.replace('pos="0 0 .4"', f'pos="{pos}"')
    if not ball:
        xml = xml.replace('<geom name="ball"', '<geom name="ball" contype="0" '
                          'conaffinity="0" group="3"')
    return mujoco.MjModel.from_xml_string(xml)


def stretch(m, d):
    """Edge length / rest length for every edge of the flex."""
    p = d.flexvert_xpos
    e = m.flex_edge
    return np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / m.flexedge_length0


def simulate(m, t_end, video=None, cam=None):
    """Run t_end seconds; optionally save a 30 fps video. Returns d, wall time."""
    d = mujoco.MjData(m)
    frames, fps = [], 30
    renderer = mujoco.Renderer(m, 480, 640) if video else None
    start = time.perf_counter()
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        if renderer and len(frames) < d.time * fps:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
    wall = time.perf_counter() - start
    if renderer:
        renderer.close()
        media.write_video(str(video), frames, fps=fps)
        print(f"  saved {video}")
    return d, wall


def report(name, m, d, wall, t_end):
    s = stretch(m, d)
    print(f"  {name:34s} stretch mean {100 * (s.mean() - 1):5.1f} %, "
          f"max {100 * (s.max() - 1):6.1f} % | contacts {d.ncon:4d} | "
          f"{t_end / wall:5.2f} x real time")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no viewer")
    args = parser.parse_args()

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.15]
    cam.distance, cam.elevation, cam.azimuth = 1.2, -25, 45

    # ----------------------------------------------------------------------
    # 1. The slide's cloth draped over a ball
    # ----------------------------------------------------------------------
    m = load()
    print("=== 1. Slide-7 cloth dropped on a ball (2 s) ===")
    print(f"points {m.nflexvert}, triangles {m.flex_elemnum[0]}, edges "
          f"{m.flex_edgenum[0]}, DOFs nv = {m.nv}, edge-equality rows "
          "= one per edge")
    d, wall = simulate(m, 2.0, OUT / "02_cloth_drape.mp4", cam)
    report("edge equality (slide)", m, d, wall, 2.0)
    print("  (real-time factors are noisy: other jobs share the CPU)")

    # ----------------------------------------------------------------------
    # 2. Self-collision cost (slide 7: "off here for speed")
    # ----------------------------------------------------------------------
    print("\n=== 2. Self-collision: none vs auto (2 s each) ===")
    for mode in ["none", "auto"]:
        mi = load(f'<edge equality="true"/>\n      <contact selfcollide="{mode}"/>')
        di, wall = simulate(mi, 2.0)
        report(f'selfcollide="{mode}"', mi, di, wall, 2.0)
    print("  auto = sweep-and-prune for 2D flexes. Valid values in MuJoCo 4.1:")
    print("  none, narrow, bvh, sap, auto (default).")

    # ----------------------------------------------------------------------
    # 3. Hanging by two corners: <pin> and the edge-constraint softness
    # ----------------------------------------------------------------------
    print("\n=== 3. Hang the cloth by two corners with <pin id=\"0 23\"/> (3 s) ===")
    # Point ids run along y fastest: 0 and 23 are the two corners at x = -0.23.
    variants = {
        "edge equality, default solref": '<edge equality="true"/>',
        'edge equality, solref="0.004 1"': '<edge equality="true" solref="0.004 1"/>',
    }
    cam_hang = mujoco.MjvCamera()
    cam_hang.lookat[:] = [-0.1, 0, 0.4]
    cam_hang.distance, cam_hang.elevation, cam_hang.azimuth = 1.4, -10, 0
    for i, (name, edge) in enumerate(variants.items()):
        inner = (f'{edge}\n      <contact selfcollide="none"/>\n'
                 '      <pin id="0 23"/>')
        mi = load(inner, pos="0 0 .6", ball=False)
        video = OUT / "02_cloth_hanging.mp4" if i == 1 else None
        di, wall = simulate(mi, 3.0, video, cam_hang)
        report(name, mi, di, wall, 3.0)
    print("  Edge equality is a soft constraint (default solref 0.02 s): the")
    print("  edges next to the pins carry the whole weight and stretch a lot.")
    print("  A stiffer solref (time constant ~2 x timestep) keeps it cloth-like.")

    # ----------------------------------------------------------------------
    # 4. Elasticity with thickness (slides 7-8)
    # ----------------------------------------------------------------------
    print("\n=== 4. <elasticity> for cloth (young 5e4 Pa, poisson 0.3, "
          "thickness 1 mm, 2 s) ===")
    el = '<elasticity young="5e4" poisson="0.3" thickness="1e-3"{}/>'
    variants = {
        "thickness only (elastic2d default)": el.format(""),
        'elastic2d="both"': el.format(' elastic2d="both"'),
        'edge equality + elastic2d="bend"': '<edge equality="true"/>\n      '
                                            + el.format(' elastic2d="bend"'),
        'edge equality + elastic2d="both"': '<edge equality="true"/>\n      '
                                            + el.format(' elastic2d="both"'),
    }
    for name, inner in variants.items():
        try:
            mi = load(inner + '\n      <contact selfcollide="none"/>')
        except ValueError as e:
            print(f"  {name:34s} REFUSED: {str(e).splitlines()[0]}")
            continue
        di, wall = simulate(mi, 2.0)
        report(name, mi, di, wall, 2.0)
    print("  elastic2d defaults to 'none': thickness alone gives NO elastic")
    print("  force and the sheet stretches without limit. 'both' adds stretching")
    print("  (~ thickness) and bending (~ thickness^3). Edge equality can only be")
    print("  combined with bending-only elasticity.")

    if not args.headless:
        m = load()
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
