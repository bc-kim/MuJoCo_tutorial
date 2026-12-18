"""Lecture 8, slides 12, 13 and 17: a cloth with flexcomp.

The model in cloth.xml is the slide-12 cloth (24 x 24 points, edge equality,
no self-collision), dropped onto a sphere.

  1. Drape            the slide's cloth falls onto a ball: how much it stretches
  2. Self-collision   the cost of selfcollide="auto" vs "none"
  3. Pin              hang the cloth by two corners with <pin>; edge solref
  4. Elasticity       a thickness-based <elasticity> instead of edge equality

After the terminal output the MuJoCo viewer opens with three cloths:
  middle   the slide's cloth dropped on the ball
  left     hung by two corners, edge equality with the default solref
  right    hung by two corners, edge equality with solref="0.004 1"
Edges are coloured by stretch (blue = rest length, red = 25 % or more), a
panel shows mean / max stretch, lowest point and contacts of each cloth,
and live plots show the max edge stretch and the lowest point (the sag).
Space pauses, Right arrow steps one frame while paused, Backspace drops
and hangs the cloths again.

Run:   python 02_cloth.py               (experiments, then the viewer)
       python 02_cloth.py --speed 0.5   (slow motion)
       python 02_cloth.py --no-window   (terminal and videos only)
"""

import argparse
import shutil
import time
from pathlib import Path

import mediapy as media
import mujoco
import mujoco.viewer
import numpy as np

import viewer_helpers as vh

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
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and videos only")
    parser.add_argument("--headless", action="store_true",
                        help=argparse.SUPPRESS)          # old name of --no-window
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.15]
    cam.distance, cam.elevation, cam.azimuth = 1.2, -25, 45

    # ----------------------------------------------------------------------
    # 1. The slide's cloth draped over a ball
    # ----------------------------------------------------------------------
    m = load()
    print("=== 1. Slide-12 cloth dropped on a ball (2 s) ===")
    print(f"points {m.nflexvert}, triangles {m.flex_elemnum[0]}, edges "
          f"{m.flex_edgenum[0]}, DOFs nv = {m.nv}, edge-equality rows "
          "= one per edge")
    d, wall = simulate(m, 2.0, OUT / "02_cloth_drape.mp4", cam)
    report("edge equality (slide)", m, d, wall, 2.0)
    print("  (real-time factors are noisy: other jobs share the CPU)")

    # ----------------------------------------------------------------------
    # 2. Self-collision cost (slide 12: "off here for speed")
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
    # 4. Elasticity with thickness (slides 12-13)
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

    if not (args.no_window or args.headless):
        show_viewer(args.speed)


# ==========================================================================
# Viewer: drape and two hanging cloths in one model
# ==========================================================================
T_VIEW = 3.0                 # simulated seconds shown in the viewer
STEPS_PER_FRAME = 8          # 16 ms of simulation per drawn frame
STRETCH_RED = 0.25           # edges this stretched (or more) are drawn red
CLOTHS = [  # name, flexcomp name, pos, child elements, colour in the plots
    ("drape (slide)", "drape", "0 0 .4", SLIDE_INNER, vh.COLORS[1]),
    ("hang, default solref", "soft", "0 .7 .6",
     '<edge equality="true"/>\n      <contact selfcollide="none"/>\n'
     '      <pin id="0 23"/>', vh.COLORS[0]),
    ("hang, solref 0.004", "stiff", "0 -.7 .6",
     '<edge equality="true" solref="0.004 1"/>\n      '
     '<contact selfcollide="none"/>\n      <pin id="0 23"/>', vh.COLORS[2]),
]


def three_cloth_model():
    """cloth.xml with its flexcomp repeated three times (different children)."""
    start = XML.index("<flexcomp name")
    end = XML.index("</flexcomp>") + len("</flexcomp>")
    block = XML[start:end]
    blocks = []
    for _, name, pos, inner, _ in CLOTHS:
        blocks.append(block.replace('name="cloth"', f'name="{name}"')
                           .replace('pos="0 0 .4"', f'pos="{pos}"')
                           .replace(SLIDE_INNER, inner))
    xml = XML[:start] + "\n    ".join(blocks) + XML[end:]
    return mujoco.MjModel.from_xml_string(xml)


def stretch_color(s):
    """Blue at rest length, red at STRETCH_RED or more."""
    a = float(np.clip((s - 1.0) / STRETCH_RED, 0.0, 1.0))
    return np.array([0.2 + 0.8 * a, 0.5 - 0.3 * a, 1.0 - 0.8 * a, 1.0], np.float32)


def show_viewer(speed):
    m = three_cloth_model()
    d = mujoco.MjData(m)
    # Per cloth: its points and its edges (edge ids are local to the flex).
    parts = []
    for i in range(m.nflex):
        va, vn = m.flex_vertadr[i], m.flex_vertnum[i]
        ea, en = m.flex_edgeadr[i], m.flex_edgenum[i]
        parts.append(dict(v=slice(va, va + vn), e=m.flex_edge[ea:ea + en] + va,
                          l0=m.flexedge_length0[ea:ea + en]))
    # MuJoCo draws the cloth surfaces; on top we draw the stretched edges.
    lines = [(c[0], c[4]) for c in CLOTHS]
    fig_s = vh.make_figure("max edge stretch [%]", "time [s]", [0, T_VIEW],
                           [0, 150], lines, extend=True, yformat="%.0f")
    fig_z = vh.make_figure("lowest point z [cm] (sag)", "time [s]",
                           [0, T_VIEW], [0, 60], lines, yformat="%.0f")
    keys = vh.Keys()

    def stats(k):
        part = parts[k]
        p = d.flexvert_xpos
        e = part["e"]
        s = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / part["l0"]
        return s, p[part["v"], 2].min()

    def contacts(k):
        if d.ncon == 0:
            return 0
        return int((d.contact.flex[:d.ncon] == k).any(axis=1).sum())

    def draw_edges(scn):
        """The most stretched edges of every cloth, coloured by stretch."""
        p = d.flexvert_xpos
        for k, part in enumerate(parts):
            s, _ = stats(k)
            e = part["e"]
            for j in np.flatnonzero(s > 1.0 + 0.02):   # only edges > 2 %
                if scn.ngeom >= scn.maxgeom:
                    return
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                                    np.zeros(3), np.eye(3).flatten(),
                                    stretch_color(s[j]))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 3.0,
                                     p[e[j, 0]], p[e[j, 1]])
                scn.ngeom += 1

    def panel():
        labels = [f"t = {d.time:.2f} s", ""]
        values = ["stretch mean / max   lowest z   contacts",
                  "(coloured lines: edges stretched > 2 %)"]
        for k, c in enumerate(CLOTHS):
            s, zmin = stats(k)
            labels.append(c[0])
            values.append(f"{100 * (s.mean() - 1):5.1f} % / {100 * (s.max() - 1):6.1f} %"
                          f"   {zmin * 100:5.1f} cm   {contacts(k):4d}")
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.3]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.6, -12, 0
        step = 0
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    mujoco.mj_resetData(m, d)
                    mujoco.mj_forward(m, d)
                vh.clear(fig_s, fig_z)
                step = 0
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    for _ in range(STEPS_PER_FRAME):
                        if d.time >= T_VIEW - 1e-9:
                            break
                        mujoco.mj_step(m, d)
                        step += 1
                        if step % 5 == 0:                 # plot every 10 ms
                            for k in range(len(CLOTHS)):
                                s, zmin = stats(k)
                                vh.add_point(fig_s, k, d.time, 100 * (s.max() - 1))
                                vh.add_point(fig_z, k, d.time, 100 * zmin)
            with v.lock():
                v.user_scn.ngeom = 0
                draw_edges(v.user_scn)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside it they deadlock the viewer).
            done = d.time >= T_VIEW - 1e-9
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (vh.FONT, vh.GRID.mjGRID_TOPLEFT, *panel()),
                (vh.FONT, vh.GRID.mjGRID_BOTTOMLEFT,
                 *vh.key_help(keys.status(done, speed), close="close: exit")),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures(vh.right_column(vp, [fig_z, fig_s]))
            vh.sleep_until(frame_start, STEPS_PER_FRAME * m.opt.timestep, speed)


if __name__ == "__main__":
    main()
