"""Lecture 8, slide 19: cables as a one-dimensional flex.

The model in cable.xml is the first version of the slide-19 cable: 41 points 2.5 cm apart (1 m),
young = 1e7 Pa, pinned at point 0.

  1. The first-version cable     what it compiles to, and a surprise: it stretches
  2. The fix               add <edge equality="true"/> for stretching
  3. Bending stiffness     clamp one end and compare the sag with beam theory
                           for four values of young (video with four cables)

After the terminal output the MuJoCo viewer opens with all of it at once:
  red, far side    the first-version cable (pin 0, no edge equality), simulated
                   as a separate world and drawn by hand: it stretches as it
                   falls and flies apart when it hits the floor
  blue, near side  the same cable + edge equality: a 1 m pendulum
  middle           four clamped cables, young 1e7 ... 1e10 (part 3)
A panel shows the length and stretch of both pendulum cables and the tip
sag of the clamped ones against beam theory; live plots show the length
of both cables (the first version's grows without bound) and the stretch of the
fixed one. Space pauses, Right arrow steps one frame while paused,
Backspace starts again.

Run:   python 03_cable.py               (experiments, then the viewer)
       python 03_cable.py --speed 0.5   (slow motion)
       python 03_cable.py --no-window   (terminal and videos only)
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
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and videos only")
    parser.add_argument("--headless", action="store_true",
                        help=argparse.SUPPRESS)          # old name of --no-window
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()

    # ----------------------------------------------------------------------
    # 1. The first-version cable
    # ----------------------------------------------------------------------
    m = mujoco.MjModel.from_xml_path(str(HERE / "cable.xml"))
    print("=== 1. The first-version slide-19 cable, as written ===")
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

    if not (args.no_window or args.headless):
        show_viewer(youngs, args.speed)


# ==========================================================================
# Viewer: the first-version cable, the fixed cable and the clamped cables together
# ==========================================================================
T_VIEW = 8.0                 # simulated seconds shown in the viewer
STEPS_PER_FRAME = 8          # 16 ms of simulation per drawn frame
Y_SLIDE, Y_FIXED = 0.6, -0.6  # where the two pendulum cables are drawn


def viewer_xml(youngs):
    """The four clamped cables plus the fixed pendulum cable at y = Y_FIXED."""
    xml = multi_cable_xml(youngs)
    fixed = f"""
    <flexcomp name="fixed" type="grid" dim="1" count="41 1 1"
        spacing=".025 .025 .025" pos="0 {Y_FIXED} .5" radius=".005" mass=".05"
        rgba=".2 .5 .95 1">
      <elasticity young="1e7" poisson="0.3"/>
      {EDGE}
      {SLIDE_PIN}
    </flexcomp>
  </worldbody>"""
    return xml.replace("  </worldbody>", fixed, 1)


def show_viewer(youngs, speed):
    m = mujoco.MjModel.from_xml_string(viewer_xml(youngs))
    d = mujoco.MjData(m)
    fixed = m.nflex - 1
    # The first-version cable is a separate world (its own model and data). Flex
    # objects of a second world are not drawn by mjv_addGeoms in the viewer,
    # and its flying points would hit the other cables, so we draw its 41
    # points by hand as capsules, shifted to y = Y_SLIDE.
    m_s = mujoco.MjModel.from_xml_path(str(HERE / "cable.xml"))
    d_s = mujoco.MjData(m_s)
    slide = {"blow": None}

    I = np.pi * RADIUS**4 / 4
    q = MASS * 9.81 / L
    theory = [q * (L - SPACING)**4 / (8 * E * I) for E in youngs]

    red, blue = vh.COLORS[0], vh.COLORS[1]
    # Length: the y axis grows with the first-version cable (to kilometres).
    fig_len = vh.make_figure("cable length [m]  (rest 1 m)", "time [s]",
                             [0, T_VIEW], [0, 2],
                             [("first-version cable", red), ("with edge equality", blue)],
                             extend=True, xformat="%.0f", yformat="%.0f",
                             grid=(5, 4))
    fig_fix = vh.make_figure("with edge equality: stretch [%]", "time [s]",
                             [0, T_VIEW], [0, 4], [("with edge equality", blue)],
                             xformat="%.0f", yformat="%.0f", grid=(5, 5))
    keys = vh.Keys()

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        mujoco.mj_resetData(m_s, d_s)
        mujoco.mj_forward(m_s, d_s)
        slide["blow"] = None
        vh.clear(fig_len, fig_fix)

    def step_all():
        mujoco.mj_step(m, d)
        if slide["blow"] is None:
            mujoco.mj_step(m_s, d_s)
            if (d_s.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
                    or not np.isfinite(d_s.qpos).all()):
                slide["blow"] = d.time         # MuJoCo reset it: freeze it

    def draw_slide_cable(scn):
        p = d_s.flexvert_xpos + np.array([0.0, Y_SLIDE, 0.0])
        rgba = np.array([*red, 1.0], np.float32)
        for a, b in zip(p[:-1], p[1:]):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                np.zeros(3), np.eye(3).flatten(), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, RADIUS, a, b)
            scn.ngeom += 1

    def panel():
        len_s = cable_length(d_s)
        len_f = cable_length(d, m.flex_vertadr[fixed])
        labels = [f"t = {d.time:.2f} s", "first-version cable (red)",
                  "with edge equality (blue)", "", "clamped, young"]
        values = ["length      stretch",
                  f"{len_s:9.3f} m  {100 * (len_s - 1):+10.1f} %",
                  f"{len_f:9.4f} m  {100 * (len_f - 1):+10.3f} %",
                  "", "tip sag: sim   beam theory q L^4 / 8EI"]
        if slide["blow"] is not None:
            values[1] = f"blew up at t = {slide['blow']:.2f} s (frozen)"
        for i, E in enumerate(youngs):
            tip_z = d.flexvert_xpos[m.flex_vertadr[i] + 40, 2]
            labels.append(f"  {E:.0e} Pa")
            values.append(f"{(0.5 - tip_z) * 1e3:7.1f} mm  {theory[i] * 1e3:9.1f} mm"
                          + ("" if theory[i] < 0.15 else "  (theory invalid)"))
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.0]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.0, -12, 120
        step = 0
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    reset()
                step = 0
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    for _ in range(STEPS_PER_FRAME):
                        if d.time >= T_VIEW - 1e-9:
                            break
                        step_all()
                        step += 1
                        if step % 10 == 0:                # plot every 20 ms
                            len_f = cable_length(d, m.flex_vertadr[fixed])
                            vh.add_point(fig_len, 0, d.time, cable_length(d_s))
                            vh.add_point(fig_len, 1, d.time, len_f)
                            vh.add_point(fig_fix, 0, d.time, 100 * (len_f - 1))
            with v.lock():
                v.user_scn.ngeom = 0
                draw_slide_cable(v.user_scn)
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
                v.set_figures(vh.right_column(vp, [fig_fix, fig_len]))
            vh.sleep_until(frame_start, STEPS_PER_FRAME * m.opt.timestep, speed)


if __name__ == "__main__":
    main()
