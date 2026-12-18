"""Lecture 2, preview of Lecture 8: a rigid flex instead of convex pieces.

A flex is MuJoCo's object made of many small elements: points (dim 1),
triangles (dim 2) or tetrahedra (dim 3). Lecture 8 uses flexes for soft
bodies, cloth and cables. Here we use only one property of a flex: every
element collides as its own small convex shape. So if we turn the mug's
triangle mesh into a flex, the cup stays open and the handle keeps its hole,
with no convex decomposition at all.

    <body name="mug">
      <freejoint/>
      <flexcomp name="mug_flex" type="mesh" file="mug.obj" dim="2"
                rigid="true" radius="0.001"/>
    </body>

rigid="true" puts every vertex in the mug body, so the flex does not deform:
it moves with the body like a geom. radius gives the triangles a small
thickness (1 mm) for collision. In Python the same line is
body.make_flex(..., type="mesh", dim=2, rigid=1, radius=0.001, file=...).

The slide 36 demo once more (ball dropped at 0 s, rod through the handle at
0.5 s, rod lifted 12 cm from 1.5 s), with three collision models:

  A  single convex hull          (slide 36)
  B  CoACD, 35 convex pieces     (slide 36)
  E  rigid flex from mug.obj     960 triangles, no decomposition step

Shape accuracy (measured once with trimesh; it takes minutes, so it is not
recomputed here): CoACD pieces are an estimate of the mesh. At threshold 0.05,
70 % of the piece surface lies outside the mug, by 0.87 mm on average and
3.3 mm at most (threshold 0.1: 1.36 mm, 5.4 mm; single hull: 33.7 mm). The
flex uses the mesh triangles themselves, thickened by radius = 1 mm. But a
dim=2 flex is a thin shell with no inside: an object that gets through a
triangle is not pushed back out, and the flex is only as exact as the mesh.

What to watch: B and E give the same result (ball in the cup, mug lifted).
E needs no CoACD run, but it makes more contacts and costs a few times more
per step than B; still far less than the SDF mugs of 15_sdf_mug.py.
How flexes work (and when they bend) is the topic of Lecture 8.

Writes outputs/flex_mug.mp4 (B left, E right). After the terminal output, a
viewer shows B and E side by side; E's triangles are drawn as edges.

Run:   python 16_flex_mug.py
       python 16_flex_mug.py --no-window   (table and video, no window)
       python 16_flex_mug.py --speed 0.5   (slow motion in the viewer)
macOS: mjpython 16_flex_mug.py
"""

import argparse
import importlib
import time
from pathlib import Path

import mediapy
import mujoco
import numpy as np

import mug
import viz

demo = importlib.import_module("12_mug_demo")    # build, drive, simulate (slide 36)

HERE = Path(__file__).parent
OUT = HERE / "outputs"
T_END = demo.T_END
FLEX_RADIUS = 0.001                               # collision thickness of the triangles [m]


def build_flex(x0=0.0, prefix="", spec=None) -> mujoco.MjSpec:
    """The slide 36 mug, but its collision shape is a rigid flex from mug.obj."""
    spec = mug.mug_spec(None, free=True, pos=(x0, 0, 0), name=f"{prefix}mug", spec=spec)
    spec.delete(spec.geom(f"{prefix}mug_hull"))   # the flex replaces the hull geom
    flex = spec.body(f"{prefix}mug").make_flex(
        f"{prefix}mug_flex", type="mesh", dim=2, rigid=1, radius=FLEX_RADIUS,
        file=str(OUT / "mug.obj"))
    flex.rgba = [0.95, 0.85, 0.6, 1]
    demo.add_props(spec, prefix, x0)
    return spec


MODELS = [
    ("A: single hull", lambda **kw: demo.build(None, **kw)),
    ("B: CoACD 0.05", lambda **kw: demo.build(0.05, **kw)),
    ("E: rigid flex", lambda **kw: build_flex(**kw)),
]


def report():
    mug.write_mug()
    print("=== Preview of Lecture 8: a rigid flex as the mug's collision shape ===")
    print("ball: height above the mug base at t = 0.5 s; lift: rise of the mug's centre of "
          "mass at the end;\ncontacts: mean and max per step; us/step: wall time in mj_step "
          "(best of 2)")
    print(f"{'model':18s} {'collision elements':>20s} {'ball [mm]':>9s} {'lift [mm]':>9s} "
          f"{'contacts':>8s} {'max':>4s} {'us/step':>8s}")
    rows = {}
    for name, make in MODELS:
        m = make().compile()
        r = min((demo.simulate(m) for _ in range(2)), key=lambda r: r["us_step"])
        rows[name] = r
        parts = (f"{m.nflexelem} triangles" if m.nflex else
                 f"{r['ngeom_mug']} convex geom" + ("s" if r["ngeom_mug"] > 1 else ""))
        print(f"{name:18s} {parts:>20s} {r['ball_z'] * 1e3:9.1f} {r['lift'] * 1e3:9.1f} "
              f"{r['ncon_mean']:8.1f} {r['ncon_max']:4d} {r['us_step']:8.1f}")
    b, e = rows["B: CoACD 0.05"], rows["E: rigid flex"]
    print(f"\nE behaves like B (ball in the cup, rod lifts the mug) with no decomposition step;"
          f"\nit makes {e['ncon_mean'] / b['ncon_mean']:.0f}x the contacts and takes "
          f"{e['us_step'] / b['us_step']:.0f}x the time per step of B "
          f"({e['us_step']:.0f} vs {b['us_step']:.1f} us).")
    print("Flexes (soft bodies, cloth, cables) are the topic of Lecture 8.")
    return rows


# --------------------------------------------------------------------------
# B and E side by side: video and viewer
# --------------------------------------------------------------------------
PAIR = [("B_", -0.15, "B  CoACD, 35 convex pieces", (40, 80, 60)),
        ("E_", 0.15, "E  rigid flex, 960 triangles", (150, 60, 40))]


def pair_model():
    spec = demo.build(0.05, x0=PAIR[0][1], prefix=PAIR[0][0])
    build_flex(x0=PAIR[1][1], prefix=PAIR[1][0], spec=spec)
    viz.studio(spec)
    spec.visual.scale.contactwidth = 0.1     # smaller dots: the flex makes many contacts
    return spec.compile()


def scene_option():
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = True    # show E's triangles
    return opt


def video(fps=30):
    from PIL import Image, ImageDraw

    m = pair_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    props = [(p, x0) for p, x0, *_ in PAIR]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.11]
    cam.distance, cam.azimuth, cam.elevation = 0.56, 100, -28
    opt = scene_option()
    big, small = viz.font(30, bold=True), viz.font(22)
    frames = []
    with mujoco.Renderer(m, 720, 1280) as r:
        for i in range(int(round(T_END * fps)) + 1):
            while d.time < i / fps - 1e-9:
                demo.drive(m, d, props)
                mujoco.mj_step(m, d)
            r.update_scene(d, cam, scene_option=opt)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            for (_, _, title, colour), x in zip(PAIR, [330, 950]):
                draw.text((x, 36), title, font=big, fill=colour, anchor="mt")
            now = ("ball dropped" if d.time < 0.5 else "rod moves through the handle"
                   if d.time < 1.5 else "rod lifts 12 cm")
            draw.text((24, 700), f"t = {d.time:.2f} s   {now}", font=small,
                      fill=(60, 60, 60), anchor="lb")
            draw.text((1256, 700), "dots: contact points", font=small, fill=(60, 60, 60),
                      anchor="rb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * fps
    path = OUT / "flex_mug.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(path, frames, fps=fps)
    print(f"Saved {path} (B left, E right, real time)")


def show_viewer(speed):
    import mujoco.viewer

    m = pair_model()
    d = mujoco.MjData(m)
    props = [(p, x0) for p, x0, *_ in PAIR]
    mugs = [m.body(f"{p}mug").id for p, *_ in PAIR]
    keys = viz.Keys()
    cols = [(0.3, 0.6, 0.95), (0.9, 0.55, 0.2)]
    fig = viz.make_figure("mug lift [mm]", [0, T_END], [0, 100],
                          [("B: CoACD", cols[0]), ("E: rigid flex", cols[1])],
                          grid=(4, 5), xformat="%.0f", yformat="%.0f")
    state = {}

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        state["com0"] = [d.subtree_com[b][2] for b in mugs]
        viz.clear(fig)

    def contacts(b):
        """Contacts that touch the mug body: geom contacts and flex contacts."""
        n = 0
        for c in d.contact[:d.ncon]:
            for g, f in ((c.geom[0], c.flex[0]), (c.geom[1], c.flex[1])):
                if (g >= 0 and m.geom_bodyid[g] == b) or \
                   (f >= 0 and m.flex_vertbodyid[m.flex_vertadr[f]] == b):
                    n += 1
                    break
        return n

    def tick():
        if d.time >= T_END:
            return
        demo.drive(m, d, props)
        mujoco.mj_step(m, d)
        if round(d.time / m.opt.timestep) % 10 == 0:
            for i, b in enumerate(mugs):
                viz.add_point(fig, i, d.time, (d.subtree_com[b][2] - state["com0"][i]) * 1e3)

    def panel():
        labels, values = [], []
        for (p, _, title, _), b, z0 in zip(PAIR, mugs, state["com0"]):
            ball = (d.body(f"{p}ball").xpos[2] - d.xpos[b][2]) * 1e3
            labels.append(title)
            values.append(f"ball {ball:5.1f} mm above the base   lift "
                          f"{(d.subtree_com[b][2] - z0) * 1e3:5.1f} mm   "
                          f"{contacts(b):3d} contacts")
        labels += ["", "flex"]
        values += ["", "preview only: taught in Lecture 8"]
        return "\n".join(labels), "\n".join(values)

    per_frame = 4
    frame_dt = per_frame * m.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.11]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.56, 100, -28
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = True
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="replay",
                                 extra=[("time", f"{d.time:.2f} s"),
                                        ("edges on E", "the flex triangles")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="table and video only, no viewer")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--no-video", action="store_true", help="skip the video")
    args = parser.parse_args()
    report()
    if not args.no_video:
        video()
    if not args.no_window:
        print("\nOpening the viewer: B on the left, E on the right.")
        show_viewer(args.speed)


if __name__ == "__main__":
    main()
