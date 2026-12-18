"""Lecture 2, slides 37-38: a signed distance field instead of convex pieces.

An SDF stores, for every point, the distance to the surface (negative inside).
Since version 3.3.6 MuJoCo builds one from a mesh by itself: give the geom
type="sdf" and a mesh. At compile time it fits the distance into an octree
(a grid that is finer near the surface); during the simulation it finds
contact points by gradient descent on the distance (sdf_initpoints starting
points, sdf_iterations steps). No convex pieces are needed.

The mug and the slide 36 demo once more (ball dropped at 0 s, rod through the
handle at 0.5 s, rod lifted 12 cm from 1.5 s), now with four collision models:

  A  single convex hull          (slide 36)
  B  CoACD, 35 convex pieces     (slide 36)
  C  SDF from mug.obj            cup and handle as two overlapping shells
  D  SDF from mug_solid.obj      the same mug merged into one solid (slide 34)

What to watch: where the ball ends up, whether the rod lifts the mug, the
contacts per step and the time per step. With the two-shell file the rod
slips out of the handle; with one solid it lifts the mug. Both SDF models cost
about 40-50 times more per step than CoACD here (timings are noisy).

Also draws the cup cross-section stored four ways for slide 37 (SDF, voxel
grid, primitive set, point cloud: outputs/alt_*.png) and writes
outputs/sdf_mug.mp4 (C on the left, D on the right; the slide 38 video). After the terminal output, a viewer shows C and D side by side with
live numbers and a lift plot.
Needs manifold3d to merge the mug (pip install manifold3d).

Run:   python 15_sdf_mug.py
       python 15_sdf_mug.py --no-window   (table and video, no window)
       python 15_sdf_mug.py --speed 0.5   (slow motion in the viewer)
macOS: mjpython 15_sdf_mug.py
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


def build_sdf(mesh_file: str, x0=0.0, prefix="", spec=None) -> mujoco.MjSpec:
    """The slide 36 mug, but its one mesh geom becomes an SDF geom."""
    spec = mug.mug_spec(None, free=True, pos=(x0, 0, 0), name=f"{prefix}mug", spec=spec)
    spec.mesh(f"{prefix}mug_mesh").file = mesh_file
    spec.geom(f"{prefix}mug_hull").type = mujoco.mjtGeom.mjGEOM_SDF
    demo.add_props(spec, prefix, x0)
    return spec


MODELS = [
    ("A: single hull", lambda **kw: demo.build(None, **kw)),
    ("B: CoACD 0.05", lambda **kw: demo.build(0.05, **kw)),
    ("C: SDF, mug.obj", lambda **kw: build_sdf("mug.obj", **kw)),
    ("D: SDF, mug_solid.obj", lambda **kw: build_sdf("mug_solid.obj", **kw)),
]


def report():
    mug.write_mug()
    mug.write_solid()
    print("=== Slides 37-38: four collision models of the same mug, same demo ===")
    print("ball: height above the mug base at t = 0.5 s; lift: rise of the mug's centre of "
          "mass at the end;\ncontacts: mean and max per step; us/step: wall time in mj_step "
          "(best of 2)")
    print(f"{'model':24s} {'geoms':>5s} {'ball [mm]':>9s} {'lift [mm]':>9s} "
          f"{'contacts':>8s} {'max':>4s} {'us/step':>8s}")
    rows = {}
    for name, make in MODELS:
        m = make().compile()
        r = min((demo.simulate(m) for _ in range(2)), key=lambda r: r["us_step"])
        rows[name] = r
        print(f"{name:24s} {r['ngeom_mug']:5d} {r['ball_z'] * 1e3:9.1f} {r['lift'] * 1e3:9.1f} "
              f"{r['ncon_mean']:8.1f} {r['ncon_max']:4d} {r['us_step']:8.1f}")
    m = MODELS[3][1]().compile()
    mesh = m.mesh("mug_mesh").id
    print(f"\nSDF settings (defaults): octree_maxdepth {mujoco.MjSpec().add_mesh().octree_maxdepth}, "
          f"{m.mesh_octnum[mesh]} octree nodes for the mug; sdf_initpoints "
          f"{m.opt.sdf_initpoints}, sdf_iterations {m.opt.sdf_iterations}")
    b, c, d = (rows[n] for n, _ in MODELS[1:])
    print(f"C: the rod slips out through the top of the handle, next to the wall where the two "
          f"shells overlap\n   (lift {max(c['lift'], 0) * 1e3:.0f} mm): inside and outside are "
          "ambiguous there, so the distance is wrong.")
    print(f"D: one solid, the rod lifts the mug {d['lift'] * 1e3:.0f} mm; "
          f"{d['us_step'] / b['us_step']:.0f}x the time per step of B "
          f"({d['us_step']:.0f} vs {b['us_step']:.1f} us).")
    return rows


# --------------------------------------------------------------------------
# Slide 37: four ways to store the same concave shape (2-D cup cross-section)
# --------------------------------------------------------------------------
def cup_section(n=400):
    """The cup cross-section of slide 27 in mm: a U, 80 wide, 90 high."""
    R, W, H, B = mug.R_OUT * 1e3, mug.WALL * 1e3, mug.HEIGHT * 1e3, mug.BOTTOM * 1e3
    return np.array([[-R, 0], [R, 0], [R, H], [R - W, H], [R - W, B], [-R + W, B],
                     [-R + W, H], [-R, H]])


def signed_distance(poly, pts):
    """Distance to the polygon edges, negative inside (even-odd rule)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    d = np.full(len(pts), np.inf)
    inside = np.zeros(len(pts), bool)
    for p0, p1 in zip(a, b):
        e = p1 - p0
        t = np.clip(((pts - p0) @ e) / (e @ e), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (p0 + t[:, None] * e), axis=1))
        cross = ((p0[1] > pts[:, 1]) != (p1[1] > pts[:, 1])) & (
            pts[:, 0] < p0[0] + (pts[:, 1] - p0[1]) * e[0] / (e[1] + 1e-12))
        inside ^= cross
    return np.where(inside, -d, d)


def alternatives_pictures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    poly = cup_section()
    print("\n=== Slide 37: the cup cross-section (80 x 90 mm) stored four ways ===")

    def axes():
        fig, ax = plt.subplots(figsize=(2.6, 2.2), dpi=200)
        ax.set_xlim(-60, 60)
        ax.set_ylim(-12, 102)
        ax.set_aspect("equal")
        ax.axis("off")
        return fig, ax

    def outline(ax, **kw):
        ax.add_patch(Polygon(poly, closed=True, fill=False, lw=1.0, ec="#2E4E3F", **kw))

    def save(fig, name):
        fig.savefig(OUT / name, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    # SDF: distance on a 2 mm grid; the solid red, lines every 5 mm outside
    xs, ys = np.arange(-60, 60.1, 1.0), np.arange(-12, 102.1, 1.0)
    X, Y = np.meshgrid(xs, ys)
    D = signed_distance(poly, np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    fig, ax = axes()
    ax.contourf(X, Y, np.clip(D, 0, 25), levels=np.linspace(0, 25, 11), cmap="Blues_r",
                alpha=0.45)
    ax.contour(X, Y, D, levels=[5, 10, 15, 20], colors="#5B8BD0", linewidths=0.6)
    ax.contourf(X, Y, D, levels=[-10, 0], colors=["#C0392B"], alpha=0.9)
    ax.text(0, 46, "d > 0\noutside", ha="center", va="center", fontsize=8, color="#2E4E3F")
    ax.text(0, -7, "red: d < 0 (inside)", ha="center", va="center", fontsize=7,
            color="#C0392B")
    save(fig, "alt_sdf.png")
    n_sdf = len(np.arange(-60, 60.1, 2.0)) * len(np.arange(-12, 102.1, 2.0))
    print(f"SDF:        a distance at every grid point, {n_sdf} values on a 2 mm grid; "
          f"surface where d = 0, normal = gradient of d")

    # Voxel grid: a cell is occupied if its centre is inside
    def voxels(size):
        cells = [(x, y) for x in np.arange(-60, 60, size) for y in np.arange(-10, 100, size)
                 if signed_distance(poly, np.array([[x + size / 2, y + size / 2]]))[0] < 0]
        return cells

    fig, ax = axes()
    for x, y in voxels(5.0):
        ax.add_patch(Rectangle((x, y), 5, 5, fc="#5B8BD0", ec="white", lw=0.4, alpha=0.85))
    outline(ax, ls="--")
    save(fig, "alt_voxel.png")
    print(f"Voxel grid: 5 mm cells: {len(voxels(5.0))} occupied, each wall one cell thick; "
          f"10 mm cells: {len(voxels(10.0))} occupied, the walls vanish")

    # Primitive set: three boxes (bottom and two walls)
    fig, ax = axes()
    R, W, H, B = mug.R_OUT * 1e3, mug.WALL * 1e3, mug.HEIGHT * 1e3, mug.BOTTOM * 1e3
    for x0, y0, w, h in [(-R, 0, 2 * R, B), (-R, 0, W, H), (R - W, 0, W, H)]:
        ax.add_patch(Rectangle((x0, y0), w, h, fc="#C08A10", ec="#2E4E3F", lw=0.8, alpha=0.85))
    outline(ax, ls="--")
    save(fig, "alt_primitives.png")
    print("Primitive set: 3 boxes for this section (the 3-D mug of slide 29: 20 boxes and "
          "1 cylinder)")

    # Point cloud: what one depth camera, up and to the right, sees of the surface
    rng = np.random.default_rng(0)
    edges = np.c_[poly, np.roll(poly, -1, axis=0)]
    pts = []
    for x0, y0, x1, y1 in edges:
        n = int(np.hypot(x1 - x0, y1 - y0) / 3)
        for t in np.linspace(0, 1, max(n, 2)):
            pts.append([x0 + t * (x1 - x0), y0 + t * (y1 - y0)])
    pts = np.array(pts)
    cam = np.array([150.0, 200.0])
    seen = []
    for q in pts:                       # visible if the ray from the camera hits q first
        ray = np.linspace(cam, q, 300)[:-6]
        if np.all(signed_distance(poly, ray) > 0.3):
            seen.append(q)
    seen = np.array(seen) + rng.normal(0, 0.6, (len(seen), 2))
    fig, ax = axes()
    outline(ax, ls="--", alpha=0.5)
    ax.scatter(seen[:, 0], seen[:, 1], s=3, color="#C0392B")
    ax.annotate("camera", xy=(46, 92), xytext=(58, 102), fontsize=7, color="#6B7177",
                ha="right", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#6B7177", lw=0.8))
    save(fig, "alt_points.png")
    print(f"Point cloud: {len(seen)} of {len(pts)} surface samples seen by one camera "
          "(up, right); no inside or outside, hidden sides missing")


# --------------------------------------------------------------------------
# The slide 38 video: C left, D right
# --------------------------------------------------------------------------
PAIR = [("C_", -0.15, "mug.obj", "C  SDF from mug.obj (2 shells)", (150, 60, 40)),
        ("D_", 0.15, "mug_solid.obj", "D  SDF from one merged solid", (40, 80, 60))]


def pair_model():
    spec = None
    for prefix, x0, mesh_file, _, _ in PAIR:
        spec = build_sdf(mesh_file, x0=x0, prefix=prefix, spec=spec)
    viz.studio(spec)
    spec.visual.scale.contactwidth = 0.1     # smaller dots: an SDF makes many contacts
    return spec.compile()


def video(fps=30):
    from PIL import Image, ImageDraw

    m = pair_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    props = [(p, x0) for p, x0, *_ in PAIR]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.11]
    cam.distance, cam.azimuth, cam.elevation = 0.56, 100, -28
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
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
            for (_, _, _, title, colour), x in zip(PAIR, [330, 950]):
                draw.text((x, 36), title, font=big, fill=colour, anchor="mt")
            now = ("ball dropped" if d.time < 0.5 else "rod moves through the handle"
                   if d.time < 1.5 else "rod lifts 12 cm")
            draw.text((24, 700), f"t = {d.time:.2f} s   {now}", font=small,
                      fill=(60, 60, 60), anchor="lb")
            draw.text((1256, 700), "dots: contact points", font=small, fill=(60, 60, 60),
                      anchor="rb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * fps
    path = OUT / "sdf_mug.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(path, frames, fps=fps)
    print(f"Saved {path} (C left, D right, real time)")


# --------------------------------------------------------------------------
# Viewer: C and D side by side, live numbers and a lift plot
# --------------------------------------------------------------------------
def show_viewer(speed):
    import mujoco.viewer

    m = pair_model()
    d = mujoco.MjData(m)
    props = [(p, x0) for p, x0, *_ in PAIR]
    mugs = [m.body(f"{p}mug").id for p, *_ in PAIR]
    keys = viz.Keys()
    cols = [(0.9, 0.55, 0.2), (0.3, 0.6, 0.95)]
    fig = viz.make_figure("mug lift [mm]", [0, T_END], [0, 100],
                          [("C: SDF, 2 shells", cols[0]), ("D: SDF, one solid", cols[1])],
                          grid=(4, 5), xformat="%.0f", yformat="%.0f")
    state = {}

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        state["com0"] = [d.subtree_com[b][2] for b in mugs]
        viz.clear(fig)

    def contacts(b):
        return sum(b in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
                   for c in d.contact[:d.ncon])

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
        for (p, _, mesh_file, _, _), b, z0 in zip(PAIR, mugs, state["com0"]):
            ball = (d.body(f"{p}ball").xpos[2] - d.xpos[b][2]) * 1e3
            labels.append(f"{p[0]}: SDF from {mesh_file}")
            values.append(f"ball {ball:5.1f} mm above the base   lift "
                          f"{(d.subtree_com[b][2] - z0) * 1e3:5.1f} mm   "
                          f"{contacts(b):2d} contacts")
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
                                 extra=[("time", f"{d.time:.2f} s")])),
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
    alternatives_pictures()
    if not args.no_video:
        video()
    if not args.no_window:
        print("\nOpening the viewer: C on the left, D on the right.")
        show_viewer(args.speed)


if __name__ == "__main__":
    main()
