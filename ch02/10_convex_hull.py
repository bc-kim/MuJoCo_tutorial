"""Lecture 2, slides 27-29: the convex hull, and where a single hull fails.

  1. Slide 27: the cup cross-section S and conv(S) in 2D. Every convex
     combination sum(l_i x_i) of points of S lies in the hull.
  2. Slide 28: MuJoCo replaces a mesh by its convex hull for collision.
     Hull size of the mug mesh, and what maxhullvert does to it.
  3. Slide 29: drop a ball into the mug.
       single hull            the ball rests on top of the opening
       hand-placed primitives the ball falls inside (the first fix)

After the terminal output, two windows open:
  1. MuJoCo viewer: three mugs side by side, a ball dropped into each,
     with the convex hulls drawn (Rendering > Convex Hull):
       left   single convex hull          the ball stops on the opening
       middle 21 hand-placed primitives   the ball falls inside
       right  single hull, maxhullvert=8  coarser hull, still closed
     A panel shows ball heights and hull sizes, a plot the ball heights.
     Space pauses, Right arrow steps once while paused, Backspace drops
     the balls again.
  2. Matplotlib: conv(S) of the cup cross-section (slide 27).

Run:   python 10_convex_hull.py              (saves plots/images to outputs/)
       python 10_convex_hull.py --speed 1    (real time; default 0.5x)
       python 10_convex_hull.py --no-window  (files and terminal only)
Also:  python -m mujoco.viewer --mjcf=mug_single_hull.xml
macOS: mjpython 10_convex_hull.py
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mediapy
import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, Delaunay

import mug
import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def section_1_2d(plt):
    print("=== 1. Slide 27: conv(S) of the cup cross-section ===")
    R, W, H, B = mug.R_OUT, mug.WALL, mug.HEIGHT, mug.BOTTOM
    # U-shaped cross-section (outline, counter-clockwise)
    S = np.array([[-R, 0], [R, 0], [R, H], [R - W, H], [R - W, B],
                  [-R + W, B], [-R + W, H], [-R, H]])
    hull = ConvexHull(S)
    print(f"area of S = {polygon_area(S) * 1e4:.1f} cm^2, area of conv(S) = "
          f"{hull.volume * 1e4:.1f} cm^2  (2D 'volume' is area)")
    print(f"hull vertices: {len(hull.vertices)} of the {len(S)} corners "
          f"(the inner corners are not on the hull)")

    # The definition: random convex combinations of points of S
    rng = np.random.default_rng(0)
    pts_in_S = S[rng.integers(len(S), size=(2000, 3))]      # 3 points each
    lam = rng.dirichlet(np.ones(3), size=2000)             # l >= 0, sum = 1
    combos = np.einsum("nk,nkd->nd", lam, pts_in_S)
    inside = Delaunay(S[hull.vertices]).find_simplex(combos) >= 0
    in_opening = np.sum((np.abs(combos[:, 0]) < R - W) & (combos[:, 1] > B))
    print(f"2000 random convex combinations: {inside.sum()} inside conv(S); "
          f"{in_opening} of them in the cup's opening, which is not in S")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.fill(S[:, 0] * 100, S[:, 1] * 100, color="tab:blue", alpha=0.8,
            label="S (cup cross-section)")
    hv = np.append(hull.vertices, hull.vertices[0])
    ax.plot(S[hv, 0] * 100, S[hv, 1] * 100, "--", color="tab:orange", lw=2,
            label="conv(S)")
    ax.plot(combos[::10, 0] * 100, combos[::10, 1] * 100, ".", ms=2,
            color="gray", label=r"$\sum_i \lambda_i x_i$ samples")
    ax.set_aspect("equal")
    ax.set(xlabel="x [cm]", ylabel="z [cm]",
           title="The convex hull fills the cavity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    png = OUT / "convex_hull_2d.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")


def hull_counts(model, mesh_id=0):
    """Number of vertices and faces of a mesh's convex hull in mjModel.
    mesh_graph stores, per mesh: [numvert, numface, ...]."""
    adr = model.mesh_graphadr[mesh_id]
    return model.mesh_graph[adr], model.mesh_graph[adr + 1]


def section_2_hull():
    print("\n=== 2. Slide 28: a mesh geom collides as its convex hull ===")
    mesh = trimesh.load(mug.write_mug(), force="mesh")
    print(f"mug mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"cup volume {mug.cup_mesh().volume * 1e6:.0f} cm^3, hull volume "
          f"{mesh.convex_hull.volume * 1e6:.0f} cm^3 "
          f"(the hull is {mesh.convex_hull.volume / mug.cup_mesh().volume:.1f}x"
          f" the material)")
    print("maxhullvert   hull vertices   hull faces")
    for mhv in [-1, 64, 32, 16, 8]:
        spec = mujoco.MjSpec.from_file(str(HERE / "mug_single_hull.xml"))
        spec.mesh("mug").maxhullvert = mhv
        nv, nf = hull_counts(spec.compile())
        print(f"{mhv:11d}   {nv:13d}   {nf:10d}")
    print("Rendering keeps the full mesh; only the collision shape changes.")


def primitive_cup() -> mujoco.MjSpec:
    """The mug cavity approximated by hand-placed boxes (slide 29, fix 1)."""
    spec = mujoco.MjSpec.from_file(str(HERE / "mug_single_hull.xml"))
    spec.compiler.degree = False
    body = spec.body("mug")
    spec.delete(spec.geom("mug"))
    n = 20                                       # boxes around the wall
    r_mid = mug.R_OUT - mug.WALL / 2
    half_w = np.pi * r_mid / n * 1.05            # slight overlap
    for k in range(n):
        a = 2 * np.pi * k / n
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[mug.WALL / 2, half_w, mug.HEIGHT / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), mug.HEIGHT / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                      rgba=[0.95, 0.85, 0.6, 1])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[mug.R_OUT, mug.BOTTOM / 2, 0],
                  pos=[0, 0, mug.BOTTOM / 2], rgba=[0.95, 0.85, 0.6, 1])
    return spec


def drop_ball(model, t_end=1.5):
    d = mujoco.MjData(model)
    while d.time < t_end:
        mujoco.mj_step(model, d)
    return d


def section_3_ball():
    print("\n=== 3. Slide 29: drop a ball (r = 15 mm) into the mug ===")
    hull_model = mujoco.MjModel.from_xml_path(str(HERE / "mug_single_hull.xml"))
    prim_model = primitive_cup().compile()
    results = {}
    for name, model in [("single convex hull", hull_model),
                        ("primitives (21 geoms)", prim_model)]:
        d = drop_ball(model)
        z = d.body("ball").xpos[2]
        results[name] = (model, d)
        where = ("on top of the opening" if z > mug.HEIGHT
                 else "inside, on the bottom")
        print(f"{name:22s}: ball rests at z = {z * 1000:5.1f} mm, {where}")
    print(f"(rim at {mug.HEIGHT * 1000:.0f} mm, inner bottom at "
          f"{mug.BOTTOM * 1000:.0f} mm, ball radius 15 mm)")

    # Pictures: the hull is drawn with the convex-hull flag
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.01, 0, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.32, 60, -55
    images = []
    for name, (model, d) in results.items():
        opt = mujoco.MjvOption()
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
        with mujoco.Renderer(model, 400, 400) as r:
            r.update_scene(d, cam, scene_option=opt)
            images.append(r.render())
    png = OUT / "single_hull_vs_primitives.png"
    mediapy.write_image(png, np.concatenate(images, axis=1))
    print(f"Saved {png} (left: single hull, right: primitives)")


# ==========================================================================
# Viewer: the three collision models side by side
# ==========================================================================
MUGS = [  # label, x, ball colour
    ("single hull", -0.13, (0.85, 0.25, 0.2)),
    ("21 primitives", 0.0, (0.2, 0.5, 0.95)),
    ("hull, maxhullvert 8", 0.13, (0.25, 0.7, 0.3)),
]
T_DROP = 1.5


def side_by_side(spec_only: bool = False):
    """One model with all three mugs (one model, so the viewer has every
    mesh and hull) and a ball above each."""
    spec = primitive_cup()                   # primitives mug "mug" at x = 0
    spec.body("mug").pos = [MUGS[1][1], 0, 0]
    spec.body("ball").pos = [MUGS[1][1], 0, 0.2]
    spec.geom("ball").rgba = list(MUGS[1][2]) + [1]
    for (label, x, rgb), mhv, name in [(MUGS[0], -1, "hull"),
                                       (MUGS[2], 8, "hull8")]:
        mesh = spec.add_mesh(name=f"{name}_mesh", file="mug.obj")
        mesh.maxhullvert = mhv
        body = spec.worldbody.add_body(name=name, pos=[x, 0, 0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_mesh",
                      rgba=[0.95, 0.85, 0.6, 1])
        ball = spec.worldbody.add_body(name=f"{name}_ball", pos=[x, 0, 0.2])
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                      rgba=list(rgb) + [1])
    return spec if spec_only else spec.compile()


def studio(spec: mujoco.MjSpec):
    """A light gradient sky for the videos (the default background is black)."""
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720


def ball_drop_video(fps: int = 30, slow: float = 0.5):
    """The video on the slide: the three mugs of the viewer, a ball dropped
    into each, at half speed, with the hulls drawn."""
    from PIL import Image, ImageDraw, ImageFont

    spec = side_by_side(spec_only=True)
    studio(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.07]
    cam.distance, cam.azimuth, cam.elevation = 0.40, 90, -38
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 28)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    short = {"hull, maxhullvert 8": "maxhullvert 8"}
    half_w = cam.distance * np.tan(np.radians(m.vis.global_.fovy / 2)) * 1280 / 720
    frames = []
    with mujoco.Renderer(m, 720, 1280) as r:
        for k in range(int(round(T_DROP * fps / slow)) + 1):
            while d.time < k * slow / fps - 1e-9:
                mujoco.mj_step(m, d)
            r.update_scene(d, cam, scene_option=opt)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            for (label, x, rgb), z in zip(MUGS, ball_heights(m, d)):
                xc = 640 + x / half_w * 640
                col = tuple(int(255 * c * 0.8) for c in rgb)
                draw.text((xc, 585), short.get(label, label), font=font, fill=col, anchor="mt")
                draw.text((xc, 625), f"ball z = {z * 1000:5.1f} mm", font=small, fill=(60, 60, 60), anchor="mt")
            draw.text((24, 700), f"t = {d.time:.2f} s    {slow:g}x speed", font=small, fill=(60, 60, 60), anchor="lb")
            draw.text((1256, 700), f"rim at {mug.HEIGHT * 1000:.0f} mm", font=small, fill=(60, 60, 60), anchor="rb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * fps                 # one second on the result
    mp4 = OUT / "ball_drop.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} (left to right: " + ", ".join(lbl for lbl, _, _ in MUGS) + ")")


def ball_heights(m, d):
    return [d.body("ball").xpos[2] if name == "21 primitives" else d.body(f"{key}_ball").xpos[2]
            for (name, _, _), key in zip(MUGS, ["hull", None, "hull8"])]


def show_viewer(speed: float):
    import mujoco.viewer

    m = side_by_side()
    d = mujoco.MjData(m)
    balls = ["hull_ball", "ball", "hull8_ball"]
    hulls = {"single hull": hull_counts(m, m.mesh("hull_mesh").id),
             "hull, maxhullvert 8": hull_counts(m, m.mesh("hull8_mesh").id)}
    keys = viz.Keys()
    fig = viz.make_figure("ball height z [mm]", [0, T_DROP], [0, 200],
                          [(lbl, rgb) for lbl, _, rgb in MUGS],
                          grid=(4, 5), yformat="%.0f")

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        viz.clear(fig)

    def tick():
        if d.time >= T_DROP:
            return
        mujoco.mj_step(m, d)
        if round(d.time / m.opt.timestep) % 5 == 0:
            for i, b in enumerate(balls):
                viz.add_point(fig, i, d.time, d.body(b).xpos[2] * 1e3)

    def panel():
        labels, values = [], []
        for (label, _, _), b in zip(MUGS, balls):
            z = d.body(b).xpos[2] * 1e3
            where = "above the rim" if z > mug.HEIGHT * 1e3 else "inside"
            extra = (f"   hull: {hulls[label][0]} vertices, "
                     f"{hulls[label][1]} faces" if label in hulls else
                     "   20 boxes + 1 cylinder")
            labels.append(label)
            values.append(f"ball z = {z:5.1f} mm ({where}){extra}")
        labels += ["", "rim / inner bottom"]
        values += ["", f"{mug.HEIGHT * 1e3:.0f} mm / {mug.BOTTOM * 1e3:.0f} mm"
                   " (ball radius 15 mm)"]
        return "\n".join(labels), "\n".join(values)

    per_frame = 4
    frame_dt = per_frame * m.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.6, -35, 90
        v.cam.lookat[:] = [0, 0, 0.05]
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                for label, x, _ in MUGS:
                    viz.add_label(v.user_scn, [x - 0.04, -0.07, 0.0], label)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="drop again",
                                 extra=[("time", f"{d.time:.3f} s"),
                                        ("H key", "convex hulls on or off")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="files and terminal output only, no windows")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    show = not args.no_window
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    section_1_2d(plt)
    section_2_hull()
    section_3_ball()
    ball_drop_video()
    if show:
        print("\nOpening the viewer: close it to see the 2D plot.")
        show_viewer(args.speed)
        plt.show()


if __name__ == "__main__":
    main()
