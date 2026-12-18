"""Lecture 2, slides 31-33, 35: convex decomposition with CoACD, mesh to MJCF.

  1. Slide 35, option 1: the CoACD code on the mug (threshold 0.05)
  2. Slide 32: vary the threshold. Fewer pieces = faster but less faithful.
     For each result: does the cavity stay open (a ball falls in)? Does the
     handle stay open (is the middle of the handle hole outside all pieces)?
     Candidate collision pairs grow as k1 x k2.
  3. Slide 35: write the MJCF. Each piece is one mesh asset and one
     collision geom on the same body; the original mesh is the visual geom.
  4. Slide 33: V-HACD and obj2mjcf, if they are installed.

CoACD takes 1-3 minutes per threshold on this mug (depending on load), so
the pieces are cached in outputs/mug_coacd_<threshold>/. The first run
decomposes the missing thresholds in parallel; later runs take seconds.
Delete those folders to decompose again.

After the terminal output a MuJoCo viewer shows the threshold sweep side
by side: the single hull and the four CoACD results, each with its convex
pieces in colour and a ball dropped into it. A marker in each handle hole
is green when the hole stays open, red when the pieces close it. A panel
repeats the table, a plot shows the ball heights. Keys 2 and 3 toggle the
visual mesh and the pieces. Space pauses, Right arrow steps once while
paused, Backspace drops the balls again.

Run:   python 11_coacd_decompose.py
       python 11_coacd_decompose.py --no-window   (terminal and files only)
Then:  python -m mujoco.viewer --mjcf=outputs/mug_coacd.xml
       (press 3 for the collision pieces, 2 to hide the visual mesh)
macOS: mjpython 11_coacd_decompose.py
"""

import argparse
import importlib.util
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import Delaunay

import mug
import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
THRESHOLDS = [0.05, 0.1, 0.2, 0.4]
HOLE = np.array([0.049, 0.0, 0.045])    # middle of the handle opening


def handle_open(parts) -> bool:
    """True if the middle of the handle hole lies outside every piece."""
    return all(Delaunay(v).find_simplex(HOLE) < 0 for v, _ in parts)


def ball_rest_height(threshold) -> float:
    spec = mug.mug_spec(threshold)
    ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.2])
    ball.add_freejoint()
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0])
    m = spec.compile()
    d = mujoco.MjData(m)
    while d.time < 1.5:
        mujoco.mj_step(m, d)
    return d.body("ball").xpos[2]


def _decompose(threshold):
    return mug.decompose(threshold, verbose=False)[1]


def main():
    mesh_path = mug.write_mug()

    # ----------------------------------------------------------------------
    # 1. The slide 35 code. mug.decompose() runs exactly these lines:
    #      import coacd, trimesh
    #      mesh  = trimesh.load("mug.obj", force="mesh")
    #      parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces),
    #                              threshold=0.05)
    #    and caches the result.
    # ----------------------------------------------------------------------
    missing = [t for t in THRESHOLDS
               if not (OUT / f"mug_coacd_{t:g}" / "info.json").exists()]
    if missing:
        print(f"Running CoACD for thresholds {missing} in parallel "
              f"(1-3 min) ...")
        with ProcessPoolExecutor(len(missing)) as pool:
            list(pool.map(_decompose, missing))

    print("=== 1. CoACD on the mug, threshold 0.05 (the default) ===")
    parts, seconds = mug.decompose(0.05, verbose=False)
    print(f"parts is a list of (vertices, faces): {len(parts)} convex pieces")
    print(f"first piece: {parts[0][0].shape[0]} vertices, "
          f"{parts[0][1].shape[0]} faces")
    print(f"CoACD time: {seconds:.0f} s (machine shared with other jobs: noisy)")

    # ----------------------------------------------------------------------
    # 2. Threshold sweep
    # ----------------------------------------------------------------------
    print("\n=== 2. Lower threshold, more pieces (slide 32) ===")
    cup_volume = mug.cup_mesh().volume
    single_hull = trimesh.load(mesh_path, force="mesh").convex_hull.volume
    print(f"{'threshold':>9s} {'k':>3s} {'CoACD s':>7s} {'volume/cup':>10s} "
          f"{'ball rests':>11s} {'handle':>7s} {'pairs mug-mug':>13s}")
    table = []                                     # kept for the viewer
    z_hull = ball_rest_height(None)
    table.append((None, 1, single_hull / cup_volume, z_hull, False))
    print(f"{'1 hull':>9s} {1:3d} {'-':>7s} {single_hull / cup_volume:10.2f} "
          f"{z_hull * 1e3:8.1f} mm {'closed':>7s} {1:13d}")
    for t in THRESHOLDS:
        p, s = mug.decompose(t, verbose=False)
        vol = sum(trimesh.Trimesh(v, f).volume for v, f in p)
        k = len(p)
        z = ball_rest_height(t)
        table.append((t, k, vol / cup_volume, z, handle_open(p)))
        print(f"{t:9.2f} {k:3d} {s:7.0f} {vol / cup_volume:10.2f} "
              f"{z * 1e3:8.1f} mm "
              f"{'open' if handle_open(p) else 'closed':>7s} {k * k:13d}")
    print("volume/cup: total piece volume over the true material volume "
          "(1.00 = exact).")
    print("ball rests: 104.6 mm = on top of the rim; about 23 mm = on the "
          "bottom inside.")
    print("pairs mug-mug: candidate geom pairs when two such mugs touch, "
          "k1 x k2.")

    # ----------------------------------------------------------------------
    # 3. Write the MJCF (slide 35)
    # ----------------------------------------------------------------------
    print("\n=== 3. MJCF: one mesh asset and one collision geom per piece ===")
    spec = mug.mug_spec(0.05)
    m = spec.compile()
    print(f"ngeom = {m.ngeom} (floor + 1 visual mesh + {m.ngeom - 2} "
          f"collision pieces), nmesh = {m.nmesh}")
    xml = spec.to_xml().replace(f'meshdir="{OUT}"', 'meshdir="."')
    out = OUT / "mug_coacd.xml"
    out.write_text(xml)
    mujoco.MjModel.from_xml_path(str(out))          # check that it loads
    print(f"Saved {out}")
    for line in xml.splitlines():
        if "mug_col0" in line or "mug_visual" in line or 'name="mug_piece0"' in line:
            print("   " + line.strip())

    # ----------------------------------------------------------------------
    # 4. The other tools on slides 33, 35
    # ----------------------------------------------------------------------
    print("\n=== 4. V-HACD and obj2mjcf ===")
    if importlib.util.find_spec("vhacdx"):
        pieces = trimesh.load(mesh_path).convex_decomposition()
        print(f"V-HACD (trimesh + vhacdx): {len(pieces)} pieces")
    else:
        print("V-HACD: not installed here. With `pip install vhacdx`, "
              "trimesh.Trimesh.convex_decomposition() runs it.")
    if shutil.which("obj2mjcf"):
        print("obj2mjcf found: obj2mjcf --obj-dir outputs --save-mjcf --decompose")
    else:
        print("obj2mjcf: not installed here (`pip install obj2mjcf`). Then: "
              "obj2mjcf --obj-dir . --save-mjcf --decompose")
    return table


# ==========================================================================
# Viewer: the threshold sweep side by side
# ==========================================================================
SPACING = 0.13
T_DROP = 1.5
BALL_RGB = [(0.9, 0.9, 0.9), (0.85, 0.25, 0.2), (0.95, 0.6, 0.1),
            (0.25, 0.7, 0.3), (0.3, 0.5, 0.95)]


def sweep_model(table, sky=False):
    """All five mugs in one model (so the viewer has every piece's mesh),
    each with a ball above it. sky=True: light background for pictures."""
    spec = None
    xs = [SPACING * (i - 2) for i in range(len(table))]
    for i, ((t, *_), x) in enumerate(zip(table, xs)):
        spec = mug.mug_spec(t, pos=(x, 0, 0), name=f"m{i}", spec=spec)
        ball = spec.worldbody.add_body(name=f"ball{i}", pos=[x, 0, 0.2])
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                      rgba=list(BALL_RGB[i]) + [1])
    if sky:
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    m = spec.compile()
    # see-through pieces and hull, so a marker inside a closed handle shows
    m.geom_rgba[m.geom_group == 3, 3] = 0.6
    m.geom_rgba[m.geom("m0_hull").id, 3] = 0.6
    return m, xs


def pieces_picture(table):
    """The picture on the slide: the single hull and the four thresholds side
    by side, collision geometry only (visual meshes hidden), pieces coloured."""
    import matplotlib
    import mediapy
    from PIL import Image, ImageDraw, ImageFont

    m, xs = sweep_model(table, sky=True)
    m.geom_rgba[m.geom_group == 3, 3] = 1.0
    m.geom_rgba[m.geom("m0_hull").id, 3] = 1.0
    m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 520
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.42, 90, -28
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True   # model A drawn as its hull
    opt.geomgroup[2] = 0                     # hide the visual meshes
    opt.geomgroup[3] = 1                     # show the collision pieces
    for i in range(len(table)):              # and the balls, not needed here
        m.geom_rgba[m.body_geomadr[m.body(f"ball{i}").id], 3] = 0
    with mujoco.Renderer(m, 520, 1600) as r:
        r.update_scene(d, cam, scene_option=opt)
        img = Image.fromarray(r.render())
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    draw = ImageDraw.Draw(img)
    half_w = cam.distance * np.tan(np.radians(m.vis.global_.fovy / 2)) * 1600 / 520
    for (t, k, _, _, is_open), x in zip(table, xs):
        xc = 800 + x / half_w * 800
        draw.text((xc, 400), "1 hull" if t is None else f"k = {k}", font=font, fill=(40, 40, 40), anchor="mt")
        draw.text((xc, 438), "single hull" if t is None else f"t = {t:g}", font=small, fill=(90, 90, 90), anchor="mt")
        draw.text((xc, 466), "handle open" if is_open else "handle closed", font=small,
                  fill=(40, 130, 60) if is_open else (190, 60, 40), anchor="mt")
    png = OUT / "coacd_pieces.png"
    mediapy.write_image(png, np.asarray(img))
    print(f"Saved {png} (collision geometry only: 1 hull, then thresholds {', '.join(f'{t:g}' for t in THRESHOLDS)})")


def show_viewer(table):
    import mujoco.viewer

    m, xs = sweep_model(table)
    d = mujoco.MjData(m)
    names = ["1 hull"] + [f"CoACD {t:g}" for t in THRESHOLDS]
    keys = viz.Keys()
    fig = viz.make_figure("ball height z [mm]", [0, T_DROP], [0, 200],
                          list(zip(names, BALL_RGB)), grid=(4, 5),
                          yformat="%.0f")

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        viz.clear(fig)

    def tick():
        if d.time >= T_DROP:
            return
        mujoco.mj_step(m, d)
        if round(d.time / m.opt.timestep) % 5 == 0:
            for i in range(len(table)):
                viz.add_point(fig, i, d.time, d.body(f"ball{i}").xpos[2] * 1e3)

    def panel():
        labels = ["", ""]
        values = ["pieces k   volume/cup   ball now   handle   pairs k x k", ""]
        for i, (name, (t, k, vol, z, open_)) in enumerate(zip(names, table)):
            labels.append(name)
            values.append(f"{k:3d}          {vol:5.2f}          "
                          f"{d.body(f'ball{i}').xpos[2] * 1e3:5.1f} mm   "
                          f"{'open  ' if open_ else 'closed'}   {k * k:5d}")
        labels += ["", "ball colours"]
        values += ["", "white, red, orange, green, blue (left to right)"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for x, name, (*_, open_) in zip(xs, names, table):
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3,
                         HOLE + [x, 0, 0],
                         (0.1, 0.9, 0.1, 1) if open_ else (0.95, 0.1, 0.1, 1))
            viz.add_label(scn, [x - 0.03, -0.07, 0.0], name)

    per_frame = 4
    frame_dt = per_frame * m.opt.timestep / 0.5          # half speed
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.75, -30, 90
        v.cam.lookat[:] = [0, 0, 0.04]
        with v.lock():
            v.opt.geomgroup[2] = 0                # hide the visual meshes
            v.opt.geomgroup[3] = 1                # show the CoACD pieces
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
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
                 *viz.help_panel(keys, 0.5, reset_text="drop again",
                                 extra=[("time", f"{d.time:.3f} s"),
                                        ("handle marker", "green open, "
                                         "red closed (pieces see-through)"),
                                        ("keys 2 / 3", "visual mesh / pieces "
                                         "on or off")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and files only, no window")
    args = parser.parse_args()
    table = main()
    pieces_picture(table)
    if not args.no_window:
        print("\nOpening the viewer: the threshold sweep side by side.")
        show_viewer(table)
