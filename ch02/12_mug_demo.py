"""Lecture 2, slide 36: demo, one mug, two collision models.

  Model A  single convex hull      (mug_spec(None))
  Model B  CoACD decomposition     (mug_spec(0.05), 35 pieces)

The mug stands free on the floor and the same two things happen to both:
  0.0 s  a ball (r = 15 mm) is dropped above the opening
  0.5 s  a rod (a mocap "hook", r = 5 mm) moves sideways through the handle
  1.5 s  the rod lifts by 12 cm in 2 s, then holds
         (lifted in 1 s instead, the swinging mug slips off the rod)
What to watch (slide 36): where the ball ends up, whether the mug is lifted
by its handle, the number of contacts and collision geoms, and the
simulation time per step. Then the threshold is varied (speaker notes).

The script prints the comparison table and saves outputs/mug_demo.png,
then opens the viewer: A on the left, B on the right, in one scene. Panels
show, live for each mug, the ball height, the lift of the mug and the
contacts, next to the time per step measured without the viewer; plots
show the lift and the number of contacts. The run stops at the end.
Space pauses, Right arrow steps once while paused, Backspace replays.

Run:   python 12_mug_demo.py                 (viewer: A on the left, B right)
       python 12_mug_demo.py --speed 0.5     (slow motion)
       python 12_mug_demo.py --no-window     (same run, no window)
       python 12_mug_demo.py --threshold 0.1 (another cached CoACD result)
In the viewer: Rendering > Contact Point / Contact Force; press 3 to show
the collision pieces of Model B (group 3), 2 to hide the visual meshes.
macOS: mjpython 12_mug_demo.py
"""

import argparse
import time
from pathlib import Path

import mediapy
import mujoco
import numpy as np

import mug
import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
T_END = 4.5
HOLE_X = 0.049                       # x of the middle of the handle opening
HOLE_Z = 0.045


def add_props(spec: mujoco.MjSpec, prefix: str, x0: float):
    """A ball above the mug and a mocap rod beside the handle."""
    ball = spec.worldbody.add_body(name=f"{prefix}ball", pos=[x0, 0, 0.2])
    ball.add_freejoint()
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                  rgba=[0.8, 0.2, 0.2, 1])
    hook = spec.worldbody.add_body(name=f"{prefix}hook", mocap=True,
                                   pos=[x0 + HOLE_X, -0.15, HOLE_Z])
    hook.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.005, 0, 0],
                  fromto=[0, -0.06, 0, 0, 0.06, 0], rgba=[0.3, 0.3, 0.3, 1])


def hook_pos(t: float, x0: float) -> np.ndarray:
    """Scripted rod motion: approach along +y, then lift along +z."""
    y = -0.15 + 0.15 * np.clip((t - 0.5) / 1.0, 0, 1)
    z = HOLE_Z + 0.12 * np.clip((t - 1.5) / 2.0, 0, 1)
    return np.array([x0 + HOLE_X, y, z])


def build(threshold, x0=0.0, prefix="", spec=None) -> mujoco.MjSpec:
    spec = mug.mug_spec(threshold, free=True, pos=(x0, 0, 0),
                        name=f"{prefix}mug", spec=spec)
    add_props(spec, prefix, x0)
    return spec


def drive(m, d, prefixes_x0):
    for prefix, x0 in prefixes_x0:
        d.mocap_pos[m.body(f"{prefix}hook").mocapid[0]] = hook_pos(d.time, x0)


def run_one(threshold, repeats=3):
    """Simulate one model alone; return the numbers for the table.
    The run is repeated and the fastest time per step is kept, because
    other programs on the machine make single timings noisy."""
    m = build(threshold).compile()
    best = np.inf
    for _ in range(repeats):
        r = simulate(m)
        best = min(best, r["us_step"])
    r["us_step"] = best
    return r


def simulate(m):
    d = mujoco.MjData(m)
    ncon, ball_z = [], None
    mujoco.mj_forward(m, d)
    com0 = d.subtree_com[m.body("mug").id][2]
    wall = 0.0                        # time spent inside mj_step only
    while d.time < T_END:
        drive(m, d, [("", 0.0)])
        start = time.perf_counter()
        mujoco.mj_step(m, d)
        wall += time.perf_counter() - start
        ncon.append(d.ncon)
        if ball_z is None and d.time >= 0.5:
            ball_z = d.body("ball").xpos[2] - d.body("mug").xpos[2]
    # collision geoms of the mug (not the floor, ball and rod)
    n_col = int(np.sum(m.geom_contype[1:] != 0))
    lift = d.subtree_com[m.body("mug").id][2] - com0   # at the end
    return dict(ngeom_mug=n_col - 2, ball_z=ball_z, lift=lift,
                ncon_mean=np.mean(ncon), ncon_max=np.max(ncon),
                us_step=wall / len(ncon) * 1e6, nstep=len(ncon))


def print_row(name, r):
    print(f"{name:22s} {r['ngeom_mug']:5d} {r['ball_z'] * 1e3:9.1f} "
          f"{r['lift'] * 1e3:8.1f} {r['ncon_mean']:8.1f} {r['ncon_max']:5d} "
          f"{r['us_step']:8.1f}")


def headless_report(threshold):
    header = (f"{'model':22s} {'geoms':>5s} {'ball [mm]':>9s} {'lift [mm]':>8s}"
              f" {'contacts':>8s} {'max':>5s} {'us/step':>8s}")
    print("=== Slide 36: Model A vs Model B ===")
    print("geoms: collision geoms on the mug; ball: ball height above the mug "
          "base at t = 0.5 s;")
    print("lift: rise of the mug's centre of mass at the end; contacts: mean per step; "
          "us/step: wall time in mj_step")
    print(header)
    a = run_one(None)
    b = run_one(threshold)
    print_row("A: single hull", a)
    print_row(f"B: CoACD {threshold}", b)
    print(f"\nBall: A {'on top of the hull' if a['ball_z'] > 0.09 else 'inside'}"
          f", B {'on top of the hull' if b['ball_z'] > 0.09 else 'inside'}.")
    print(f"Handle: A lifted {max(a['lift'], 0) * 1e3:.0f} mm, B lifted "
          f"{b['lift'] * 1e3:.0f} mm (the rod rises 120 mm).")
    print(f"Cost: B takes {b['us_step'] / a['us_step']:.1f}x the time per step "
          f"of A (timings are noisy: other jobs share this machine).")
    table = (a, b)

    print("\n=== Vary the threshold (cached CoACD results) ===")
    print(header)
    for folder in sorted(OUT.glob("mug_coacd_*/info.json")):
        t = float(folder.parent.name.split("_")[-1])
        print_row(f"CoACD {t}", run_one(t))
    return table


def snapshots(threshold):
    """Both models side by side in one scene: A at x = -0.15, B at +0.15.
    Two pictures for the slides: the ball at 0.5 s, the lift at the end."""
    spec = build(None, x0=-0.15, prefix="A_")
    build(threshold, x0=0.15, prefix="B_", spec=spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    props = [("A_", -0.15), ("B_", 0.15)]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.07]
    cam.distance, cam.azimuth, cam.elevation = 0.75, 110, -30
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.geomgroup[3] = 1                     # show B's collision pieces
    frames = []
    with mujoco.Renderer(m, 480, 640) as r:
        for t_snap in [0.5, T_END]:
            while d.time < t_snap:
                drive(m, d, props)
                mujoco.mj_step(m, d)
            r.update_scene(d, cam, scene_option=opt)
            frames.append(r.render())
    png = OUT / "mug_demo.png"
    mediapy.write_image(png, np.concatenate(frames, axis=1))
    print(f"Saved {png} (left: t = 0.5 s, right: t = {T_END} s; "
          f"A left, B right in each)")
    za = d.subtree_com[m.body("A_mug").id][2]
    zb = d.subtree_com[m.body("B_mug").id][2]
    print(f"\nSide-by-side scene, {T_END} s without a window: centre of "
          f"mass of mug A at {za * 1e3:.0f} mm, mug B at {zb * 1e3:.0f} mm")


def demo_video(threshold, fps=30):
    """The video on the slide: Model A (left) and Model B (right) in one scene,
    the same ball and rod for both, in real time, B's collision pieces shown."""
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib

    spec = build(None, x0=-0.15, prefix="A_")
    build(threshold, x0=0.15, prefix="B_", spec=spec)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    props = [("A_", -0.15), ("B_", 0.15)]
    parts, _ = mug.decompose(threshold, verbose=False)
    k = len(parts)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.11]
    cam.distance, cam.azimuth, cam.elevation = 0.56, 100, -28
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.geomgroup[3] = 1                     # B's collision pieces, coloured
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    frames = []
    with mujoco.Renderer(m, 720, 1280) as r:
        for i in range(int(round(T_END * fps)) + 1):
            while d.time < i / fps - 1e-9:
                drive(m, d, props)
                mujoco.mj_step(m, d)
            r.update_scene(d, cam, scene_option=opt)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            draw.text((330, 36), "A  single convex hull", font=font, fill=(150, 60, 40), anchor="mt")
            draw.text((950, 36), f"B  CoACD, {k} pieces", font=font, fill=(40, 80, 60), anchor="mt")
            now = ("ball dropped" if d.time < 0.5 else "rod moves through the handle" if d.time < 1.5
                   else "rod lifts 12 cm")
            draw.text((24, 700), f"t = {d.time:.2f} s   {now}", font=small, fill=(60, 60, 60), anchor="lb")
            draw.text((1256, 700), "dots: contact points", font=small, fill=(60, 60, 60), anchor="rb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * fps
    mp4 = OUT / "mug_demo.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} (A left, B right, real time)")


# ==========================================================================
# Viewer: A and B side by side, with live numbers and plots
# ==========================================================================
T_SHOW = T_END + 1.5


def show_viewer(threshold, table, speed):
    import mujoco.viewer

    spec = build(None, x0=-0.15, prefix="A_")
    build(threshold, x0=0.15, prefix="B_", spec=spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    props = [("A_", -0.15), ("B_", 0.15)]
    mugs = [m.body("A_mug").id, m.body("B_mug").id]
    n_col = [int(np.sum((m.geom_bodyid == b) & (m.geom_contype != 0)))
             for b in mugs]
    keys = viz.Keys()
    cols = [(0.9, 0.55, 0.2), (0.3, 0.6, 0.95)]
    fig_lift = viz.make_figure("mug lift [mm]", [0, T_SHOW], [0, 100],
                               [("A: single hull", cols[0]),
                                (f"B: CoACD {threshold:g}", cols[1])],
                               grid=(4, 5), xformat="%.0f", yformat="%.0f")
    fig_con = viz.make_figure("contacts on the mug", [0, T_SHOW], [0, 25],
                              [("A", cols[0]), ("B", cols[1])],
                              grid=(4, 6), xformat="%.0f", yformat="%.0f")
    state = {}

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        state["com0"] = [d.subtree_com[b][2] for b in mugs]
        state["ball"] = [None, None]
        viz.clear(fig_lift, fig_con)

    def mug_contacts(b):
        return sum(1 for c in d.contact[:d.ncon]
                   if b in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]))

    def tick():
        if d.time >= T_SHOW:
            return
        drive(m, d, props)
        mujoco.mj_step(m, d)
        if state["ball"][0] is None and d.time >= 0.5:
            state["ball"] = [d.body(f"{p}ball").xpos[2] - d.body(f"{p}mug").xpos[2]
                             for p, _ in props]
        if round(d.time / m.opt.timestep) % 10 == 0:
            for i, b in enumerate(mugs):
                lift = (d.subtree_com[b][2] - state["com0"][i]) * 1e3
                viz.add_point(fig_lift, i, d.time, lift)
                viz.add_point(fig_con, i, d.time, mug_contacts(b))

    def phase():
        t = d.time
        if t < 0.5:
            return "ball falls"
        if t < 1.5:
            return "rod moves into the handle"
        if t < 3.5:
            return "rod lifts 12 cm"
        return "rod holds" if t < T_SHOW else "finished: Backspace to replay"

    def panel():
        labels = ["", "collision geoms on the mug",
                  "ball above mug base (now)", "ball at t = 0.5 s",
                  "mug lift (now)", "contacts on the mug (now)",
                  "us per mj_step (alone, no viewer)"]
        cells = []
        for i, (p, _) in enumerate(props):
            ball_now = (d.body(f"{p}ball").xpos[2]
                        - d.body(f"{p}mug").xpos[2]) * 1e3
            at05 = state["ball"][i]
            cells.append([
                "A: single hull" if i == 0 else f"B: CoACD {threshold:g}",
                f"{n_col[i]}", f"{ball_now:6.1f} mm",
                "-" if at05 is None else f"{at05 * 1e3:6.1f} mm",
                f"{(d.subtree_com[mugs[i]][2] - state['com0'][i]) * 1e3:6.1f}"
                " mm", f"{mug_contacts(mugs[i])}",
                f"{table[i]['us_step']:.1f}"])
        values = [f"{x:18s}  {y}" for x, y in zip(*cells)]
        return "\n".join(labels), "\n".join(values)

    per_frame = 8
    frame_dt = per_frame * m.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            v.cam.lookat[:] = [0, 0, 0.06]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, 120, -25
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                viz.add_label(v.user_scn, [-0.15, -0.1, 0.0], "A")
                viz.add_label(v.user_scn, [0.15, -0.1, 0.0], "B")
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="replay",
                                 extra=[("time", f"{d.time:.2f} s"),
                                        ("now", phase()),
                                        ("key 3", "B's collision pieces")])),
            ], [fig_con, fig_lift])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", action="store_true",
                        dest="no_window",
                        help="print the comparison and save the picture only")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="CoACD threshold for Model B (default 0.05)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    mug.decompose(args.threshold)          # computes it once if not cached
    table = headless_report(args.threshold)
    snapshots(args.threshold)
    demo_video(args.threshold)
    if not args.no_window:
        print("\nOpening the viewer: A on the left, B on the right.")
        show_viewer(args.threshold, table, args.speed)
