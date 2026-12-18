"""Lecture 8, slides 8, 9, 10 and 13: a soft sponge cube with flexcomp, and why
flex elasticity needs integrator="discrete".

The model in sponge.xml is the slide-9 flexcomp: 6 x 6 x 6 points, 2 cm apart
(a 10 cm cube), young = 5e4 Pa, poisson = 0.3, damping = 0.002 s.

  1. What flexcomp generated     points, tetrahedra, bodies, joints, DOFs
  2. integrator="discrete"       falls and settles stably at h = 2 ms
  3. integrator="Euler"          the same model blows up at h = 2 ms
  4. How small must h be?        Euler time-step sweep, with and without damping
  5. Outputs                     plot of vertex speed vs time, video of the drop

After the terminal output two windows open:
  1. MuJoCo viewer, slow motion: the same sponge with three integrators
     side by side, all started together on a common clock.
       solid yellow   discrete, h = 2 ms         (the slide: settles)
       red wireframe  Euler,    h = 2 ms         (blows up in mid-air)
       blue wireframe Euler,    h = 0.1 ms       (stable, keeps buzzing)
     A panel shows height, compression, contacts and vertex speed of each;
     live plots show the compression and log10 of the vertex speed.
     Space pauses, Right arrow steps one frame while paused, Backspace
     drops the cubes again. Ctrl + right-drag on the yellow cube pokes it.
  2. Matplotlib: the stability plot (also saved to outputs/).

Run:   python 01_sponge_flexcomp.py               (experiments, then windows)
       python 01_sponge_flexcomp.py --speed 1     (viewer in real time)
       python 01_sponge_flexcomp.py --no-window   (terminal and files only)
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib
import mediapy as media
import mujoco
import mujoco.viewer
import numpy as np

import viewer_helpers as vh

# mediapy needs ffmpeg; on Windows use the copy bundled with imageio-ffmpeg.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = (HERE / "sponge.xml").read_text()

BADQACC = mujoco.mjtWarning.mjWARN_BADQACC


def load(integrator="discrete", timestep=None, damping=None):
    """Load sponge.xml with a different integrator, time step or damping.

    MJCF keywords are case sensitive: "discrete", "Euler", "RK4",
    "implicit", "implicitfast".
    """
    xml = XML.replace('integrator="discrete"', f'integrator="{integrator}"')
    if timestep is not None:
        xml = xml.replace("<option ", f'<option timestep="{timestep}" ')
    if damping is not None:
        xml = xml.replace('damping="0.002"', f'damping="{damping}"')
    return mujoco.MjModel.from_xml_string(xml)


def run(m, t_end, record=False):
    """Simulate until t_end or until MuJoCo detects a blow-up.

    MuJoCo checks every step for NaN or huge accelerations. By default it then
    prints a warning, increments d.warning[mjWARN_BADQACC] and resets the
    data (auto-reset), so d.time jumps back to 0. We therefore remember the
    time before each step to know when it happened.
    Returns (times, max vertex speed, blow-up time or None, final data).
    """
    d = mujoco.MjData(m)
    ts, speeds = [], []
    while d.time < t_end - 1e-12:
        t_before = d.time
        mujoco.mj_step(m, d)
        # RK4 can diverge without triggering MuJoCo's check, so we also
        # treat non-finite positions or speeds above 100 m/s as a blow-up.
        if (d.warning[BADQACC].number > 0 or not np.isfinite(d.qpos).all()
                or np.abs(d.qvel).max() > 100):
            return np.array(ts), np.array(speeds), t_before, d
        if record:
            ts.append(d.time)
            speeds.append(np.abs(d.qvel).max())
    return np.array(ts), np.array(speeds), None, d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--headless", action="store_true",
                        help=argparse.SUPPRESS)          # old name of --no-window
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    show = not (args.no_window or args.headless)
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. What flexcomp generated (slides 8-9: flexcomp is a macro)
    # ----------------------------------------------------------------------
    m = load()
    print("=== 1. What the flexcomp expanded into ===")
    print(f"flex points (nflexvert)      = {m.nflexvert}   (6 x 6 x 6)")
    print(f"tetrahedra  (flex_elemnum)   = {m.flex_elemnum[0]}")
    print(f"edges       (flex_edgenum)   = {m.flex_edgenum[0]}")
    print(f"bodies      (nbody)          = {m.nbody}   (world + one per point)")
    print(f"DOFs        (nv)             = {m.nv}   (3 slide joints per point)")
    print(f"integrator = {mujoco.mjtIntegrator(m.opt.integrator).name}, "
          f"timestep = {m.opt.timestep * 1e3:.0f} ms (the default)")

    # ----------------------------------------------------------------------
    # 2. integrator="discrete": the slide's setting
    # ----------------------------------------------------------------------
    print("\n=== 2. integrator='discrete', h = 2 ms, 3 s ===")
    start = time.perf_counter()
    t_d, v_d, blow, d = run(m, 3.0, record=True)
    wall = time.perf_counter() - start
    z = d.flexvert_xpos[:, 2]
    print(f"blow-up: {'none' if blow is None else f'at t = {blow:.3f} s'}")
    print(f"after 3 s: bottom z = {z.min() * 1e3:.1f} mm, top z = {z.max() * 1e3:.1f} mm "
          f"(cube is 100 mm tall), max |qvel| = {v_d[-1]:.1e} m/s")
    print(f"wall time {wall:.2f} s -> {3.0 / wall:.1f} x real time "
          "(CPU shared with other jobs: noisy)")

    # ----------------------------------------------------------------------
    # 2b. The settled sponge inside mj_step: Lecture 3's stages (slide 10)
    # ----------------------------------------------------------------------
    mujoco.mj_forward(m, d)
    fz = lambda q: q.reshape(-1, 3)[:, 2]                # z part of every point
    print("\n=== 2b. The settled sponge, stage by stage (Lecture 3) ===")
    print(f"stage 1  positions of {m.nflexvert} points -> {m.flex_elemnum[0]} tetrahedra;"
          f" contacts with the floor: ncon = {d.ncon} (the bottom layer, 6 x 6)")
    print(f"stage 2  elastic + damping forces of the tetrahedra in qfrc_passive:"
          f" largest {np.abs(d.qfrc_passive).max():.4f} N, sum of z parts"
          f" {fz(d.qfrc_passive).sum():.1e} N (internal: they cancel)")
    print(f"stage 5  floor contacts in qfrc_constraint: sum of z parts"
          f" {fz(d.qfrc_constraint).sum():.3f} N = m g = {m.body_mass.sum():.1f} kg x 9.81")
    print("stage 6  integrator 'discrete': stable at h = 2 ms (sections 3-4: Euler is not)")

    # ----------------------------------------------------------------------
    # 3. The other integrators on the same model and step
    # ----------------------------------------------------------------------
    print("\n=== 3. Same model, other integrators, h = 2 ms ===")
    runs = {}
    for integ in ["Euler", "RK4", "implicitfast", "implicit"]:
        try:
            mi = load(integ)
            # Compile succeeds; the check happens in the first step.
            t_i, v_i, blow, _ = run(mi, 1.0, record=True)
        except Exception as e:  # implicit / implicitfast refuse flex elasticity
            print(f"{integ:13s} refused: {str(e).splitlines()[0]}")
            continue
        runs[integ] = (t_i, v_i)
        status = "stable" if blow is None else f"UNSTABLE at t = {blow:.3f} s"
        print(f"{integ:13s} {status}")
    print("The cube starts 15 cm above the floor and lands at t ~ 0.17 s, so the")
    print("explicit integrators blow up in mid-air: the elastic forces alone are")
    print("too stiff for a 2 ms explicit step (Lecture 3's spring argument).")

    # ----------------------------------------------------------------------
    # 4. Euler: how small must the step be?
    # ----------------------------------------------------------------------
    print("\n=== 4. Euler time-step sweep (1.5 s each) ===")
    print("'no blow-up' cells give the largest vertex speed at t = 1.5 s;")
    print("a cube at rest should be near 0 (discrete: ~1e-9 m/s).")
    print(f"{'h [ms]':>7} | {'damping 0.002 s (slide)':>26} | {'damping 0':>26}")
    euler_ok = None
    for h in [2e-3, 1e-3, 5e-4, 2.5e-4, 1e-4]:
        cells = []
        for damping in [None, 0]:
            mi = load("Euler", timestep=h, damping=damping)
            t_i, v_i, blow, d_i = run(mi, 1.5, record=(h == 1e-4 and damping is None))
            if blow is None:
                cells.append(f"no blow-up, |v| {np.abs(d_i.qvel).max():.1e}")
            else:
                cells.append(f"unstable at {blow:.3f} s")
            if h == 1e-4 and damping is None:
                euler_ok = (t_i, v_i)
        print(f"{h * 1e3:7.2f} | {cells[0]:>26} | {cells[1]:>26}")
    print("Rayleigh damping (D = damping * K) makes the explicit limit tighter:")
    print("with the slide's damping Euler needs 0.1 ms, 20x smaller than the")
    print("discrete step, and even then the vertices keep buzzing instead of")
    print("coming to rest (see the plot).")

    # ----------------------------------------------------------------------
    # 5. Plot and video
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(t_d, v_d + 1e-12, label="discrete, h = 2 ms")
    if "Euler" in runs:
        ax.semilogy(*runs["Euler"], "o-", ms=3, label="Euler, h = 2 ms (blows up)")
    if euler_ok is not None:
        ax.semilogy(euler_ok[0], euler_ok[1] + 1e-12, label="Euler, h = 0.1 ms")
    ax.axvline(0.175, color="gray", lw=0.8)
    ax.text(0.18, 1e-8, "lands on floor", color="gray")
    ax.set(xlabel="time [s]", ylabel="max |qvel| [m/s]", xlim=(0, 1.5),
           title="Soft cube (slide 9): integrator stability")
    ax.legend()
    fig.tight_layout()
    png = OUT / "01_sponge_stability.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")

    m = load()
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.08]
    cam.distance, cam.elevation, cam.azimuth = 0.7, -20, 60
    frames, fps = [], 30
    with mujoco.Renderer(m, height=480, width=640) as renderer:
        while d.time < 2.0:
            mujoco.mj_step(m, d)
            if len(frames) < d.time * fps:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
    video = OUT / "01_sponge_drop.mp4"
    media.write_video(str(video), frames, fps=fps)
    print(f"Saved {video}")
    if show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: three integrators side by side on a common clock
# ==========================================================================
T_VIEW = 1.5                 # simulated seconds shown in the viewer
TICK = 2e-3                  # the common clock advances in 2 ms ticks
TICKS_PER_FRAME = 4          # 8 ms of simulation per drawn frame
SIDE_MM = 100.0              # cube height at rest without load [mm]
WORLDS = [  # name, integrator, timestep, x shift for drawing, colour
    ("discrete 2 ms", "discrete", 2e-3, 0.0, vh.COLORS[3]),
    ("Euler 2 ms", "Euler", 2e-3, -0.25, vh.COLORS[0]),
    ("Euler 0.1 ms", "Euler", 1e-4, 0.25, vh.COLORS[1]),
]


def surface_edges(m):
    """Edges that lie on one face of the cube (for a clean wireframe)."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p = d.flexvert_xpos
    lo, hi = p.min(axis=0), p.max(axis=0)
    e = m.flex_edge
    keep = np.zeros(len(e), bool)
    for ax in range(3):
        for bound in (lo[ax], hi[ax]):
            on = np.abs(p[:, ax] - bound) < 1e-6
            keep |= on[e[:, 0]] & on[e[:, 1]]
    return e[keep]


def show_viewer(speed):
    worlds = []
    for name, integ, h, dx, rgb in WORLDS:
        mw = load(integ, timestep=h)
        worlds.append(dict(name=name, m=mw, d=mujoco.MjData(mw), h=h, dx=dx,
                           rgb=rgb, blow=None, pos=None, peak=0.0))
    m0, d0 = worlds[0]["m"], worlds[0]["d"]
    edges = surface_edges(m0)

    # Compression only for the slide's (discrete) cube: the Euler cubes
    # stretch and buzz by centimetres and would hide its 2 mm impact dent.
    fig_c = vh.make_figure("discrete cube: compression [mm]", "time [s]",
                           [0, T_VIEW], [0.0, 3.0],
                           [("100 mm - height", worlds[0]["rgb"])])
    fig_v = vh.make_figure("log10 max vertex speed [m/s]", "time [s]",
                           [0, T_VIEW], [-10, 10],
                           [(w["name"], w["rgb"]) for w in worlds],
                           yformat="%.0f", grid=(4, 5))
    keys = vh.Keys()
    clock = {"t": 0.0}

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            mujoco.mj_forward(w["m"], w["d"])
            w["blow"], w["peak"] = None, 0.0
            w["pos"] = w["d"].flexvert_xpos.copy()
        vh.clear(fig_c, fig_v)
        clock["t"] = 0.0

    def tick():
        """Advance the common clock by 2 ms; each world takes its own steps."""
        if clock["t"] >= T_VIEW - 1e-9:
            return
        clock["t"] += TICK
        for w in worlds:
            m, d = w["m"], w["d"]
            while w["blow"] is None and d.time + 0.5 * w["h"] <= clock["t"]:
                t_before = d.time
                mujoco.mj_step(m, d)
                if (d.warning[BADQACC].number > 0
                        or not np.isfinite(d.qpos).all()
                        or np.abs(d.qvel).max() > 100):
                    w["blow"] = t_before        # freeze the last good shape
                    break
                w["pos"] = d.flexvert_xpos.copy()
            if w["blow"] is None:
                z = w["pos"][:, 2]
                comp = SIDE_MM - (z.max() - z.min()) * 1e3
                w["peak"] = max(w["peak"], comp)
        k = int(round(clock["t"] / TICK))
        if k % 5 == 0:                          # plot every 10 ms
            z = worlds[0]["pos"][:, 2]
            vh.add_point(fig_c, 0, clock["t"], SIDE_MM - (z.max() - z.min()) * 1e3)
            for i, w in enumerate(worlds):
                if w["blow"] is None:
                    v = np.abs(w["d"].qvel).max()
                    vh.add_point(fig_v, i, clock["t"], np.log10(v + 1e-12))

    def draw_wireframes(scn):
        for w in worlds[1:]:
            p = w["pos"] + np.array([w["dx"], 0.0, 0.0])
            rgba = np.array([*w["rgb"], 1.0], np.float32)
            if w["blow"] is not None:
                rgba = np.array([1.0, 0.1, 0.1, 1.0], np.float32)
            for a, b in edges:
                if scn.ngeom >= scn.maxgeom:
                    return
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                                    np.zeros(3), np.eye(3).flatten(), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 2.0,
                                     p[a], p[b])
                scn.ngeom += 1

    def panel():
        labels = [f"t = {clock['t']:.3f} s", "young / poisson / damping"]
        values = ["height  compr.  contacts  max|v|",
                  "5e4 Pa / 0.3 / 0.002 s (slide 9)"]
        for w in worlds:
            labels.append(w["name"])
            if w["blow"] is not None:
                values.append(f"BLEW UP at t = {w['blow']:.3f} s (in mid-air)")
                continue
            z = w["pos"][:, 2]
            hgt = (z.max() - z.min()) * 1e3
            v = np.abs(w["d"].qvel).max()
            values.append(f"{hgt:6.2f} mm  {SIDE_MM - hgt:5.2f} mm  "
                          f"{w['d'].ncon:3d}  {v:.1e} m/s")
        labels.append("peak compression")
        values.append("  ".join(f"{w['peak']:.2f}" for w in worlds) + " mm")
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m0, d0, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.08]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.1, -15, 90
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    reset()
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    for _ in range(TICKS_PER_FRAME):
                        tick()
            with v.lock():
                v.user_scn.ngeom = 0
                draw_wireframes(v.user_scn)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside it they deadlock the viewer).
            done = clock["t"] >= T_VIEW - 1e-9
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (vh.FONT, vh.GRID.mjGRID_TOPLEFT, *panel()),
                (vh.FONT, vh.GRID.mjGRID_BOTTOMLEFT,
                 *vh.key_help(keys.status(done, speed),
                              close="close: show the plot")),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures(vh.right_column(vp, [fig_v, fig_c]))
            vh.sleep_until(frame_start, TICKS_PER_FRAME * TICK, speed)


if __name__ == "__main__":
    main()
