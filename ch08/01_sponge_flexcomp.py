"""Lecture 8, slides 5, 6 and 8: a soft sponge cube with flexcomp, and why
flex elasticity needs integrator="discrete".

The model in sponge.xml is the slide-6 flexcomp: 6 x 6 x 6 points, 2 cm apart
(a 10 cm cube), young = 5e4 Pa, poisson = 0.3, damping = 0.002 s.

  1. What flexcomp generated     points, tetrahedra, bodies, joints, DOFs
  2. integrator="discrete"       falls and settles stably at h = 2 ms
  3. integrator="Euler"          the same model blows up at h = 2 ms
  4. How small must h be?        Euler time-step sweep, with and without damping
  5. Outputs                     plot of vertex speed vs time, video of the drop

Run:   python 01_sponge_flexcomp.py              (experiments, then the viewer)
       python 01_sponge_flexcomp.py --headless   (no window)
       python 01_sponge_flexcomp.py --show       (also open the plot window)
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
    parser.add_argument("--headless", action="store_true", help="no viewer")
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. What flexcomp generated (slides 5-6: flexcomp is a macro)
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
           title="Soft cube (slide 6): integrator stability")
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
    if args.show:
        plt.show()

    # ----------------------------------------------------------------------
    # Interactive viewer: try Ctrl + right-drag on the cube to poke it.
    # ----------------------------------------------------------------------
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
