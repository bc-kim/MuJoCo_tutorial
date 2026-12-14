"""Lecture 2, slide 23: demo, one mug, two collision models.

  Model A  single convex hull      (mug_spec(None))
  Model B  CoACD decomposition     (mug_spec(0.05), 35 pieces)

The mug stands free on the floor and the same two things happen to both:
  0.0 s  a ball (r = 15 mm) is dropped above the opening
  0.5 s  a rod (a mocap "hook", r = 5 mm) moves sideways through the handle
  1.5 s  the rod lifts by 12 cm in 2 s, then holds
         (lifted in 1 s instead, the swinging mug slips off the rod)
What to watch (slide 23): where the ball ends up, whether the mug is lifted
by its handle, the number of contacts and collision geoms, and the
simulation time per step. Then the threshold is varied (speaker notes).

Run:   python 12_mug_demo.py                 (viewer: A on the left, B right)
       python 12_mug_demo.py --headless      (same run, no window)
       python 12_mug_demo.py --threshold 0.1 (another cached CoACD result)
In the viewer: Rendering > Contact Point / Contact Force; press 3 to show
the collision pieces of Model B (group 3), 2 to hide the visual meshes.
"""

import argparse
import time
from pathlib import Path

import mediapy
import mujoco
import mujoco.viewer
import numpy as np

import mug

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
    print("=== Slide 23: Model A vs Model B ===")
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

    print("\n=== Vary the threshold (cached CoACD results) ===")
    print(header)
    for folder in sorted(OUT.glob("mug_coacd_*/info.json")):
        t = float(folder.parent.name.split("_")[-1])
        print_row(f"CoACD {t}", run_one(t))


def viewer(threshold, headless):
    """Both models side by side in one scene: A at x = -0.15, B at +0.15."""
    spec = build(None, x0=-0.15, prefix="A_")
    build(threshold, x0=0.15, prefix="B_", spec=spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    props = [("A_", -0.15), ("B_", 0.15)]
    if headless:
        # Two snapshots for the slides: the ball at 0.5 s, the lift at the end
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
        return
    with mujoco.viewer.launch_passive(m, d) as v:
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            v.cam.lookat[:] = [0, 0, 0.06]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, 120, -25
        while v.is_running():
            step_start = time.perf_counter()
            if d.time > T_END + 1.5:              # loop the demo
                mujoco.mj_resetData(m, d)
            drive(m, d, props)
            mujoco.mj_step(m, d)
            v.sync()
            remaining = m.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="run without a window and print the comparison")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="CoACD threshold for Model B (default 0.05)")
    args = parser.parse_args()
    mug.decompose(args.threshold)          # computes it once if not cached
    if args.headless:
        headless_report(args.threshold)
    viewer(args.threshold, args.headless)
