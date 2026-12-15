"""Lecture 7, slides 10-11: using MuJoCo Warp from Python.

The same three moves as MJX (slide 8), but the data is changed in place:
  m = mjw.put_model(mjm)                    model on the GPU
  d = mjw.put_data(mjm, mjd, nworld=4096)   4,096 worlds
  mjw.step(m, d)                            all worlds advance together

Then, from the speaker notes and the slide-10 table:
  - capture the step in a CUDA graph to remove launch overhead
  - give every world its own initial state, read results back with .numpy()
  - float32: compare one world with CPU MuJoCo (float64)

MuJoCo Warp runs on the GPU on this Windows machine (warp-lang has CUDA
wheels for Windows), unlike JAX/MJX. It needs an NVIDIA GPU; without one,
Warp falls back to its CPU device and this script is slow.

Model: the slide's "humanoid.xml" is MuJoCo's model/humanoid/humanoid.xml.
The mujoco-warp package ships a copy in its test_data folder; we use that.

After the terminal output a MuJoCo viewer shows the parallel worlds live:
all nworld humanoids are stepped on the GPU (CUDA graph), and each frame
d.qpos.numpy() brings the state back so that 9 of them are drawn side by
side. A gold ghost on world 0 is CPU MuJoCo (float64) from the same start:
it separates from world 0 as float32 and float64 drift apart. Plots show
torso heights and how many of ALL worlds have fallen. Space pauses, Right
arrow steps once, Backspace draws new random start states.

Run:   python 04_warp_basics.py
       python 04_warp_basics.py --nworld 16384
       python 04_warp_basics.py --no-window      (terminal only)
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import vis

wp.config.quiet = True                  # no Warp start-up banner
wp.config.log_level = wp.LOG_WARNING    # no per-kernel compile messages

HUMANOID = Path(mjw.__file__).parent / "test_data" / "humanoid" / \
    "humanoid.xml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nworld", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no viewer")
    args = parser.parse_args()
    wp.init()
    print(f"Warp {wp.__version__}, device: {wp.get_device()} "
          f"({wp.get_device().name})")

    # ----------------------------------------------------------------------
    # 1. The slide's code (slide 11)
    # ----------------------------------------------------------------------
    mjm = mujoco.MjModel.from_xml_path(str(HUMANOID))
    mjd = mujoco.MjData(mjm)
    # Warp prints a warning from inside the GPU kernels whenever a limit is
    # hit. The solver-iteration warnings are expected for a falling humanoid;
    # keep the buffer-overflow warnings (contacts, constraints) switched on.
    mjm_warn = (mjw.OverflowType.ALL & ~mjw.OverflowType.ITERATIONS
                & ~mjw.OverflowType.LS_ITERATIONS)

    m = mjw.put_model(mjm)                             # model on the GPU
    m.opt.warn_overflow = int(mjm_warn)
    # nconmax / njmax: buffer sizes per world. Warp allocates everything up
    # front. The defaults come from a simple heuristic (here 48 contacts and
    # 64 constraint rows); setting them explicitly makes the memory use and
    # the limits visible. If Warp prints an overflow warning, raise them.
    d = mjw.put_data(mjm, mjd, nworld=args.nworld,     # 4,096 worlds
                     nconmax=32, njmax=256)
    print(f"Humanoid: nq = {mjm.nq}, nv = {mjm.nv}, ngeom = {mjm.ngeom}, "
          f"h = {mjm.opt.timestep} s; d.qpos shape {d.qpos.shape}, "
          f"dtype {d.qpos.dtype.__name__}")

    t0 = time.perf_counter()
    mjw.step(m, d)
    wp.synchronize()
    print(f"\nFirst step (compiles the GPU kernels, cached on disk for next "
          f"time): {time.perf_counter() - t0:.2f} s")

    t0 = time.perf_counter()
    for _ in range(args.steps):
        mjw.step(m, d)                                 # all worlds advance
    wp.synchronize()                                   # wait for the GPU
    dt = time.perf_counter() - t0
    plain = args.steps * args.nworld / dt
    print(f"{args.steps} steps x {args.nworld} worlds, plain loop: "
          f"{dt:.2f} s -> {plain:,.0f} steps/s")

    # ----------------------------------------------------------------------
    # 2. CUDA graph: record the step's ~100 kernel launches once, then replay
    #    them with a single call (speaker notes, slide 11)
    # ----------------------------------------------------------------------
    if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
            mjw.step(m, d)
        t0 = time.perf_counter()
        for _ in range(args.steps):
            wp.capture_launch(capture.graph)
        wp.synchronize()
        dt = time.perf_counter() - t0
        graph = args.steps * args.nworld / dt
        print(f"Same with a CUDA graph:          {dt:.2f} s -> "
              f"{graph:,.0f} steps/s ({graph / plain:.1f}x)")

    # ----------------------------------------------------------------------
    # 3. Different start states per world, and reading results back
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(0)
    mujoco.mj_resetData(mjm, mjd)
    qpos0 = np.tile(mjm.qpos0, (args.nworld, 1))
    qpos0[:, 7:] += 0.05 * rng.standard_normal((args.nworld, mjm.nq - 7))
    d = mjw.put_data(mjm, mjd, nworld=args.nworld, nconmax=32, njmax=256)
    d.qpos.assign(qpos0.astype(np.float32))            # host -> GPU, in place
    n = 300                                            # 1.5 s simulated
    for _ in range(n):
        mjw.step(m, d)
    q = d.qpos.numpy()                                 # GPU -> host (NumPy)
    torso_z = q[:, 2]
    print(f"\nRandom joint angles, after {n * mjm.opt.timestep:.1f} s: torso "
          f"height min/mean/max = {torso_z.min():.3f} / {torso_z.mean():.3f}"
          f" / {torso_z.max():.3f} m")
    print(f"Contacts in use: {int(d.nacon.numpy()[0])} of "
          f"{d.naconmax} allocated; NaN worlds: "
          f"{int(np.isnan(q).any(axis=1).sum())}")

    # ----------------------------------------------------------------------
    # 4. float32 on the GPU vs float64 on the CPU (slide 10 table)
    # ----------------------------------------------------------------------
    mjd_cpu = mujoco.MjData(mjm)
    mjd_cpu.qpos[:] = qpos0[0]
    errs = []
    d1 = mjw.put_data(mjm, mjd_cpu, nworld=1, nconmax=32, njmax=256)
    for k in range(1, n + 1):
        mujoco.mj_step(mjm, mjd_cpu)
        mjw.step(m, d1)
        if k in (10, 100, 300):
            errs.append((k, np.abs(d1.qpos.numpy()[0] - mjd_cpu.qpos).max()))
    print("\nWorld 0: max |qpos(Warp, float32) - qpos(CPU, float64)|")
    for k, e in errs:
        print(f"  after {k:3d} steps: {e:.2e}")
    print("Differences start at float32 round-off and grow once contacts and"
          "\nthe falling motion amplify them: same physics, not same numbers.")
    print("Not differentiable: unlike MJX there is no jax.grad through "
          "mjw.step.")

    if not args.no_window:
        print("\nOpening the viewer: the parallel worlds, live (close it to "
              "exit).")
        show_viewer(mjm, m, args.nworld)


# ==========================================================================
# Viewer: a few of the parallel worlds, all of them stepped on the GPU
# ==========================================================================
N_SHOW = 9
SPACING = 2.0                  # [m]; a fallen humanoid is about 1.6 m long
FALLEN_Z = 0.6                 # torso below this height counts as fallen


def show_viewer(mjm, m, nworld):
    import mujoco.viewer

    n_show = min(N_SHOW, nworld)
    offsets = vis.grid_offsets(n_show, SPACING)
    centre = np.mean(offsets, axis=0)
    rng = np.random.default_rng(1)
    d = mjw.put_data(mjm, mujoco.MjData(mjm), nworld=nworld, nconmax=32,
                     njmax=256)
    cpu = mujoco.MjData(mjm)                       # float64 reference

    def reset():
        q0 = np.tile(mjm.qpos0, (nworld, 1))
        # More noise than above (0.05) so the worlds differ visibly.
        q0[:, 7:] += 0.3 * rng.standard_normal((nworld, mjm.nq - 7))
        # Write into the SAME Warp arrays: the CUDA graph keeps pointing
        # at them, so no new capture is needed.
        d.qpos.assign(q0.astype(np.float32))
        d.qvel.zero_()
        d.qacc_warmstart.zero_()
        d.time.zero_()
        mujoco.mj_resetData(mjm, cpu)
        cpu.qpos[:] = q0[0]
        mujoco.mj_forward(mjm, cpu)

    reset()
    mjw.step(m, d)                     # same model and sizes: compiled
    graph = None
    if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
            mjw.step(m, d)
        graph = capture.graph
    reset()

    datas = [mujoco.MjData(mjm) for _ in range(n_show)]
    keys = vis.Keys()
    fig_z = vis.make_figure("torso height [m]", yrange=[0, 1.6], lines=[
        (f"Warp world {k}", vis.PALETTE[k]) for k in range(min(3, n_show))]
        + [("CPU float64 (world 0)", (1.0, 0.8, 0.2))])
    fig_f = vis.make_figure(f"all {nworld} worlds", yrange=[0, 100], lines=[
        ("% fallen", (0.9, 0.3, 0.2)),
        ("mean torso z x 50", (0.3, 0.7, 1.0))], yformat="%.0f")
    steps_per_frame = 3                # 3 x 5 ms = 15 ms per frame
    n_steps, t_gpu = 0, 0.0

    with mujoco.viewer.launch_passive(mjm, datas[0], key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 8.5, -30, 120
        v.cam.lookat[:] = centre + [0, 0, 0.5]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                reset()
                n_steps, t_gpu = 0, 0.0
                vis.clear(fig_z)
                vis.clear(fig_f)
            n = keys.n_steps(steps_per_frame)
            if n:
                t0 = time.perf_counter()
                for _ in range(n):
                    if graph is not None:
                        wp.capture_launch(graph)   # all worlds, one call
                    else:
                        mjw.step(m, d)
                wp.synchronize()
                t_gpu += time.perf_counter() - t0
                for _ in range(n):
                    mujoco.mj_step(mjm, cpu)
                n_steps += n
            q = d.qpos.numpy()                     # GPU -> host, all worlds
            z = q[:, 2]
            t = n_steps * mjm.opt.timestep
            nan = int(np.isnan(q).any(axis=1).sum())
            fallen = 100.0 * np.mean(z < FALLEN_Z)
            if n:
                for k in range(min(3, n_show)):
                    vis.add_point(fig_z, k, t, z[k])
                vis.add_point(fig_z, 3, t, cpu.qpos[2])
                vis.add_point(fig_f, 0, t, fallen)
                vis.add_point(fig_f, 1, t, 50 * np.nanmean(z))
                for f in (fig_z, fig_f):
                    vis.scroll_x(f, t, 4.0)

            with v.lock():
                for k, dk in enumerate(datas):
                    dk.qpos[:] = q[k]
                    mujoco.mj_forward(mjm, dk)
                v.user_scn.ngeom = 0
                for k in range(1, n_show):
                    vis.add_world(v.user_scn, mjm, datas[k], v.opt,
                                  v.perturb, offsets[k])
                vis.add_world(v.user_scn, mjm, cpu, v.opt, v.perturb,
                              offsets[0], rgba=(1.0, 0.8, 0.2, 0.35))
                for k in range(n_show):
                    vis.add_label(v.user_scn, offsets[k] + q[k, :3] + [0, 0, 0.35],
                                  f"world {k}")
            v.sync()

            sps = n_steps * nworld / t_gpu if t_gpu > 0 else 0.0
            diff = np.abs(q[0] - cpu.qpos).max()
            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT,
                 "MuJoCo Warp\nworlds\nshown\nsteps\nsimulated\n"
                 "GPU throughput\nfallen (z < 0.6 m)\nNaN worlds\n"
                 "contacts\nworld 0 vs CPU",
                 f"{wp.get_device().name}, "
                 f"{'CUDA graph' if graph is not None else 'plain loop'}\n"
                 f"{nworld} humanoids, one Data\n"
                 f"worlds 0-{n_show - 1} (d.qpos.numpy() each frame)\n"
                 f"{n_steps}\n{t:.2f} s\n{sps:,.0f} steps/s\n"
                 f"{fallen:.0f} % of all worlds\n{nan}\n"
                 f"{int(d.nacon.numpy()[0])} in use of {d.naconmax}\n"
                 f"max |qpos diff| {diff:.1e} (gold ghost)"),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(keys)),
            ], [fig_z, fig_f])
            vis.pace(frame_start, steps_per_frame * mjm.opt.timestep)


if __name__ == "__main__":
    main()
