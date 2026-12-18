"""Lecture 7, slides 7, 13-14: stepping a batch of Go1 robots with MJX.

The three moves of slide 14:
  1. put the model and one state on the device  (mjx.put_model / put_data)
  2. make a batch of slightly different states  (vmap over random keys)
  3. jit a vmapped step                          (jit(vmap(mjx.step)))
then a check against CPU MuJoCo (slide 7: float32 vs float64).

Platform: on native Windows JAX has no CUDA support, so 'the device' here is
the CPU and the default batch is small (64). On Linux or WSL2 with
`pip install "jax[cuda12]"` (or jax[cuda13]) the same code runs on the GPU;
use --batch 4096 there.

Model: the first version of slide 14 loaded "go1/scene.xml". This script
uses MuJoCo Playground's MJX-ready Go1 (feet-only collisions). --full uses
the Menagerie Go1 scene.xml, which works but is about 1,000x slower in MJX
(see 03_mjx_slowdowns.py).

--impl warp selects MJX's Warp implementation through the same JAX interface
(slides 13 and 19). It works here too: with CPU-only JAX, Warp runs its CPU
kernels; with GPU JAX on Linux it runs CUDA kernels.

After the terminal output a MuJoCo viewer shows the batch live: the same
jit(vmap(mjx.step)) advances all robots, and each frame the qpos of the first
9 robots is copied back into CPU mjData objects and drawn side by side.
A gold ghost on robot 0 is CPU MuJoCo (float64) from the same start: it stays
on top of robot 0 while float32 and float64 agree. For the viewer the start
states get more noise (0.15 rad, dropped from up to 15 cm) so that the
robots differ visibly. Space pauses, Right arrow steps once, Backspace
restarts the batch.

Run:   python 02_mjx_batch_step.py
       python 02_mjx_batch_step.py --impl warp
       python 02_mjx_batch_step.py --batch 4096          (Linux GPU)
       python 02_mjx_batch_step.py --no-window           (terminal only)
"""

import argparse
import time

import jax
import mujoco
import numpy as np
from mujoco import mjx

import vis
from go1 import load_go1_full, load_go1_mjx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64,
                        help="number of robots (slide: 4096, needs a GPU)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--impl", choices=["jax", "warp"], default="jax",
                        help="MJX back end: pure JAX or MuJoCo Warp")
    parser.add_argument("--full", action="store_true",
                        help="use the full Menagerie Go1 (slow in MJX)")
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no viewer")
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")

    # ----------------------------------------------------------------------
    # 1. Model and one state on the device (slide 14, first block)
    # ----------------------------------------------------------------------
    m = load_go1_full() if args.full else load_go1_mjx()  # CPU, as usual
    d = mujoco.MjData(m)
    # The first version of slide 14 started from MjData(m), i.e. qpos0 (straight legs). We start
    # from the 'home' standing pose instead, so the robots stand still and
    # the CPU/MJX comparison below is meaningful. ctrl holds that pose.
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.ctrl[:] = d.qpos[7:]

    # MJX's Warp implementation needs fixed buffer sizes up front.
    # naconmax is the total number of contacts for the whole batch, njmax
    # the number of constraint rows per world (Playground's Go1 uses 40).
    extra = {}
    if args.impl == "warp":
        extra = dict(naconmax=8 * args.batch, njmax=40 if not args.full
                     else 400)

    if args.impl == "warp":
        import warp as wp
        wp.config.quiet = True                 # no start-up banner
        wp.config.log_level = wp.LOG_WARNING   # no per-kernel compile lines

    mx = mjx.put_model(m, impl=args.impl)                 # model on the device
    if args.impl == "warp":
        # Playground's Go1 uses opt.iterations = 1 on purpose (cheap, good
        # enough for RL). Warp would print 'solver iterations limit reached'
        # every step, so switch its overflow warnings off. Leave them ON
        # while you build a new model: they tell you when buffers are full.
        mx = mx.tree_replace({"opt._impl.warn_overflow": 0})
    dx = mjx.put_data(m, d, impl=args.impl, **extra)
    print(f"Model nq = {m.nq}, nv = {m.nv}, nu = {m.nu}, impl = {mx.impl}")
    print(f"dx.qpos: dtype {dx.qpos.dtype}, device {dx.qpos.device} "
          "(float32: slide 7)")

    # ----------------------------------------------------------------------
    # 2. A batch of slightly different states (slide 14, second block)
    # ----------------------------------------------------------------------
    keys = jax.random.split(jax.random.PRNGKey(0), args.batch)
    batch = jax.vmap(lambda k: dx.replace(
        qpos=dx.qpos + 0.01 * jax.random.normal(k, dx.qpos.shape)))(keys)
    # The noise also touches the quaternion qpos[3:7]; MuJoCo normalises
    # quaternions when it integrates, so a 1 % change is harmless.
    print(f"Batched qpos shape: {batch.qpos.shape}  (batch, nq)")

    # ----------------------------------------------------------------------
    # 3. jit a vmapped step (slide 14, third block)
    # ----------------------------------------------------------------------
    step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))  # model shared,
    #                                                         data batched
    t0 = time.perf_counter()
    batch = step(mx, batch)
    jax.block_until_ready(batch)
    t_first = time.perf_counter() - t0
    print(f"\nFirst call (trace + compile + 1 step): {t_first:.2f} s")

    t0 = time.perf_counter()
    for _ in range(args.steps - 1):
        batch = step(mx, batch)                           # returns new data,
    jax.block_until_ready(batch)                          # never mutates
    t_run = time.perf_counter() - t0
    n = (args.steps - 1) * args.batch
    print(f"Next {args.steps - 1} calls: {t_run:.2f} s -> "
          f"{n / t_run:,.0f} robot-steps/s on {jax.devices()[0].platform}")

    # Copy to the host (NumPy) once at the end, not every step (slide 34).
    z = np.asarray(batch.qpos[:, 2])
    print(f"After {args.steps} steps ({args.steps * m.opt.timestep:.1f} s "
          f"simulated): torso height min/mean/max = "
          f"{z.min():.3f} / {z.mean():.3f} / {z.max():.3f} m, "
          f"NaN worlds: {int(np.isnan(z).sum())}")

    # ----------------------------------------------------------------------
    # 4. Same start state on CPU MuJoCo (float64), world 0 (slide 7)
    # ----------------------------------------------------------------------
    d_cpu = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d_cpu, m.key("home").id)
    d_cpu.ctrl[:] = d_cpu.qpos[7:]
    d_cpu.qpos[:] = np.asarray(jax.vmap(lambda k: dx.qpos + 0.01 *
                               jax.random.normal(k, dx.qpos.shape))(keys)[0])
    for _ in range(args.steps):
        mujoco.mj_step(m, d_cpu)
    diff = np.abs(np.asarray(batch.qpos[0]) - d_cpu.qpos)
    print(f"\nWorld 0 vs CPU MuJoCo after {args.steps} steps: "
          f"max |qpos difference| = {diff.max():.2e}")
    print(f"  torso height: MJX {float(batch.qpos[0, 2]):.5f} m, "
          f"CPU {d_cpu.qpos[2]:.5f} m")
    print("Small differences come from float32 vs float64 and solver details;"
          "\nthey grow in chaotic motion. CPU MuJoCo is the reference.")

    if not args.no_window:
        print("\nOpening the viewer: the batch, live (close it to exit).")
        show_viewer(m, mx, dx, step, keys, args)


# ==========================================================================
# Viewer: several members of the batch side by side
# ==========================================================================
N_SHOW = 9                     # robots drawn (copied to the host each frame)
SPACING = 0.9                  # [m] between drawn robots


def show_viewer(m, mx, dx, step, keys, args):
    import mujoco.viewer

    n_show = min(N_SHOW, args.batch)
    offsets = vis.grid_offsets(n_show, SPACING)
    centre = np.mean(offsets, axis=0)

    def start_qpos():
        """Batch start states with visible differences (viewer only)."""
        def one(k):
            k1, k2 = jax.random.split(k)
            noise = 0.15 * jax.random.normal(k1, dx.qpos.shape)
            noise = noise.at[:7].set(0.0)                  # joints only
            drop = jax.random.uniform(k2, (), minval=0.0, maxval=0.15)
            return dx.qpos.at[2].add(drop) + noise
        return jax.vmap(one)(keys)

    def reset():
        q0 = start_qpos()
        b = jax.vmap(lambda q: dx.replace(qpos=q))(q0)
        cpu = mujoco.MjData(m)                         # float64 reference
        mujoco.mj_resetDataKeyframe(m, cpu, m.key("home").id)
        cpu.ctrl[:] = cpu.qpos[7:]
        cpu.qpos[:] = np.asarray(q0[0])
        mujoco.mj_forward(m, cpu)
        return b, cpu

    datas = [mujoco.MjData(m) for _ in range(n_show)]
    batch, cpu = reset()
    keys_ = vis.Keys()
    colors = vis.PALETTE[:4]
    fig = vis.make_figure("torso height [m]", yrange=[0.0, 0.5], lines=[
        (f"MJX robot {k}", colors[k]) for k in range(min(4, n_show))] +
        [("CPU float64 (robot 0)", (1.0, 0.8, 0.2))])
    n_steps, t_step, diff = 0, 0.0, 0.0
    steps_per_frame = 4                   # 4 x 4 ms = 16 ms per frame

    with mujoco.viewer.launch_passive(m, datas[0], key_callback=keys_,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.6, -35, 120
        v.cam.lookat[:] = centre + [0, 0, 0.2]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys_.take_reset():
                batch, cpu = reset()
                n_steps, t_step = 0, 0.0
                vis.clear(fig)
            n = keys_.n_steps(steps_per_frame)
            if n:
                t0 = time.perf_counter()
                for _ in range(n):
                    batch = step(mx, batch)          # the whole batch
                jax.block_until_ready(batch)
                t_step += time.perf_counter() - t0
                for _ in range(n):
                    mujoco.mj_step(m, cpu)
                n_steps += n
            # ONE host copy per frame, only of the robots we draw (slide 34)
            q = np.asarray(batch.qpos[:n_show])
            z_all = np.asarray(batch.qpos[:, 2])
            diff = np.abs(q[0] - cpu.qpos).max()
            t = n_steps * m.opt.timestep
            if n:
                for k in range(min(4, n_show)):
                    vis.add_point(fig, k, t, q[k, 2])
                vis.add_point(fig, 4, t, cpu.qpos[2])
                vis.scroll_x(fig, t, 4.0)

            with v.lock():
                for k, dk in enumerate(datas):
                    dk.qpos[:] = q[k]
                    mujoco.mj_forward(m, dk)
                v.user_scn.ngeom = 0
                for k in range(1, n_show):
                    vis.add_world(v.user_scn, m, datas[k], v.opt, v.perturb,
                                  offsets[k])
                vis.add_world(v.user_scn, m, cpu, v.opt, v.perturb,
                              offsets[0], rgba=(1.0, 0.8, 0.2, 0.35))
                for k in range(n_show):
                    vis.add_label(v.user_scn, offsets[k] + q[k, :3] * [1, 1, 0]
                                  + [0, 0, 0.42], f"robot {k}")
            v.sync()

            sps = n_steps * args.batch / t_step if t_step > 0 else 0.0
            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT,
                 "jit(vmap(mjx.step))\nbatch\nshown\nsteps\nsimulated\n"
                 "throughput\ntorso z, all robots\nrobot 0 vs CPU",
                 f"impl = {args.impl}, JAX on {jax.devices()[0].platform}\n"
                 f"{args.batch} robots, one call steps them all\n"
                 f"robots 0-{n_show - 1} (qpos copied to the host)\n"
                 f"{n_steps}\n{t:.2f} s\n{sps:,.0f} robot-steps/s\n"
                 f"min {np.nanmin(z_all):.3f} / mean {np.nanmean(z_all):.3f}"
                 f" / max {np.nanmax(z_all):.3f} m\n"
                 f"max |qpos diff| {diff:.1e} (gold ghost)"),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(keys_)),
            ], [fig])
            vis.pace(frame_start, steps_per_frame * m.opt.timestep)


if __name__ == "__main__":
    main()
