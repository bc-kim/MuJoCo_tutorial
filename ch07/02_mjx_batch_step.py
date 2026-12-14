"""Lecture 7, slides 4, 7-8: stepping a batch of Go1 robots with MJX.

The three moves of slide 8:
  1. put the model and one state on the device  (mjx.put_model / put_data)
  2. make a batch of slightly different states  (vmap over random keys)
  3. jit a vmapped step                          (jit(vmap(mjx.step)))
then a check against CPU MuJoCo (slide 4: float32 vs float64).

Platform: on native Windows JAX has no CUDA support, so 'the device' here is
the CPU and the default batch is small (64). On Linux or WSL2 with
`pip install "jax[cuda12]"` (or jax[cuda13]) the same code runs on the GPU;
use --batch 4096 as on the slide.

Model: the slide's "go1/scene.xml" is illustrative. By default this script
uses MuJoCo Playground's MJX-ready Go1 (feet-only collisions). --full uses
the Menagerie Go1 scene.xml, which works but is about 1,000x slower in MJX
(see 03_mjx_slowdowns.py).

--impl warp selects MJX's Warp implementation through the same JAX interface
(slides 7 and 10). It works here too: with CPU-only JAX, Warp runs its CPU
kernels; with GPU JAX on Linux it runs CUDA kernels.

Run:   python 02_mjx_batch_step.py
       python 02_mjx_batch_step.py --impl warp
       python 02_mjx_batch_step.py --batch 4096          (Linux GPU)
"""

import argparse
import time

import jax
import mujoco
import numpy as np
from mujoco import mjx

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
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")

    # ----------------------------------------------------------------------
    # 1. Model and one state on the device (slide 8, first block)
    # ----------------------------------------------------------------------
    m = load_go1_full() if args.full else load_go1_mjx()  # CPU, as usual
    d = mujoco.MjData(m)
    # The slide starts from MjData(m), i.e. qpos0 (straight legs). We start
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
          "(float32: slide 4)")

    # ----------------------------------------------------------------------
    # 2. A batch of slightly different states (slide 8, second block)
    # ----------------------------------------------------------------------
    keys = jax.random.split(jax.random.PRNGKey(0), args.batch)
    batch = jax.vmap(lambda k: dx.replace(
        qpos=dx.qpos + 0.01 * jax.random.normal(k, dx.qpos.shape)))(keys)
    # The noise also touches the quaternion qpos[3:7]; MuJoCo normalises
    # quaternions when it integrates, so a 1 % change is harmless.
    print(f"Batched qpos shape: {batch.qpos.shape}  (batch, nq)")

    # ----------------------------------------------------------------------
    # 3. jit a vmapped step (slide 8, third block)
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

    # Copy to the host (NumPy) once at the end, not every step (slide 18).
    z = np.asarray(batch.qpos[:, 2])
    print(f"After {args.steps} steps ({args.steps * m.opt.timestep:.1f} s "
          f"simulated): torso height min/mean/max = "
          f"{z.min():.3f} / {z.mean():.3f} / {z.max():.3f} m, "
          f"NaN worlds: {int(np.isnan(z).sum())}")

    # ----------------------------------------------------------------------
    # 4. Same start state on CPU MuJoCo (float64), world 0 (slide 4)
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


if __name__ == "__main__":
    main()
