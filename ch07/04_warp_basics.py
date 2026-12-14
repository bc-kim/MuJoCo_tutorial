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

Run:   python 04_warp_basics.py
       python 04_warp_basics.py --nworld 16384
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

wp.config.quiet = True                  # no Warp start-up banner
wp.config.log_level = wp.LOG_WARNING    # no per-kernel compile messages

HUMANOID = Path(mjw.__file__).parent / "test_data" / "humanoid" / \
    "humanoid.xml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nworld", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1000)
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


if __name__ == "__main__":
    main()
