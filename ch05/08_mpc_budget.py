"""Lecture 5, slide 14: why sampling MPC needs a fast simulator.

The slide's budget:  32 candidates x 100 steps (0.5 s at h = 5 ms)
                     x 50 replans per second = 160,000 steps/s

This script measures how many steps per second this computer manages on the
Panda + box scene, with one thread and with several threads, using
mujoco.rollout (rollouts in C++, one MjData per thread: "each planning
thread gets its own mjData", speaker notes). It then works out the
replanning rate the slide's budget would reach here.

Timings depend on the machine and on what else is running.

Run:   python 08_mpc_budget.py
"""

import os
import time

import mujoco
import numpy as np
from mujoco import rollout

from panda_scene import load_model, reset_home

N_CAND, HORIZON_S, RATE = 32, 0.5, 50


def measure(m, nthread, nstep, repeats=5):
    """Seconds for one planning cycle: N_CAND rollouts of nstep steps."""
    d0 = mujoco.MjData(m)
    reset_home(m, d0)
    nstate = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    x0 = np.zeros(nstate)
    mujoco.mj_getState(m, d0, x0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    x0 = np.tile(x0, (N_CAND, 1))
    # Random joint targets near the current pose, one sequence per candidate.
    rng = np.random.default_rng(0)
    ctrl = np.tile(d0.ctrl, (N_CAND, nstep, 1))
    ctrl[:, :, :7] += 0.1 * rng.standard_normal((N_CAND, 1, 7))
    datas = [mujoco.MjData(m) for _ in range(nthread)]
    rollout.rollout(m, datas, x0, ctrl)                 # warm-up
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        rollout.rollout(m, datas, x0, ctrl)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    print("=== Slide 14 arithmetic ===")
    h = 0.005
    nstep = int(round(HORIZON_S / h))
    per_plan = N_CAND * nstep
    print(f"{N_CAND} candidates x {nstep} steps = {per_plan:,} steps per plan")
    print(f"x {RATE} Hz = {per_plan * RATE:,} steps/s needed")

    ncpu = os.cpu_count()
    threads = sorted({1, 4, 8, min(16, ncpu)})
    for h in (0.005, 0.002, 0.01):
        m = load_model(timestep=h)
        nstep = int(round(HORIZON_S / h))
        print(f"\n=== Panda + box, h = {h * 1e3:.0f} ms: {N_CAND} x {nstep} "
              f"steps per plan ===")
        print(f"{'threads':>7} {'time per plan':>14} {'steps/s':>12} "
              f"{'max replan rate':>16}")
        for n in threads:
            t = measure(m, n, nstep)
            sps = N_CAND * nstep / t
            print(f"{n:7d} {t * 1e3:11.1f} ms {sps:12,.0f} {1 / t:13.0f} Hz")
    print(f"\n({ncpu} logical CPUs; other programs were running, so the")
    print("numbers are noisy.) A finer step (2 ms) needs 2.5x more steps for")
    print("the same 0.5 s horizon; a coarser planner step (10 ms) halves the")
    print("work, trading accuracy for more samples or a higher rate.")


if __name__ == "__main__":
    main()
