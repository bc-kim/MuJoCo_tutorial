"""Lecture 5, slide 14: why sampling MPC needs a fast simulator.

The slide's budget:  32 candidates x 100 steps (0.5 s at h = 5 ms)
                     x 50 replans per second = 160,000 steps/s

This script measures how many steps per second this computer manages on the
Panda + box scene, with one thread and with several threads, using
mujoco.rollout (rollouts in C++, one MjData per thread: "each planning
thread gets its own mjData", speaker notes). It then works out the
replanning rate the slide's budget would reach here.

Timings depend on the machine and on what else is running.

After the table, a matplotlib window shows the same numbers against the
slide's budget (also saved to outputs/mpc_budget.png): steps per second
vs threads, with the 160,000 steps/s line, and the time per plan vs
threads, with the 20 ms a 50 Hz replanning loop allows.

Run:   python 08_mpc_budget.py
       python 08_mpc_budget.py --no-window    (terminal and PNG only)
"""

import argparse
import os
import time

import mujoco
import numpy as np
from mujoco import rollout

from panda_scene import OUT, load_model, reset_home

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only, no window")
    args = parser.parse_args()

    print("=== Slide 14 arithmetic ===")
    h = 0.005
    nstep = int(round(HORIZON_S / h))
    per_plan = N_CAND * nstep
    print(f"{N_CAND} candidates x {nstep} steps = {per_plan:,} steps per plan")
    print(f"x {RATE} Hz = {per_plan * RATE:,} steps/s needed")

    ncpu = os.cpu_count()
    threads = sorted({1, 4, 8, min(16, ncpu)})
    results = {}                         # h -> list of seconds per plan
    for h in (0.005, 0.002, 0.01):
        m = load_model(timestep=h)
        nstep = int(round(HORIZON_S / h))
        print(f"\n=== Panda + box, h = {h * 1e3:.0f} ms: {N_CAND} x {nstep} "
              f"steps per plan ===")
        print(f"{'threads':>7} {'time per plan':>14} {'steps/s':>12} "
              f"{'max replan rate':>16}")
        results[h] = []
        for n in threads:
            t = measure(m, n, nstep)
            results[h].append(t)
            sps = N_CAND * nstep / t
            print(f"{n:7d} {t * 1e3:11.1f} ms {sps:12,.0f} {1 / t:13.0f} Hz")
    print(f"\n({ncpu} logical CPUs; other programs were running, so the")
    print("numbers are noisy.) A finer step (2 ms) needs 2.5x more steps for")
    print("the same 0.5 s horizon; a coarser planner step (10 ms) halves the")
    print("work, trading accuracy for more samples or a higher rate.")
    plot(threads, results, ncpu, show=not args.no_window)


def plot(threads, results, ncpu, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for h, times in results.items():
        nstep = int(round(HORIZON_S / h))
        sps = [N_CAND * nstep / t for t in times]
        label = f"h = {h * 1e3:.0f} ms ({N_CAND} x {nstep} steps)"
        ax1.plot(threads, sps, "o-", label=label)
        ax2.plot(threads, [t * 1e3 for t in times], "o-", label=label)
    need = N_CAND * int(round(HORIZON_S / 0.005)) * RATE
    ax1.axhline(need, color="k", ls="--", lw=1)
    ax1.text(threads[0], need * 1.1, f"slide budget {need:,} steps/s",
             fontsize=9)
    ax1.set(xlabel="threads", ylabel="simulation steps per second",
            yscale="log", title="Throughput of mujoco.rollout (Panda + box)")
    ax2.axhline(1e3 / RATE, color="k", ls="--", lw=1)
    ax2.text(threads[-1], 1e3 / RATE * 1.05,
             f"{1e3 / RATE:.0f} ms = {RATE} Hz replanning", ha="right",
             fontsize=9)
    ax2.set(xlabel="threads", ylabel="time per plan [ms]", ylim=(0, None),
            title=f"One plan: {N_CAND} rollouts over {HORIZON_S} s")
    ax1.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in (ax1, ax2):
        ax.set_xticks(threads)
        ax.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(f"Slide 14: is the simulator fast enough? ({ncpu} logical "
                 "CPUs, noisy timings)", fontsize=10)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    png = OUT / "mpc_budget.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
