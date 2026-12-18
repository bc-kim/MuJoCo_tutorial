"""Lecture 7, slides 8, 22 and 36: Demo 1, throughput from 1 to 65,536 robots.

Same model everywhere: the Go1 quadruped as used in MuJoCo Playground
(feet-only collisions), with random actions around the standing pose.
Back ends measured:

  CPU MuJoCo, 1 thread      mujoco.rollout, one thread (C loop, no Python)
  CPU MuJoCo, N threads     mujoco.rollout with one thread per CPU core
                            (the fair CPU baseline from the speaker notes)
  MuJoCo Warp, GPU          mjw.step captured in a CUDA graph
  MJX (JAX)                 jit(vmap(mjx.step)); on Windows JAX runs on the
                            CPU, so this column is 'MJX on CPU'. On Linux or
                            WSL2 with jax[cuda12]/jax[cuda13] it is MJX on GPU.

The first (compiling) call is timed separately, as slide 36 asks.
Throughput = physics steps per second summed over all robots
(sim_dt = 4 ms; Playground's policy runs every 5 physics steps).

At the end a matplotlib window shows the log-log chart (steps/s against
the number of environments, with the GPU/CPU crossover marked) and the
speed-up over one CPU thread. Saved to outputs/throughput.png and .csv.
The window opens only after all measurements, so it never disturbs them.

Run:   python 05_throughput.py                 (about 2-3 minutes)
       python 05_throughput.py --no-mjx        (skip the slow MJX-on-CPU column)
       python 05_throughput.py --max-envs 512  (quick check: sizes up to 512)
       python 05_throughput.py --no-window     (terminal + saved files only)
"""

import argparse
import csv
import os
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from mujoco import rollout

from go1 import load_go1_mjx

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

SIZES = [1, 8, 64, 512, 4096, 16384, 65536]
ACTION_SCALE = 0.5            # Playground Go1: target = home + 0.5 * action


def initial_states(m, n, rng):
    """n full-physics states near the 'home' pose (small joint noise)."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, state, spec)
    states = np.tile(state, (n, 1))
    # FULLPHYSICS = [time, qpos, qvel, act, ...]: qpos starts at index 1.
    states[:, 1 + 7:1 + m.nq] += 0.05 * rng.standard_normal((n, m.nq - 7))
    return states


# --------------------------------------------------------------------------
# CPU MuJoCo with mujoco.rollout
# --------------------------------------------------------------------------
def bench_cpu(m, n, nthread, budget, rng):
    nstep = int(np.clip(budget // n, 10, 1000))
    home = m.key("home").qpos[7:]
    ctrl = home + ACTION_SCALE * rng.uniform(-1, 1, (n, nstep, m.nu))
    x0 = initial_states(m, n, rng)
    datas = [mujoco.MjData(m) for _ in range(nthread)]
    rollout.rollout(m, datas, x0[:1], ctrl[:1, :2])         # warm-up
    t0 = time.perf_counter()
    rollout.rollout(m, datas, x0, ctrl)
    return n * nstep / (time.perf_counter() - t0)


# --------------------------------------------------------------------------
# MuJoCo Warp on the GPU
# --------------------------------------------------------------------------
def bench_warp(m, n, budget, rng):
    import mujoco_warp as mjw
    import warp as wp

    @wp.kernel
    def random_ctrl(seed: wp.array(dtype=int), home: wp.array(dtype=float),
                    scale: float, ctrl: wp.array2d(dtype=float)):
        w, j = wp.tid()
        nu = ctrl.shape[1]
        s = wp.rand_init(seed[0], w * nu + j)
        ctrl[w, j] = home[j] + scale * (2.0 * wp.randf(s) - 1.0)

    @wp.kernel
    def bump(seed: wp.array(dtype=int)):
        seed[0] = seed[0] + 1

    mw = mjw.put_model(m)
    # Playground's Go1 uses opt.iterations = 1 on purpose: silence the
    # 'iterations limit reached' warning, keep buffer-overflow warnings.
    mw.opt.warn_overflow = int(mjw.OverflowType.ALL
                               & ~mjw.OverflowType.ITERATIONS
                               & ~mjw.OverflowType.LS_ITERATIONS)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    dw = mjw.put_data(m, d, nworld=n, nconmax=8, njmax=40)
    x0 = initial_states(m, n, rng)
    dw.qpos.assign(x0[:, 1:1 + m.nq].astype(np.float32))
    seed = wp.zeros(1, dtype=int)
    home = wp.array(m.key("home").qpos[7:].astype(np.float32))

    def one_step():
        wp.launch(random_ctrl, dim=(n, m.nu),
                  inputs=[seed, home, ACTION_SCALE, dw.ctrl])
        wp.launch(bump, dim=1, inputs=[seed])
        mjw.step(mw, dw)

    t0 = time.perf_counter()
    one_step()                                    # compile + first step
    with wp.ScopedCapture() as cap:               # record one step
        one_step()
    wp.synchronize()
    t_first = time.perf_counter() - t0

    nstep = int(np.clip(budget // n, 100, 2000))
    t0 = time.perf_counter()
    for _ in range(nstep):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    sps = n * nstep / (time.perf_counter() - t0)
    ok = not np.isnan(dw.qpos.numpy()).any()
    return sps, t_first, ok


# --------------------------------------------------------------------------
# MJX (JAX): GPU on Linux, CPU on Windows
# --------------------------------------------------------------------------
def bench_mjx(m, n, budget, rng):
    import jax
    from mujoco import mjx

    mx = mjx.put_model(m)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    dx = mjx.put_data(m, d)
    x0 = initial_states(m, n, rng)
    batch = jax.vmap(lambda q: dx.replace(qpos=q))(
        jax.numpy.asarray(x0[:, 1:1 + m.nq], dtype=jax.numpy.float32))
    home = jax.numpy.asarray(m.key("home").qpos[7:])

    @jax.jit
    def step(batch, key):
        a = jax.random.uniform(key, (n, m.nu), minval=-1, maxval=1)
        batch = batch.replace(ctrl=home + ACTION_SCALE * a)
        return jax.vmap(mjx.step, in_axes=(None, 0))(mx, batch)

    key = jax.random.PRNGKey(0)
    t0 = time.perf_counter()
    batch = jax.block_until_ready(step(batch, key))        # compile
    t_first = time.perf_counter() - t0
    nstep = int(np.clip(budget // n, 5, 200))
    keys = jax.random.split(key, nstep)
    t0 = time.perf_counter()
    for k in keys:
        batch = step(batch, k)
    jax.block_until_ready(batch)
    return n * nstep / (time.perf_counter() - t0), t_first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mjx", action="store_true")
    parser.add_argument("--mjx-max", type=int, default=4096,
                        help="largest MJX batch (JAX on CPU is slow)")
    parser.add_argument("--max-envs", type=int, default=SIZES[-1],
                        help="largest number of environments to measure")
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--show", action="store_true",
                        help="(default now; kept for old command lines)")
    args = parser.parse_args()
    sizes = [n for n in SIZES if n <= args.max_envs]
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import warp as wp

    wp.config.quiet = True
    wp.config.log_level = wp.LOG_WARNING
    wp.init()

    m = load_go1_mjx()
    rng = np.random.default_rng(0)
    ncpu = os.cpu_count()
    gpu = wp.get_device("cuda:0").name if wp.is_cuda_available() else "none"
    mjx_label = "MJX"
    if not args.no_mjx:
        import jax
        mjx_label = f"MJX (JAX on {jax.devices()[0].platform.upper()})"
    print(f"Go1 (Playground, feet-only): nq = {m.nq}, nu = {m.nu}, "
          f"h = {m.opt.timestep} s")
    print(f"CPU: {ncpu} logical cores   GPU: {gpu}")
    print("Other programs on this machine add noise: run twice to compare.\n")

    cols = ["CPU 1 thread", f"CPU {ncpu} threads", "Warp GPU", mjx_label]
    results = {c: {} for c in cols}
    first = {"Warp GPU": {}, mjx_label: {}}
    hdr = f"{'envs':>6} | " + " | ".join(f"{c:>20}" for c in cols)
    print(hdr + "\n" + "-" * len(hdr))
    for n in sizes:
        results[cols[0]][n] = bench_cpu(m, n, 1, 100_000, rng)
        results[cols[1]][n] = bench_cpu(m, n, ncpu, 1_000_000, rng)
        if wp.is_cuda_available():
            sps, tf, ok = bench_warp(m, n, 20_000_000, rng)
            results["Warp GPU"][n] = sps
            first["Warp GPU"][n] = tf
            if not ok:
                print(f"  warning: NaN in Warp worlds at n = {n}")
        if not args.no_mjx and n <= args.mjx_max:
            sps, tf = bench_mjx(m, n, 20_000, rng)
            results[mjx_label][n] = sps
            first[mjx_label][n] = tf
        print(f"{n:6d} | " + " | ".join(
            f"{results[c][n]:20,.0f}" if n in results[c] else f"{'-':>20}"
            for c in cols))

    print("\nFirst (compiling) call, not included above [s]:")
    for c, v in first.items():
        if v:
            print(f"  {c:22s} " + ", ".join(f"n={n}: {t:.2f}"
                                           for n, t in v.items()))
    print("  (Warp caches compiled kernels on disk: the very first run of a "
          "new model is longer.)")

    # Where does the GPU overtake the multi-threaded CPU?
    if results["Warp GPU"]:
        cross = [n for n in sizes if results["Warp GPU"][n] >
                 results[cols[1]][n]]
        print(f"\nWarp GPU beats {ncpu}-thread CPU from "
              f"{cross[0] if cross else 'never'} environments on.")
        best = max(results["Warp GPU"].values())
        print(f"Peak GPU: {best:,.0f} steps/s = "
              f"{best * m.opt.timestep / 3600:,.0f} hours of robot time "
              f"per second")

    with open(OUT / "throughput.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["envs"] + cols)
        for n in sizes:
            w.writerow([n] + [f"{results[c].get(n, float('nan')):.0f}"
                              for c in cols])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    base = results[cols[0]]
    for c, style in zip(cols, ["o-", "s-", "^-", "d--"]):
        if results[c]:
            ns = sorted(results[c])
            ax.loglog(ns, [results[c][n] for n in ns], style, label=c)
            ax2.loglog(ns, [results[c][n] / base[n] for n in ns], style,
                       label=c)
    ax.set(xlabel="parallel environments", ylabel="total steps per second",
           title=f"Go1 throughput (GPU: {gpu})")
    if results["Warp GPU"] and cross:
        n0 = cross[0]
        ax.axvline(n0, color="gray", lw=1, ls=":")
        ax.annotate(f"GPU overtakes {ncpu} CPU threads\nat {n0:,} envs",
                    (n0, results["Warp GPU"][n0]), xytext=(15, -75),
                    textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="gray"))
        nb = max(results["Warp GPU"], key=results["Warp GPU"].get)
        ax.annotate(f"peak {best / 1e6:.1f} M steps/s\n= "
                    f"{best * m.opt.timestep / 3600:,.0f} h robot time / s",
                    (nb, best), xytext=(-260, -12),
                    textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="gray"))
    ax2.axhline(1, color="gray", lw=1)
    ax2.set(xlabel="parallel environments",
            ylabel="speed-up over CPU, 1 thread",
            title="Below 1: slower than one CPU core")
    for a in (ax, ax2):
        a.set_xticks(sizes, [f"{n:,}" for n in sizes])
        a.tick_params(axis="x", labelrotation=30)
        a.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    png = OUT / "throughput.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png} and {OUT / 'throughput.csv'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
