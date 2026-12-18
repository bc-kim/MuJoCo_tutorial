"""Lecture 8, slide 28: MPM resolution: what a finer grid buys and costs.

Slide 27 lists particle density and substeps as Genesis' main knobs. In MPM
both follow from one choice, the grid cell dx:

  particles   a fixed number per cell (here 2 x 2), so ~1/dx^2 in 2D, 1/dx^3 in 3D
  time step   an elastic wave must not cross a cell in one step (as for Flex,
              slide 11): dt ~ dx / c, so ~1/dx steps per simulated second
  cost        particles x steps: ~1/dx^3 in 2D, ~1/dx^4 in 3D,
              i.e. halving dx costs 8x in 2D and 16x in 3D

Test with mpm2d.py: a rigid pad 16 cm wide, moved by script and coupled
through the grid (grid nodes inside it move with it), starts 1 cm above an
elastic block (30 x 15 cm, young 2e5 Pa) resting on the floor, moves down
4 cm at 0.1 m/s (3 cm into the block), then holds for 0.2 s. Grids of 32, 64 and 128 cells per metre side
(dx = 31, 16, 8 mm), dt = 0.4, 0.2, 0.1 ms. Measured: the pad force against
its depth, and the CPU time per simulated second.

Printed: the table. Saved: outputs/16_mpm_resolution.png. Then the plot window.

Run:   python 16_mpm_resolution.py
       python 16_mpm_resolution.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np

import mpm2d

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

GRIDS = [32, 64, 128]
V_PAD, T_PRESS, T_HOLD = 0.1, 0.4, 0.2


def press(n_grid):
    sim = mpm2d.MPM2D(n_grid=n_grid, dt=1e-4 * 128 / n_grid, E=2e5)
    floor = sim.wall * sim.dx
    sim.add_block((0.35, floor), (0.65, floor + 0.15), mpm2d.ELASTIC)
    sim.run(0.3)                                      # settle under gravity
    mid = np.abs(sim.x[:, 0] - 0.5) < 0.04
    top = sim.x[mid, 1].max() + 0.25 * sim.dx         # block surface
    sim.set_pad((0.42, top + 0.01), (0.58, top + 0.06), (0.0, -V_PAD))
    depth, force = [], []
    acc, k = np.zeros(2), 0
    start = time.perf_counter()
    steps = int(round((T_PRESS + T_HOLD) / sim.dt))
    for s in range(steps):
        if s == int(round(T_PRESS / sim.dt)):
            sim.pad["v"][:] = 0.0
        sim.step()
        acc += sim.pad_force
        k += 1
        if k == int(round(0.005 / sim.dt)):           # 5 ms averages
            depth.append(top - sim.pad["lo"][1])
            force.append(acc[1] / k)
            acc, k = np.zeros(2), 0
    cpu = (time.perf_counter() - start) / (T_PRESS + T_HOLD)
    return sim, np.array(depth), np.array(force), cpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("  grid      dx      dt       particles   pad force at 3 cm   CPU s per sim s")
    runs = {}
    for n in GRIDS:
        sim, depth, force, cpu = press(n)
        hold = force[depth >= 0.0299][-int(T_HOLD / 0.005):].mean()
        runs[n] = (sim, depth, force, cpu, hold)
        print(f"  {n:3d}^2   {1000 / n:5.1f} mm  {sim.dt * 1e3:.1f} ms   {len(sim.x):6d}"
              f"         {hold / 1e3:5.2f} kN/m          {cpu:6.2f}")
    f = [runs[n][4] for n in GRIDS]
    c = [runs[n][3] for n in GRIDS]
    print(f"\n  force at 3 cm: {f[0] / 1e3:.2f} -> {f[1] / 1e3:.2f} -> {f[2] / 1e3:.2f} kN/m: "
          f"still {100 * (f[2] / f[1] - 1):.0f} % higher from 64 to 128, not converged")
    print(f"  cost per halving of dx: {c[1] / c[0]:.1f}x and {c[2] / c[1]:.1f}x here "
          "(theory 8x in 2D, 16x in 3D; NumPy overhead hides it on small grids)")
    print("  The pad force drives the grasp; a coarse grid makes the object feel softer.")

    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw={"width_ratios": [1.3, 1]})
    cols = ["#9DB4C8", "#5B8BD0", "#2E4E3F"]
    for n, col in zip(GRIDS, cols):
        sim, depth, force, cpu, hold = runs[n]
        press_part = depth <= 0.03 + 1e-9
        ax[0].plot(depth[press_part] * 100, force[press_part] / 1e3, color=col,
                   label=f"{n} cells/m (dx {1000 / n:.0f} mm)")
    ax[0].set(xlabel="pad depth [cm]", ylabel="pad force [kN per m]",
              title="Pad force against depth", xlim=(0, 3.1))
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].loglog(GRIDS, c, "o-", color="#2E4E3F", label="measured (NumPy, this CPU)")
    ax[1].loglog(GRIDS, c[-1] * (np.array(GRIDS) / GRIDS[-1]) ** 3, "k:", lw=1,
                 label="~ (1/dx)^3, 2D theory")
    ax[1].set(xlabel="cells per metre", ylabel="CPU s per simulated s", title="Cost")
    ax[1].set_xticks(GRIDS, [str(g) for g in GRIDS])
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].legend(fontsize=8)
    ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "16_mpm_resolution.png", dpi=150)
    print(f"\nSaved {OUT / '16_mpm_resolution.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
