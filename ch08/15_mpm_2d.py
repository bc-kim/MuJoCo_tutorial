"""Lecture 8, slides 24-25: inside an MPM step, and one code for three materials.

Genesis' MPM solver (slide 23) does not run on this machine, but the method
does: mpm2d.py is a complete 2D material point method in about 150 lines of
NumPy (MLS-MPM, Hu et al. 2018). Here it drops three 22 x 22 cm blocks of
different material from 20 cm above the floor into a 1 m box:

  elastic   corotated elasticity (young 2e5 Pa, poisson 0.2): bounces
  snow      the same elasticity, but the stretch of F is clipped (plastic
            yield) and the material hardens when compressed: it squashes
            and keeps its new shape
  water     no shear stiffness, pressure from the volume change J only:
            it splashes and spreads

The three blocks share the grid, so they also collide with each other, with
no collision detection at all: contact comes for free from the grid.

Part 1 prints what one step does (particles, nodes, transfers) and its cost;
part 2 runs 2 s and prints what each material did.

Saved: outputs/15_mpm_three_materials.mp4 (the drop), 15_mpm_frames.png (four
moments) and 15_mpm_step.png (a sketch of the P2G and G2P transfers).
Then the plot window.

Run:   python 15_mpm_2d.py
       python 15_mpm_2d.py --no-window   (terminal + files only)
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib
import mediapy as media
import numpy as np

import mpm2d

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

N_GRID, DT, T_END, FPS = 64, 2e-4, 2.0, 30
COLORS = {mpm2d.ELASTIC: (217, 115, 26), mpm2d.SNOW: (150, 170, 190), mpm2d.WATER: (40, 110, 200)}


def draw(sim, size=540):
    """Particles as small discs on a white box, uint8 RGB."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (size, size), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    b = sim.wall * sim.dx * size
    dr.rectangle([0, size - b, size, size], fill=(200, 205, 210))
    dr.rectangle([0, 0, b, size], fill=(200, 205, 210))
    dr.rectangle([size - b, 0, size, size], fill=(200, 205, 210))
    r = 2.2
    for (x, y), mat in zip(sim.x * size, sim.mat):
        y = size - y
        dr.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[int(mat)])
    return np.asarray(im)


def sketch(path):
    """P2G and G2P on a few grid cells: one particle and its 3 x 3 nodes."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
    rng = np.random.default_rng(3)
    pts = rng.uniform(0.6, 4.4, (26, 2))
    p = np.array([2.35, 2.6])
    base = np.floor(p - 0.5).astype(int)
    nodes = np.array([[base[0] + i, base[1] + j] for i in range(3) for j in range(3)])
    for k, (title, arrow) in enumerate([("1  P2G: particle -> 9 nodes\nmass, momentum, stress", 1),
                                        ("3  G2P: 9 nodes -> particle\nvelocity, gradient C; then move", -1)]):
        a = ax[k]
        for g in range(6):
            a.axhline(g, color="0.8", lw=0.8)
            a.axvline(g, color="0.8", lw=0.8)
        a.plot(pts[:, 0], pts[:, 1], "o", color="#D9731A", ms=4, alpha=0.5)
        a.plot(*nodes.T, "s", color="#2E4E3F", ms=6)
        a.plot(*p, "o", color="#D9731A", ms=9, mec="k")
        for n in nodes:
            w = np.prod(np.clip(1.5 - np.abs(n - p), 0, None) ** 2 / 2 * 1.3)
            s, e = (p, n) if arrow > 0 else (n, p)
            a.annotate("", e, s, arrowprops=dict(arrowstyle="->", lw=0.6 + 3 * w, color="#2E4E3F"))
        a.set(xlim=(0, 5), ylim=(0, 5), xticks=[], yticks=[], aspect="equal")
        a.set_title(title, fontsize=9)
    fig.text(0.5, 0.02, "2  Grid: velocity = momentum / mass, + gravity, walls, rigid bodies",
             ha="center", fontsize=9, color="#2E4E3F")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = mpm2d.MPM2D(n_grid=N_GRID, dt=DT, E=2e5)
    blocks = {}
    for mat, x0 in [(mpm2d.ELASTIC, 0.08), (mpm2d.SNOW, 0.39), (mpm2d.WATER, 0.66)]:
        blocks[mat] = sim.add_block((x0, 0.25), (x0 + 0.22, 0.47), mat)
    n = len(sim.x)
    floor = sim.wall * sim.dx

    print("=== 1. One MPM step ===")
    print(f"  {n} particles (3 blocks, 2 x 2 per cell), grid {N_GRID} x {N_GRID} = {N_GRID ** 2} nodes, "
          f"cell {sim.dx * 1e3:.1f} mm, dt {DT * 1e3:.1f} ms")
    print(f"  P2G: {n} x 9 = {9 * n} weighted transfers of mass and momentum onto the grid")
    print(f"  grid: velocity = momentum / mass, gravity, walls ({sim.wall} cells)")
    print(f"  G2P: {9 * n} transfers back: each particle's velocity and velocity gradient C")
    c = np.sqrt(2e5 / 1000)
    print(f"  wave speed sqrt(E / rho) = {c:.1f} m/s: dt / (dx / c) = {DT / (sim.dx / c):.2f} "
          "(must stay well below 1)")

    frames, snaps = [], {}
    t_snap = [0.0, 0.3, 0.6, 2.0]
    lowest = {m: [] for m in blocks}
    start = time.perf_counter()

    def record(s):
        frames.append(draw(s))
        for m, sl in blocks.items():
            lowest[m].append(s.x[sl, 1].min())

    record(sim)
    sim.run(T_END, every=1 / FPS, callback=record)
    wall = time.perf_counter() - start
    steps = int(round(T_END / DT))
    print(f"  {steps} steps in {wall:.1f} s (drawing included): {1e3 * wall / steps:.2f} ms per step "
          f"in NumPy on this CPU")

    print("\n=== 2. What each material did (2 s) ===")
    t = np.arange(len(lowest[mpm2d.ELASTIC])) / FPS
    for m, sl in blocks.items():
        x = sim.x[sl]
        J = np.linalg.det(sim.F[sl])
        name = mpm2d.NAMES[m]
        lo, hi = np.percentile(x[:, 0], [5, 95])
        line = (f"  {name:7s} height {100 * (np.percentile(x[:, 1], 95) - floor):5.1f} cm (start 22.0), "
                f"width {100 * (hi - lo):5.1f} cm (5-95 % of particles), "
                f"volume ratio J = {J.mean():.3f}")
        if m == mpm2d.SNOW:
            line += (f", plastic volume change Jp = {sim.Jp[sl].mean():.2f} "
                     f"({100 * (np.abs(sim.Jp[sl] - 1) > 0.01).mean():.0f} % of particles yielded)")
        print(line)
    low = np.array(lowest[mpm2d.ELASTIC])
    hit = np.argmax(low < floor + 0.01)
    bounce = low[hit:].max() - floor
    print(f"  elastic: first floor contact at {t[hit]:.2f} s, then bounces back up to "
          f"{100 * bounce:.1f} cm above the floor")
    print("  Same code for all three: only the stress from F differs (mpm2d.MPM2D.stress)")
    print("  (heights: 95th percentile of the particles, so splashes in the air do not count)")

    media.write_video(OUT / "15_mpm_three_materials.mp4", frames, fps=FPS)
    strip = np.concatenate([frames[min(int(round(ts * FPS)), len(frames) - 1)] for ts in t_snap], 1)
    plt.imsave(OUT / "15_mpm_frames.png", strip)
    sketch(OUT / "15_mpm_step.png")
    print(f"\nSaved {OUT / '15_mpm_three_materials.mp4'}, 15_mpm_frames.png, 15_mpm_step.png")
    if not args.no_window:
        fig, ax = plt.subplots(figsize=(10, 2.8))
        ax.imshow(strip)
        ax.set_xticks([270 + 540 * k for k in range(4)], [f"t = {ts} s" for ts in t_snap])
        ax.set_yticks([])
        plt.show()


if __name__ == "__main__":
    main()
