"""Lecture 8, slide 11: stiffness sets the time step of an explicit integrator.

Slide 9 showed the sponge blowing up with Euler at 2 ms. How small
must the step be, and why? An explicit integrator is stable only while the
step is shorter than the time an elastic wave needs to cross one element:

    h_crit ~ dx / c,   c = sqrt(E / rho)   (the wave speed of the material)

so h_crit halves when the elements get half as long, and drops by sqrt(10)
for every factor 10 in Young's modulus. Here, for the sponge of slide 9
(10 cm cube, 0.2 kg, poisson 0.3, no damping so only stiffness counts):

  1. h_crit of Euler, found by bisection, for young 5e3 ... 1.5e6 Pa and
     three resolutions (4, 6 and 8 points per side)
  2. what it costs: CPU time per simulated second for Euler at 90 % of its
     largest stable step and for integrator="discrete" at 2 ms, for the soft
     sponge without and with the slide's damping (0.002), and a stiff one

A run counts as stable if no vertex speed exceeds 50 m/s within 0.15 s of
free fall (with 0.1 mm of random noise on the start positions).

Printed: the table of h_crit and the costs. Saved: outputs/10_flex_timestep.png.
Then the plot window.

Run:   python 10_flex_timestep.py
       python 10_flex_timestep.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = (HERE / "sponge.xml").read_text()

SIDE, MASS = 0.10, 0.2
RHO = MASS / SIDE ** 3                      # 200 kg/m^3
YOUNGS = [5e3, 1.5e4, 5e4, 1.5e5, 5e5, 1.5e6]
COUNTS = [4, 6, 8]


def model(young, count=6, integrator="Euler", h=0.002, damping=1e-7):
    sp = SIDE / (count - 1)
    xml = (XML.replace('young="5e4"', f'young="{young:g}"')
              .replace('damping="0.002"', f'damping="{damping:g}"')
              .replace('count="6 6 6" spacing=".02 .02 .02"',
                       f'count="{count} {count} {count}" spacing="{sp} {sp} {sp}"')
              .replace('<option integrator="discrete"/>',
                       f'<option integrator="{integrator}" timestep="{h}"/>'))
    return mujoco.MjModel.from_xml_string(xml)


def stable(young, h, count, t_end=0.15, damping=1e-7):
    m = model(young, count, "Euler", h, damping)
    d = mujoco.MjData(m)
    d.qpos[:] = 1e-4 * np.random.default_rng(0).standard_normal(m.nq)
    for _ in range(int(t_end / h)):
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qvel).all() or np.abs(d.qvel).max() > 50:
            return False
    return True


def h_crit(young, count, damping=1e-7):
    lo, hi = 1e-6, 4e-3
    if stable(young, hi, count, damping=damping):
        return hi
    for _ in range(14):                      # bisection in log h: ~1 %
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if stable(young, mid, count, damping=damping) else (lo, mid)
    return lo


def cost(m, t_sim=0.3):
    """CPU seconds per simulated second (free fall, then landing)."""
    d = mujoco.MjData(m)
    start = time.perf_counter()
    while d.time < t_sim - 1e-12:
        mujoco.mj_step(m, d)
    ok = np.isfinite(d.qvel).all() and np.abs(d.qvel).max() < 50
    return (time.perf_counter() - start) / t_sim, ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=== 1. Largest stable Euler step (no damping) ===")
    print("  young [Pa]  wave speed c   " + "   ".join(f"{c} pts (dx {SIDE / (c - 1) * 100:.1f} cm)"
                                              for c in COUNTS))
    table = {}
    for E in YOUNGS:
        row = [h_crit(E, c) for c in COUNTS]
        table[E] = row
        print(f"  {E:9.3g}   {np.sqrt(E / RHO):6.1f} m/s     "
              + "      ".join(f"{h * 1e3:7.3f} ms     " for h in row))
    h6 = np.array([table[E][1] for E in YOUNGS])
    slope = np.polyfit(np.log(YOUNGS), np.log(h6), 1)[0]
    print(f"\n  slope of log h_crit vs log young (6 points): {slope:.2f}   (theory -0.5)")
    dx6 = SIDE / 5
    ratio = h6 / (dx6 / np.sqrt(np.array(YOUNGS) / RHO))
    print(f"  h_crit / (dx / c) = {ratio.min():.2f} ... {ratio.max():.2f}   (a constant: the wave argument)")
    for E in (5e4,):
        r = table[E]
        print(f"  young 5e4: dx 3.3 / 2.0 / 1.4 cm -> h_crit {r[0] * 1e3:.2f} / {r[1] * 1e3:.2f} / "
              f"{r[2] * 1e3:.2f} ms: finer mesh, smaller step")

    print("\n=== 2. What it costs (6 points per side, CPU time per simulated second) ===")
    costs = {}
    cases = [("soft, no damping", 5e4, 1e-7), ("soft, slide damping", 5e4, 0.002),
             ("stiff, no damping", 1.5e6, 1e-7)]
    for name, E, damp in cases:
        hc = table[E][1] if damp < 1e-6 else h_crit(E, 6, damp)
        h = 0.9 * hc
        c_eu, ok_eu = cost(model(E, 6, "Euler", h, damp))
        c_di, ok_di = cost(model(E, 6, "discrete", 0.002, damp))
        costs[name] = (E, damp, h, c_eu, c_di)
        print(f"  {name:20s} young {E:.2g}, damping {damp:g}: Euler at {h * 1e3:.3f} ms "
              f"({int(round(1 / h))} steps/s): {c_eu:.2f} s ({'stable' if ok_eu else 'UNSTABLE'});"
              f"  discrete at 2 ms (500 steps/s): {c_di:.2f} s ({'stable' if ok_di else 'UNSTABLE'})"
              f"  -> Euler/discrete {c_eu / c_di:.1f}")
    per_eu = costs["soft, no damping"][3] * costs["soft, no damping"][2]
    per_di = costs["soft, no damping"][4] / 500
    print(f"\n  One discrete step costs {per_di / per_eu:.0f}x an Euler step here, but its size does")
    print("  not depend on stiffness or damping: it wins once these force Euler's step down.")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    marks = ["o", "s", "^"]
    for k, c in enumerate(COUNTS):
        hs = [table[E][k] * 1e3 for E in YOUNGS]
        ax[0].loglog(YOUNGS, hs, marks[k] + "-", label=f"Euler, {c} points/side (dx {SIDE / (c - 1) * 100:.1f} cm)")
    E_line = np.array([YOUNGS[0], YOUNGS[-1]])
    ax[0].loglog(E_line, 1e3 * 0.5 * dx6 / np.sqrt(E_line / RHO), "k:", lw=1,
                 label="0.5 dx / c  (6 points/side)")
    ax[0].axhline(2.0, color="#2E4E3F", lw=2, alpha=0.6)
    ax[0].text(1.5e5, 2.35, 'discrete: 2 ms works for all', fontsize=8, color="#2E4E3F")
    ax[0].set(xlabel="young [Pa]", ylabel="largest stable step [ms]",
              title="Explicit Euler: h_crit ~ dx / sqrt(E / rho)")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[0].grid(True, which="both", alpha=0.3)
    labels, eu, di = [], [], []
    for name, (E, damp, h, c_eu, c_di) in costs.items():
        labels.append(f"{name}\n(Euler {h * 1e3:.2f} ms)")
        eu.append(c_eu)
        di.append(c_di)
    xs = np.arange(len(labels))
    ax[1].bar(xs - 0.18, eu, 0.36, color="#C0392B", label="Euler at 90 % of its largest stable step")
    ax[1].bar(xs + 0.18, di, 0.36, color="#2E4E3F", label='discrete at 2 ms')
    for x0, a, b in zip(xs, eu, di):
        ax[1].text(x0 - 0.18, a, f"{a:.2f} s", ha="center", va="bottom", fontsize=8)
        ax[1].text(x0 + 0.18, b, f"{b:.2f} s", ha="center", va="bottom", fontsize=8)
    ax[1].set(xticks=xs, xticklabels=labels, ylabel="CPU s per simulated s",
              title="What the step costs (6 points/side)")
    ax[1].tick_params(axis="x", labelsize=7.5)
    ax[1].set_ylim(0, 1.4 * max(eu + di))
    ax[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "10_flex_timestep.png", dpi=150)
    print(f"\nSaved {OUT / '10_flex_timestep.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
