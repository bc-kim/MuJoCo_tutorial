"""Lecture 1, slide 21: demo, the falling box against the analytic answer.

    z(t) = z0 - 1/2 g t^2       (valid until the box touches the floor)

Three experiments from the slide:
  1. Change gravity       Earth (9.81) and Moon (1.62): fall time vs formula
  2. Change the time step h = 0.002 s and h = 0.02 s: height error and impact
  3. Real-time factor     simulated time / wall-clock time, as h changes

Run:   python 05_analytic_check.py           (saves a plot to outputs/)
       python 05_analytic_check.py --show    (also opens the plot window)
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

Z0 = 1.0          # initial height of the box centre [m]
HALF = 0.1        # box half-size: the box touches the floor at z = HALF
T_END = 1.5       # simulated time per run [s]


def simulate(g: float, h: float, t_end: float = T_END):
    """Drop the box under gravity g with time step h. Returns t, z arrays."""
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.gravity[:] = [0, 0, -g]
    m.opt.timestep = h
    d = mujoco.MjData(m)

    ts, zs = [d.time], [d.qpos[2]]
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        zs.append(d.qpos[2])
    return np.array(ts), np.array(zs)


def first_contact_time(t, z):
    """First time the box centre reaches z = HALF (bottom face meets floor)."""
    idx = np.argmax(z <= HALF)
    return t[idx] if z[idx] <= HALF else np.nan


def realtime_factor(h: float, t_end: float = 5.0) -> float:
    """Simulated seconds per wall-clock second, without any rendering."""
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.timestep = h
    d = mujoco.MjData(m)
    start = time.perf_counter()
    while d.time < t_end:
        mujoco.mj_step(m, d)
    return d.time / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Change gravity: compare the fall time with the formula
    # ----------------------------------------------------------------------
    print("=== 1. Change gravity (h = 0.002 s) ===")
    print(f"{'':6} {'g [m/s^2]':>9} {'formula [s]':>11} {'simulated [s]':>13}")
    for name, g in [("Earth", 9.81), ("Moon", 1.62)]:
        t, z = simulate(g, 0.002, t_end=2.0)
        t_formula = np.sqrt(2 * (Z0 - HALF) / g)   # solve z(t) = HALF
        print(f"{name:6} {g:9.2f} {t_formula:11.4f} "
              f"{first_contact_time(t, z):13.4f}")

    # ----------------------------------------------------------------------
    # 2. Change the time step: height error before impact, and the impact
    # ----------------------------------------------------------------------
    print("\n=== 2. Change the time step (Earth gravity) ===")
    g = 9.81
    t_check = 0.4                                   # still in free fall
    runs = {}
    for h in [0.002, 0.02]:
        t, z = simulate(g, h)
        runs[h] = (t, z)
        i = np.argmin(np.abs(t - t_check))
        err = z[i] - (Z0 - 0.5 * g * t[i] ** 2)
        # Semi-implicit Euler under constant gravity gives exactly
        #   z_n = z0 - 1/2 g t^2 - 1/2 g h t
        # so the error grows linearly with h. The run confirms it.
        predicted = -0.5 * g * h * t[i]
        penetration = HALF - z.min()                # how far into the floor
        print(f"h = {h:5.3f} s | error at t = {t[i]:.2f} s: {err * 1e3:7.2f} mm"
              f" (theory {predicted * 1e3:7.2f} mm)"
              f" | max penetration {penetration * 1e3:6.2f} mm"
              f" | rest height {z[-1]:.4f} m")
    print("Free fall: the error is 10x larger with the 10x larger step.")
    print("Impact: with the small step the soft contact sinks in and springs")
    print("back; with the large step the box stops within a single step.")
    print("The contact behaviour depends on h. Lecture 3 tunes it (solref).")

    # ----------------------------------------------------------------------
    # 3. Real-time factor
    # ----------------------------------------------------------------------
    print("\n=== 3. Real-time factor (no rendering) ===")
    for h in [0.002, 0.02]:
        print(f"h = {h:5.3f} s: {realtime_factor(h):10.0f} x real time")
    print("A 10x larger step needs 10x fewer steps per simulated second.")

    # ----------------------------------------------------------------------
    # Plot: simulated height against the formula
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    t_fine = np.linspace(0, T_END, 500)
    z_formula = Z0 - 0.5 * g * t_fine ** 2
    ax1.plot(t_fine, z_formula, "k--", lw=1, label="formula $z_0 - gt^2/2$")
    for h, style in [(0.002, "-"), (0.02, "o-")]:
        t, z = runs[h]
        ax1.plot(t, z, style, ms=3, label=f"MuJoCo, h = {h} s")
    ax1.axhline(HALF, color="gray", lw=0.8)
    ax1.text(T_END, HALF + 0.02, "floor contact (z = 0.1 m)", color="gray",
             ha="right")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set(xlabel="time [s]", ylabel="box centre height z [m]",
            title="Falling box: simulation vs formula")
    ax1.legend()

    # Zoom on the impact: soft contact and the effect of the time step
    for h, style in [(0.002, "-"), (0.02, "o-")]:
        t, z = runs[h]
        ax2.plot(t, (z - HALF) * 1e3, style, ms=3, label=f"h = {h} s")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_xlim(0.35, 0.8)
    ax2.set_ylim(-60, 60)
    ax2.set(xlabel="time [s]", ylabel="height above contact [mm]",
            title="Impact (zoom)")
    ax2.legend()

    fig.tight_layout()
    png = OUT / "analytic_check.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
