"""Lecture 3, slides 14-16: the soft contact model, solref and solimp.

Each constraint row aims for a reference acceleration (slide 14)
    a* = -b v - k r          r: violation (penetration < 0), v: its rate
with (slide 15, positive solref = "timeconst dampratio")
    b = 2 / (dmax * timeconst)
    k = d(r) / (dmax^2 * timeconst^2 * dampratio^2)
and d(r) the impedance from solimp = "dmin dmax width midpoint power" (slide 16).

MuJoCo stores, per constraint row i, efc_KBIP[i] = [K, B, d(r), d'(r)] with
k = K * d(r). This script reads those numbers for the Lecture 1 falling box and
checks them against the formulas, then checks:
  - the refsafe rule (timeconst is raised to 2h),
  - the negative "direct" format solref = "-stiffness -damping",
  - the impedance curve d(r) of slide 16 (plot).

Run:   python 07_soft_contact.py           (saves a plot to outputs/)
       python 07_soft_contact.py --show    (also opens the plot window)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def impedance(r, solimp):
    """d(r) as MuJoCo computes it (Modeling chapter, 'Impedance')."""
    dmin, dmax, width, mid, power = solimp
    x = np.clip(np.abs(r) / width, 0.0, 1.0)
    if power == 1:
        y = x
    else:
        y = np.where(x <= mid,
                     x ** power / mid ** (power - 1),
                     1 - (1 - x) ** power / (1 - mid) ** (power - 1))
    return dmin + y * (dmax - dmin)


def first_contact_row(m, d, z, vz=-0.1):
    """Put the box at height z moving down at vz; return the first row's data."""
    mujoco.mj_resetData(m, d)
    d.qpos[2], d.qvel[2] = z, vz
    mujoco.mj_forward(m, d)
    K, B, imp, _ = d.efc_KBIP[0]
    return dict(r=d.efc_pos[0], v=d.efc_vel[0], K=K, B=B, d=imp,
                aref=d.efc_aref[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    d = mujoco.MjData(m)
    h = m.opt.timestep

    # ----------------------------------------------------------------------
    # 1. Default solref / solimp: MuJoCo's numbers against the formulas
    # ----------------------------------------------------------------------
    tc, dr = m.geom_solref[0]
    solimp = m.geom_solimp[0]
    dmax = solimp[1]
    print(f"defaults: solref = {m.geom_solref[0]}, solimp = {solimp}")
    print(f"formula : b = 2/(dmax*tc) = {2 / (dmax * tc):.2f} 1/s,"
          f"  k/d(r) = 1/(dmax^2 tc^2 dr^2) = {1 / (dmax * tc * dr) ** 2:.1f} 1/s^2")
    print(f"\n{'depth [mm]':>10} {'B':>8} {'K':>8} {'d MuJoCo':>9} {'d formula':>10}"
          f" {'a* MuJoCo':>10} {'-bv-kr':>8}")
    for depth in [0.1e-3, 0.25e-3, 0.5e-3, 0.75e-3, 1e-3, 2e-3]:
        row = first_contact_row(m, d, 0.1 - depth)
        k = row["K"] * row["d"]
        aref = -row["B"] * row["v"] - k * row["r"]
        print(f"{depth * 1e3:10.2f} {row['B']:8.2f} {row['K']:8.1f} {row['d']:9.4f} "
              f"{impedance(row['r'], solimp):10.4f} {row['aref']:10.3f} {aref:8.3f}")
    print("B and K do not depend on depth; d rises from dmin to dmax over 'width'"
          " (1 mm).")
    print("Halving timeconst makes K four times larger (k ~ 1/timeconst^2):")
    for t in [0.02, 0.01]:
        m.geom_solref[:, 0] = t
        print(f"  timeconst {t}: K = {first_contact_row(m, d, 0.0995)['K']:.1f}")

    # ----------------------------------------------------------------------
    # 2. refsafe: timeconst is raised to at least 2h (slide 15, last line)
    # ----------------------------------------------------------------------
    print(f"\n=== refsafe (h = {h * 1e3:.0f} ms, so 2h = {2 * h * 1e3:.0f} ms) ===")
    m.geom_solref[:, 0] = 0.001             # asks for a 1 ms time constant
    b_used = first_contact_row(m, d, 0.0995)["B"]
    print(f"solref 0.001 asked: B = {b_used:.1f} -> timeconst used = "
          f"{2 / (dmax * b_used) * 1e3:.1f} ms")
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_REFSAFE
    b_used = first_contact_row(m, d, 0.0995)["B"]
    print(f"with refsafe disabled: B = {b_used:.1f} -> timeconst used = "
          f"{2 / (dmax * b_used) * 1e3:.1f} ms")
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)

    # ----------------------------------------------------------------------
    # 3. Direct format: solref = "-stiffness -damping"
    # ----------------------------------------------------------------------
    print("\n=== Direct format solref = '-10000 -200' ===")
    m.geom_solref[:] = [-10000, -200]
    row = first_contact_row(m, d, 0.0995)
    print(f"B = {row['B']:.1f} (damping/dmax = {200 / dmax:.1f}),"
          f" K = {row['K']:.1f} (stiffness/dmax^2 = {10000 / dmax ** 2:.1f})")
    print("So k = stiffness * d(r) / dmax^2 and b = damping / dmax: still scaled"
          " by the impedance, not set 'directly'.")
    m.geom_solref[:] = [0.02, 1.0]

    # ----------------------------------------------------------------------
    # 4. Slide 16: the impedance curve
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    depth = np.linspace(0, 2e-3, 400)
    for si, style in [((0.9, 0.95, 0.001, 0.5, 2), "-"),
                      ((0.95, 0.99, 0.001, 0.5, 2), "--"),
                      ((0.9, 0.95, 0.001, 0.5, 6), ":")]:
        ax.plot(depth * 1e3, impedance(-depth, si), style,
                label=f"solimp = {' '.join(f'{v:g}' for v in si)}")
    # MuJoCo's own values for the default, as dots
    m.geom_solimp[:] = [0.9, 0.95, 0.001, 0.5, 2]
    pts = [(dd, first_contact_row(m, d, 0.1 - dd)["d"]) for dd in
           np.linspace(0.05e-3, 1.9e-3, 15)]
    ax.plot([p[0] * 1e3 for p in pts], [p[1] for p in pts], "k.",
            label="d read from efc_KBIP (default)")
    ax.axvline(1.0, color="gray", lw=0.8)
    ax.text(1.02, 0.965, "width", color="gray")
    ax.set(xlabel="penetration depth |r| [mm]", ylabel="impedance d",
           title="solimp: impedance d(r)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    png = OUT / "solimp_impedance.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
