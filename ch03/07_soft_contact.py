"""Lecture 3, slides 36-38: the soft contact model, solref and solimp.

Each constraint row aims for a reference acceleration (slide 36)
    a* = -b v - k r          r: violation (penetration < 0), v: its rate
with (slide 37, positive solref = "timeconst dampratio")
    b = 2 / (dmax * timeconst)
    k = d(r) / (dmax^2 * timeconst^2 * dampratio^2)
and d(r) the impedance from solimp = "dmin dmax width midpoint power" (slide 38).

MuJoCo stores, per constraint row i, efc_KBIP[i] = [K, B, d(r), d'(r)] with
k = K * d(r). This script reads those numbers for the Lecture 1 falling box and
checks them against the formulas, then checks:
  - the refsafe rule (timeconst is raised to 2h),
  - the negative "direct" format solref = "-stiffness -damping",
  - the impedance curve d(r) of slide 38 (plot).

The numbers are printed to the terminal; a plot window then shows the
impedance curve d(r) and the reference acceleration a* = -b v - k r against
depth, with MuJoCo's own values as dots on the formula lines (also saved to
outputs/).

It also writes outputs/solref_drop.mp4, the video on slide 37.

Run:   python 07_soft_contact.py
       python 07_soft_contact.py --no-window   (terminal output only)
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
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no plot window")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are default
    args = parser.parse_args()
    if args.no_window:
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
    # 2. refsafe: timeconst is raised to at least 2h (slide 37, last line)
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
    # 4. Slide 38: the impedance curve
    # ----------------------------------------------------------------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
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

    # Slides 36-37: the reference acceleration a* = -b v - k r for the box
    # moving down at 0.1 m/s, for three time constants. Lines: the formulas
    # with d(r); dots: efc_aref read from MuJoCo.
    v = -0.1
    for tc, color in [(0.01, "tab:red"), (0.02, "tab:blue"), (0.05, "tab:green")]:
        m.geom_solref[:] = [tc, 1.0]
        b = 2 / (dmax * tc)
        k = impedance(-depth, m.geom_solimp[0]) / (dmax * tc) ** 2
        ax2.plot(depth * 1e3, -b * v - k * (-depth), color=color,
                 label=f"timeconst {tc * 1e3:g} ms: -b v - k r")
        pts = [first_contact_row(m, d, 0.1 - dd, v) for dd in
               np.linspace(0.05e-3, 1.9e-3, 12)]
        ax2.plot([-p["r"] * 1e3 for p in pts], [p["aref"] for p in pts], ".",
                 color="k")
    ax2.plot([], [], "k.", label="efc_aref read from MuJoCo")
    m.geom_solref[:] = [0.02, 1.0]
    ax2.axvline(1.0, color="gray", lw=0.8)
    ax2.set(xlabel="penetration depth |r| [mm]",
            ylabel="reference acceleration a* [m/s^2]",
            title=f"a* = -b v - k r  (v = {v} m/s, into the floor)")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    png = OUT / "solimp_impedance.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    solref_video()
    if not args.no_window:
        plt.show()


SOLREF_LANES = [("solref 0.005 1", (0.005, 1.0)), ("0.02 1 (default)", (0.02, 1.0)),
                ("0.1 1", (0.1, 1.0)), ("0.02 0.2", (0.02, 0.2))]


def solref_video(seconds: float = 2.0, drop: float = 0.15):
    """The video on slide 37: the Lecture 1 box dropped from 0.15 m onto the
    floor with four solref settings, seen from the side at floor level (the
    floor hides what sank). Prints the deepest penetration, the depth at the
    end and the rebound height. Saved to outputs/solref_drop.mp4."""
    import viewer_tools as vt

    lanes = []
    for title, sr in SOLREF_LANES:
        spec = mujoco.MjSpec.from_file(str(HERE / "falling_box.xml"))
        vt.studio(spec)
        spec.geom("floor").size = [1.2, 1.2, 0.1]
        spec.body("box").pos = [0, 0, 0.1 + drop]
        m = spec.compile()
        m.geom_solref[:] = sr
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        st = dict(max_depth=0.0, touched=False, up=False, bounce=0.0)

        def advance(t, m=m, d=d, st=st):
            while d.time < t - 1e-9:
                mujoco.mj_step(m, d)
                depth = 0.1 - d.qpos[2]
                st["max_depth"] = max(st["max_depth"], depth)
                if depth > 0:
                    st["touched"] = True
                if st["touched"] and d.qvel[2] > 0:
                    st["up"] = True
                if st["up"]:
                    st["bounce"] = max(st["bounce"], -depth)

        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, 0.12]
        cam.distance, cam.azimuth, cam.elevation = 0.95, 90, -3
        lanes.append(dict(title=title, m=m, d=d, advance=advance, cam=cam, st=st,
                          value=lambda d=d: f"depth {max(0.0, 0.1 - d.qpos[2]) * 1e3:5.1f} mm"))
    vt.lanes_video(OUT / "solref_drop.mp4", lanes, seconds,
                   footer=f"solref = timeconst dampratio;  dropped from {drop:g} m;  real time")
    print(f"\n=== Slide 37 video: box dropped from {drop:g} m ===")
    for ln in lanes:
        st, d = ln["st"], ln["d"]
        print(f"{ln['title']:18s} deepest {st['max_depth'] * 1e3:6.2f} mm,  at {seconds:g} s "
              f"{(0.1 - d.qpos[2]) * 1e3:6.3f} mm,  rebound {st['bounce'] * 1e3:5.1f} mm")


if __name__ == "__main__":
    main()
