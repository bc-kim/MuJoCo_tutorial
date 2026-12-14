"""Lecture 3, slide 22 (experiment 2 in code), with slides 15-16: sinking.

Part 1  The slide code: the Lecture 1 falling box (8 kg, half-size 0.1 m)
        with timeconst 5, 10, 20, 50 ms. How far does it sink at rest?
Part 2  Where the number comes from. For one contact at rest, with impedance d
        at the resting depth,
            sink = (1 - d) * g * dmax^2 * timeconst^2 * dampratio^2 / d^2
        A box resting on 4 corner contacts sinks 4x less. The mass does not
        appear at all.
Part 3  Slide 16 notes: the first fix, solimp dmin/dmax 0.95/0.99.
Part 4  Margin and gap: where the contact starts acting.
Part 5  Back to Lecture 1: the ~26 mm sink at impact (h = 2 ms) and why the box
        "stops within one step" at h = 20 ms.

Run:   python 08_sinking_vs_timeconst.py           (saves a plot to outputs/)
       python 08_sinking_vs_timeconst.py --show    (also opens the plot window)
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker
import mujoco
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = str(HERE / "falling_box.xml")
G = 9.81


def impedance(r, solimp):
    """d(r) from solimp (same function as in 07_soft_contact.py)."""
    dmin, dmax, width, mid, power = solimp
    x = min(abs(r) / width, 1.0)
    y = x ** power / mid ** (power - 1) if x <= mid else \
        1 - (1 - x) ** power / (1 - mid) ** (power - 1)
    return dmin + y * (dmax - dmin)


def rest_sink_theory(tc, n_contacts=1, dampratio=1.0,
                     solimp=(0.9, 0.95, 0.001, 0.5, 2)):
    """Solve sink = (1-d) g dmax^2 tc^2 dr^2 / (n d^2) with d = d(sink)."""
    dmax = solimp[1]

    def f(r):
        d = impedance(r, solimp)
        return r - (1 - d) * G * dmax ** 2 * tc ** 2 * dampratio ** 2 / (n_contacts * d ** 2)
    return brentq(f, 1e-12, 1.0)


def settle(m, t_end=2.0):
    d = mujoco.MjData(m)
    zmin = 1.0
    while d.time < t_end:
        mujoco.mj_step(m, d)
        zmin = min(zmin, d.qpos[2])
    return d, zmin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Slide 22 code, as on the slide
    # ----------------------------------------------------------------------
    print("=== 1. Slide 22: sinking against timeconst (h = 2 ms) ===")
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)

    for tc in [0.005, 0.01, 0.02, 0.05]:
        m.geom_solref[:, 0] = tc          # timeconst of every geom
        mujoco.mj_resetData(m, d)
        while d.time < 2.0:
            mujoco.mj_step(m, d)
        z = d.qpos[2]                     # box half-height is 0.1 m
        print(f"timeconst {tc}: sinks {(0.1 - z) * 1000:.2f} mm")

    # ----------------------------------------------------------------------
    # 2. Compare with the formula
    # ----------------------------------------------------------------------
    print("\n=== 2. Rest sink: simulation against the formula (in micrometres) ===")
    print("(slide 22 prints mm with 2 decimals, which hides most of it)")
    SPHERE = """<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
      <body pos="0 0 .1"><freejoint/><geom type="sphere" size=".1" mass="8"/></body>
      </worldbody></mujoco>"""
    tcs = np.array([0.005, 0.01, 0.02, 0.05])
    box_sim, sph_sim = [], []
    print(f"{'timeconst':>9} | {'box sim':>8} {'theory/4':>9} | {'sphere sim':>10} {'theory':>8}")
    for tc in tcs:
        m = mujoco.MjModel.from_xml_path(XML)
        m.geom_solref[:, 0] = tc
        d, _ = settle(m)
        box_sim.append(0.1 - d.qpos[2])
        ms = mujoco.MjModel.from_xml_string(SPHERE)
        ms.geom_solref[:, 0] = tc
        ds, _ = settle(ms, 3.0)
        sph_sim.append(0.1 - ds.qpos[2])
        print(f"{tc:9.3f} | {box_sim[-1] * 1e6:8.2f} {rest_sink_theory(tc, 4) * 1e6:9.2f} | "
              f"{sph_sim[-1] * 1e6:10.2f} {rest_sink_theory(tc, 1) * 1e6:8.2f}")
    print("Each doubling of timeconst sinks ~4x deeper (timeconst^2), a bit less"
          " at 50 ms because d rises towards dmax as the depth nears 'width'.")
    print("4 corner contacts share the load: the box sinks 4x less than the"
          " formula for one contact (the sphere).")

    print("\nMass does not matter (8 g to 800 kg, same timeconst 0.02):")
    for mass in [0.008, 8.0, 800.0]:
        m = mujoco.MjModel.from_xml_path(XML)
        m.body_mass[1] = mass
        m.body_inertia[1] *= mass / 8.0
        # Changing masses at run time: recompute the derived constants that
        # the solver uses (e.g. the inverse weights behind the regularizer).
        # Without this, a much lighter box is simulated with wrong constants.
        mujoco.mj_setConst(m, mujoco.MjData(m))
        d, _ = settle(m)
        print(f"  mass {mass:7.3f} kg: sinks {(0.1 - d.qpos[2]) * 1e6:.2f} um")
    print("Soft contact is defined in acceleration space, so the sink depends on"
          " g, timeconst and solimp, not on the mass.")

    # ----------------------------------------------------------------------
    # 3. Slide 16 notes: raise dmin and dmax
    # ----------------------------------------------------------------------
    print("\n=== 3. First fix for sinking: solimp 0.9/0.95 -> 0.95/0.99 ===")
    for tc in [0.02, 0.05]:
        out = []
        for si in [(0.9, 0.95), (0.95, 0.99)]:
            m = mujoco.MjModel.from_xml_path(XML)
            m.geom_solref[:, 0] = tc
            m.geom_solimp[:, :2] = si
            d, _ = settle(m)
            out.append((0.1 - d.qpos[2]) * 1e6)
        print(f"timeconst {tc}: {out[0]:.1f} um -> {out[1]:.1f} um "
              f"({out[1] / out[0]:.2f}x)")

    # ----------------------------------------------------------------------
    # 4. Margin and gap
    # ----------------------------------------------------------------------
    # MuJoCo 4.1 semantics (XML reference, geom/gap): contacts are detected
    # at dist <= margin + gap, but only generate force at dist <= margin.
    print("\n=== 4. Margin and gap (timeconst 0.02) ===")
    for margin, gap in [(0.0, 0.0), (0.002, 0.0), (0.0, 0.05)]:
        m = mujoco.MjModel.from_xml_path(XML)
        m.geom_margin[:] = margin / 2       # the two geoms' values add up
        m.geom_gap[:] = gap / 2
        d = mujoco.MjData(m)
        z_detect = z_force = None
        while d.time < 2.0:
            mujoco.mj_step(m, d)
            if z_detect is None and d.ncon > 0:
                z_detect = d.qpos[2] - 0.1
            if z_force is None and any(c.efc_address >= 0 for c in d.contact):
                z_force = d.qpos[2] - 0.1
        print(f"margin {margin * 1e3:3.0f} mm, gap {gap * 1e3:3.0f} mm: contacts appear at "
              f"{z_detect * 1e3:+6.1f} mm, push from {z_force * 1e3:+6.1f} mm, "
              f"box rests at {(d.qpos[2] - 0.1) * 1e3:+.3f} mm")
    print("margin moves the contact surface out: the box floats ~margin above the"
          " floor.\ngap only adds early, inactive contacts (efc_address = -1) for"
          " your own use; the physics is unchanged.\n(Positions are sampled once per"
          " step of 2 ms, at ~4 m/s, so they are rounded to ~8 mm.)")

    # ----------------------------------------------------------------------
    # 5. Back to Lecture 1: the impact
    # ----------------------------------------------------------------------
    print("\n=== 5. Lecture 1 revisited: peak sink at impact ===")
    v0 = np.sqrt(2 * G * 0.9)                   # speed after falling 0.9 m
    print(f"impact speed {v0:.2f} m/s. A critically damped contact with time"
          f" constant tc stops it after\nabout v0 * tc * dmax / e"
          f" (= {v0 * 0.02 * 0.95 / np.e * 1e3:.1f} mm for tc = 20 ms).")
    print(f"{'h [ms]':>6} {'timeconst':>9} {'refsafe tc':>10} {'peak sink':>10} {'rest sink':>10}")
    runs = {}
    for h, tc in [(0.0005, 0.02), (0.002, 0.02), (0.002, 0.01), (0.002, 0.04),
                  (0.02, 0.02)]:
        m = mujoco.MjModel.from_xml_path(XML)
        m.opt.timestep = h
        m.geom_solref[:, 0] = tc
        d = mujoco.MjData(m)
        ts, zs = [0.0], [d.qpos[2]]
        while d.time < 1.0:
            mujoco.mj_step(m, d)
            ts.append(d.time)
            zs.append(d.qpos[2])
        zs = np.array(zs)
        runs[(h, tc)] = (np.array(ts), zs)
        print(f"{h * 1e3:6.1f} {tc:9.3f} {max(tc, 2 * h):10.3f} "
              f"{(0.1 - zs.min()) * 1e3:8.2f} mm {(0.1 - zs[-1]) * 1e3:7.3f} mm")
    t, z = runs[(0.02, 0.02)]
    i = np.argmax(z < 0.1)
    print(f"h = 20 ms: refsafe raises timeconst to 2h = 40 ms. The contact damping"
          f" b = 2/(dmax*tc) then\nremoves h*d*b ~ {0.02 * 0.95 * 2 / (0.95 * 0.04):.2f}"
          f" of the approach speed in one step. The box is caught where the first step"
          f"\ninside the floor put it: z - 0.1 = {(z[i] - 0.1) * 1e3:.2f} mm,"
          f" then {(z[i + 1] - 0.1) * 1e3:.2f} mm, {(z[i + 2] - 0.1) * 1e3:.2f} mm, ...")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    tt = np.geomspace(0.004, 0.06, 50)
    ax1.loglog(tt * 1e3, [rest_sink_theory(x, 4) * 1e6 for x in tt], "k-",
               lw=0.8, label="formula, 4 contacts")
    ax1.loglog(tt * 1e3, [rest_sink_theory(x, 1) * 1e6 for x in tt], "k--",
               lw=0.8, label="formula, 1 contact")
    ax1.loglog(tcs * 1e3, np.array(box_sim) * 1e6, "o", label="box (sim)")
    ax1.loglog(tcs * 1e3, np.array(sph_sim) * 1e6, "s", label="sphere (sim)")
    ax1.set_xticks([5, 10, 20, 50], labels=["5", "10", "20", "50"])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set(xlabel="timeconst [ms]", ylabel="rest sink [um]",
            title="Rest sink grows ~ timeconst^2")
    ax1.legend()
    for (h, tc), (t, z) in runs.items():
        ax2.plot(t, (z - 0.1) * 1e3, "o-" if h >= 0.02 else "-", ms=3,
                 label=f"h = {h * 1e3:g} ms, tc = {tc * 1e3:g} ms")
    ax2.set(xlim=(0.38, 0.65), ylim=(-70, 20), xlabel="time [s]",
            ylabel="box bottom height [mm]", title="Impact of the Lecture 1 box")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "sinking_vs_timeconst.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
