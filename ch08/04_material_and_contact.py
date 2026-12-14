"""Lecture 8, slides 8-9: elasticity parameters and contact with flexes.

Uses the slide-6 sponge (sponge.xml, a 10 cm cube) resting on the floor.

  1. poisson          the allowed range, and what happens at 0.5
  2. radius           each element collides as if inflated by its radius
  3. Press test       a 2 kg plate on the cube: compression vs young,
                      compared with the linear estimate strain = F / (A E)
  4. Calibration      pick young from a "measured" compression (slide 8 notes)

Run:   python 04_material_and_contact.py           (saves a plot to outputs/)
       python 04_material_and_contact.py --show    (also opens the plot)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = (HERE / "sponge.xml").read_text()

SIDE = 0.10          # cube edge length [m] (5 spacings of 2 cm)
AREA = SIDE * SIDE   # loaded area [m^2]
PLATE_MASS = 2.0     # [kg]
G = 9.81


def sponge(young=5e4, poisson=0.3, radius=0.004, solref="0.01 1", plate=False):
    """sponge.xml resting on the floor, with optional changes and a plate.

    The plate slides on a vertical joint so it cannot tip off the cube.
    """
    xml = (XML.replace('young="5e4"', f'young="{young:g}"')
              .replace('poisson="0.3"', f'poisson="{poisson}"')
              .replace('radius=".004"', f'radius="{radius}"')
              .replace('solref="0.01 1"', f'solref="{solref}"')
              .replace('pos="0 0 .2"', f'pos="0 0 {SIDE / 2 + radius:.4f}"'))
    if plate:
        top = SIDE + 2 * radius + 0.006
        xml = xml.replace("  </worldbody>", f"""
    <body name="plate" pos="0 0 {top:.4f}">
      <joint name="plate_z" type="slide" axis="0 0 1"/>
      <geom type="box" size=".07 .07 .005" mass="{PLATE_MASS}" rgba=".5 .5 .55 1"/>
    </body>
  </worldbody>""")
    return mujoco.MjModel.from_xml_string(xml)


def settle(m, t_end=3.0, t_avg=0.5):
    """Run t_end seconds; average the cube's height and bottom over the last
    t_avg seconds (the loaded cube keeps a small jitter at the contacts)."""
    d = mujoco.MjData(m)
    heights, bottoms = [], []
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        if d.time > t_end - t_avg:
            z = d.flexvert_xpos[:, 2]
            heights.append(z.max() - z.min())
            bottoms.append(z.min())
    return np.mean(heights), np.mean(bottoms), d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Poisson's ratio
    # ----------------------------------------------------------------------
    print("=== 1. poisson ===")
    for nu in [0.3, 0.45, 0.49, 0.5]:
        try:
            sponge(poisson=nu)
            print(f"  poisson = {nu}: compiles")
        except ValueError as e:
            print(f"  poisson = {nu}: REFUSED: {str(e).splitlines()[0]}")
    print("  0.5 (exactly volume-preserving) is not allowed. Linear tetrahedra")
    print("  also 'lock' (become far too stiff) as poisson approaches 0.5, so")
    print("  stay at or below about 0.45.")

    # ----------------------------------------------------------------------
    # 2. Contact thickness from radius (slide 9)
    # ----------------------------------------------------------------------
    print("\n=== 2. radius: where does the cube rest? (no load, 3 s) ===")
    for r in [0.002, 0.004, 0.008]:
        _, bottom, _ = settle(sponge(radius=r))
        print(f"  radius {r * 1e3:3.0f} mm: lowest point at z = {bottom * 1e3:5.2f} mm")
    print("  The points stop about one radius above the floor (minus a little")
    print("  soft-contact penetration): the collision surface is inflated.")

    # ----------------------------------------------------------------------
    # 3. Press test: 2 kg plate on the cube
    # ----------------------------------------------------------------------
    force = PLATE_MASS * G
    print(f"\n=== 3. Press test: {PLATE_MASS} kg plate ({force:.1f} N) on the "
          "10 cm cube, 3 s each ===")
    youngs = [2e4, 5e4, 1e5, 2e5]
    results = {}
    for solref in ["0.01 1", "0.004 1"]:
        label = "slide" if solref == "0.01 1" else "stiffer"
        print(f"  contact solref = \"{solref}\" ({label})")
        print(f"  {'young':>7} | {'compression':>11} | {'F/(A E) x side':>14} "
              f"| {'floor sink':>10}")
        comp = []
        for E in youngs:
            h0, b0, _ = settle(sponge(young=E, solref=solref))
            h1, b1, _ = settle(sponge(young=E, solref=solref, plate=True))
            theory = force / (AREA * E) * SIDE
            comp.append(h0 - h1)
            print(f"  {E:7.0e} | {(h0 - h1) * 1e3:8.2f} mm | {theory * 1e3:11.2f} mm "
                  f"| {(b0 - b1) * 1e3:7.2f} mm")
        results[solref] = np.array(comp)
    print("  'compression' is the change of the cube's own height. The floor")
    print("  sink is how much deeper the loaded cube presses into the floor:")
    print("  the light flex points make the contact soft under heavy loads, so")
    print("  a stiffer contact solref (about 2 x timestep) helps.")
    print("  The 2 x 2 x 2 cm tetrahedra are coarse, and friction at the plate")
    print("  and floor stops the sides from bulging: expect tens of percent")
    print("  difference from the one-line formula, not a perfect match.")

    # ----------------------------------------------------------------------
    # 4. Calibration (slide 8 notes)
    # ----------------------------------------------------------------------
    measured = 3.0e-3     # pretend the real sponge compressed 3 mm under 2 kg
    comp = results["0.004 1"]
    # Compression falls monotonically with young: interpolate in log-log.
    order = np.argsort(comp)
    log_e = np.interp(np.log(measured), np.log(comp[order]),
                      np.log(np.array(youngs)[order]))
    E_fit = float(np.exp(log_e))
    print(f"\n=== 4. Calibration: measured {measured * 1e3:.1f} mm under "
          f"{PLATE_MASS} kg -> young ~ {E_fit:.2g} Pa ===")
    h0, _, _ = settle(sponge(young=E_fit, solref="0.004 1"))
    h1, _, _ = settle(sponge(young=E_fit, solref="0.004 1", plate=True))
    print(f"  check: with young = {E_fit:.2g} the simulated compression is "
          f"{(h0 - h1) * 1e3:.2f} mm")

    fig, ax = plt.subplots(figsize=(7, 4))
    E_line = np.logspace(np.log10(youngs[0]), np.log10(youngs[-1]), 50)
    ax.loglog(E_line, force / (AREA * E_line) * SIDE * 1e3, "k--", lw=1,
              label="F / (A E) x side")
    for solref, comp in results.items():
        ax.loglog(youngs, np.maximum(comp, 1e-5) * 1e3, "o-",
                  label=f'flex, contact solref "{solref}"')
    ax.axhline(measured * 1e3, color="gray", lw=0.8)
    ax.axvline(E_fit, color="gray", lw=0.8)
    ax.set(xlabel="young [Pa]", ylabel="compression under 2 kg [mm]",
           title="Press test on the slide-6 sponge")
    ax.legend()
    fig.tight_layout()
    png = OUT / "04_press_test.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
