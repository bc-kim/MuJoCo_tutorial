"""Lecture 8, slides 13 and 17: elasticity parameters and contact with flexes.

Uses the slide-9 sponge (sponge.xml, a 10 cm cube) resting on the floor.

  1. poisson          the allowed range, and what happens at 0.5
  2. radius           each element collides as if inflated by its radius
  3. Press test       a 2 kg plate on the cube: compression vs young,
                      compared with the linear estimate strain = F / (A E)
  4. Calibration      pick young from a "measured" compression (slide 13 notes)

After the terminal output two windows open:
  1. MuJoCo viewer: the press test for every young of part 3 plus the
     calibrated one, side by side in one model (five cubes, five 2 kg
     plates, contact solref "0.004 1"). A panel shows each cube's live
     compression next to F / (A E) x side and how far it sinks into the
     floor; a live plot shows the compression over time.
     Space pauses, Right arrow steps one frame while paused, Backspace
     drops the plates again.
  2. Matplotlib: compression vs young (also saved to outputs/).

Run:   python 04_material_and_contact.py               (terminal, then windows)
       python 04_material_and_contact.py --speed 0.25  (slow-motion viewer)
       python 04_material_and_contact.py --no-window   (terminal + saved plot)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import mujoco.viewer
import numpy as np

import viewer_helpers as vh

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
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are now the default
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    show = not args.no_window
    if not show:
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
    # 2. Contact thickness from radius (slide 17)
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
    rest_height = {}          # (young, solref) -> unloaded cube height
    for solref in ["0.01 1", "0.004 1"]:
        label = "slide" if solref == "0.01 1" else "stiffer"
        print(f"  contact solref = \"{solref}\" ({label})")
        print(f"  {'young':>7} | {'compression':>11} | {'F/(A E) x side':>14} "
              f"| {'floor sink':>10}")
        comp = []
        for E in youngs:
            h0, b0, _ = settle(sponge(young=E, solref=solref))
            h1, b1, _ = settle(sponge(young=E, solref=solref, plate=True))
            rest_height[(E, solref)] = (h0, b0)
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
    # 4. Calibration (slide 13 notes)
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
    h0, b0, _ = settle(sponge(young=E_fit, solref="0.004 1"))
    rest_height[(E_fit, "0.004 1")] = (h0, b0)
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
           title="Press test on the slide-9 sponge")
    ax.legend()
    fig.tight_layout()
    png = OUT / "04_press_test.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(youngs + [E_fit], rest_height, args.speed)
        plt.show()


# ==========================================================================
# Viewer: the press test for several materials side by side
# ==========================================================================
T_VIEW = 3.0                 # simulated seconds shown in the viewer
STEPS_PER_FRAME = 8          # 16 ms of simulation per drawn frame
SOLREF = "0.004 1"           # the stiffer contact of part 3
SPACING_X = 0.25             # distance between the cubes [m]


def press_row_xml(youngs):
    """One sponge + plate per young, in a row along x, in one model.

    The cubes are far apart, so they do not touch: each is its own press
    test, but all are drawn in one viewer.
    """
    xml = (XML.replace('solref="0.01 1"', f'solref="{SOLREF}"')
              .replace('size="1 1 .1"', 'size="1 .5 .1"'))
    start = xml.index("<flexcomp name")
    end = xml.index("</flexcomp>") + len("</flexcomp>")
    block = xml[start:end]
    radius = 0.004
    top = SIDE + 2 * radius + 0.006
    parts = []
    for i, E in enumerate(youngs):
        x = SPACING_X * (i - (len(youngs) - 1) / 2)
        rgb = " ".join(f"{c:.2f}" for c in vh.COLORS[i % len(vh.COLORS)])
        parts.append(
            block.replace('name="sponge"', f'name="sponge{i}"')
                 .replace('young="5e4"', f'young="{E:g}"')
                 .replace('pos="0 0 .2"', f'pos="{x:.3f} 0 {SIDE / 2 + radius:.4f}"')
                 .replace('rgba=".9 .7 .2 1"', f'rgba="{rgb} 1"'))
        parts.append(f"""
    <body name="plate{i}" pos="{x:.3f} 0 {top:.4f}">
      <joint name="plate{i}_z" type="slide" axis="0 0 1"/>
      <geom type="box" size=".07 .07 .005" mass="{PLATE_MASS}" rgba=".5 .5 .55 1"/>
    </body>""")
    return xml[:start] + "\n    ".join(parts) + xml[end:]


def show_viewer(youngs, rest_height, speed):
    m = mujoco.MjModel.from_xml_string(press_row_xml(youngs))
    d = mujoco.MjData(m)
    force = PLATE_MASS * G
    names = [f"young {E:.2g}" + (" (fit)" if i == len(youngs) - 1 else "")
             for i, E in enumerate(youngs)]
    lines = [(n, vh.COLORS[i % len(vh.COLORS)]) for i, n in enumerate(names)]
    fig = vh.make_figure("compression under the plate [mm]", "time [s]",
                         [0, T_VIEW], [0, 20], lines, yformat="%.0f",
                         grid=(4, 5))
    keys = vh.Keys()
    history = [[] for _ in youngs]   # compression every 10 ms, for the average

    def cube(i):
        a, n = m.flex_vertadr[i], m.flex_vertnum[i]
        z = d.flexvert_xpos[a:a + n, 2]
        h0, b0 = rest_height[(youngs[i], SOLREF)]
        return h0 - (z.max() - z.min()), b0 - z.min()   # compression, sink

    def panel():
        labels = [f"t = {d.time:.2f} s   ({PLATE_MASS:g} kg plates)"]
        values = ["compression (0.5 s avg)   F/(A E) x side   floor sink"]
        for i, E in enumerate(youngs):
            c, sink = cube(i)
            avg = np.mean(history[i][-50:]) if history[i] else c
            labels.append(names[i])
            values.append(f"{c * 1e3:6.2f} ({avg * 1e3:5.2f}) mm   "
                          f"{force / (AREA * E) * SIDE * 1e3:9.2f} mm   {sink * 1e3:6.2f} mm")
        labels.append("contacts")
        values.append(f"{d.ncon}  (contact solref \"{SOLREF}\")")
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.12]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.5, -15, 90
        step = 0
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    mujoco.mj_resetData(m, d)
                    mujoco.mj_forward(m, d)
                vh.clear(fig)
                for h in history:
                    h.clear()
                step = 0
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    for _ in range(STEPS_PER_FRAME):
                        if d.time >= T_VIEW - 1e-9:
                            break
                        mujoco.mj_step(m, d)
                        step += 1
                        if step % 5 == 0:                 # plot every 10 ms
                            for i in range(len(youngs)):
                                c = cube(i)[0]
                                history[i].append(c)
                                vh.add_point(fig, i, d.time, c * 1e3)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside it they deadlock the viewer).
            done = d.time >= T_VIEW - 1e-9
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (vh.FONT, vh.GRID.mjGRID_TOPLEFT, *panel()),
                (vh.FONT, vh.GRID.mjGRID_BOTTOMLEFT,
                 *vh.key_help(keys.status(done, speed), backspace="drop the plates again",
                              close="close: show the plot")),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures(vh.right_column(vp, [fig], frac=3))
            vh.sleep_until(frame_start, STEPS_PER_FRAME * m.opt.timestep, speed)


if __name__ == "__main__":
    main()
