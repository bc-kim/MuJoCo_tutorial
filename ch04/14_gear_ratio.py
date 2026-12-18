"""Lecture 4, slide 13: choosing the gear ratio: torque, speed and reflected inertia.

A gearbox of ratio N multiplies the motor torque by N, divides the speed
by N, and makes the rotor look N^2 heavier at the joint (armature, slide 11):

    joint acceleration at rest = N tau_s / (J_load + N^2 J_rotor)

which is largest at N* = sqrt(J_load / J_rotor) ("inertia matching"). But
the joint can never turn faster than w0 / N (slide 12), so long moves
prefer a smaller N.

Test: the DC motor of 13_dc_motor.py (tau_s 0.5 N m, w0 600 rad/s, rotor
1e-5 kg m^2) driving the 0.083 kg m^2 link (N* = 91), for N from 10 to 400.
Each run applies full voltage from rest and records the time to turn
0.01, 0.1, 1 and 3 rad (MuJoCo, 0.1 ms steps).

Printed: the best N for each distance. Saved: outputs/14_gear_ratio.png.
Then the plot window.

Run:   python 14_gear_ratio.py
       python 14_gear_ratio.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TAU_S, W0, J_ROTOR = 0.5, 600.0, 1e-5
J_LOAD = 1.0 * 0.5 ** 2 / 3
DISTANCES = [0.01, 0.1, 1.0, 3.0]
RATIOS = np.unique(np.round(np.geomspace(10, 400, 40))).astype(int)


def model(gear):
    xml = f"""
<mujoco>
  <option timestep="0.0001" integrator="implicitfast"/>
  <worldbody>
    <body>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-6 {J_LOAD} {J_LOAD}"/>
      <joint name="j" type="hinge" axis="0 0 1" armature="{J_ROTOR * gear ** 2}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="j" gear="{gear}" ctrlrange="-1 1" gainprm="{TAU_S}"
             biastype="affine" biasprm="0 0 {-TAU_S / W0:.6g}"/>
  </actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def times(gear):
    m = model(gear)
    d = mujoco.MjData(m)
    d.ctrl[0] = 1.0
    out = {}
    while len(out) < len(DISTANCES) and d.time < 5.0:
        mujoco.mj_step(m, d)
        for x in DISTANCES:
            if x not in out and d.qpos[0] >= x:
                out[x] = d.time
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_star = np.sqrt(J_LOAD / J_ROTOR)
    print(f"Link {J_LOAD:.3f} kg m^2, rotor {J_ROTOR:g} kg m^2: N* = sqrt(J_load / J_rotor) = {n_star:.0f}")
    table = {g: times(g) for g in RATIOS}
    print("\n  distance   best N   time      N = 30    N = 91    N = 300")
    best = {}
    for x in DISTANCES:
        t = np.array([table[g][x] for g in RATIOS])
        k = int(np.argmin(t))
        best[x] = (RATIOS[k], t[k])
        near = {g0: table[RATIOS[np.argmin(np.abs(RATIOS - g0))]][x] for g0 in (30, 91, 300)}
        print(f"  {x:5.2f} rad   {RATIOS[k]:4d}   {t[k] * 1e3:6.1f} ms   "
              + "   ".join(f"{near[g0] * 1e3:6.1f} ms" for g0 in (30, 91, 300)))
    acc = lambda g: g * TAU_S / (J_LOAD + g * g * J_ROTOR)
    print(f"\n  acceleration at rest: N = 30: {acc(30):.0f}, N = 91: {acc(91):.0f}, "
          f"N = 300: {acc(300):.0f} rad/s^2 (largest at N*)")
    print(f"  top speed w0 / N: N = 30: {W0 / 30:.0f}, N = 91: {W0 / 91:.1f}, N = 300: {W0 / 300:.1f} rad/s")
    print("  Short moves are limited by acceleration (best near N*), long moves by the")
    print("  motor's no-load speed (best with a smaller N).")

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    cols = ["#9DB4C8", "#2E4E3F", "#5B8BD0", "#C0392B"]
    for x, c in zip(DISTANCES, cols):
        t = np.array([table[g][x] for g in RATIOS])
        ax.loglog(RATIOS, t * 1e3, color=c, label=f"turn {x:g} rad")
        g, tb = best[x]
        ax.plot([g], [tb * 1e3], "o", color=c)
    ax.axvline(n_star, color="k", ls=":", lw=1)
    ax.text(n_star * 1.05, ax.get_ylim()[1] * 0.6, "N* = sqrt(J_load / J_rotor)", fontsize=8)
    ax.set(xlabel="gear ratio N", ylabel="time from rest, full voltage [ms]",
           title="The best gear ratio depends on the move")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "14_gear_ratio.png", dpi=150)
    print(f"\nSaved {OUT / '14_gear_ratio.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
