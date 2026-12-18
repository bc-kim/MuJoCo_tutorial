"""Lecture 8, slide 14: what young and poisson do inside one element.

A flex turns every tetrahedron's deformation gradient F (current shape
relative to rest shape) into an elastic energy W(F); the forces on its
points are -dW/dx. MuJoCo offers two energies (both isotropic, with the
Lame parameters mu = E / (2 (1 + nu)) and lambda = E nu / ((1 + nu)(1 - 2 nu))):

  StVK (default)         W = lambda/2 (tr E)^2 + mu tr(E^2),  E = (F^T F - I) / 2
  Stable Neo-Hookean     W = mu/2 (tr F^T F - 3) - mu (J - 1) + (lambda + mu)/2 (J - 1)^2
  (elastic3d = 1, experimental, MjSpec only; J = det F; this simplified form
  is the one given in arXiv:2611.24008, and the test below confirms it)

Test: the smallest flex cube (2 x 2 x 2 points, 6 tetrahedra, 2 cm, the
slide-8 material young 5e4, poisson 0.3). The four bottom points stay put,
the four top points are moved straight down to a fraction s of the height
(s < 0: pushed through the bottom, every tetrahedron turned inside out).
Every tetrahedron then has F = diag(1, 1, s), and the force MuJoCo puts on
the top points (qfrc_passive, mj_forward, no motion) is compared with the
formula for that F:

  StVK                   P = (2 mu + lambda) (s^2 - 1) s / 2   [per unit area]
  Stable Neo-Hookean     P = (2 mu + lambda) (s - 1)

StVK's push-back peaks at s = 1/sqrt(3) = 0.577, falls to zero when the cube
is flat (s = 0) and stays zero again at s = -1: the inside-out shape is a
second rest shape. That is why 432 of the 1296 StVK tetrahedra stayed
inverted after the squeeze of slide 32, and why the Neo-Hookean cube
sprang back.

Printed: the table. Saved: outputs/11_element_energy.png. Then the plot window.

Run:   python 11_element_energy.py
       python 11_element_energy.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

E, NU, H = 5e4, 0.3, 0.02
MU = E / (2 * (1 + NU))
LAM = E * NU / ((1 + NU) * (1 - 2 * NU))

XML = f"""
<mujoco>
  <option integrator="discrete" gravity="0 0 0"/>
  <worldbody>
    <flexcomp name="cube" type="grid" dim="3" count="2 2 2" spacing="{H} {H} {H}"
              radius=".001" mass=".008">
      <elasticity young="{E:g}" poisson="{NU}" damping="1e-6"/>
      <contact selfcollide="none" contype="0" conaffinity="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def build(neo_hookean):
    spec = mujoco.MjSpec.from_string(XML)
    if neo_hookean:
        spec.flexes[0].elastic3d = 1        # Stable Neo-Hookean (experimental)
    return spec.compile()


def push_back(m, s):
    """Force [N] that the elasticity puts on the 4 top points, cube height s*H."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    z0 = d.flexvert_xpos[:, 2].copy()
    top = np.flatnonzero(z0 > z0.mean())
    for i in top:                           # point i: body i+1, slide x, y, z
        d.qpos[3 * i + 2] = (s - 1) * H
    mujoco.mj_forward(m, d)
    return sum(d.qfrc_passive[3 * i + 2] for i in top)


def stvk(s):
    return (2 * MU + LAM) * (s * s - 1) * s / 2


def snh(s):
    return (2 * MU + LAM) * (s - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = {"StVK": build(False), "Stable Neo-Hookean": build(True)}
    m = models["StVK"]
    print(f"2 x 2 x 2 flex cube: {m.nflexvert} points, {m.flex_elemnum[0]} tetrahedra, "
          f"young {E:g} Pa, poisson {NU}: mu = {MU:.0f} Pa, lambda = {LAM:.0f} Pa")
    print("\n=== Push-back of the elasticity on the top face [kPa = force / (2 cm)^2] ===")
    print("  height s   StVK MuJoCo  formula    Neo-Hookean MuJoCo  formula")
    show = [1.2, 1.0, 0.8, 0.577, 0.4, 0.2, 0.0, -0.2, -0.577, -1.0, -1.2]
    err = []
    for s in show:
        a = push_back(models["StVK"], s) / H ** 2
        b = push_back(models["Stable Neo-Hookean"], s) / H ** 2
        err += [abs(a + stvk(s)), abs(b + snh(s))]
        print(f"  {s:7.3f}   {a / 1e3:9.2f}  {-stvk(s) / 1e3:9.2f}       {b / 1e3:9.2f}  {-snh(s) / 1e3:9.2f}")
    print(f"  largest difference MuJoCo vs formula: {max(err):.2e} Pa (signs: + pushes the top up)")
    s_peak = 1 / np.sqrt(3)
    print(f"\n  StVK: largest push-back at s = 1/sqrt(3) = {s_peak:.3f}: {-stvk(s_peak) / 1e3:.2f} kPa;"
          f" zero at s = 0 (flat) and at s = -1 (inside out, a second rest shape)")
    print(f"  Neo-Hookean: push-back keeps growing, {-snh(0) / 1e3:.1f} kPa at s = 0, "
          f"{-snh(-1) / 1e3:.1f} kPa at s = -1: it always pushes the element back")
    print(f"  small strains: both start with slope 2 mu + lambda = {2 * MU + LAM:.0f} Pa,"
          " the same stiffness")

    s = np.linspace(-1.25, 1.25, 101)
    meas = {k: np.array([push_back(mm, v) / H ** 2 for v in s[::5]]) for k, mm in models.items()}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.plot(s, -stvk(s) / 1e3, color="#C0392B", label="StVK (default): formula")
    ax.plot(s[::5], meas["StVK"] / 1e3, "o", color="#C0392B", ms=4, label="StVK: MuJoCo")
    ax.plot(s, -snh(s) / 1e3, color="#2E4E3F", label="Stable Neo-Hookean (elastic3d=1): formula")
    ax.plot(s[::5], meas["Stable Neo-Hookean"] / 1e3, "s", color="#2E4E3F", ms=4,
            label="Stable Neo-Hookean: MuJoCo")
    ax.plot([s_peak], [-stvk(s_peak) / 1e3], "*", color="k", ms=10)
    ax.annotate("StVK peak, s = 0.577", (s_peak, -stvk(s_peak) / 1e3), (0.75, -24), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="0.3"))
    ax.annotate("inside out:\na second rest shape", (-1, 0), (-0.45, 22), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="0.3"))
    ax.set(xlabel="height s of the cube (1 = rest, 0 = flat, < 0 = inside out)",
           ylabel="push-back on the top face [kPa]", ylim=(-30, 160))
    ax.invert_xaxis()
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "11_element_energy.png", dpi=150)
    print(f"\nSaved {OUT / '11_element_energy.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
