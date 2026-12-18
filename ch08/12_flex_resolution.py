"""Lecture 8, slide 15: resolution: coarse tetrahedra are too stiff in bending.

Slide 13 found the press-test cubes 30-50 % stiffer than F / (A E). The
reason is the element: a linear tetrahedron can only stretch uniformly, so a
coarse mesh cannot represent the curved strain field of bending and resists
it far too much ("locking"). The test that shows it most clearly is a
cantilever, where beam theory gives the exact answer:

    a 30 cm beam, 3 x 3 cm cross-section, young 1e7 Pa, density 1000 kg/m^3,
    clamped at one end (all points of the first cross-section pinned),
    sagging under its own weight:  tip sag = q L^4 / (8 E I) = 13.2 mm

The beam is built as a 3D flex with N points along it and n x n points
across, from 4 x 2 x 2 = 16 points to 37 x 5 x 5 = 925 points. Each run
settles for 3 s (discrete integrator, 2 ms) and the tip sag is averaged over
the last 0.5 s. The CPU time per simulated second is measured too.

The 1D cable of slide 19 (41 points) matched beam theory within 6 %: for
slender parts, use elements made for bending.

Printed: the table. Saved: outputs/12_flex_resolution.png. Then the plot window.

Run:   python 12_flex_resolution.py
       python 12_flex_resolution.py --no-window   (terminal + PNG only)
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

L, A, E, RHO, G = 0.30, 0.03, 1e7, 1000.0, 9.81
Q = RHO * G * A * A                          # weight per length [N/m]
I = A ** 4 / 12
THEORY = Q * L ** 4 / (8 * E * I)
MESHES = [(4, 2), (7, 2), (7, 3), (13, 3), (25, 3), (25, 4), (25, 5), (37, 5)]


def beam(n_len, n_across):
    sx, sa = L / (n_len - 1), A / (n_across - 1)
    clamp = " ".join(str(i) for i in range(n_across * n_across))   # x = 0 face
    xml = f"""
<mujoco>
  <option integrator="discrete" timestep="0.002"/>
  <worldbody>
    <flexcomp name="beam" type="grid" dim="3" count="{n_len} {n_across} {n_across}"
              spacing="{sx} {sa} {sa}" pos="{L / 2} 0 0.5" radius=".001"
              mass="{RHO * L * A * A}">
      <elasticity young="{E:g}" poisson="0.3" damping="0.002"/>
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <pin id="{clamp}"/>
    </flexcomp>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def sag(m, t_end=3.0, t_avg=0.5):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p0 = d.flexvert_xpos.copy()
    tip = p0[:, 0] > p0[:, 0].max() - 1e-9
    vals = []
    start = time.perf_counter()
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        if d.time > t_end - t_avg:
            vals.append((p0[tip, 2] - d.flexvert_xpos[tip, 2]).mean())
    return np.mean(vals), (time.perf_counter() - start) / t_end, d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"Cantilever 30 cm x 3 cm x 3 cm, young {E:g} Pa: beam theory tip sag "
          f"q L^4 / (8 E I) = {THEORY * 1e3:.1f} mm")
    print("\n  mesh (along x across)   points   tetrahedra   tip sag    of theory   CPU s per sim s")
    rows = []
    for n_len, n_acr in MESHES:
        m = beam(n_len, n_acr)
        s, cpu, d = sag(m)
        rows.append((n_len, n_acr, m.nflexvert, m.flex_elemnum[0], s, cpu))
        print(f"  {n_len:3d} x {n_acr} x {n_acr}            {m.nflexvert:5d}    {m.flex_elemnum[0]:6d}"
              f"     {s * 1e3:6.2f} mm   {100 * s / THEORY:5.1f} %     {cpu:6.3f}")
    first, last = rows[0], rows[-1]
    print(f"\n  {first[2]} points: {100 * first[4] / THEORY:.0f} % of the theory sag, "
          f"i.e. {THEORY / first[4]:.0f}x too stiff;  {last[2]} points: {100 * last[4] / THEORY:.0f} %,"
          f" at {last[5] / first[5]:.0f}x the CPU time")
    by_len = [r for r in rows if r[1] == 3]
    print("  refining only along the beam (3 x 3 across): "
          + " -> ".join(f"{100 * r[4] / THEORY:.0f} %" for r in by_len)
          + ": the cross-section needs points too")

    pts = np.array([r[2] for r in rows])
    pct = np.array([100 * r[4] / THEORY for r in rows])
    cpu = np.array([r[5] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].semilogx(pts, pct, "o-", color="#C0392B", label="3D flex (linear tetrahedra)")
    for (nl, na, n, _, s, _) in rows:
        ax[0].annotate(f"{nl}x{na}x{na}", (n, 100 * s / THEORY), (4, -11),
                       textcoords="offset points", fontsize=7)
    ax[0].axhline(100, color="k", ls="--", lw=1, label="beam theory q L^4 / 8EI")
    ax[0].plot([41], [100 * 0.0120 / 0.0113], "D", color="#2E4E3F",
               label="1D cable, 41 points (slide 19, young 1e10)")
    ax[0].set(xlabel="flex points", ylabel="tip sag, % of beam theory", ylim=(0, 115),
              title="Coarse tetrahedra lock in bending")
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[1].loglog(pts, cpu, "o-", color="#2E4E3F")
    ax[1].set(xlabel="flex points", ylabel="CPU s per simulated s",
              title="... and resolution costs time")
    ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "12_flex_resolution.png", dpi=150)
    print(f"\nSaved {OUT / '12_flex_resolution.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
