"""Lecture 8, slide 16: cloth that bends: thickness sets the bending stiffness.

Slide 12 found that <elasticity thickness=...> alone does nothing to the
cloth: a 2D flex resists bending only with elastic2d="bend" or "both". With
it, the sheet behaves like a thin plate, whose bending stiffness per unit
width grows with the cube of the thickness t:

    D = E t^3 / (12 (1 - nu^2))      tip sag of a cantilever strip = w L^4 / (8 D)

Test: a 20 x 6 cm strip (21 x 7 points, 10 g, young 2e9 Pa like a stiff
plastic film), clamped along one short edge (first two rows pinned), for
t = 0.7, 1.0, 1.4 and 2.0 mm with elastic2d="both", and once with the
default elastic2d="none": thickness 1 mm and edge constraints so it does
not stretch, the cloth of slide 12 (MuJoCo refuses young together with edge
constraints). Each settles for 4 s; the tip sag is averaged over the last 0.5 s.

Printed: sag vs plate theory. Saved: outputs/13_cloth_bending.png (the
settled strips) and outputs/13_cloth_bending_plot.png. Then the plot window.

Run:   python 13_cloth_bending.py
       python 13_cloth_bending.py --no-window   (terminal + PNGs only)
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

L, W, MASS, E, NU = 0.20, 0.06, 0.01, 2e9, 0.3
N_L, N_W = 21, 7
W_AREA = MASS * 9.81 / (L * W)                       # weight per area [N/m^2]
THICK = [0.7e-3, 1.0e-3, 1.4e-3, 2.0e-3]
COLORS = ["0.85 0.45 0.1 1", "0.9 0.7 0.2 1", "0.35 0.6 0.45 1", "0.18 0.31 0.25 1"]


def strip(t, y, mode, color, name, edge=False):
    clamp = " ".join(str(i) for i in range(2 * N_W))  # the first two rows
    if edge:     # MuJoCo refuses young together with edge constraints
        elasticity = f'<elasticity thickness="{t}"/>'
    else:
        elasticity = (f'<elasticity young="{E:g}" poisson="{NU}" thickness="{t}" '
                      f'damping="0.001" elastic2d="{mode}"/>')
    return f"""
    <flexcomp name="{name}" type="grid" dim="2" count="{N_L} {N_W} 1"
              spacing="{L / (N_L - 1)} {W / (N_W - 1)} .01" pos="{L / 2} {y} 0.30"
              radius=".001" mass="{MASS}" rgba="{color}">
      {elasticity}
      <edge equality="{'true' if edge else 'false'}"/>
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <pin id="{clamp}"/>
    </flexcomp>"""


def scene(entries):
    body = "".join(entries)
    return f"""
<mujoco>
  <option integrator="discrete" timestep="0.002"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".86 .89 .91"
             width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos=".1 -.5 1" dir="0 .5 -1"/>
    <geom type="box" size=".02 .23 .02" pos="-.02 -.18 .30" rgba=".45 .45 .5 1"
          contype="0" conaffinity="0"/>
    {body}
  </worldbody>
</mujoco>"""


def plate_sag(t):
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    return W_AREA * L ** 4 / (8 * D)


def tip_sags(m, d, t_end=4.0, t_avg=0.5):
    mujoco.mj_forward(m, d)
    p0 = d.flexvert_xpos.copy()
    sags = []
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        if d.time > t_end - t_avg:
            row = []
            for f in range(m.nflex):
                a, n = m.flex_vertadr[f], m.flex_vertnum[f]
                tip = p0[a:a + n, 0] > p0[a:a + n, 0].max() - 1e-9
                row.append((p0[a:a + n][tip, 2] - d.flexvert_xpos[a:a + n][tip, 2]).mean())
            sags.append(row)
    return np.mean(sags, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [strip(t, -0.09 * k, "both", c, f"t{k}") for k, (t, c) in enumerate(zip(THICK, COLORS))]
    entries.append(strip(1.0e-3, -0.09 * len(THICK), "none", "0.75 0.3 0.25 1", "none", edge=True))
    m = mujoco.MjModel.from_xml_string(scene(entries))
    d = mujoco.MjData(m)
    sags = tip_sags(m, d)

    print(f"Strip 20 x 6 cm, 10 g, young {E:g} Pa, clamped on one short edge")
    print("\n  thickness   elastic2d   tip sag    plate theory w L^4 / 8D   ratio")
    for t, s in zip(THICK, sags[:len(THICK)]):
        print(f"  {t * 1e3:5.1f} mm    both       {s * 1e3:7.2f} mm   {plate_sag(t) * 1e3:7.2f} mm"
              f"                {s / plate_sag(t):.2f}")
    print(f"  {1.0:5.1f} mm    none       {sags[-1] * 1e3:7.2f} mm   (no bending stiffness: "
          "it hangs straight down)")
    slope = np.polyfit(np.log(THICK), np.log(sags[:len(THICK)]), 1)[0]
    print(f"\n  slope of log sag vs log thickness: {slope:.2f}   (plate theory: -3)")
    print("  The 2D flex bends like a plate: twice as thick is 8x stiffer.")

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.10, -0.18, 0.23]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 160, -10
    with mujoco.Renderer(m, 540, 960) as r:
        r.update_scene(d, cam)
        img = r.render()
    diff = np.abs(img.astype(int) - img[:1, :1].astype(int)).sum(2) > 40   # crop to the strips
    rows, cols = np.flatnonzero(diff.any(1)), np.flatnonzero(diff.any(0))
    img = img[max(rows[0] - 30, 0):rows[-1] + 30, max(cols[0] - 40, 0):cols[-1] + 40]
    plt.imsave(OUT / "13_cloth_bending.png", img)

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    tt = np.linspace(0.6e-3, 2.2e-3, 50)
    ax.loglog(tt * 1e3, plate_sag(tt) * 1e3, "k--", lw=1, label="plate theory  w L^4 / 8D,  D ~ t^3")
    ax.loglog(np.array(THICK) * 1e3, sags[:len(THICK)] * 1e3, "o", color="#C0392B", ms=7,
              label='MuJoCo, elastic2d="both"')
    ax.set(xlabel="thickness t [mm]", ylabel="tip sag [mm]",
           title="A 2D flex bends like a plate")
    ax.set_xticks([0.7, 1.0, 1.4, 2.0], ["0.7", "1.0", "1.4", "2.0"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "13_cloth_bending_plot.png", dpi=150)
    print(f"\nSaved {OUT / '13_cloth_bending.png'} and {OUT / '13_cloth_bending_plot.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
