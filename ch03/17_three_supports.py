"""Lecture 3, slide 34: more contacts than equations.

A 1 m bar (3 kg) carries a 1 kg load at x = +0.3 m and rests on three
supports at x = -0.4, 0 and +0.4 m. Statics gives two equations,
    f1 + f2 + f3 = W = 39.24 N        (forces balance)
    -0.4 f1 + 0.4 f3 = W * 0.075      (moments balance; the centre of mass
                                        is at x = 0.075 m)
for three unknowns: a whole line of answers, and rigid-body physics cannot
pick one. The bar is "statically indeterminate".

A soft contact lets each support sink a little. The bar is rigid, so the
three sinks lie on one straight line (one sink and one tilt), and each
force grows with its sink. That adds the missing equation, and MuJoCo
returns one answer. The answer depends on the contact model:

  equal supports           ~ equal springs: 9.40, 13.08, 16.76 N
  middle support 0.5 mm higher
  left support softer (solref 0.1 instead of 0.02)

In every case the forces add up to W and balance the moment.

Saves outputs/three_supports.png. After the terminal output, a viewer shows
the three cases side by side with MuJoCo's contact-force arrows.

Run:   python 17_three_supports.py
       python 17_three_supports.py --no-window   (terminal output and picture only)
macOS: mjpython 17_three_supports.py
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output and picture only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

G = 9.81
XS = np.array([-0.4, 0.0, 0.4])             # support positions [m]
W = 4 * G                                    # bar 3 kg + load 1 kg
XC = 0.3 * 1 / 4                             # centre of mass: 0.075 m
CASES = [  # title, middle raised [m], solref of the left support
    ("equal supports", 0.0, "0.02 1"),
    ("middle 0.5 mm higher", 0.0005, "0.02 1"),
    ("left support softer", 0.0, "0.1 1"),
]


def bar_xml(raise_mid, solref_left):
    sup = ""
    for i, x in enumerate(XS):
        z = -0.01 + (raise_mid if i == 1 else 0.0)
        sr = solref_left if i == 0 else "0.02 1"
        sup += (f'<geom name="s{i + 1}" type="cylinder" size="0.01 0.05" euler="90 0 0" '
                f'pos="{x} 0 {z}" solref="{sr}" rgba="0.45 0.47 0.5 1"/>')
    return f"""
    <mujoco><option timestep="0.002"/>
      <worldbody>
        <light pos="0 -1 2" dir="0 1 -1"/>
        {sup}
        <body name="bar" pos="0 0 0.0105"><freejoint/>
          <geom name="bar" type="box" size="0.5 0.025 0.01" mass="3" rgba="0.36 0.55 0.82 1"/>
          <geom name="load" type="box" size="0.03 0.025 0.02" pos="0.3 0 0.03" mass="1"
                rgba="0.75 0.54 0.06 1"/>
        </body>
      </worldbody></mujoco>"""


def support_forces(m, d):
    """Normal force at each support [N]."""
    f, f6 = np.zeros(3), np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, f6)
        names = {m.geom(c.geom1).name, m.geom(c.geom2).name}
        for k in range(3):
            if f"s{k + 1}" in names:
                f[k] += f6[0]
    return f


print(f"=== Bar on three supports: W = {W:.2f} N, centre of mass at x = {XC:.3f} m ===")
print(f"Statics: f1 + f2 + f3 = {W:.2f} N and -0.4 f1 + 0.4 f3 = {W * XC:.3f} N m: "
      "two equations, three unknowns.")
f_spring = W / 3 + W * XC * XS / np.sum(XS ** 2)
print(f"If the three supports were equal linear springs: f = {np.round(f_spring, 2)} N")
results = []
for title, raise_mid, sr in CASES:
    m = mujoco.MjModel.from_xml_string(bar_xml(raise_mid, sr))
    d = mujoco.MjData(m)
    while d.time < 3.0:                      # settle
        mujoco.mj_step(m, d)
    f = support_forces(m, d)
    results.append(f)
    print(f"{title:22s} f = [{f[0]:6.2f} {f[1]:6.2f} {f[2]:6.2f}] N   sum {f.sum():.2f} N   "
          f"moment {np.dot(f, XS):.3f} N m")
print("Every answer balances forces and moments; the split depends on the contact model.")


# --------------------------------------------------------------------------
# Picture for the slide: the three cases, forces drawn to scale
# --------------------------------------------------------------------------
def picture(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6), dpi=100)
    for ax, (title, raise_mid, sr), f in zip(axes, CASES, results):
        ax.add_patch(plt.Rectangle((-0.5, 0.0), 1.0, 0.04, color="#5B8BD0"))
        ax.add_patch(plt.Rectangle((0.27, 0.04), 0.06, 0.06, color="#C08A10"))
        for i, (x, fi) in enumerate(zip(XS, f)):
            lift = 0.02 if (i == 1 and raise_mid) else 0.0
            ax.add_patch(plt.Polygon([[x - 0.04, -0.1 + lift], [x + 0.04, -0.1 + lift],
                                      [x, 0.0]], color="#2E4E3F" if not (i == 0 and sr != "0.02 1")
                                     else "#9DB7AA"))
            L = fi / 40 * 0.45
            if fi > 0.05:
                ax.annotate("", xy=(x, 0.0), xytext=(x, -0.1 - L),
                            arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=2.5))
            ax.text(x, -0.16 - L, f"{fi:.1f} N", ha="center", va="top", fontsize=13,
                    color="#C0392B" if fi > 0.05 else "#6B7177", weight="bold")
        ax.annotate("", xy=(XC, -0.02), xytext=(XC, 0.25),
                    arrowprops=dict(arrowstyle="-|>", color="#404040", lw=1.5))
        ax.text(XC + 0.02, 0.22, f"W = {W:.1f} N", fontsize=11, color="#404040")
        ax.set_title(title, fontsize=14, color="#2E4E3F", weight="bold")
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.75, 0.3)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


picture(OUT / "three_supports.png")


# --------------------------------------------------------------------------
# Viewer: the three cases side by side, with contact forces
# --------------------------------------------------------------------------
def show_viewer(speed):
    import viewer_tools as vt

    worlds = [vt.World(mujoco.MjModel.from_xml_string(bar_xml(r, sr)), title,
                       offset=(0, (1 - i) * 0.4, 0), label_pos=(-0.5, 0, 0.12))
              for i, (title, r, sr) in enumerate(CASES)]
    stage = vt.stage_model(size=(1, 1), center=(0, 0), z=-0.2)
    ds = mujoco.MjData(stage)

    def reset():
        for w in worlds:
            w.reset()

    def advance(dt):
        for w in worlds:
            w.advance_to(w.t + dt)

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert)

    def panel():
        left = [w.name for w in worlds]
        right = ["f = " + "  ".join(f"{x:5.1f}" for x in support_forces(w.m, w.d)) + " N"
                 for w in worlds]
        return [(vt.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right))]

    vt.run_viewer(stage, ds, advance=advance, reset=reset, draw=draw, panels=panel,
                  cam=dict(lookat=[0, 0, 0], distance=2.2, azimuth=-90, elevation=-25),
                  contacts=True, speed=speed)


if not args.no_window:
    print("\nOpening the viewer: the three cases with contact-force arrows.")
    show_viewer(args.speed)
