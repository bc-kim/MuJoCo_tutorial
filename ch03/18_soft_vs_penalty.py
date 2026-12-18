"""Lecture 3, slide 35: three ways simulators approximate contact.

  Penalty          let the bodies overlap and push back with a spring and a
                   damper, f = k * depth + c * speed (k in N/m)
  Complementarity  enforce the rigid laws of slides 32-33 exactly; no overlap
                   (ODE, PhysX, DART, Bullet; not available in MuJoCo)
  Soft convex      relax the rigid laws a little, then find all contact
                   forces from one convex problem (MuJoCo, Drake)

We compare the first and the last on one ball (radius 0.1 m) resting on the
floor, for masses of 0.1 to 100 kg:

  penalty, k = 1e5 N/m   contact switched off, the spring-damper floor
                         applied by hand every step (critical damping)
  MuJoCo default         solref 0.02 1 (slide 37)

A penalty spring sinks in proportion to the weight (m g / k) and a light
ball makes it stiff relative to the mass: at h = 2 ms the 0.1 kg ball has
h * omega = 2.0 and blows up (slide 27). MuJoCo's contact is set as a time
constant, so every mass sinks the same 0.37 mm and none blows up.

Saves outputs/soft_vs_penalty.png. After the terminal output, a viewer shows
the eight balls (four masses, two models) settling side by side.

Run:   python 18_soft_vs_penalty.py
       python 18_soft_vs_penalty.py --no-window   (terminal output and picture only)
macOS: mjpython 18_soft_vs_penalty.py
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

G, K, H = 9.81, 1e5, 0.002
MASSES = (0.1, 1.0, 10.0, 100.0)


def ball_xml(mass, penalty):
    flag = '<flag contact="disable"/>' if penalty else ""
    return f"""
    <mujoco><option timestep="{H}">{flag}</option>
      <worldbody>
        <light pos="0 -1 2" dir="0 1 -1"/>
        <geom name="floor" type="plane" size="0.3 0.3 0.1" condim="1" rgba="0.8 0.81 0.8 1"/>
        <body name="ball" pos="0 0 0.1"><joint name="z" type="slide" axis="0 0 1"/>
          <geom name="ball" type="sphere" size="0.1" mass="{mass}" condim="1"
                rgba="{'0.75 0.54 0.06 1' if penalty else '0.36 0.55 0.82 1'}"/></body>
      </worldbody></mujoco>"""


def penalty_force(m, d):
    """The hand-made floor: f = k depth - c v while the ball overlaps it."""
    mass = m.body_mass[1]
    c = 2 * np.sqrt(K * mass)               # critical damping for this mass
    depth = -d.qpos[0]
    d.qfrc_applied[0] = max(K * depth - c * d.qvel[0], 0.0) if depth > 0 else 0.0


def settle(mass, penalty, seconds=4.0):
    m = mujoco.MjModel.from_xml_string(ball_xml(mass, penalty))
    d = mujoco.MjData(m)
    while d.time < seconds:
        if penalty:
            penalty_force(m, d)
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos[0]) or abs(d.qpos[0]) > 1.0:
            return None
    return -d.qpos[0]


print(f"=== One ball resting on the floor, h = {H * 1e3:g} ms ===")
print(f"{'mass':>8s} {'penalty k = 1e5 N/m':>22s} {'m g / k':>10s} {'h * omega':>10s} "
      f"{'MuJoCo default':>16s}")
rows = []
for mass in MASSES:
    p = settle(mass, True)
    s = settle(mass, False)
    hw = H * np.sqrt(K / mass)
    rows.append((mass, p, s))
    ptxt = "blows up" if p is None else f"{p * 1e3:.3f} mm"
    print(f"{mass:6.1f} kg {ptxt:>22s} {mass * G / K * 1e3:8.3f} mm {hw:10.2f} "
          f"{s * 1e3:13.3f} mm")
print("Penalty: sink grows with the weight, and a light body needs a smaller h.\n"
      "MuJoCo: the same sink for every mass, set by solref's time constant.")


def picture(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ms = np.array([r[0] for r in rows])
    pen = np.array([np.nan if r[1] is None else r[1] * 1e3 for r in rows])
    soft = np.array([r[2] * 1e3 for r in rows])
    ax.loglog(ms, ms * G / K * 1e3, "--", color="#C08A10", lw=1, label="m g / k")
    ax.loglog(ms, pen, "o-", color="#C08A10", lw=2.5, ms=8, label="penalty spring, k = 10⁵ N/m")
    ax.loglog(ms, soft, "s-", color="#2E4E3F", lw=2.5, ms=8, label="MuJoCo default (solref 0.02 1)")
    for r in rows:
        if r[1] is None:
            ax.plot(r[0], r[0] * G / K * 1e3, "x", color="#C0392B", ms=14, mew=3)
            ax.annotate("blows up (h·ω = 2.0)", (r[0], r[0] * G / K * 1e3), xytext=(14, 4),
                        textcoords="offset points", color="#C0392B", fontsize=11, va="bottom")
    ax.set_xlabel("ball mass [kg]", fontsize=12)
    ax.set_ylabel("sink at rest [mm]", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


picture(OUT / "soft_vs_penalty.png")


def show_viewer(speed):
    import viewer_tools as vt

    worlds = []
    for i, mass in enumerate(MASSES):
        for j, pen in enumerate((True, False)):
            m = mujoco.MjModel.from_xml_string(ball_xml(mass, pen))
            w = vt.World(m, f"{mass:g} kg {'penalty' if pen else 'MuJoCo'}",
                          offset=((i - 1.5) * 0.3, (0.5 - j) * 0.4, 0), hide_planes=True,
                          label_pos=(0, 0, 0.25), blowup=0.5)
            w.penalty = pen
            worlds.append(w)

    def step_world(w, t):
        while not w.failed and w.t + 0.5 * w.h <= t:
            if w.penalty:
                penalty_force(w.m, w.d)
            w.step()

    stage = vt.stage_model(size=(0.8, 0.5), center=(0, 0), z=0.0)
    ds = mujoco.MjData(stage)

    def reset():
        for w in worlds:
            w.reset()

    def advance(dt):
        for w in worlds:
            step_world(w, w.t + dt)

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert)

    def panel():
        left = [w.name for w in worlds]
        right = [w.failed or f"sink {-w.d.qpos[0] * 1e3:7.3f} mm" for w in worlds]
        return [(vt.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right))]

    vt.run_viewer(stage, ds, advance=advance, reset=reset, draw=draw, panels=panel,
                  cam=dict(lookat=[0, 0, 0.1], distance=1.8, azimuth=-90, elevation=-20),
                  speed=speed)


if not args.no_window:
    print("\nOpening the viewer: four masses on a penalty floor (gold) and on MuJoCo's (blue).")
    show_viewer(args.speed)
