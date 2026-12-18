"""Lecture 3, slides 32-33: the ideal rigid-contact laws, measured in MuJoCo.

Normal direction (slide 32): a contact either has a gap and no force, or no
gap and a pushing force; never a gap and a force, never a pull.
    phi >= 0,   f_n >= 0,   phi * f_n = 0
Tangent direction (slide 33), Coulomb friction: the friction force can be
anything up to mu * f_n while the contact sticks; it is exactly mu * f_n,
against the motion, while it slips. Pushes inside the friction cone stick,
pushes outside slip; the cone's half-angle is arctan(mu).

Part 1  A 1 kg box resting on the floor, then held 1 mm above it.
Part 2  The same box (mu = 0.6, so mu m g = 5.886 N) pushed sideways for 1 s
        with 3, 5, 5.8 and 7 N. Coulomb: the first three stick, 7 N slips
        with a = (7 - 5.886) / 1 = 1.114 m/s^2, i.e. 0.557 m in 1 s.
Part 3  The box on a slope of 20-35 degrees: it should hold up to
        arctan(0.6) = 30.96 degrees and slide beyond.

MuJoCo is soft (slide 36): the box rests 0.03 mm into the floor, and a box
that "sticks" still creeps a few millimetres per second.

Saves outputs/friction_slope.mp4 (slopes of 25, 30, 32 and 35 degrees).
After the terminal output, a viewer shows the same four slopes.

Run:   python 16_rigid_laws.py
       python 16_rigid_laws.py --no-window   (terminal output and video only)
macOS: mjpython 16_rigid_laws.py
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
                    help="terminal output and video only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

G, MU, MASS, HALF = 9.81, 0.6, 1.0, 0.05


def box_xml(slope_deg=0.0, z=HALF):
    """A 1 kg box (10 cm cube) on a plane tilted by slope_deg about y."""
    th = np.radians(slope_deg)
    # box centre: HALF above the tilted plane, plus the requested gap
    pos = np.array([np.sin(th), 0, np.cos(th)]) * z
    return f"""
    <mujoco><option timestep="0.002"/>
      <worldbody>
        <light pos="0 -1 2" dir="0 1 -1"/>
        <geom name="floor" type="plane" size="1 0.3 0.1" euler="0 {slope_deg} 0"
              friction="{MU} 0.005 0.0001" rgba="0.8 0.81 0.8 1"/>
        <body name="box" pos="{pos[0]} 0 {pos[2]}" euler="0 {slope_deg} 0"><freejoint/>
          <geom name="box" type="box" size="{HALF} {HALF} {HALF}" mass="{MASS}"
                friction="{MU} 0.005 0.0001" rgba="0.36 0.55 0.82 1"/></body>
      </worldbody></mujoco>"""


def normal_force(m, d):
    """Total normal force on the box from all its contacts [N]."""
    f6, total = np.zeros(6), 0.0
    for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, f6)
        total += f6[0]
    return total


# --------------------------------------------------------------------------
# Part 1: the normal law
# --------------------------------------------------------------------------
print("=== Part 1: the normal law, phi >= 0, f_n >= 0, phi * f_n = 0 ===")
m = mujoco.MjModel.from_xml_string(box_xml())
d = mujoco.MjData(m)
for _ in range(1000):                        # 2 s: settle
    mujoco.mj_step(m, d)
phi = min(c.dist for c in d.contact[:d.ncon])
print(f"resting on the floor:  phi = {phi * 1e3:+.2f} mm  ({d.ncon} corner contacts), "
      f"f_n = {normal_force(m, d):.2f} N  (m g = {MASS * G:.2f} N)")
m2 = mujoco.MjModel.from_xml_string(box_xml(z=HALF + 0.001))
m2.opt.gravity[:] = 0                        # held in place: no weight
d2 = mujoco.MjData(m2)
mujoco.mj_forward(m2, d2)
print(f"held 1 mm above:       phi = +1.00 mm, contacts found {d2.ncon}, f_n = "
      f"{normal_force(m2, d2):.2f} N")
print("Rigid law: phi = 0 exactly at rest. MuJoCo lets the box sink "
      f"{-phi * 1e3:.2f} mm (soft contact, slide 36).")


# --------------------------------------------------------------------------
# Part 2: pushing sideways
# --------------------------------------------------------------------------
print(f"\n=== Part 2: push sideways for 1 s (mu = {MU}, mu m g = {MU * MASS * G:.3f} N) ===")
for F in (3.0, 5.0, 5.8, 7.0):
    m = mujoco.MjModel.from_xml_string(box_xml())
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    x0, t0 = d.qpos[0], d.time
    while d.time < t0 + 1.0 - 1e-9:
        d.xfrc_applied[1, 0] = F
        mujoco.mj_step(m, d)
    moved, v = d.qpos[0] - x0, d.qvel[0]
    if F < MU * MASS * G:
        rule = "Coulomb: sticks"
    else:
        a = (F - MU * MASS * G) / MASS
        rule = f"Coulomb: slips, a = {a:.3f} m/s^2 -> {0.5 * a * 1e3:.0f} mm in 1 s"
    friction = F - MASS * v / 1.0           # mean friction force from the speed gained
    print(f"push {F:3.1f} N: moved {moved * 1e3:6.1f} mm, speed {v:.3f} m/s, mean friction "
          f"{friction:.2f} N   [{rule}]")


# --------------------------------------------------------------------------
# Part 3: the friction cone on a slope
# --------------------------------------------------------------------------
print(f"\n=== Part 3: box on a slope; cone half-angle arctan({MU}) = "
      f"{np.degrees(np.arctan(MU)):.2f} deg ===")


def slide_on_slope(deg, seconds=1.0):
    m = mujoco.MjModel.from_xml_string(box_xml(deg))
    d = mujoco.MjData(m)
    p0 = d.qpos[:3].copy()
    while d.time < seconds - 1e-9:
        mujoco.mj_step(m, d)
    return np.linalg.norm(d.qpos[:3] - p0)


for deg in (20, 25, 30, 31, 32, 35):
    s = slide_on_slope(deg)
    print(f"{deg:2d} deg (tan = {np.tan(np.radians(deg)):.3f}): slid {s * 1e3:6.1f} mm in 1 s  "
          f"-> {'holds' if np.tan(np.radians(deg)) <= MU else 'slips'} by Coulomb")


# --------------------------------------------------------------------------
# Video and viewer: four slopes side by side
# --------------------------------------------------------------------------
SLOPES = (25, 30, 32, 35)


def make_video(seconds=1.5):
    import viewer_tools as vt

    lanes = []
    for deg in SLOPES:
        spec = mujoco.MjSpec.from_string(box_xml(deg))
        vt.studio(spec)
        m = spec.compile()
        d = mujoco.MjData(m)
        p0 = d.qpos[:3].copy()

        def advance(t, m=m, d=d):
            while d.time < t - 1e-9:
                mujoco.mj_step(m, d)

        cam = mujoco.MjvCamera()
        cam.lookat[:] = [-0.3, 0, 0.2]
        cam.distance, cam.azimuth, cam.elevation = 1.3, 90, -8
        lanes.append(dict(title=f"{deg} deg, tan = {np.tan(np.radians(deg)):.2f}", m=m, d=d,
                          advance=advance, cam=cam,
                          value=lambda d=d, p0=p0: f"slid {np.linalg.norm(d.qpos[:3] - p0) * 1e3:5.0f} mm"))
    vt.lanes_video(OUT / "friction_slope.mp4", lanes, seconds, grid=True,
                   footer=f"limit {np.degrees(np.arctan(MU)):.1f} deg")


make_video()


def show_viewer(speed):
    import viewer_tools as vt

    worlds = [vt.World(mujoco.MjModel.from_xml_string(box_xml(deg)), f"{deg} deg",
                       offset=(0, (1.5 - i) * 0.7, 0), label_pos=(0, 0, 0.25))
              for i, deg in enumerate(SLOPES)]
    for w, deg in zip(worlds, SLOPES):
        w.p0 = w.d.qpos[:3].copy()
    stage = vt.stage_model(size=(1, 1.6), center=(0, 0), z=-0.6)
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
        right = [f"slid {np.linalg.norm(w.d.qpos[:3] - w.p0) * 1e3:6.1f} mm" for w in worlds]
        return [(vt.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right))]

    vt.run_viewer(stage, ds, advance=advance, reset=reset, draw=draw, panels=panel,
                  cam=dict(lookat=[0, 0, 0], distance=3.0, azimuth=0, elevation=-20),
                  speed=speed)


if not args.no_window:
    print(f"\nOpening the viewer: the box on slopes of {SLOPES} degrees.")
    show_viewer(args.speed)
