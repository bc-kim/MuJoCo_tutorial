"""Lecture 3, slides 30-31: what happens between two time steps.

MuJoCo moves time forward in jumps of h and checks for overlap only at the
end of each jump. Two consequences, measured here:

Part 1  The first overlap is up to v*h. A 1 kg ball (radius 0.1 m) hits the
        floor at about 1 m/s; for h = 0.5, 2 and 10 ms we drop it from 20
        slightly different heights and print the overlap at the first step
        that sees the floor. It lies between 0 and v*h.
Part 2  A thin wall can be missed, or pushed through. A 10 g ball (radius
        5 mm) flies at 3 m/s at a 2 mm wall:
          h = 20 ms   60 mm per step: no step lands in the wall, never seen
          h = 0.5 ms  seen, but the default soft contact (slide 37) lets it
                      sink past the middle of the wall: pushed through
        Even a 20 mm wall is pushed through with the default contact; a
        stiffer contact (solref 0.004, h = 2 ms) stops it.

Saves outputs/between_steps.mp4 (the four cases of Part 2, slowed down 25x).
After the terminal output, a viewer shows the same four lanes.

Run:   python 15_between_steps.py
       python 15_between_steps.py --no-window   (terminal output and video only)
macOS: mjpython 15_between_steps.py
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
parser.add_argument("--speed", type=float, default=0.04,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

G = 9.81


# --------------------------------------------------------------------------
# Part 1: the overlap at the first step that sees the floor
# --------------------------------------------------------------------------
def first_overlap(h, drop):
    """Drop a 1 kg ball (radius 0.1 m) from `drop` metres above the floor.
    Return the overlap at the first step with a contact, and the speed."""
    xml = f"""
    <mujoco><option timestep="{h}"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <body pos="0 0 {0.1 + drop}"><freejoint/>
          <geom type="sphere" size="0.1" mass="1"/></body>
      </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    while d.time < 1.0:
        v = -d.qvel[2]
        mujoco.mj_step(m, d)
        if d.ncon:
            return -d.contact[0].dist, v
    return None, None


print("=== Part 1: overlap at the first step that sees the floor (v about 1 m/s) ===")
drop0 = 1.0 ** 2 / (2 * G)                      # falls 51 mm: hits at 1 m/s
for h in (0.0005, 0.002, 0.010):
    over = []
    for k in range(20):                         # 20 drop heights, 0.5 mm apart
        o, v = first_overlap(h, drop0 + k * 0.0005)
        over.append(o)
    over = np.array(over)
    print(f"h = {h * 1e3:4.1f} ms   v*h = {1.0 * h * 1e3:5.1f} mm   first overlap "
          f"{over.min() * 1e3:5.2f} to {over.max() * 1e3:5.2f} mm")


# --------------------------------------------------------------------------
# Part 2: a thin wall
# --------------------------------------------------------------------------
V, R = 3.0, 0.005                               # 3 m/s, 5 mm radius, 10 g
CASES = [  # title, h, wall thickness, solref
    ("2 mm wall, h = 20 ms", 0.020, 0.002, "0.02 1"),
    ("2 mm wall, h = 0.5 ms", 0.0005, 0.002, "0.02 1"),
    ("20 mm wall, h = 2 ms", 0.002, 0.020, "0.02 1"),
    ("20 mm wall, solref 0.004, h = 2 ms", 0.002, 0.020, "0.004 1"),
]


def wall_xml(h, thick, solref):
    return f"""
    <mujoco><option timestep="{h}" gravity="0 0 0"/>
      <worldbody>
        <light pos="0.1 0 0.5" dir="0 0 -1"/>
        <geom name="table" type="plane" size="0.3 0.1 0.01" pos="0.1 0 -0.04"
              contype="0" conaffinity="0" rgba="0.8 0.81 0.8 1"/>
        <geom name="wall" type="box" size="{thick / 2} 0.04 0.04" pos="0.1 0 0"
              solref="{solref}" rgba="0.18 0.31 0.25 1"/>
        <body name="ball" pos="0 0 0"><freejoint/>
          <geom name="ball" type="sphere" size="{R}" mass="0.01" solref="{solref}"
                rgba="0.36 0.55 0.82 1"/></body>
      </worldbody></mujoco>"""


def wall_run(h, thick, solref, x0=0.0, t_end=0.1):
    m = mujoco.MjModel.from_xml_string(wall_xml(h, thick, solref))
    d = mujoco.MjData(m)
    d.qpos[0], d.qvel[0] = x0, V
    seen, deepest = 0, 0.0
    while d.time < t_end:
        mujoco.mj_step(m, d)
        if d.ncon:
            seen += 1
            deepest = max(deepest, -d.contact[0].dist)
    through = d.qpos[0] > 0.1
    return seen, deepest, through, d.qpos[0]


print(f"\n=== Part 2: a 10 g ball (r = {R * 1e3:g} mm) at {V:g} m/s against a thin wall ===")
print("Three start positions each (the ball is at a different place when the steps fall).")
for title, h, thick, solref in CASES:
    res = [wall_run(h, thick, solref, x0) for x0 in (0.0, 0.003, 0.007)]
    seen = [r[0] for r in res]
    deep = [f"{r[1] * 1e3:.1f}" for r in res]
    out = ["through" if r[2] else "stopped" for r in res]
    print(f"{title:36s} v*h = {V * h * 1e3:4.1f} mm   steps in contact {seen}   "
          f"deepest overlap {deep} mm   {out}")
print("With the default contact (timeconst 20 ms) the ball gets more than halfway into "
      "even the 20 mm wall,\nwhere the contact normal flips and pushes it out the far side. "
      "A stiffer contact (solref 0.004) stops it.")


# --------------------------------------------------------------------------
# Video: the three cases of Part 2, slowed down
# --------------------------------------------------------------------------
SLOW = 25.0


def make_video(seconds=2.5):
    import viewer_tools as vt

    lanes = []
    for title, h, thick, solref in CASES:
        spec = mujoco.MjSpec.from_string(wall_xml(h, thick, solref))
        vt.studio(spec)
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qvel[0] = V
        st = dict(seen=0, deep=0.0)

        def advance(t, m=m, d=d, st=st):
            while d.time < t / SLOW - 1e-9:
                mujoco.mj_step(m, d)
                if d.ncon:
                    st["seen"] += 1
                    st["deep"] = max(st["deep"], -d.contact[0].dist)

        def value(d=d, st=st):
            where = "through" if d.qpos[0] > 0.1 else ("stopped" if d.qvel[0] <= 0 else "flying")
            return f"in contact {st['seen']} steps, {where}"

        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.1, 0, 0]
        cam.distance, cam.azimuth, cam.elevation = 0.33, 90, -62
        lanes.append(dict(title=title, m=m, d=d, advance=advance, cam=cam, value=value))
    vt.lanes_video(OUT / "between_steps.mp4", lanes, seconds, grid=True,
                   footer=f"{SLOW:g}x slower")


make_video()


# --------------------------------------------------------------------------
# Viewer: the same three lanes
# --------------------------------------------------------------------------
def show_viewer(speed):
    import viewer_tools as vt

    worlds = []
    for i, (title, h, thick, solref) in enumerate(CASES):
        m = mujoco.MjModel.from_xml_string(wall_xml(h, thick, solref))

        def init(w):
            w.d.qvel[0] = V
        worlds.append(vt.World(m, title, offset=(0, (1.5 - i) * 0.1, 0), init=init,
                               label_pos=(0.0, 0.0, 0.05), blowup=5.0))
    stage = vt.stage_model(size=(0.4, 0.4), center=(0.1, 0), z=-0.05)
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
        right = [f"x = {w.d.qpos[0] * 1e3:6.1f} mm, contacts now {w.d.ncon}" for w in worlds]
        return [(vt.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right))]

    vt.run_viewer(stage, ds, advance=advance, reset=reset, draw=draw, panels=panel,
                  cam=dict(lookat=[0.08, 0, 0], distance=0.5, azimuth=90, elevation=-70),
                  speed=speed)


if not args.no_window:
    print("\nOpening the viewer: the four thin-wall cases, slowed down.")
    show_viewer(args.speed)
