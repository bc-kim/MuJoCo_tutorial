"""Lecture 6, slide 27: friction is not one number, and which number MuJoCo uses.

Domain randomization (slides 26-29) needs a range for every parameter. For
friction, the range should come from a measurement, and it must be put on the
geom that MuJoCo actually reads.

Part 1  The tilt test of Lecture 3 (slide 33) as a measurement: tilt slowly,
        note the angle where the block starts to slide; mu = tan(angle).
        In MuJoCo the block 'slides' when it moves 50 mm within 1 s at that
        angle (its soft contact creeps a little below the limit).
Part 2  One mu per contact: MuJoCo combines the two geoms' coefficients with
        max() when they have the same priority (the default), and takes the
        higher-priority geom's values otherwise. A block with mu = 0.3 on a
        floor with mu = 0.5 slides at the floor's angle: randomizing the
        block's friction below 0.5 changes nothing.
Part 3  A randomized range that is really used: 8 draws of the block's mu in
        U(0.3, 0.7), with and without priority on the block.

The viewer tilts gravity slowly under three blocks on a mu = 0.5 floor:
mu 0.3 (same priority), mu 0.3 with priority 1, and mu 0.7; the panel shows
the angle and when each block starts to slide.

Run:   python 12_friction_range.py
       python 12_friction_range.py --no-window   (terminal only)
macOS: mjpython 12_friction_range.py
"""

import argparse
import time

import mujoco
import numpy as np

import viz

FLOOR_MU = 0.5


def block_xml(mu, priority, x=0.0, name="b"):
    return (f'<body name="{name}" pos="{x} 0 0.02"><freejoint/>'
            f'<geom type="box" size="0.02 0.02 0.02" mass="0.1" '
            f'friction="{mu} 0.005 0.0001" priority="{priority}" rgba="0.36 0.55 0.82 1"/>'
            f'</body>')


def model(blocks, floor_mu=FLOOR_MU):
    """blocks = [(mu, priority), ...] side by side in x; gravity set later."""
    bodies = "".join(block_xml(mu, pr, 0.15 * k, f"b{k}") for k, (mu, pr) in enumerate(blocks))
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><option timestep="0.002"/><worldbody>'
        f'<light pos="0 0 2" dir="0 0 -1"/>'
        f'<geom type="plane" size="5 5 0.1" friction="{floor_mu} 0.005 0.0001" '
        f'rgba="0.9 0.9 0.9 1"/>{bodies}</worldbody></mujoco>')


def tilt_gravity(m, deg):
    a = np.radians(deg)
    m.opt.gravity[:] = [9.81 * np.sin(a), 0, -9.81 * np.cos(a)]


def slides(mu, priority, deg, floor_mu=FLOOR_MU):
    """Does the block move 50 mm within 1 s on a slope of deg degrees?"""
    m = model([(mu, priority)], floor_mu)
    d = mujoco.MjData(m)
    tilt_gravity(m, deg)
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    return d.qpos[0] > 0.05


def slip_angle(mu, priority=0, floor_mu=FLOOR_MU):
    lo, hi = 0.0, 60.0
    for _ in range(16):                     # bisection to 0.001 deg
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if slides(mu, priority, mid, floor_mu) else (mid, hi)
    return hi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true", help="terminal only")
    args = parser.parse_args()

    print("=== Part 1 (slide 27): the tilt test as a measurement (block and floor with the same mu) ===")
    print("   mu    slip angle   tan(angle)   atan(mu)")
    for mu in [0.3, 0.5, 0.8]:
        a = slip_angle(mu, floor_mu=mu)
        print(f"  {mu:.1f}    {a:6.2f} deg     {np.tan(np.radians(a)):.3f}      "
              f"{np.degrees(np.arctan(mu)):5.2f} deg")

    print(f"\n=== Part 2 (slide 27): one mu per contact (floor mu = {FLOOR_MU}) ===")
    print("  block mu   same priority      block priority 1")
    for mu in [0.3, 0.5, 0.7]:
        a0, a1 = slip_angle(mu, 0), slip_angle(mu, 1)
        print(f"    {mu:.1f}      {a0:5.1f} deg (mu {np.tan(np.radians(a0)):.2f})   "
              f"{a1:5.1f} deg (mu {np.tan(np.radians(a1)):.2f})")
    print("  Same priority: the contact uses max(block, floor). With priority 1 on the "
          "block, the block's mu.")

    print("\n=== Part 3 (slide 27): randomize the block's mu in U(0.3, 0.7), 8 draws ===")
    draws = np.random.default_rng(0).uniform(0.3, 0.7, 8)
    for pr, label in [(0, "same priority"), (1, "block priority 1")]:
        mus = [np.tan(np.radians(slip_angle(mu, pr))) for mu in draws]
        print(f"  {label:17s} measured mu: " + " ".join(f"{x:.2f}" for x in mus)
              + f"   ({sum(x < 0.5 for x in mus)} of 8 below the floor's 0.5)")
    print("  drawn              mu:      " + " ".join(f"{x:.2f}" for x in draws))

    if not args.no_window:
        show_viewer()


def show_viewer():
    blocks = [(0.3, 0), (0.3, 1), (0.7, 0)]
    names = ["mu 0.3, same priority", "mu 0.3, priority 1", "mu 0.7"]
    m = model(blocks)
    d = mujoco.MjData(m)
    keys = viz.Keys()
    state = {}

    def reset():
        mujoco.mj_resetData(m, d)
        state["deg"], state["slid"] = 0.0, [None] * len(blocks)
        tilt_gravity(m, 0.0)

    reset()
    with viz.launch(m, d, keys, distance=0.6, elevation=-20, azimuth=90,
                    lookat=[0.15, 0, 0.02]) as v:
        while v.is_running():
            start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.steps(10)):
                state["deg"] = min(state["deg"] + 0.01, 45.0)        # 5 deg/s
                tilt_gravity(m, state["deg"])
                mujoco.mj_step(m, d)
                for k in range(len(blocks)):
                    if state["slid"][k] is None and d.qpos[7 * k] - 0.15 * k > 0.01:
                        state["slid"][k] = state["deg"]
            v.sync()
            vals = [f"slid at {a:.1f} deg (tan = {np.tan(np.radians(a)):.2f})" if a else
                    "holding" for a in state["slid"]]
            viz.show_overlays(v, [
                (viz.GRID.mjGRID_TOPLEFT, "\n".join(["slope (gravity tilt)"] + names),
                 "\n".join([f"{state['deg']:.1f} deg, floor mu {FLOOR_MU}"] + vals)),
                (viz.GRID.mjGRID_BOTTOMLEFT, *viz.key_help(keys, reset="tilt again"))])
            viz.pace(start, 10 * m.opt.timestep)


if __name__ == "__main__":
    main()
