"""Lecture 2, slides 5, 10 and 15: a two-link arm in MJCF (two_link.xml).

Slide 5 shows the loop of section 4 (load, MjData, while/mj_step) as the shape
of every simulation script, with the qvel it prints once per second. Slide 10 draws this model as a tree of bodies and shows sections 1 and 3 below
(parents, positions in the parent frame, the tip when j1 turns 90 degrees);
slide 15 shows the XML, the defaults and the swing video.

Reads the model as a tree, shows what the <default> block filled in, checks
the end-effector site against forward kinematics by hand, then lets the arm
swing in the viewer (both joints start with a velocity; damping="0.1" from
the default class slows it down).

    ee = (0.3 cos q1 + 0.25 cos(q1 + q2),  0.3 sin q1 + 0.25 sin(q1 + q2),  0.1)

The viewer shows the tree and the default values in a panel, the site 'ee'
next to a yellow ghost sphere at the hand-computed position (they coincide),
a trail of the end effector, and plots of the joint velocities decaying.
Space pauses, Right arrow steps once while paused, Backspace restarts.

It also writes outputs/two_link_swing.mp4, the video on slide 15 (no window needed).

Run:   python 04_two_link_arm.py               (opens the viewer)
       python 04_two_link_arm.py --speed 0.25  (slow motion)
       python 04_two_link_arm.py --no-window   (same run, no window, 5 s)
macOS: mjpython 04_two_link_arm.py
"""

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

import viz

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "two_link.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. The kinematic tree
# --------------------------------------------------------------------------
print("=== 1. The kinematic tree ===")
for b in range(m.nbody):
    name = m.body(b).name or "world"
    parent = m.body(m.body_parentid[b]).name or "world"
    joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j] == b]
    print(f"body {b}: {name:6s} parent = {parent:6s} pos in parent = "
          f"{m.body_pos[b]}  joints = {joints}")
print(f"nq = {m.nq}, nv = {m.nv}, ngeom = {m.ngeom}, nsite = {m.nsite}")

# --------------------------------------------------------------------------
# 2. What the <default> block filled in
# --------------------------------------------------------------------------
print("\n=== 2. Values from <default> ===")
print(f"joint damping = {m.dof_damping}  (from <joint damping='0.1'/>)")
for g in range(1, m.ngeom):                  # geom 0 is the floor
    print(f"geom {g} on {m.body(m.geom_bodyid[g]).name}: "
          f"type = {mujoco.mjtGeom(m.geom_type[g]).name}, radius = "
          f"{m.geom_size[g, 0]}, half-length = {m.geom_size[g, 1]:.3f}")
print("fromto sets the capsule's length and placement; the radius 0.03 "
      "comes from the default.")
print(f"link masses (capsules, rho = 1000): {m.body_mass[1:].round(4)} kg")


# --------------------------------------------------------------------------
# 3. The end-effector site vs forward kinematics by hand
# --------------------------------------------------------------------------
def ee_by_hand(q1, q2):
    return np.array([0.3 * np.cos(q1) + 0.25 * np.cos(q1 + q2),
                     0.3 * np.sin(q1) + 0.25 * np.sin(q1 + q2),
                     0.1])


print("\n=== 3. Site 'ee' vs forward kinematics ===")
for q in [(0.0, 0.0), (np.pi / 2, 0.0), (0.5, -1.0)]:
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)        # positions only; mj_forward also works
    print(f"q = ({q[0]:5.2f}, {q[1]:5.2f})  site = {d.site('ee').xpos.round(4)}"
          f"  by hand = {ee_by_hand(*q).round(4)}")


# --------------------------------------------------------------------------
# 4. Simulate: the arm swings in the horizontal plane and slows down
# --------------------------------------------------------------------------
def run(headless: bool, duration: float = 5.0, speed: float = 1.0):
    mujoco.mj_resetData(m, d)
    d.qvel[:] = [3.0, -6.0]           # rad/s, start both joints moving
    print("\n=== 4. Free swing with joint damping 0.1 ===")
    print(f"t = {d.time:4.1f} s  qvel = {d.qvel.round(3)}")

    def report():
        if abs(d.time - round(d.time)) < m.opt.timestep / 2 and d.time > 0:
            print(f"t = {d.time:4.1f} s  qvel = {d.qvel.round(3)}  "
                  f"ee = {d.site('ee').xpos.round(3)}")

    if headless:
        while d.time < duration:
            mujoco.mj_step(m, d)
            mujoco.mj_kinematics(m, d)    # site_xpos for the new qpos
            report()
        return
    show_viewer(report, speed)


# --------------------------------------------------------------------------
# Viewer: tree and defaults, site vs hand FK, trail, velocity plots
# --------------------------------------------------------------------------
PLOT_T = 3.0


def tree_panel():
    labels = ["kinematic tree", "world", "  link1  (j1 hinge z)",
              "    link2  (j2 hinge z)", "      site ee", "",
              "from <default>", "  joint damping", "  capsule radius"]
    values = ["", "", f"pos {m.body_pos[1].round(2)}",
              f"pos {m.body_pos[2].round(2)}",
              f"pos {m.site_pos[0].round(2)}", "", "",
              f"{m.dof_damping}", f"{m.geom_size[1:, 0]}"]
    return "\n".join(labels), "\n".join(values)


def show_viewer(report, speed):
    import mujoco.viewer

    keys = viz.Keys()
    fig = viz.make_figure("joint velocity [rad/s]", [0, PLOT_T], [-6, 3],
                          [("qvel j1", (0.3, 0.5, 0.95)),
                           ("qvel j2", (0.95, 0.5, 0.2))],
                          xformat="%.1f", yformat="%.0f", grid=(4, 4))
    trail = deque(maxlen=200)

    def reset():
        mujoco.mj_resetData(m, d)
        d.qvel[:] = [3.0, -6.0]
        mujoco.mj_forward(m, d)
        viz.clear(fig)
        trail.clear()

    def tick():
        mujoco.mj_step(m, d)
        mujoco.mj_kinematics(m, d)    # after mj_step, site_xpos is one step old
        report()
        k = round(d.time / m.opt.timestep)
        if k % 5 == 0:
            trail.append(d.site("ee").xpos.copy())
            if d.time <= PLOT_T:
                viz.add_point(fig, 0, d.time, d.qvel[0])
                viz.add_point(fig, 1, d.time, d.qvel[1])

    def live_panel():
        hand = ee_by_hand(*d.qpos)
        site = d.site("ee").xpos
        fmt = dict(precision=4, floatmode="fixed", suppress_small=True)
        labels = ["time", "q (j1, j2)", "qvel", "site ee  (MuJoCo)",
                  "by hand  (yellow ghost)", "difference"]
        values = [f"{d.time:.2f} s", np.array2string(d.qpos, **fmt),
                  np.array2string(d.qvel, **fmt),
                  np.array2string(site, **fmt), np.array2string(hand, **fmt),
                  f"{np.linalg.norm(site - hand):.1e} m"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for p in trail:
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p,
                         (0.2, 0.8, 0.3, 0.6))
        viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03] * 3,
                     ee_by_hand(*d.qpos), (1.0, 0.85, 0.1, 0.45))

    per_frame = 8
    frame_dt = per_frame * m.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.6, -55, 90
        v.cam.lookat[:] = [0, 0.05, 0.1]
        tree = tree_panel()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                # mj_step computes positions BEFORE it integrates, so after
                # a step d.site_xpos belongs to the previous qpos. Update
                # the kinematics to compare site and hand FK at the same q.
                mujoco.mj_kinematics(m, d)
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *tree),
                (viz.FONT, viz.GRID.mjGRID_TOPRIGHT, *live_panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="swing again",
                                 extra=[("green dots", "end-effector trail")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def arm_video(seconds: float = 5.0):
    """The video on slide 15: the free swing of run(), seen from above, with
    the site 'ee', the hand-computed position (gold ring) and a trail.
    Saved to outputs/two_link_swing.mp4."""
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(HERE / "two_link.xml"))
    viz.studio(spec)
    spec.geom("floor").size = [4, 4, 0.1]      # a larger floor for the wide video frame
    mv = spec.compile()
    dv = mujoco.MjData(mv)
    dv.qvel[:] = [3.0, -6.0]                     # the same start as run()
    mujoco.mj_forward(mv, dv)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.1]
    cam.distance, cam.azimuth, cam.elevation = 1.3, 90, -62
    trail = deque(maxlen=90)
    mid, small = viz.font(24), viz.font(22)

    def advance(t):
        while dv.time < t - 1e-9:
            mujoco.mj_step(mv, dv)
            mujoco.mj_kinematics(mv, dv)          # after mj_step, site_xpos is one step old
            if round(dv.time / mv.opt.timestep) % 10 == 0:
                trail.append(dv.site("ee").xpos.copy())

    def decorate(scn):
        for k, p in enumerate(trail):
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p,
                         (0.2, 0.7, 0.35, 0.25 + 0.75 * k / max(len(trail), 1)))
        viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.034] * 3, ee_by_hand(*dv.qpos),
                     (1.0, 0.75, 0.1, 0.45))

    def overlay(draw, scn):
        ee, fk = dv.site("ee").xpos, ee_by_hand(*dv.qpos)
        lines = [f"t = {dv.time:.2f} s    qvel = [{dv.qvel[0]:6.2f} {dv.qvel[1]:6.2f}] rad/s",
                 f"site ee      = [{ee[0]:7.4f} {ee[1]:7.4f} {ee[2]:.2f}]",
                 f"FK by hand   = [{fk[0]:7.4f} {fk[1]:7.4f} {fk[2]:.2f}]  (gold)"]
        for k, ln in enumerate(lines):
            viz.text(draw, (24, 22 + 36 * k), ln, mid, fill=(40, 40, 40))
        viz.text(draw, (24, 690), "damping 0.1 from <default> slows both joints   green: end-effector trail",
                 small, fill=(70, 70, 70), anchor="ls", box=False)

    viz.record(mv, dv, advance, seconds, cam, out / "two_link_swing.mp4", decorate, overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", action="store_true",
                        dest="no_window",
                        help="run 5 s of simulated time without a window")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    arm_video()
    run(args.no_window, speed=args.speed)
