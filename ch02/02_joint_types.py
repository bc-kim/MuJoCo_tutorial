"""Lecture 2, slides 11-12: joint types, nq/nv and velocities.

  free   nq = 7 (position + unit quaternion)   nv = 6
  ball   nq = 4 (unit quaternion)              nv = 3
  slide  nq = 1                                nv = 1
  hinge  nq = 1                                nv = 1

Because rotations are stored as quaternions, nq can be larger than nv.
A velocity is NOT (qpos2 - qpos1) / dt: use mj_differentiatePos, and go the
other way with mj_integratePos.

The script prints everything to the terminal first, then opens a MuJoCo
viewer with the four joint types side by side (no gravity), each moving:
    free   spins about z at 2 rad/s      ball   spins about a tilted axis
    slide  oscillates on a spring        hinge  turns at 1 rad/s
A panel shows nq, nv, qpos and qvel of every joint live (note 7 vs 6 and
4 vs 3), and a plot compares, for the free body's spin about z:
    true qvel (2 rad/s), mj_differentiatePos (2 rad/s), and the plain
    difference of the quaternion's z entry, which swings between -1 and 1.
Space pauses, Right arrow steps once while paused, Backspace restarts.

It also writes outputs/joint_types.mp4, the video on slide 11 (no window needed).

Run:   python 02_joint_types.py
       python 02_joint_types.py --no-window   (terminal output only)
macOS: mjpython 02_joint_types.py             (the viewer needs mjpython)
"""

import argparse
import time

import mujoco
import numpy as np

import viz


def one_joint(jtype: str) -> mujoco.MjModel:
    """A single body with one joint of the given type."""
    joint = "<freejoint/>" if jtype == "free" else f'<joint type="{jtype}"/>'
    xml = f"""<mujoco><worldbody>
      <body pos="0 0 1">{joint}<geom type="box" size=".1 .1 .1"/></body>
    </worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


# --------------------------------------------------------------------------
# 1. The table on slide 11, measured
# --------------------------------------------------------------------------
print("=== 1. nq and nv per joint type ===")
print(f"{'type':6} {'nq':>3} {'nv':>3}   qpos at rest")
for jtype in ["free", "ball", "slide", "hinge"]:
    m = one_joint(jtype)
    d = mujoco.MjData(m)
    print(f"{jtype:6} {m.nq:3d} {m.nv:3d}   {d.qpos}")

# --------------------------------------------------------------------------
# 2. The two examples at the bottom of slide 11
# --------------------------------------------------------------------------
print("\n=== 2. Whole models ===")
seven_hinges = "<mujoco><worldbody>" + "".join(
    f'<body pos="0 0 0.1"><joint type="hinge" axis="0 1 0"/>'
    f'<geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02"/>'
    for _ in range(7)) + "</body>" * 7 + "</worldbody></mujoco>"
m = mujoco.MjModel.from_xml_string(seven_hinges)
print(f"7 hinges:  nq = {m.nq}, nv = {m.nv}")
m = one_joint("free")
print(f"free box:  nq = {m.nq}, nv = {m.nv}")

# A floating-base robot (free joint + hinges) always has nq = nv + 1.
from robot_descriptions import go2_mj_description  # noqa: E402
m = mujoco.MjModel.from_xml_path(go2_mj_description.MJCF_PATH)
print(f"Unitree Go2 (free base + 12 hinges): nq = {m.nq}, nv = {m.nv}")
GO2 = (m.nq, m.nv)                               # for the viewer panel

# A body with no joint is welded to its parent: it adds no coordinates.
welded = """<mujoco><worldbody>
  <body name="base" pos="0 0 1"><joint type="hinge"/><geom size=".05"/>
    <body name="welded" pos="0.2 0 0"><geom size=".05"/></body>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(welded)
print(f"2 bodies, 1 joint (the child body has none): nbody = {m.nbody - 1}, "
      f"nq = {m.nq}, body_weldid = {m.body_weldid}")

# --------------------------------------------------------------------------
# 3. Velocity from two positions: plain difference vs mj_differentiatePos
# --------------------------------------------------------------------------
print("\n=== 3. Never compute a velocity as a plain difference of qpos ===")
m = one_joint("free")
d = mujoco.MjData(m)
d.qvel[:] = [0.5, 0.0, 0.0, 0.0, 0.0, 2.0]   # move along x, spin about z
dt = 0.01
q1 = d.qpos.copy()
mujoco.mj_integratePos(m, d.qpos, d.qvel, dt)   # q2 = q1 "+" qvel * dt
q2 = d.qpos.copy()

naive = (q2 - q1) / dt                           # shape (7,): wrong size!
v = np.zeros(m.nv)
mujoco.mj_differentiatePos(m, v, dt, q1, q2)     # shape (6,): correct
print(f"true qvel                     = {d.qvel}")
print(f"(q2 - q1)/dt          (nq = 7) = {naive.round(4)}")
print(f"mj_differentiatePos   (nv = 6) = {v.round(4)}")
print("The naive difference has 7 entries and the angular part is a")
print("quaternion rate (about half the angular velocity), not rad/s.")

# The ball joint: the same point
m = one_joint("ball")
q1 = np.array([1.0, 0, 0, 0])
angle = 0.3                                    # rotate 0.3 rad about z
q2 = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
v = np.zeros(3)
mujoco.mj_differentiatePos(m, v, 1.0, q1, q2)
print(f"ball joint, 0.3 rad about z in 1 s: mj_differentiatePos = {v.round(4)}, "
      f"plain difference = {(q2 - q1).round(4)}")


# ==========================================================================
# Window: the four joint types moving side by side
# ==========================================================================
SHOWCASE = """
<mujoco>
  <option gravity="0 0 0"/>
  <default><geom contype="0" conaffinity="0"/></default>  <!-- no contacts -->
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="1.4 0.6 0.1" rgba=".9 .9 .9 1"/>
    <body name="free" pos="-0.9 0 0.4">
      <freejoint name="free"/>
      <geom type="box" size=".1 .1 .1" rgba=".85 .3 .25 1"/>
      <geom type="box" size=".11 .02 .02" pos=".05 0 .09" rgba="1 1 1 1"
            density="0"/>
    </body>
    <body name="ball" pos="-0.3 0 0.4">
      <joint name="ball" type="ball"/>
      <geom type="box" size=".1 .1 .1" rgba=".95 .6 .1 1"/>
      <geom type="box" size=".11 .02 .02" pos=".05 0 .09" rgba="1 1 1 1"
            density="0"/>
    </body>
    <body name="slide" pos="0.3 0 0.4">
      <joint name="slide" type="slide" axis="1 0 0" stiffness="20"/>
      <geom type="box" size=".1 .1 .1" rgba=".25 .65 .3 1"/>
    </body>
    <body name="hinge" pos="0.9 0 0.4">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom type="box" size=".1 .1 .1" rgba=".2 .45 .9 1"/>
      <geom type="box" size=".11 .02 .02" pos=".05 0 .09" rgba="1 1 1 1"
            density="0"/>
    </body>
  </worldbody>
</mujoco>"""
NAMES = ["free", "ball", "slide", "hinge"]
SPIN = 2.0                                   # free body: rad/s about z
BALL_W = 1.5 * np.array([0, 1, 1]) / np.sqrt(2)
PLOT_T = 6.0                                 # width of the plot window [s]


def show_viewer():
    import mujoco.viewer

    ms = mujoco.MjModel.from_xml_string(SHOWCASE)
    ds = mujoco.MjData(ms)
    keys = viz.Keys()
    fig = viz.make_figure("free body, rotation about z [rad/s]", [0, PLOT_T],
                          [-2, 3], [("true qvel[5]", (0.2, 0.6, 1.0)),
                                    ("mj_differentiatePos", (0.9, 0.9, 0.2)),
                                    ("(q2 - q1)/dt, quat z", (1.0, 0.3, 0.3))],
                          xformat="%.0f", yformat="%.0f",
                          grid=(4, 6))
    jnt = {n: ms.joint(n) for n in NAMES}
    fadr = jnt["free"].dofadr[0]
    fq = jnt["free"].qposadr[0]
    state = {"t0": 0.0}

    def reset():
        mujoco.mj_resetData(ms, ds)
        ds.qvel[fadr + 5] = SPIN
        ds.qvel[jnt["ball"].dofadr[0]:jnt["ball"].dofadr[0] + 3] = BALL_W
        ds.qvel[jnt["slide"].dofadr[0]] = 0.4
        ds.qvel[jnt["hinge"].dofadr[0]] = 1.0
        mujoco.mj_forward(ms, ds)
        viz.clear(fig)
        state["t0"] = 0.0
        fig.range[0] = [0, PLOT_T]

    def tick():
        q1 = ds.qpos.copy()
        mujoco.mj_step(ms, ds)
        h = ms.opt.timestep
        v = np.zeros(ms.nv)
        mujoco.mj_differentiatePos(ms, v, h, q1, ds.qpos)
        naive = (ds.qpos - q1) / h
        step = round(ds.time / h)
        if step % 10:
            return
        if ds.time > state["t0"] + PLOT_T:          # next plot window
            state["t0"] += PLOT_T
            fig.range[0] = [state["t0"], state["t0"] + PLOT_T]
            viz.clear(fig)
        viz.add_point(fig, 0, ds.time, ds.qvel[fadr + 5])
        viz.add_point(fig, 1, ds.time, v[fadr + 5])
        viz.add_point(fig, 2, ds.time, naive[fq + 6])

    def fmt(a):
        return np.array2string(np.asarray(a), precision=2, floatmode="fixed",
                               suppress_small=True, sign=" ")

    def panel():
        labels, values = [], []
        for n in NAMES:
            j = jnt[n]
            nq = {0: 7, 1: 4}.get(int(ms.jnt_type[j.id]), 1)
            nv = {0: 6, 1: 3}.get(int(ms.jnt_type[j.id]), 1)
            qa, da = j.qposadr[0], j.dofadr[0]
            labels += [f"{n}   qpos  nq = {nq}", f"         qvel  nv = {nv}"]
            values += [fmt(ds.qpos[qa:qa + nq]), fmt(ds.qvel[da:da + nv])]
        labels += ["", "this model", "Unitree Go2"]
        values += ["", f"nq = {ms.nq}, nv = {ms.nv}",
                   f"nq = {GO2[0]}, nv = {GO2[1]}  (free base + 12 hinges)"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for n in NAMES:
            p = ms.body(n).pos
            viz.add_label(scn, [p[0] - 0.05, -0.2, 0.15], n)
        # angular velocity arrows (free and ball: qvel is in the body frame)
        for n, w_local in [("free", ds.qvel[fadr + 3:fadr + 6]),
                           ("ball", ds.qvel[jnt["ball"].dofadr[0]:
                                            jnt["ball"].dofadr[0] + 3])]:
            b = ds.body(n)
            w = b.xmat.reshape(3, 3) @ w_local
            g = viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0],
                             b.xpos, (0.2, 0.6, 1.0, 1))
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.015,
                                     b.xpos, b.xpos + 0.2 * w)

    per_frame = 8
    frame_dt = per_frame * ms.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(ms, ds, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.3, -15, 90
        v.cam.lookat[:] = [0, 0, 0.65]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="start again",
                                 extra=[("time", f"{ds.time:.2f} s"),
                                        ("blue arrows", "angular velocity"),
                                        ("plot: blue", "true qvel[5] = 2"),
                                        ("plot: yellow",
                                         "mj_differentiatePos (on blue)"),
                                        ("plot: red",
                                         "(q2 - q1)/dt, quaternion z")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def joint_video(seconds: float = 6.0):
    """The video on slide 11: the four joint types of the viewer, moving, with
    nq and nv under each body. Saved to outputs/joint_types.mp4."""
    from pathlib import Path
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    spec = mujoco.MjSpec.from_string(SHOWCASE)
    viz.studio(spec)
    for g in spec.geoms:                      # a larger floor for the wide video frame
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.size = [4, 4, 0.1]
    ms = spec.compile()
    ds = mujoco.MjData(ms)
    jnt = {n: ms.joint(n) for n in NAMES}
    ds.qvel[jnt["free"].dofadr[0] + 5] = SPIN
    ds.qvel[jnt["ball"].dofadr[0]:jnt["ball"].dofadr[0] + 3] = BALL_W
    ds.qvel[jnt["slide"].dofadr[0]] = 0.4
    ds.qvel[jnt["hinge"].dofadr[0]] = 1.0
    mujoco.mj_forward(ms, ds)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.36]
    cam.distance, cam.azimuth, cam.elevation = 1.95, 90, -12
    big, small = viz.font(30, bold=True), viz.font(21)
    motion = {"free": "spins about z", "ball": "spins, tilted axis",
              "slide": "slides on a spring", "hinge": "turns about z"}
    counts = {"free": (7, 6), "ball": (4, 3), "slide": (1, 1), "hinge": (1, 1)}

    def advance(t):
        while ds.time < t - 1e-9:
            mujoco.mj_step(ms, ds)

    def decorate(scn):                 # angular velocity arrows, as in the viewer
        for n in ("free", "ball"):
            a = jnt[n].dofadr[0] + (3 if n == "free" else 0)
            b = ds.body(n)
            w = b.xmat.reshape(3, 3) @ ds.qvel[a:a + 3]
            g = viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], b.xpos,
                             (0.2, 0.6, 1.0, 1))
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.015,
                                     b.xpos, b.xpos + 0.2 * w)

    def overlay(draw, scn):
        for n in NAMES:
            x = ms.body(n).pos[0]
            u, v = viz.project(scn, [x, 0, 0.58], 1280, 720)
            viz.text(draw, (u, v), n, big, anchor="ms", box=False)
            u, v = viz.project(scn, [x, -0.12, 0.2], 1280, 720)
            nq, nv = counts[n]
            viz.text(draw, (u, v), f"nq {nq} · nv {nv}", big, fill=(46, 78, 63), anchor="mt")
            viz.text(draw, (u, v + 42), motion[n], small, fill=(70, 70, 70), anchor="mt")
        viz.text(draw, (24, 24), f"t = {ds.time:.2f} s   no gravity   blue arrows: angular velocity", small,
                 fill=(70, 70, 70), box=False)

    viz.record(ms, ds, advance, seconds, cam, out / "joint_types.mp4", decorate, overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no window")
    args = parser.parse_args()
    joint_video()
    if not args.no_window:
        print("\nOpening the viewer: four joint types side by side.")
        show_viewer()
