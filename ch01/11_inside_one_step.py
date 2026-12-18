"""Lecture 1, slide 21: what a physics engine does inside one step.

A one-joint (1R) arm swings forward and hits a box on the floor. We stop at
one time step during the hit and print what each stage of that step produced:

  1. Collision detection   which geoms touch, where, and how deep
  2. Constraint solving    the contact forces that stop the penetration
  3. Integration           acceleration -> new velocity -> new position

All three happen inside every call to mj_step, once every h = 2 ms.

After the terminal output, a MuJoCo viewer opens at the same moment, paused
just before that step. Right arrow runs ONE stage at a time:
  1. collision detection  contact points appear (yellow), with their depth
  2. constraint solving   contact force arrows appear (red), in newtons
  3. integration          the new qvel and qpos (the panel shows old -> new)
Space plays the rest of the push at 0.25x; the plots show the contact forces
and the arm velocity. Backspace goes back to the step before the hit.

Run:   python 11_inside_one_step.py
       python 11_inside_one_step.py --no-window   (terminal + saved PNG only)
       (writes outputs/inside_one_step.png and prints the three stages)
macOS: mjpython 11_inside_one_step.py             (the viewer needs mjpython)
"""

import argparse
import shutil
import time
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np

import viz

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="960" offheight="720"/>
    <map force="0.03"/>
    <scale contactwidth="0.03" contactheight="0.006" forcewidth="0.012"/>
    <rgba contactpoint="1 .8 0 1" contactforce=".85 .15 .1 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".85 .9 .87" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".9 .9 .9" rgb2=".8 .8 .8" width="64" height="64"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="1 1 .1" material="grid"/>
    <geom type="cylinder" fromto="0 .1 0  0 .1 .5" size=".03" rgba=".45 .45 .45 1"/>
    <body name="arm" pos="0 0 .5">
      <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0.02"/>
      <geom name="link" type="capsule" fromto="0 0 0 0 0 -.42" size=".02" mass=".5" rgba=".18 .31 .25 1"/>
      <geom name="tip" type="box" pos="0 0 -.45" size=".03 .03 .03" mass=".3" rgba=".85 .55 .15 1"/>
    </body>
    <body name="box" pos=".12 0 .05">
      <freejoint/>
      <geom name="box" type="box" size=".05 .05 .05" mass=".2" friction=".5 .005 .0001" rgba=".3 .45 .75 1"/>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder" ctrlrange="-3 3"/></actuator>
</mujoco>
"""

KP, KD = 8.0, 0.8
Q_START, Q_GOAL = np.radians(-30), np.radians(40)   # swing from behind to past the box
RATE = np.radians(30)                               # the target moves at 30 deg/s: a slow, steady push


def describe(m, d):
    """Print the three stages for the current time step (call after mj_forward)."""
    print(f"\nt = {d.time:.3f} s  ->  t + h = {d.time + m.opt.timestep:.3f} s   (h = {m.opt.timestep * 1000:.0f} ms)")

    print("\n1. Collision detection")
    print(f"   {d.ncon} contacts")
    rows = []
    for i, c in enumerate(d.contact[: d.ncon]):
        g1, g2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        rows.append((g1, g2, c.pos.copy(), -c.dist * 1000, c.frame[:3].copy()))
        print(f"   {g1:>5} - {g2:<5} at x = {c.pos[0]:.3f}, z = {c.pos[2]:.3f} m   "
              f"penetration {-c.dist * 1000:5.2f} mm   normal {np.round(c.frame[:3], 2)}")

    print("\n2. Constraint solving (force on the second geom, in the contact frame)")
    f6 = np.zeros(6)
    totals = {}
    for i, c in enumerate(d.contact[: d.ncon]):
        mujoco.mj_contactForce(m, d, i, f6)
        g1, g2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        key = f"{g1}-{g2}"
        n, t = f6[0], np.hypot(f6[1], f6[2])
        tot = totals.setdefault(key, [0.0, 0.0])
        tot[0] += n
        tot[1] += t
    for key, (n, t) in totals.items():
        print(f"   {key:<11} normal {n:6.2f} N   friction {t:5.2f} N")
    return totals


def main():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    arm = m.joint("shoulder").qposadr[0]
    box_x = m.joint(1).qposadr[0]          # the free joint: x, y, z, quaternion
    box_dx = m.joint(1).dofadr[0]
    d.qpos[arm] = Q_START

    # run until the arm has been pushing the box for a while
    pushing = 0
    while d.time < 3.0:
        target = min(Q_START + RATE * d.time, Q_GOAL)
        d.ctrl[0] = KP * (target - d.qpos[arm]) + KD * (RATE - d.qvel[arm])
        mujoco.mj_forward(m, d)
        touching = any({m.geom(c.geom1).name, m.geom(c.geom2).name} == {"tip", "box"}
                       for c in d.contact[: d.ncon])
        pushing = pushing + 1 if touching else 0
        if pushing == 1:                   # the first step of the hit
            break
        mujoco.mj_step(m, d)
    hit = mujoco.MjData(m)                 # the viewer starts from this state
    mujoco.mj_copyData(hit, m, d)

    # ---- the step we look at
    totals = describe(m, d)
    q0, v0, a0 = d.qpos[arm], d.qvel[arm], d.qacc[arm]
    x0, vx0 = d.qpos[box_x], d.qvel[box_dx]
    h = m.opt.timestep

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.08, 0, 0.16]
    cam.distance, cam.elevation, cam.azimuth = 0.62, -14, 90
    with mujoco.Renderer(m, 720, 960) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        media.write_image(str(OUT / "inside_one_step.png"), r.render())

    mujoco.mj_step(m, d)
    print("\n3. Integration (semi-implicit Euler)")
    print(f"   arm:  a = {a0:7.2f} rad/s^2   v {v0:6.3f} -> {d.qvel[arm]:6.3f} rad/s   "
          f"q {np.degrees(q0):6.2f} -> {np.degrees(d.qpos[arm]):6.2f} deg")
    print(f"   check v + h a = {v0 + h * a0:6.3f} rad/s")
    print(f"   box:  vx {vx0:6.3f} -> {d.qvel[box_dx]:6.3f} m/s   x {x0:.4f} -> {d.qpos[box_x]:.4f} m")
    print(f"\nSaved {OUT / 'inside_one_step.png'} (yellow: contact points, red arrows: contact forces)")
    return m, hit


# ==========================================================================
# Viewer: the same step, one stage per Right arrow
# ==========================================================================
T_PLAY = 3.0                         # Space plays the push until t = 3 s
PAIR_RGB = {"tip-box": (0.95, 0.55, 0.15), "floor-box": (0.35, 0.55, 0.95)}
STAGES = [  # name, the MuJoCo functions that run in this stage
    ("1 Collision detection", "mj_fwdPosition (kinematics, then collision)"),
    ("2 Constraint solving", "mj_fwdVelocity ... mj_fwdConstraint"),
    ("3 Integration", "mj_Euler (semi-implicit Euler)"),
]


def control(m, d):
    """The same slow push as in main()."""
    arm = m.joint("shoulder").qposadr[0]
    target = min(Q_START + RATE * d.time, Q_GOAL)
    d.ctrl[0] = KP * (target - d.qpos[arm]) + KD * (RATE - d.qvel[arm])


def pairs(m, d, forces):
    """Contacts grouped by geom pair: count, deepest penetration, mean position
    and (forces=True, after the solver) the summed normal and friction force."""
    out, f6 = {}, np.zeros(6)
    for i, c in enumerate(d.contact[: d.ncon]):
        key = f"{m.geom(c.geom1).name}-{m.geom(c.geom2).name}"
        p = out.setdefault(key, dict(n=0, pen=0.0, pos=np.zeros(3), normal=0.0, friction=0.0))
        p["n"] += 1
        p["pen"] = max(p["pen"], -c.dist * 1000)
        p["pos"] += c.pos
        if forces:
            mujoco.mj_contactForce(m, d, i, f6)
            p["normal"] += f6[0]
            p["friction"] += np.hypot(f6[1], f6[2])
    for p in out.values():
        p["pos"] /= p["n"]
    return out


def show_viewer(m, hit, speed):
    import mujoco.viewer

    d = mujoco.MjData(m)
    arm = m.joint("shoulder").qposadr[0]
    box_x = m.joint(1).qposadr[0]
    h = m.opt.timestep
    keys = viz.Keys()
    fig_f = viz.make_figure("contact normal force [N]", [1.0, T_PLAY], [0, 10],
                            list(PAIR_RGB.items()), yformat="%.0f", grid=(5, 6))
    fig_v = viz.make_figure("arm velocity qvel [rad/s]", [1.0, T_PLAY], [-1.0, 1.0],
                            [("arm qvel", (0.3, 0.8, 0.4))], grid=(5, 5))
    st = {}

    def reset():
        mujoco.mj_copyData(d, m, hit)       # paused, just before the hit step
        st.update(stage=0, before=None, found={}, forces={}, qacc=0.0)
        viz.clear(fig_f, fig_v)
        keys.paused, keys.single = True, 0

    def stage_step():
        """Right arrow: run only the next stage of mj_step."""
        if st["stage"] == 3:                # a new step starts at stage 1
            st["stage"] = 0
            control(m, d)
        if st["stage"] == 0:
            st["before"] = dict(t=d.time, q=d.qpos[arm], v=d.qvel[arm], x=d.qpos[box_x])
            mujoco.mj_fwdPosition(m, d)     # kinematics + collision detection
            st["found"], st["forces"] = pairs(m, d, forces=False), {}
        elif st["stage"] == 1:
            mujoco.mj_fwdVelocity(m, d)
            mujoco.mj_fwdActuation(m, d)
            mujoco.mj_fwdAcceleration(m, d)
            mujoco.mj_fwdConstraint(m, d)   # the solver: contact forces, qacc
            st["forces"] = pairs(m, d, forces=True)
            st["qacc"] = d.qacc[arm]
            for i, key in enumerate(PAIR_RGB):
                viz.add_point(fig_f, i, d.time, st["forces"].get(key, {}).get("normal", 0.0))
        else:
            mujoco.mj_Euler(m, d)           # semi-implicit Euler: qvel, qpos, time
            viz.add_point(fig_v, 0, d.time, d.qvel[arm])
        st["stage"] += 1

    def finished():
        return d.time >= T_PLAY - 1e-9 and st["stage"] in (0, 3)

    def full_step():
        """Space: finish the current step, or run one whole step (= mj_step)."""
        if finished():
            return
        stage_step()
        while st["stage"] < 3:
            stage_step()

    def stage_panel():
        """The three stages; under each one that has run, what it produced."""
        s, b = st["stage"], st["before"]
        t = b["t"] if b else d.time
        left = [f"inside one mj_step at t = {t:.3f} s"]
        right = [f"h = {h * 1000:.0f} ms" + ("" if s else "   (press Right)")]
        for i, (name, fn) in enumerate(STAGES):
            left.append(("[x] " if i < s else "--> " if i == s else "[  ] ") + name)
            right.append(fn)
            if i == 0 and s >= 1:
                for key, p in st["found"].items():
                    left.append(f"        {key}")
                    right.append(f"{p['n']} contacts, {p['pen']:.2f} mm deep")
            elif i == 1 and s >= 2:
                for key, p in st["forces"].items():
                    left.append(f"        {key}")
                    right.append(f"normal {p['normal']:.2f} N, friction {p['friction']:.2f} N")
                left.append("        arm qacc")
                right.append(f"{st['qacc']:.2f} rad/s^2")
            elif i == 2 and s >= 3:
                left += ["        arm qvel", "        arm qpos", "        box x"]
                right += [f"{b['v']:.3f} -> {d.qvel[arm]:.3f} rad/s"
                          f"   (v + h a = {b['v'] + h * st['qacc']:.3f})",
                          f"{np.degrees(b['q']):.2f} -> {np.degrees(d.qpos[arm]):.2f} deg",
                          f"{b['x']:.4f} -> {d.qpos[box_x]:.4f} m"]
        return "\n".join(left), "\n".join(right)

    def decorate(scn):
        """A label at each touching pair: depth, and the force after stage 2."""
        s = st["stage"]
        for key, p in (st["forces"] if s >= 2 else st["found"] if s >= 1 else {}).items():
            text = f"{key}  {p['pen']:.2f} mm"
            if s >= 2:
                text += f"  {p['normal']:.1f} N"
            up = 0.05 if key == "tip-box" else -0.03
            viz.add_label(scn, p["pos"] + [0, -0.06, up], text, (*PAIR_RGB.get(key, (1, 1, 1)), 1))

    per_frame = 4                           # 4 steps of 2 ms per frame
    frame_dt = per_frame * h / speed
    vis = mujoco.mjtVisFlag
    reset()                                 # hit was saved after mj_forward
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.16, 0, 0.2]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.1, -10, 90
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            singles, keys.single = keys.single, 0
            with v.lock():
                if not keys.paused:
                    for _ in range(per_frame):
                        full_step()
                for _ in range(singles):
                    stage_step()
                # contacts exist after stage 1, contact forces after stage 2
                v.opt.flags[vis.mjVIS_CONTACTPOINT] = st["stage"] >= 1
                v.opt.flags[vis.mjVIS_CONTACTFORCE] = st["stage"] >= 2
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            extra = [("yellow / red", "contact points / contact forces")]
            if finished():
                extra.append(("t = 3 s", "finished: Backspace to start again"))
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *stage_panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, step_text="next stage",
                                 reset_text="back to the step before the hit", extra=extra)),
            ], [fig_f, fig_v])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved PNG only")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    model, hit_state = main()
    if not args.no_window:
        print("\nOpening the viewer: Right arrow runs one stage, Space plays the push.")
        show_viewer(model, hit_state, args.speed)
