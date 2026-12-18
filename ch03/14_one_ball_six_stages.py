"""Lecture 3, slides 7-12, 14-15: one ball through the six stages of mj_step.

The simplest object that touches every stage: a 1 kg ball (radius 0.1 m) that
can only move up and down (a slide joint), so every quantity is ONE number.

    - a damper on the rail (2 N s/m)          -> stage 2, qfrc_passive
    - a motor pushing it up with 2 N          -> stage 3, qfrc_actuator
    - gravity                                 -> stage 2, qfrc_bias
    - the floor: the ball has just hit it, 0.5 mm deep, moving down at
      0.5 m/s                                  -> stages 1 and 5

We call the stages one at a time and print what each one computes:

  1 Position      mj_fwdPosition      ball height, M, the contact and its depth
  2 Velocity      mj_fwdVelocity      qfrc_bias (gravity), qfrc_passive (damper)
  3 Actuation     mj_fwdActuation     qfrc_actuator (motor)
  4 Acceleration  mj_fwdAcceleration  qacc_smooth: the acceleration without the floor
  5 Constraint    mj_fwdConstraint    contact force, qacc
  6 Integration   mj_Euler            new qvel, qpos, time

and check the result against one call to mj_step. Both condim are 1 (normal
force only), so the contact is one constraint row; with the default condim 3 it
would be four rows (slide 39).

After the terminal output, a viewer shows the ball: Right arrow runs ONE stage
and draws the force that stage adds (gold: gravity, green: damper, blue: motor,
red: contact); the panel shows the numbers. Space runs the simulation (the ball
settles on the floor), Backspace starts again.

Run:   python 14_one_ball_six_stages.py
       python 14_one_ball_six_stages.py --no-window   (terminal output only)
macOS: mjpython 14_one_ball_six_stages.py
"""

import argparse

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=0.25,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

BALL_XML = """
<mujoco model="one_ball">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 -1 2" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="0.5 0.5 0.1" condim="1" rgba="0.85 0.85 0.85 1"/>
    <!-- The rail: a slide joint along z, with a damper on it. qpos = height of the centre. -->
    <body name="ball">
      <joint name="rail" type="slide" axis="0 0 1" damping="2"/>
      <geom name="ball" type="sphere" size="0.1" mass="1" condim="1" rgba="0.36 0.55 0.82 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="rail" gear="1"/>
  </actuator>
</mujoco>
"""

Z0, V0, CTRL = 0.0995, -0.5, 2.0      # 0.5 mm into the floor, moving down, 2 N up

m = mujoco.MjModel.from_xml_string(BALL_XML)


def set_state(d):
    mujoco.mj_resetData(m, d)
    d.qpos[0] = Z0
    d.qvel[0] = V0
    d.ctrl[0] = CTRL


def line(name, value, note=""):
    print(f"  {name:22} = {value:<12} {note}")


d = mujoco.MjData(m)
set_state(d)
h = m.opt.timestep
print("One ball on a vertical rail: m = 1 kg, r = 0.1 m, damper b = 2 N s/m,"
      f" motor ctrl = {CTRL} N, h = {h * 1000:.0f} ms")
print(f"state at t = 0: qpos (height) = {Z0} m, qvel = {V0} m/s, ctrl = {CTRL}")

# -- Stage 1: needs only qpos ----------------------------------------------
mujoco.mj_fwdPosition(m, d)
M = np.zeros((1, 1))
mujoco.mj_fullM(m, d, M)
print("\n1 Position (mj_fwdPosition): from qpos only")
line("ball centre z", f"{d.geom('ball').xpos[2]:.4f} m", "(1a forward kinematics)")
line("M", f"{M[0, 0]:.3f} kg", "(1b inertia: for a slide joint, just the mass)")
line("ncon", d.ncon, "(1c-1d collision: ball-floor)")
c = d.contact[0]
line("contact dist", f"{c.dist * 1000:+.2f} mm", "(negative: overlap)")
line("contact normal", str(np.round(c.frame[:3], 3)), "(first axis of the contact frame)")
line("nefc", d.nefc, "(1e one constraint row: condim 1)")

# -- Stage 2: needs qvel --------------------------------------------------
mujoco.mj_fwdVelocity(m, d)
print("\n2 Velocity (mj_fwdVelocity): forces that depend on qpos and qvel")
line("qfrc_bias", f"{d.qfrc_bias[0]:+.3f} N", "(c: gravity m g; no Coriolis on a rail)")
line("qfrc_passive", f"{d.qfrc_passive[0]:+.3f} N",
     f"(damper: -b v = -2 x ({V0}) )")

# -- Stage 3: needs ctrl ---------------------------------------------------
mujoco.mj_fwdActuation(m, d)
print("\n3 Actuation (mj_fwdActuation): ctrl -> force")
line("qfrc_actuator", f"{d.qfrc_actuator[0]:+.3f} N", f"(gear 1 x ctrl {CTRL})")

# -- Stage 4: everything except the floor ----------------------------------
mujoco.mj_fwdAcceleration(m, d)
qfrc_smooth = d.qfrc_smooth[0]
print("\n4 Acceleration (mj_fwdAcceleration): as if there were no floor")
line("qfrc_smooth", f"{qfrc_smooth:+.3f} N", "(passive + actuator - bias)")
line("qacc_smooth", f"{d.qacc_smooth[0]:+.3f} m/s^2", "(M^-1 qfrc_smooth)")

# -- Stage 5: the floor ------------------------------------------------------
mujoco.mj_fwdConstraint(m, d)
K, B, imp = d.efc_KBIP[0, 0], d.efc_KBIP[0, 1], d.efc_KBIP[0, 2]
print("\n5 Constraint (mj_fwdConstraint): the solver adds the floor")
line("r (efc_pos)", f"{d.efc_pos[0] * 1000:+.2f} mm", "(violation: the depth)")
line("v (efc_vel)", f"{d.efc_vel[0]:+.3f} m/s", "(how fast it grows)")
line("impedance d", f"{imp:.4f}", "(from solimp at this depth, slide 38)")
line("b, k = d K", f"{B:.2f}, {imp * K:.0f}", "(from solref and d, slides 36-37)")
line("a* (efc_aref)", f"{d.efc_aref[0]:+.2f} m/s^2",
     f"(= -b v - k r = {-B * d.efc_vel[0]:.2f} + {-imp * K * d.efc_pos[0]:.2f})")
line("contact force f", f"{d.efc_force[0]:+.3f} N", "(efc_force, along the normal)")
line("qfrc_constraint", f"{d.qfrc_constraint[0]:+.3f} N", "(J^T f; J = 1 here)")
line("qacc", f"{d.qacc[0]:+.3f} m/s^2", "(with the floor)")
blend = (1 - imp) * d.qacc_smooth[0] + imp * d.efc_aref[0]
print(f"  one contact row: qacc = (1 - d) qacc_smooth + d a* = {1 - imp:.3f} x"
      f" ({d.qacc_smooth[0]:.2f}) + {imp:.3f} x {d.efc_aref[0]:.2f} = {blend:.3f}"
      f"  (solver: {d.qacc[0]:.3f})")
print(f"  f = M (qacc - qacc_smooth) = {M[0, 0]:.0f} x ({d.qacc[0]:.3f} -"
      f" ({d.qacc_smooth[0]:.3f})) = {M[0, 0] * (d.qacc[0] - d.qacc_smooth[0]):.3f} N")
hard = (0 - V0) / h
print(f"  (a perfectly hard floor would stop the ball in one step: qacc = {hard:.0f} m/s^2;"
      f" the soft contact asks for {d.qacc[0]:.1f})")
check = M[0, 0] * d.qacc[0] + d.qfrc_bias[0] - (
    d.qfrc_passive[0] + d.qfrc_actuator[0] + d.qfrc_constraint[0])
print(f"  check  M qacc + c - (passive + actuator + constraint) = {check:.1e}")
print(f"         {M[0, 0]:.0f} x {d.qacc[0]:.3f} + {d.qfrc_bias[0]:.3f}"
      f" = {d.qfrc_passive[0]:.3f} + {d.qfrc_actuator[0]:.3f}"
      f" + {d.qfrc_constraint[0]:.3f}")

# -- Stage 6: integrate ------------------------------------------------------
v_new = d.qvel[0] + h * d.qacc[0]
z_new = d.qpos[0] + h * v_new
mujoco.mj_Euler(m, d)
print("\n6 Integration (mj_Euler, semi-implicit; the damper is implicit)")
line("qvel", f"{d.qvel[0]:+.4f} m/s", f"(by hand v + h qacc: {v_new:+.4f})")
line("qpos", f"{d.qpos[0]:.6f} m", f"(by hand z + h v_new: {z_new:.6f})")
line("time", f"{d.time:.3f} s")
print("  The hand values differ slightly: MuJoCo's Euler treats the joint damper"
      " implicitly (slide 28).")

d_step = mujoco.MjData(m)
set_state(d_step)
mujoco.mj_step(m, d_step)
print(f"\nmj_step from the same state gives qpos {d_step.qpos[0]:.6f}, qvel"
      f" {d_step.qvel[0]:+.4f}: identical = "
      f"{np.array_equal(d.qpos, d_step.qpos) and np.array_equal(d.qvel, d_step.qvel)}")

# Where the ball ends up: it settles where the floor carries m g - 2 N.
d_rest = mujoco.MjData(m)
set_state(d_rest)
while d_rest.time < 2.0:
    mujoco.mj_step(m, d_rest)
mujoco.mj_forward(m, d_rest)
print(f"after 2 s at rest: depth {(0.1 - d_rest.qpos[0]) * 1000:.3f} mm,"
      f" contact force {d_rest.efc_force[0]:.3f} N (= m g - 2 N ="
      f" {9.81 - CTRL:.2f})")


# Picture for slide 7: the ball at the frozen moment, contact point in yellow.
def save_picture(path):
    import matplotlib.pyplot as plt
    import viewer_tools as vt
    spec = mujoco.MjSpec.from_string(BALL_XML)
    vt.studio(spec)
    mp = spec.compile()
    dp = mujoco.MjData(mp)
    dp.qpos[0] = Z0
    mujoco.mj_forward(mp, dp)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.75, 90, -8
    cam.lookat[:] = [0, 0, 0.1]
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
    with mujoco.Renderer(mp, 480, 640) as r:
        r.update_scene(dp, cam, opt)
        plt.imsave(path, r.render())
    print(f"saved {path}")


try:
    from pathlib import Path
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    save_picture(out / "one_ball.png")
except Exception as e:          # no OpenGL (e.g. a headless server without EGL)
    print("picture skipped:", e)


# ==========================================================================
# Viewer: the stages one key press at a time
# ==========================================================================
STAGES = [("1 Position", mujoco.mj_fwdPosition),
          ("2 Velocity", mujoco.mj_fwdVelocity),
          ("3 Actuation", mujoco.mj_fwdActuation),
          ("4 Acceleration", mujoco.mj_fwdAcceleration),
          ("5 Constraint", mujoco.mj_fwdConstraint),
          ("6 Integration", mujoco.mj_Euler)]


def show_viewer(speed):
    import viewer_tools as vt

    d = mujoco.MjData(m)
    dv = mujoco.MjData(m)
    st = {"stage": 0}

    def reset():
        set_state(d)
        st["stage"] = 0

    def stage_step():
        if st["stage"] == 6:
            st["stage"] = 0
        STAGES[st["stage"]][1](m, d)
        st["stage"] += 1

    def advance(dt):
        for _ in range(max(1, int(round(dt / m.opt.timestep)))):
            while st["stage"] not in (0, 6):
                stage_step()
            mujoco.mj_step(m, d)
            st["stage"] = 6

    def draw(scn, opt, pert):
        mujoco.mj_copyData(dv, m, d)
        mujoco.mj_kinematics(m, dv)
        s = st["stage"] if st["stage"] < 6 else 6
        p = np.array([0.0, -0.12, dv.qpos[0]])
        arrows = []                 # (force [N], colour, label, after stage)
        if s >= 2:
            arrows += [(-d.qfrc_bias[0], (0.75, 0.54, 0.06, 1), "gravity"),
                       (d.qfrc_passive[0], (0.18, 0.55, 0.3, 1), "damper")]
        if s >= 3:
            arrows.append((d.qfrc_actuator[0], (0.36, 0.55, 0.82, 1), "motor"))
        if s >= 5:
            arrows.append((d.qfrc_constraint[0], (0.75, 0.22, 0.17, 1), "contact"))
        for i, (f, rgba, label) in enumerate(arrows):
            q = p + [0.07 * i, 0, 0]
            vt.add_connector(scn, q, q + [0, 0, 0.02 * f], rgba, 0.006,
                             mujoco.mjtGeom.mjGEOM_ARROW)
            vt.add_label(scn, q + [0, 0, 0.02 * f + 0.02], f"{label} {f:+.1f} N")

    def panels():
        s = st["stage"]
        left, right = ["stage of mj_step"], ["computes"]
        vals = [f"z {d.qpos[0]:.4f} m, {d.ncon} contact",
                f"bias {d.qfrc_bias[0]:+.2f}, passive {d.qfrc_passive[0]:+.2f}",
                f"actuator {d.qfrc_actuator[0]:+.2f}",
                f"qacc_smooth {d.qacc_smooth[0]:+.2f}",
                f"contact {d.qfrc_constraint[0]:+.2f}, qacc {d.qacc[0]:+.2f}",
                f"qvel {d.qvel[0]:+.4f}, t {d.time:.3f}"]
        for i, (name, _) in enumerate(STAGES):
            mark = "[x]" if i < s else ("-->" if i == s else "[  ]")
            left.append(f"{mark} {name}")
            right.append(vals[i] if i < s else "")
        return [(vt.GRID.mjGRID_TOPLEFT, "\n".join(left), "\n".join(right))]

    set_state(d)
    vt.run_viewer(m, dv, advance=advance, reset=reset, single=stage_step,
                  draw=draw, panels=panels,
                  cam=dict(distance=0.9, elevation=-5, azimuth=90,
                           lookat=[0, 0, 0.12]),
                  contacts=True, speed=speed, start_paused=True,
                  single_help="next stage (when paused)")


if not args.no_window:
    print("\nOpening the viewer: Right arrow runs one stage, Space runs mj_step.")
    show_viewer(args.speed)
