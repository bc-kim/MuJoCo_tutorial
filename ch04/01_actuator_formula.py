"""Lecture 4, slides 3-5: how an actuator turns ctrl into force.

Every MuJoCo actuator computes the same formula

    force  = gain * ctrl + b0 + b1 * length + b2 * velocity   (clamped to forcerange)
    torque = gear * force                                     (added to qfrc_actuator)

and the shortcut elements <motor>, <position>, <velocity> only fill in
gainprm and biasprm. This script

  1. prints the gain and bias each element writes into the model,
  2. recomputes actuator_force by hand and compares it with MuJoCo,
  3. shows that <position> and an equivalent <general> are the same thing,
  4. shows the silent ctrlrange clamping and named access to ctrl.

Then it opens a MuJoCo viewer with the three actuators driven by scripted
commands: a Python PD writes the shoulder motor's ctrl (often beyond +-1, so
you see ctrl and actuator_force differ), the elbow servo gets a square-wave
target angle (gold ghost arm), the wheel a square-wave target speed. The
panel recomputes gain*ctrl + bias for every actuator, live; the plots show
ctrl vs force, target vs angle and target vs speed.
Space pauses, Right arrow steps 2 ms while paused, Backspace restarts.

Run:   python 01_actuator_formula.py
       python 01_actuator_formula.py --no-window      (terminal output only)
       python -m mujoco.viewer --mjcf=actuators.xml   (move the sliders)
macOS: mjpython 01_actuator_formula.py                (the viewer needs mjpython)
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import live_view as lv

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "actuators.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. What each shortcut element writes into gainprm / biasprm (slides 3-4)
# --------------------------------------------------------------------------
print("=== 1. gain and bias of each actuator (slide 4 table) ===")
print(f"{'name':9} {'gain':>6} {'b0':>6} {'b1':>7} {'b2':>7} {'gear':>5}  ctrlrange")
for i in range(m.nu):
    a = m.actuator(i)
    print(f"{a.name:9} {a.gainprm[0]:6.0f} {a.biasprm[0]:6.0f} {a.biasprm[1]:7.0f} "
          f"{a.biasprm[2]:7.0f} {a.gear[0]:5.0f}  {a.ctrlrange}"
          f"{'' if m.actuator_ctrllimited[i] else '  (not limited)'}")
print("motor:    force = 1 * ctrl")
print("position: force = kp*ctrl - kp*q - kv*qdot = kp (ctrl - q) - kv qdot")
print("velocity: force = kv*ctrl - kv*qdot        = kv (ctrl - qdot)")

# --------------------------------------------------------------------------
# 2. Recompute the force by hand at an arbitrary state
# --------------------------------------------------------------------------
print("\n=== 2. force = gain*ctrl + b0 + b1*length + b2*velocity ===")
d.qpos[:] = [0.3, -0.4, 1.0]
d.qvel[:] = [0.5, 1.5, -2.0]
d.ctrl[:] = [0.7, 0.2, 3.0]           # torque cmd, target angle, target speed
mujoco.mj_forward(m, d)               # computes actuator_length/velocity/force

for i in range(m.nu):
    a = m.actuator(i)
    # length and velocity of the *actuator*: gear * joint position/velocity.
    # With gear = 1 (elbow, wheel) they equal the joint's q and qdot.
    L, V = d.actuator_length[i], d.actuator_velocity[i]
    by_hand = a.gainprm[0] * d.ctrl[i] + a.biasprm[0] + a.biasprm[1] * L + a.biasprm[2] * V
    print(f"{a.name:9} length {L:6.2f}  velocity {V:6.2f}  "
          f"by hand {by_hand:8.3f}  MuJoCo {d.actuator_force[i]:8.3f}  "
          f"joint torque {d.qfrc_actuator[i]:8.3f}")
print("joint torque = gear * force: the shoulder motor's 0.7 becomes 70 N*m.")

# --------------------------------------------------------------------------
# 3. <position> is just a <general> with a particular gain and bias
# --------------------------------------------------------------------------
print("\n=== 3. <position> == <general> with an affine bias ===")
pair = """
<mujoco><worldbody><body>
  <joint name="j" axis="0 1 0"/><geom size="0.1" mass="1"/>
</body></worldbody>
<actuator>
  <position name="servo" joint="j" kp="200" kv="20"/>
  <general  name="same"  joint="j" gaintype="fixed" gainprm="200"
            biastype="affine" biasprm="0 -200 -20"/>
</actuator></mujoco>"""
m2 = mujoco.MjModel.from_xml_string(pair)
for i in range(m2.nu):
    print(f"{m2.actuator(i).name:6} gaintype {m2.actuator_gaintype[i]} "
          f"gainprm {m2.actuator_gainprm[i, :3]}  biastype {m2.actuator_biastype[i]} "
          f"biasprm {m2.actuator_biasprm[i, :3]}")
print("Identical numbers: the shortcut only saves typing.")

# --------------------------------------------------------------------------
# 4. ctrlrange clamps silently, every step (slide 5)
# --------------------------------------------------------------------------
print("\n=== 4. ctrl outside ctrlrange is clamped silently ===")
mujoco.mj_resetData(m, d)
d.actuator("shoulder").ctrl = 5.0    # named access; same as d.ctrl[0]
mujoco.mj_step(m, d)
print(f"wrote ctrl = 5.0 -> after mj_step: d.ctrl[0] = {d.ctrl[0]:.1f}, "
      f"actuator_force = {d.actuator_force[0]:.1f}, "
      f"qfrc_actuator = {d.qfrc_actuator[0]:.1f} N*m")
# NOTE (slide 5 notes, slide 21): MuJoCo does NOT overwrite d.ctrl with the
# clamped value; it clamps internally when it computes the force. Printing
# d.ctrl after the step shows 5.0, so it does not reveal the clamping. Look
# at d.actuator_force (or clip yourself with m.actuator_ctrlrange) instead.
lo, hi = m.actuator_ctrlrange[0]
print(f"what the motor really used: clip(5.0, {lo}, {hi}) = {np.clip(5.0, lo, hi)}"
      " -> 100 N*m, not 500 N*m.")

# The order of d.ctrl is the order of <actuator> children in the file.
print("\nd.ctrl order:", [m.actuator(i).name for i in range(m.nu)])


# ==========================================================================
# Viewer: the same formula, live
# ==========================================================================
T_RUN = 8.0                      # two 4 s cycles of the scripted commands
KP_PY, KD_PY = 2.0, 0.3          # the Python PD that writes the shoulder ctrl


def commands(t, q, qd):
    """Scripted ctrl for [shoulder, elbow, wheel] at time t."""
    first_half = (t % 4.0) < 2.0
    q_target = 0.8 if first_half else -0.8                  # shoulder angle
    shoulder = KP_PY * (q_target - q[0]) - KD_PY * qd[0]    # can exceed +-1
    elbow = 1.0 if first_half else -1.0                     # target angle [rad]
    wheel = 6.0 if first_half else -6.0                     # target speed [rad/s]
    return np.array([shoulder, elbow, wheel]), q_target


def arm_tip(body, q, length=0.5):
    """End of a 0.5 m arm along x after rotating by q about the y axis."""
    return d.body(body).xpos + length * np.array([np.cos(q), 0, -np.sin(q)])


def show_viewer(speed):
    st = {"q_target": 0.8}
    pair = lambda a, b: [(a, lv.COLORS[0]), (b, lv.COLORS[1])]
    f_sh = lv.make_figure("shoulder motor: ctrl vs force", [0, T_RUN], [-4, 4],
                          pair("d.ctrl (written)", "actuator_force"))
    f_el = lv.make_figure("elbow position servo [rad]", [0, T_RUN], [-1.5, 1.5],
                          pair("ctrl = target", "q"))
    f_wh = lv.make_figure("wheel velocity servo [rad/s]", [0, T_RUN], [-8, 8],
                          pair("ctrl = target", "qdot"))

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        lv.clear(f_sh, f_el, f_wh)

    def tick():
        d.ctrl[:], st["q_target"] = commands(d.time, d.qpos, d.qvel)
        mujoco.mj_step(m, d)
        if round(d.time / m.opt.timestep) % 5 == 0:         # plot every 10 ms
            t = d.time
            lv.add_point(f_sh, 0, t, d.ctrl[0])
            lv.add_point(f_sh, 1, t, d.actuator_force[0])
            lv.add_point(f_el, 0, t, d.ctrl[1])
            lv.add_point(f_el, 1, t, d.qpos[1])
            lv.add_point(f_wh, 0, t, d.ctrl[2])
            lv.add_point(f_wh, 1, t, d.qvel[2])

    def draw(scn):
        gold = (1.0, 0.8, 0.2, 0.35)                         # target ghosts
        for body, target in [("upper_arm", st["q_target"]),
                             ("forearm", d.ctrl[1])]:
            lv.add_segment(scn, d.body(body).xpos, arm_tip(body, target),
                           gold, 0.045)
        for body, text, dz in [("upper_arm", "motor", -0.25),
                               ("forearm", "position", -0.25),
                               ("wheel", "velocity", 0.35)]:
            lv.add_label(scn, d.body(body).xpos + [0.2, 0, dz], text)

    def panel():
        labels = ["force = gain * ctrl + b0 + b1 L + b2 V"]
        values = ["ctrl -> used | by hand = MuJoCo | joint torque"]
        for i in range(m.nu):
            a = m.actuator(i)
            u = d.ctrl[i]
            if m.actuator_ctrllimited[i]:      # MuJoCo clips inside, silently
                u = np.clip(u, *m.actuator_ctrlrange[i])
            L, V = d.actuator_length[i], d.actuator_velocity[i]
            by_hand = (a.gainprm[0] * u + a.biasprm[0] + a.biasprm[1] * L
                       + a.biasprm[2] * V)
            labels.append(f"{a.name}")
            values.append(f"{d.ctrl[i]:+6.2f} -> {u:+6.2f} | {by_hand:+7.3f} = "
                          f"{d.actuator_force[i]:+7.3f} | {d.qfrc_actuator[i]:+7.2f} N*m")
        labels.append("time")
        values.append(f"{d.time:.2f} s   (shoulder gear 100: force 1 = 100 N*m)")
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 3.8, -8, 90
        cam.lookat[:] = [0.25, 0, 1.0]

    lv.run(m, d, tick=tick, reset=reset, sim_dt=m.opt.timestep, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_wh, f_el, f_sh],
           camera=camera, finished=lambda: d.time >= T_RUN - 1e-9)


if not args.no_window:
    print("\nOpening the viewer: the formula, live. Close it to end.")
    show_viewer(args.speed)
