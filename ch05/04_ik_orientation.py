"""Lecture 5, slide 15: adding orientation to the IK target.

  1. "Never subtract angles": an error across +-180 deg, quaternion vs angles.
  2. The slide's quaternion error code, checked against a known rotation.
  3. Position-only IK (slide 12) vs 6-D IK (slide 15) for a grasp pose: the
     position-only answer reaches the point but tilts the gripper.
  4. Weighting the rows: metres vs radians.

The script prints everything to the terminal first and saves the slide-15
picture outputs/ik_orientation.png (position only vs 6-D), then opens a
MuJoCo viewer where both IKs run side by side, one iteration at a time, from the
home pose: the solid arm is the 6-D IK (position + orientation), the orange
ghost the position-only IK. Coordinate frames (x red, y green, z blue) are
drawn at the target and at both tool centre points, with the approach axis
extended as a line: the ghost reaches the point but its frame stays tilted.
Plots: angle error and log10 position error per iteration.
  Space pause / resume, Right arrow one iteration while paused,
  Backspace restart, Enter change the orientation row weight.

Run:   python 04_ik_orientation.py
       python 04_ik_orientation.py --no-window    (terminal output and the picture)
macOS: mjpython 04_ik_orientation.py
"""

import argparse
import time

import mujoco
import numpy as np

import viz
from panda_scene import (DOWN, load_model, orientation_error, reset_home,
                         solve_ik, solve_ik_pose)

np.set_printoptions(precision=4, suppress=True, linewidth=100)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no windows")
args = parser.parse_args()


def quat_from_axis_angle(axis, angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), angle)
    return q


def angle_between(m, d, ee, q_target):
    return np.linalg.norm(orientation_error(m, d, ee, q_target))


# --------------------------------------------------------------------------
# 1. Never subtract angles
# --------------------------------------------------------------------------
print("=== 1. Error across +-180 deg ===")
yaw_cur, yaw_tgt = np.deg2rad(179.0), np.deg2rad(-179.0)
print(f"Angle subtraction: {np.rad2deg(yaw_tgt - yaw_cur):8.1f} deg")
q_cur = quat_from_axis_angle([0, 0, 1], yaw_cur)
q_tgt = quat_from_axis_angle([0, 0, 1], yaw_tgt)
q_inv, q_err, w = np.zeros(4), np.zeros(4), np.zeros(3)
mujoco.mju_negQuat(q_inv, q_cur)
mujoco.mju_mulQuat(q_err, q_tgt, q_inv)
mujoco.mju_quat2Vel(w, q_err, 1.0)
print(f"Quaternion error:  {np.rad2deg(w[2]):8.1f} deg about z   (w = {w})")
print("Subtracting angles would turn the wrist almost a full circle.")

# --------------------------------------------------------------------------
# 2. Slide-15 code: check the sign and frame of w
# --------------------------------------------------------------------------
print("\n=== 2. Slide-15 error code on the Panda's tcp site ===")
m = load_model()
d = mujoco.MjData(m)
ee = m.site("tcp").id
reset_home(m, d)

q_cur = np.zeros(4)
mujoco.mju_mat2Quat(q_cur, d.site_xmat[ee])
# Target: the current orientation turned by +0.3 rad about the WORLD z axis.
q_turn = quat_from_axis_angle([0, 0, 1], 0.3)
q_target = np.zeros(4)
mujoco.mju_mulQuat(q_target, q_turn, q_cur)
w = orientation_error(m, d, ee, q_target)       # the slide's five lines
print(f"tcp orientation now: {q_cur}")
print(f"w for +0.3 rad about world z: {w}")
print("w is axis * angle in the WORLD frame, the same frame as jacr from")
print("mj_jacSite, so e = [dx, w] and J = [jacp; jacr] match row by row.")

# --------------------------------------------------------------------------
# 3. Position-only vs 6-D IK for a grasp pose
# --------------------------------------------------------------------------
print("\n=== 3. Position-only vs position + orientation ===")
target_pos = np.array([0.30, 0.40, 0.15])       # off to the side, low
d_plan = mujoco.MjData(m)

reset_home(m, d_plan)
solve_ik(m, d_plan, target_pos, ee)
mujoco.mj_forward(m, d_plan)
e_pos = np.linalg.norm(target_pos - d_plan.site_xpos[ee])
e_ang = angle_between(m, d_plan, ee, DOWN)
z_axis = d_plan.site_xmat[ee].reshape(3, 3)[:, 2]
print(f"position only: pos error {e_pos * 1e3:6.3f} mm, "
      f"rotation error {np.rad2deg(e_ang):5.1f} deg, approach axis tilted "
      f"{np.rad2deg(np.arccos(-z_axis[2])):4.1f} deg from straight down")

reset_home(m, d_plan)
_, e_pos, e_ang = solve_ik_pose(m, d_plan, target_pos, DOWN, ee)
z_axis = d_plan.site_xmat[ee].reshape(3, 3)[:, 2]
print(f"6-D:           pos error {e_pos * 1e3:6.3f} mm, "
      f"rotation error {np.rad2deg(e_ang):5.1f} deg, approach axis tilted "
      f"{np.rad2deg(np.arccos(-z_axis[2])):4.1f} deg from straight down")
print("For a top-down grasp the orientation must be part of the target.")

# --------------------------------------------------------------------------
# 4. Weighting the rows
# --------------------------------------------------------------------------
print("\n=== 4. Row weights: 1 rad of orientation error counts as w m ===")
print(f"{'rot weight':>10} {'pos error [mm]':>15} {'angle error [deg]':>18}"
      "   (after 15 iterations)")
for wr in [0.01, 0.1, 0.5, 2.0]:
    reset_home(m, d_plan)
    _, e_pos, e_ang = solve_ik_pose(m, d_plan, target_pos, DOWN, ee,
                                    rot_weight=wr, iters=15)
    print(f"{wr:10.2f} {e_pos * 1e3:15.3f} {np.rad2deg(e_ang):18.3f}")
print("With a small weight the orientation rows are tiny next to the")
print("damping lambda^2, so they are neglected and converge slowly.")
print("Weights of about 0.5-2 (1 rad ~ 0.5-2 m) balance both errors here.")


# ==========================================================================
# Window: position-only vs 6-D IK, iteration by iteration, with frames
# ==========================================================================
WEIGHTS = [0.01, 0.1, 0.5, 2.0]
ITERS = 40
ITER_DT = 0.4          # wall seconds per shown iteration
POS_RGB, POSE_RGB = (1.0, 0.55, 0.15), (0.3, 0.7, 1.0)


def tilt_deg(dd):
    """Angle between the tcp approach axis (z) and straight down."""
    z = dd.site_xmat[ee].reshape(3, 3)[:, 2]
    return np.rad2deg(np.arccos(np.clip(-z[2], -1, 1)))


def show_viewer():
    import mujoco.viewer

    d6 = mujoco.MjData(m)          # 6-D IK: the arm the viewer shows
    d3 = mujoco.MjData(m)          # position-only IK: ghost
    st = {"w": 2, "it": 0, "clock": 0.0}
    fig_a = viz.make_figure("angle error [deg] / iter.", "", [0, ITERS],
                            [0, 90], [("position only", POS_RGB),
                                      ("6-D", POSE_RGB)],
                            xformat="%.0f", yformat="%.0f")
    fig_p = viz.make_figure("log10 pos. error [mm]", "", [0, ITERS],
                            [-2, 3], [], xformat="%.0f", yformat="%.0f")
    fig_p.linergb[0], fig_p.linergb[1] = POS_RGB, POSE_RGB

    def next_weight():
        st["w"] = (st["w"] + 1) % len(WEIGHTS)
        keys.reset = True

    keys = viz.Keys({viz.KEY_ENTER: next_weight})

    def errors(dd):
        mujoco.mj_forward(m, dd)
        return (np.linalg.norm(target_pos - dd.site_xpos[ee]),
                np.rad2deg(angle_between(m, dd, ee, DOWN)))

    def record():
        for line, dd in enumerate((d3, d6)):
            e_pos, e_ang = errors(dd)
            viz.add_point(fig_a, line, st["it"], e_ang)
            viz.add_point(fig_p, line, st["it"],
                          np.log10(max(e_pos * 1e3, 1e-2)))

    def restart():
        reset_home(m, d6)
        reset_home(m, d3)
        st.update(it=0, clock=0.0)
        viz.clear(fig_a, fig_p)
        record()

    def iterate():
        if st["it"] >= ITERS:
            return
        solve_ik(m, d3, target_pos, ee, iters=1)                  # slide 12
        solve_ik_pose(m, d6, target_pos, DOWN, ee, iters=1,       # slide 15
                      rot_weight=WEIGHTS[st["w"]])
        st["it"] += 1
        record()

    def panel():
        left = ["iteration", "rot weight", "", "pos. only (ghost)",
                "6-D (solid)"]
        right = [f"{st['it']} / {ITERS}", f"{WEIGHTS[st['w']]} m per rad",
                 "pos     angle    tilt [deg]"]
        for dd in (d3, d6):
            e_pos, e_ang = errors(dd)
            right.append(f"{e_pos * 1e3:.2f} mm  {e_ang:4.1f}  "
                         f"{tilt_deg(dd):4.1f}")
        return "\n".join(left), "\n".join(right)

    R_down = np.zeros(9)
    mujoco.mju_quat2Mat(R_down, DOWN)
    frame_dt = 1 / 60
    with mujoco.viewer.launch_passive(m, d6, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.3, 0.3, 0.25]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 300, -25
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                if not keys.paused:
                    st["clock"] += frame_dt
                    if st["clock"] >= ITER_DT:
                        st["clock"] = 0.0
                        iterate()
                for _ in range(keys.take_single()):
                    iterate()
                mujoco.mj_forward(m, d6)
                mujoco.mj_forward(m, d3)
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_ghost(scn, m, d3, v.opt, v.perturb,
                              (*POS_RGB, 0.3))
                viz.add_sphere(scn, target_pos, 0.012, (0.1, 0.9, 0.2, 0.8))
                viz.add_frame(scn, target_pos, R_down, 0.12, 0.004, 0.5)
                for dd, rgb in ((d3, POS_RGB), (d6, POSE_RGB)):
                    x, R = dd.site_xpos[ee], dd.site_xmat[ee].reshape(3, 3)
                    viz.add_frame(scn, x, R, 0.08, 0.005)
                    viz.add_line(scn, x, x + 0.25 * R[:, 2], 3, (*rgb, 1))
            v.sync()

            status = ("finished: Backspace replays" if st["it"] >= ITERS else
                      "PAUSED" if keys.paused else "running")
            viz.overlay(v, [
                ("topleft", *panel()),
                ("topright", "part 1: +179 -> -179 deg\nangle subtraction"
                 "\nquaternion error", "\n-358 deg\n+2 deg"),
                ("bottomleft", *viz.help_panel(status, [
                    ("Space, Right", "pause, one iteration"),
                    ("Backspace", "restart from home"),
                    ("Enter", "rot weight 0.01 / 0.1 / 0.5 / 2"),
                    ("frames", "x red, y green, z blue"),
                ])),
            ], [fig_p, fig_a])
            viz.pace(frame_start, frame_dt)


def orientation_picture():
    """The picture on slide 18: the two answers of section 3 side by side,
    position-only (left) and position + orientation (right), with the tcp
    frame (blue axis = approach) and the target. Saved to
    outputs/ik_orientation.png."""
    from PIL import Image, ImageDraw
    from panda_scene import OUT, make_camera
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    poses = []
    dd = mujoco.MjData(m)
    reset_home(m, dd)
    solve_ik(m, dd, target_pos, ee)
    mujoco.mj_forward(m, dd)
    poses.append(("position only", dd, f"approach tilted {tilt_deg(dd):.0f}° from straight down"))
    d6 = mujoco.MjData(m)
    reset_home(m, d6)
    solve_ik_pose(m, d6, target_pos, DOWN, ee)
    mujoco.mj_forward(m, d6)
    poses.append(("position + orientation (6-D)", d6, f"approach tilted {tilt_deg(d6):.0f}°"))
    cam = make_camera(lookat=(0.25, 0.3, 0.25), distance=1.25, azimuth=150, elevation=-18)
    canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
    with mujoco.Renderer(m, 716, 636) as r:
        for i, (title, dk, note) in enumerate(poses):
            r.update_scene(dk, cam)
            viz.add_sphere(r.scene, target_pos, 0.02, (0.2, 0.9, 0.3, 1))
            viz.add_frame(r.scene, dk.site_xpos[ee], dk.site_xmat[ee].reshape(3, 3), length=0.12, width=0.006)
            tile = Image.fromarray(r.render())
            draw = ImageDraw.Draw(tile)
            viz.text(draw, (18, 18), title, viz.font(28, bold=True))
            viz.text(draw, (18, 690), note, viz.font(25), fill=(46, 78, 63), anchor="ls")
            canvas.paste(tile, (i * 640 + 2, 2))
    OUT.mkdir(exist_ok=True)
    png = OUT / "ik_orientation.png"
    canvas.save(png)
    print(f"Saved {png}")


orientation_picture()

if not args.no_window:
    print("\nOpening the viewer (close it to quit).")
    show_viewer()
