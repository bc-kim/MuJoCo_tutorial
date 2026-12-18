"""Lecture 5, slides 7-8: forward kinematics, inverse kinematics and the Jacobian.

  Forward kinematics   q -> x     one answer, computed by mj_forward
  Inverse kinematics   x -> q     none, one or many answers
  Jacobian             dx = J(q) dq     for small steps

The script uses the Menagerie Franka Panda with a box on the floor
(pick_place_scene.xml) and a "tcp" site between the fingertips.

The script prints everything to the terminal first and saves the slide-7
picture outputs/ik_two_answers.png (one target, two IK answers), then opens
a MuJoCo viewer: the seven columns of the position Jacobian drawn as arrows at the
tcp (column i = how the tcp moves per rad of joint i). One joint at a time
swings back and forth; a white arrow shows the linear prediction J dq from
the start pose and the orange trace the true path, so you see where the
linearisation holds. Panels list J and compare dx with J dq; the plots show
|dx| vs |J dq| and their difference.
  Space pause / resume, Right arrow one frame (when paused), Backspace
  restart, 1-7 pick the joint, A change the swing amplitude, I show the two
  IK answers of part 2 as ghosts.

Run:   python 01_jacobian.py
       python 01_jacobian.py --no-window    (terminal output and the picture)
macOS: mjpython 01_jacobian.py
"""

import argparse
import time

import mujoco
import numpy as np

import viz
from panda_scene import HOME, load_model, reset_home, solve_ik

np.set_printoptions(precision=4, suppress=True, linewidth=100)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no windows")
args = parser.parse_args()

m = load_model()
d = mujoco.MjData(m)
reset_home(m, d)
ee = m.site("tcp").id          # slide code calls the end-effector site "ee"

# --------------------------------------------------------------------------
# 1. Forward kinematics: one q gives exactly one hand pose (slide 7)
# --------------------------------------------------------------------------
print("=== 1. Forward kinematics ===")
print(f"arm q    = {d.qpos[:7]}")
print(f"tcp pos  = {d.site_xpos[ee]}  (computed by mj_forward)")

# --------------------------------------------------------------------------
# 2. Inverse kinematics: one target, many answers (slide 7, notes)
# --------------------------------------------------------------------------
# Solve the same target from two different starting postures. The 7-joint
# arm has one more joint than a 6-D pose needs, and here we only ask for a
# 3-D position, so the solutions differ but both reach the target.
print("\n=== 2. Inverse kinematics: same target, different answers ===")
target = np.array([0.45, 0.15, 0.30])
d_plan = mujoco.MjData(m)      # planning copy, as on slide 12
ik_answers = []                # kept for the viewer
for start_j1 in (0.0, 1.0):
    reset_home(m, d_plan)
    d_plan.qpos[0] = start_j1          # rotate the base joint first
    q = solve_ik(m, d_plan, target, ee)
    err = np.linalg.norm(target - d_plan.site_xpos[ee])
    ik_answers.append(q)
    print(f"start joint1 = {start_j1:.1f} -> q = {q[:7]}, error = {err * 1e3:.3f} mm")

def ik_answers_picture():
    """The picture on slide 10: the two IK answers of section 2 in one scene,
    the first solid, the second as an orange ghost; both put the tcp on the
    red target. Saved to outputs/ik_two_answers.png."""
    from PIL import Image, ImageDraw
    from panda_scene import OUT, make_camera
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    dd = mujoco.MjData(m)
    reset_home(m, dd)
    dd.qpos[:7] = ik_answers[0][:7]
    mujoco.mj_forward(m, dd)
    dg = mujoco.MjData(m)
    reset_home(m, dg)
    dg.qpos[:7] = ik_answers[1][:7]
    mujoco.mj_forward(m, dg)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    cam = make_camera(lookat=(0.22, 0.08, 0.32), distance=1.45, azimuth=165, elevation=-42)
    with mujoco.Renderer(m, 720, 1280) as r:
        r.update_scene(dd, cam)
        viz.add_ghost(r.scene, m, dg, opt, pert, (1.0, 0.6, 0.2, 0.45))
        viz.add_sphere(r.scene, target, 0.03, (0.9, 0.15, 0.15, 1))
        img = Image.fromarray(r.render())
    draw = ImageDraw.Draw(img)
    big = viz.font(30, bold=True)
    viz.text(draw, (24, 22), "One target (red), two IK answers", big)
    viz.text(draw, (24, 70), f"solid: start joint1 = 0     q1 = {ik_answers[0][0]:.2f}, q3 = {ik_answers[0][2]:.2f} rad",
             viz.font(24))
    viz.text(draw, (24, 110), f"orange: start joint1 = 1   q1 = {ik_answers[1][0]:.2f}, q3 = {ik_answers[1][2]:.2f} rad",
             viz.font(24), fill=(170, 90, 20))
    OUT.mkdir(exist_ok=True)
    png = OUT / "ik_two_answers.png"
    img.save(png)
    print(f"Saved {png}")


ik_answers_picture()


# --------------------------------------------------------------------------
# 3. The Jacobian (slide 8 code, unchanged)
# --------------------------------------------------------------------------
print("\n=== 3. Jacobian of the tcp site ===")
jacp = np.zeros((3, m.nv))  # position
jacr = np.zeros((3, m.nv))  # rotation
mujoco.mj_jacSite(m, d, jacp, jacr, ee)
J = np.vstack([jacp, jacr])  # 6 x nv
print(f"m.nq = {m.nq}, m.nv = {m.nv}  ->  J has shape {J.shape}")
print("Columns are degrees of freedom (nv), not qpos entries: the box's free")
print("joint has 7 qpos (position + quaternion) but 6 dofs.")
print(f"Column norms per dof: {np.linalg.norm(J, axis=0)}")
print("dofs 0-6: arm joints; 7-8: fingers (do not move the tcp site,")
print("which is fixed to the hand); 9-14: the box (not attached to the arm).")

# Check dx ~ J dq with a small random joint step.
rng = np.random.default_rng(0)
dq = np.zeros(m.nv)
dq[:7] = 1e-4 * rng.standard_normal(7)
x0 = d.site_xpos[ee].copy()
d2 = mujoco.MjData(m)
d2.qpos[:] = d.qpos
mujoco.mj_integratePos(m, d2.qpos, dq, 1.0)
mujoco.mj_forward(m, d2)
dx_true = d2.site_xpos[ee] - x0
dx_lin = jacp @ dq
print(f"\nSmall step |dq| = {np.linalg.norm(dq):.1e} rad")
print(f"  true dx  (two mj_forward calls) = {dx_true * 1e3} mm")
print(f"  linear dx (J dq)                = {dx_lin * 1e3} mm")
print(f"  relative difference             = "
      f"{np.linalg.norm(dx_true - dx_lin) / np.linalg.norm(dx_true):.1e}")

# --------------------------------------------------------------------------
# 4. The three Jacobian functions in the slide table
# --------------------------------------------------------------------------
print("\n=== 4. mj_jacSite, mj_jacBody, mj_jac ===")
hand = m.body("hand").id
jp_body = np.zeros((3, m.nv))
mujoco.mj_jacBody(m, d, jp_body, None, hand)       # origin of the hand frame
jp_point = np.zeros((3, m.nv))
# mj_jac: any world point attached to a body. Using the tcp position on the
# hand body must give the same answer as mj_jacSite.
mujoco.mj_jac(m, d, jp_point, None, d.site_xpos[ee], hand)
print(f"|mj_jac(point = tcp) - mj_jacSite|  = {np.abs(jp_point - jacp).max():.1e}")
print(f"|mj_jacBody(hand) - mj_jacSite|     = {np.abs(jp_body - jacp).max():.3f}"
      "  (different point: hand origin is 10 cm above the tcp)")
print("Rotation part: every point on a rigid body has the same jacr.")

# --------------------------------------------------------------------------
# 5. Why mj_forward first (slide 8, notes)
# --------------------------------------------------------------------------
print("\n=== 5. Stale Jacobian: change qpos without mj_forward ===")
d.qpos[1] += 0.5                      # bend joint 2 by 0.5 rad
stale = np.zeros((3, m.nv))
mujoco.mj_jacSite(m, d, stale, None, ee)     # still uses the old xpos/xmat
mujoco.mj_kinematics(m, d)                   # the minimum the notes mention:
mujoco.mj_comPos(m, d)                       # kinematics + com positions
fresh = np.zeros((3, m.nv))
mujoco.mj_jacSite(m, d, fresh, None, ee)
print(f"max |J_stale - J_fresh| = {np.abs(stale - fresh).max():.3f}")
print("The stale Jacobian belongs to the old pose. Call mj_forward (or at")
print("least mj_kinematics and mj_comPos) after changing qpos.")


# ==========================================================================
# Window: the Jacobian columns as arrows at the tcp
# ==========================================================================
SWING_T = 3.0                          # seconds per back-and-forth swing
AMPLITUDES = [0.05, 0.25, 0.6]         # rad; the largest shows the limits
ARROW_SCALE = 0.4                      # metres of arrow per (m/rad)
COLORS = [(0.95, 0.3, 0.3), (0.95, 0.6, 0.2), (0.9, 0.9, 0.2),
          (0.3, 0.85, 0.3), (0.2, 0.8, 0.9), (0.35, 0.45, 1.0),
          (0.8, 0.4, 0.95)]


def show_viewer():
    import mujoco.viewer

    dv = mujoco.MjData(m)              # the arm shown in the viewer
    d_ghost = mujoco.MjData(m)
    st = {"joint": 0, "amp": 1, "phase": 0.0, "ik": False}
    trace = []
    fig_dx = viz.make_figure("|dx|, |J dq| [mm]", "",
                             [0, SWING_T], [0, 200],
                             [("|dx| true", (1.0, 0.55, 0.1)),
                              ("|J dq| linear", (1, 1, 1))], yformat="%.0f")
    fig_err = viz.make_figure("|dx - J dq| [mm]", "",
                              [0, SWING_T], [0, 40], [], yformat="%.0f")
    fig_err.linergb[0] = (0.9, 0.3, 0.3)

    def pick(j):
        st["joint"] = j
        keys.reset = True

    def next_amp():
        st["amp"] = (st["amp"] + 1) % len(AMPLITUDES)
        keys.reset = True

    def toggle_ik():
        st["ik"] = not st["ik"]

    extra = {viz.key(str(i + 1)): (lambda i=i: pick(i)) for i in range(7)}
    extra[viz.key("A")] = next_amp
    extra[viz.key("I")] = toggle_ik
    keys = viz.Keys(extra)

    def restart():
        reset_home(m, dv)
        st["phase"] = 0.0
        trace.clear()
        viz.clear(fig_dx, fig_err)

    restart()
    x_home = dv.site_xpos[ee].copy()
    J_home = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, dv, J_home, None, ee)
    J_now = np.zeros((3, m.nv))
    frame_dt = 1 / 30
    pred = {"dx": np.zeros(3), "lin": np.zeros(3), "dq": 0.0}

    def advance(dt):
        st["phase"] += dt
        if st["phase"] >= SWING_T:     # next joint after one full swing
            st["phase"] = 0.0
            st["joint"] = (st["joint"] + 1) % 7
            trace.clear()
            viz.clear(fig_dx, fig_err)
        k, A = st["joint"], AMPLITUDES[st["amp"]]
        dq = A * np.sin(2 * np.pi * st["phase"] / SWING_T)
        dv.qpos[:7] = HOME
        dv.qpos[k] += dq
        mujoco.mj_forward(m, dv)       # kinematics only: no physics here
        dx = dv.site_xpos[ee] - x_home
        lin = J_home[:, k] * dq        # first-order prediction
        pred.update(dx=dx, lin=lin, dq=dq)
        trace.append(dv.site_xpos[ee].copy())
        viz.add_point(fig_dx, 0, st["phase"], np.linalg.norm(dx) * 1e3)
        viz.add_point(fig_dx, 1, st["phase"], np.linalg.norm(lin) * 1e3)
        viz.add_point(fig_err, 0, st["phase"],
                      np.linalg.norm(dx - lin) * 1e3)

    def jacobian_panel():
        k = st["joint"]
        left = ["J (mj_jacSite, tcp)"]
        right = ["dx/dq  [m/rad]"]
        for i in range(7):
            c = J_now[:, i]
            left.append(f"{'>' if i == k else ' '} joint {i + 1}")
            right.append(f"{c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}")
        left.append("dofs 7-14")
        right.append(f"max {np.abs(J_now[:, 7:]).max():.2f} (fingers, box)")
        return "\n".join(left), "\n".join(right)

    def check_panel():
        dx, lin = pred["dx"] * 1e3, pred["lin"] * 1e3
        nd = np.linalg.norm(dx)
        rel = np.linalg.norm(dx - lin) / nd if nd > 1e-9 else 0.0
        left = ["dx = J dq ?", "joint, dq", "true dx [mm]", "J dq [mm]",
                "difference"]
        right = ["", f"{st['joint'] + 1}, {pred['dq']:+.3f} rad",
                 f"{dx[0]:+.1f} {dx[1]:+.1f} {dx[2]:+.1f}",
                 f"{lin[0]:+.1f} {lin[1]:+.1f} {lin[2]:+.1f}",
                 f"{rel * 100:.2f} % of |dx|"]
        return "\n".join(left), "\n".join(right)

    with mujoco.viewer.launch_passive(m, dv, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.4, 0.0, 0.4]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.4, 130, -15
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            n = 0 if keys.paused else 1
            n += keys.take_single()
            with v.lock():
                for _ in range(n):
                    advance(frame_dt)
                if n == 0:
                    mujoco.mj_forward(m, dv)   # e.g. after a viewer reset
                mujoco.mj_jacSite(m, dv, J_now, None, ee)
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                x = dv.site_xpos[ee]
                k = st["joint"]
                for i in range(7):             # the 7 arm columns
                    alpha = 1.0 if i == k else 0.35
                    viz.add_arrow(scn, x, x + ARROW_SCALE * J_now[:, i],
                                  0.006 if i == k else 0.004,
                                  (*COLORS[i], alpha))
                # Axis of the moving joint.
                jid = m.joint(f"joint{k + 1}").id
                a = dv.xanchor[jid]
                viz.add_arrow(scn, a - 0.08 * dv.xaxis[jid],
                              a + 0.12 * dv.xaxis[jid], 0.008,
                              (*COLORS[k], 0.9))
                # Linear prediction from the start pose vs the true path.
                viz.add_sphere(scn, x_home, 0.008, (1, 1, 1, 0.8))
                viz.add_arrow(scn, x_home, x_home + pred["lin"], 0.003,
                              (1, 1, 1, 0.9))
                viz.add_polyline(scn, trace[::2] + trace[-1:], 3,
                                 (1.0, 0.55, 0.1, 1))
                viz.add_sphere(scn, x, 0.01, (1.0, 0.55, 0.1, 1))
                if st["ik"]:
                    viz.add_sphere(scn, target, 0.015, (0.1, 0.9, 0.2, 0.9))
                    for q, rgba in zip(ik_answers, [(0.3, 0.5, 1.0, 0.35),
                                                    (1.0, 0.4, 0.8, 0.35)]):
                        d_ghost.qpos[:] = q
                        mujoco.mj_kinematics(m, d_ghost)
                        viz.add_ghost(scn, m, d_ghost, v.opt, v.perturb, rgba)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside, they freeze the viewer).
            status = "PAUSED" if keys.paused else "running"
            viz.overlay(v, [
                ("topleft", *jacobian_panel()),
                ("topright", *check_panel()),
                ("bottomleft", *viz.help_panel(status, [
                    ("Space, Right", "pause, one frame"),
                    ("Backspace", "restart"),
                    ("1-7, A", f"joint, amplitude {AMPLITUDES[st['amp']]}"),
                    ("I", "IK answers " + ("on" if st["ik"] else "off")),
                ])),
            ], [fig_err, fig_dx])
            viz.pace(frame_start, frame_dt)


if not args.no_window:
    print("\nOpening the viewer (close it to quit).")
    show_viewer()
