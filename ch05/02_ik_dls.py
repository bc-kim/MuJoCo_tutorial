"""Lecture 5, slides 10-12: iterative IK with damped least squares.

    dq = J^T (J J^T + lambda^2 I)^-1 e

  1. The slide-12 function, unchanged, on the bare Panda (panda.xml).
  2. The same function in a scene with a free-joint box: the clip line breaks.
     panda_scene.solve_ik is the fixed version used in the other scripts.
  3. Effect of lambda on the number of iterations and the final error.
  4. Solve on a planning copy d_plan, then let the position actuators of the
     running simulation d track the answer.

The script prints everything to the terminal first, then opens a MuJoCo
viewer that animates the IK: one iteration every half second from the home
pose toward the green target. The red line is the error e, the white arrow
the step J dq the next iteration expects. A plot collects log10 |e| per
iteration for every lambda you try (keys 1-5), so the convergence speeds can
be compared. When the IK has converged, the planned pose stays as a green
ghost and the real arm (physics, position servos) tracks it: watch the
gravity sag of part 4 in the second plot.
  Space pause / resume, Right arrow one IK iteration (or 20 ms of physics)
  while paused, Backspace restart, 1-5 pick lambda, T other target.

Run:   python 02_ik_dls.py
       python 02_ik_dls.py --no-window    (terminal output only)
macOS: mjpython 02_ik_dls.py
"""

import argparse
import time

import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

import viz
from panda_scene import HOME, load_model, reset_home, solve_ik

np.set_printoptions(precision=4, suppress=True, linewidth=100)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no windows")
args = parser.parse_args()


# Slide 12, character for character (plus a counter for the printout).
def solve_ik_slide(m, d, target, ee, lam=0.05, iters=200, tol=1e-4):
    J = np.zeros((3, m.nv))
    for it in range(iters):
        mujoco.mj_forward(m, d)
        e = target - d.site_xpos[ee]
        if np.linalg.norm(e) < tol:
            break
        mujoco.mj_jacSite(m, d, J, None, ee)
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), e)
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)    # safe for quaternions
        d.qpos[:] = np.clip(d.qpos, m.jnt_range[:, 0], m.jnt_range[:, 1])
    solve_ik_slide.iterations = it
    return d.qpos.copy()


def ik_with_count(m, d, target, ee, lam, iters=200, tol=1e-4):
    """Same algorithm as panda_scene.solve_ik, returns (iterations, error)."""
    for it in range(1, iters + 1):
        solve_ik(m, d, target, ee, lam=lam, iters=1, tol=tol)
        mujoco.mj_forward(m, d)
        err = np.linalg.norm(target - d.site_xpos[ee])
        if err < tol:
            break
    return it, err


target = np.array([0.45, 0.20, 0.25])

# --------------------------------------------------------------------------
# 1. Slide code on the bare Panda: 9 qpos, 9 limited joints -> works
# --------------------------------------------------------------------------
print("=== 1. Slide-12 code on the bare Menagerie Panda ===")
spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)
spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])
m0 = spec.compile()
d0 = mujoco.MjData(m0)
d0.qpos[:7] = HOME
t0 = time.perf_counter()
q = solve_ik_slide(m0, d0, target, m0.site("tcp").id)
ms = (time.perf_counter() - t0) * 1e3
print(f"nq = {m0.nq}, jnt_range rows = {m0.njnt}")
print(f"q = {q[:7]}")
print(f"error = {np.linalg.norm(target - d0.site_xpos[m0.site('tcp').id]) * 1e3:.3f} mm"
      f" after {solve_ik_slide.iterations} iterations, {ms:.1f} ms")

# --------------------------------------------------------------------------
# 2. Same code with a box (free joint) in the scene
# --------------------------------------------------------------------------
print("\n=== 2. Slide-12 code with a free-joint box in the scene ===")
m = load_model()
d = mujoco.MjData(m)
ee = m.site("tcp").id
reset_home(m, d)
d_plan = mujoco.MjData(m)
d_plan.qpos[:] = d.qpos
try:
    solve_ik_slide(m, d_plan, target, ee)
except ValueError as err:
    print(f"ValueError: {err}")
    print(f"nq = {m.nq} but jnt_range has {m.njnt} rows (one per joint).")
    print("Fix (panda_scene.solve_ik): clip only the arm joints' qpos entries.")

# --------------------------------------------------------------------------
# 3. Damping: iterations and final error for a reachable target
# --------------------------------------------------------------------------
print("\n=== 3. Effect of lambda (reachable target, start at home) ===")
print(f"{'lambda':>7} {'iterations':>10} {'final error [mm]':>17}")
for lam in [0.0, 0.01, 0.05, 0.2, 0.5]:
    reset_home(m, d_plan)
    it, err = ik_with_count(m, d_plan, target, ee, lam)
    print(f"{lam:7.2f} {it:10d} {err * 1e3:17.4f}")
print("Away from singularities lambda = 0 converges fastest; the damping")
print("only slows it down a little. Slide 13 shows where damping matters.")

# --------------------------------------------------------------------------
# 4. Plan on d_plan, track with the position actuators on d
# --------------------------------------------------------------------------
print("\n=== 4. Plan on d_plan, execute on d ===")
reset_home(m, d)
mujoco.mj_step(m, d, 500)              # let the arm settle under gravity
d_plan.qpos[:] = d.qpos                # copy the current state (slide 22)
q_before = d.qpos.copy()
q_goal = solve_ik(m, d_plan, target, ee)
print(f"d.qpos unchanged by planning: {np.array_equal(d.qpos, q_before)}")

d.ctrl[:7] = q_goal[:7]                # ctrl of a position actuator = angle
for t_check in [0.25, 0.5, 1.0, 2.0]:
    while d.time < 1.0 + t_check:
        mujoco.mj_step(m, d)
    err = np.linalg.norm(target - d.site_xpos[ee])
    print(f"t = {t_check:4.2f} s after the command: tcp error = {err * 1e3:6.2f} mm")
sag = d.site_xpos[ee][2] - target[2]
print(f"Remaining error is mostly a sag of {sag * 1e3:.1f} mm in z: the Menagerie")
print("servos are pure PD (no gravity compensation), so gravity needs a small")
print("steady joint error. Lecture 4's gravity compensation would remove it.")


# ==========================================================================
# Window: the IK iterations, one at a time, then tracking with the servos
# ==========================================================================
LAMBDAS = [0.0, 0.01, 0.05, 0.2, 0.5]
LAM_RGB = [(0.95, 0.3, 0.3), (0.95, 0.65, 0.2), (0.3, 0.9, 0.3),
           (0.3, 0.7, 1.0), (0.8, 0.45, 1.0)]
TARGETS = [target, np.array([0.30, -0.35, 0.55])]
ITER_DT = 0.5          # seconds of wall time per shown IK iteration
TRACK_T = 2.5          # seconds of physics in the tracking phase


def show_viewer():
    import mujoco.viewer

    dv = mujoco.MjData(m)               # shown arm: IK pose, then physics
    dp = mujoco.MjData(m)               # the planned answer (ghost)
    st = {"lam": 2, "tgt": 0, "phase": "plan", "it": 0, "err": 0.0,
          "dq": 0.0, "clock": 0.0, "t0": 0.0}
    fig_it = viz.make_figure("log10 |e| [mm] / iter.", "", [0, 20],
                             [-2, 3], [(f"lambda {lam}", rgb) for lam, rgb
                                       in zip(LAMBDAS, LAM_RGB)],
                             xformat="%.0f", yformat="%.0f")
    fig_tr = viz.make_figure("tracking error [mm]", "",
                             [0, TRACK_T], [0, 100], [], yformat="%.0f")
    fig_tr.linergb[0] = (1.0, 0.6, 0.2)
    J = np.zeros((3, m.nv))

    def choose_lam(i):
        st["lam"] = i
        keys.reset = True

    def other_target():
        st["tgt"] = (st["tgt"] + 1) % len(TARGETS)
        viz.clear(fig_it)
        keys.reset = True

    extra = {viz.key(str(i + 1)): (lambda i=i: choose_lam(i))
             for i in range(len(LAMBDAS))}
    extra[viz.key("T")] = other_target
    keys = viz.Keys(extra)

    def restart():
        reset_home(m, dv)
        st.update(phase="plan", it=0, clock=0.0, dq=0.0)
        st["err"] = np.linalg.norm(TARGETS[st["tgt"]] - dv.site_xpos[ee])
        fig_it.linepnt[st["lam"]] = 0
        viz.add_point(fig_it, st["lam"], 0, np.log10(st["err"] * 1e3))
        viz.clear(fig_tr)

    def ik_iteration():
        """One pass of the slide-12 loop (panda_scene.solve_ik, iters=1)."""
        tgt, lam = TARGETS[st["tgt"]], LAMBDAS[st["lam"]]
        q_old = dv.qpos[:7].copy()
        solve_ik(m, dv, tgt, ee, lam=lam, iters=1)
        mujoco.mj_forward(m, dv)
        st["it"] += 1
        st["dq"] = np.linalg.norm(dv.qpos[:7] - q_old)
        st["err"] = np.linalg.norm(tgt - dv.site_xpos[ee])
        viz.add_point(fig_it, st["lam"], st["it"],
                      np.log10(max(st["err"] * 1e3, 1e-2)))
        if st["err"] < 1e-4 or st["it"] >= 200:
            start_tracking()

    def start_tracking():
        """Part 4: keep the answer as a ghost, let the servos track it."""
        dp.qpos[:] = dv.qpos
        mujoco.mj_forward(m, dp)
        reset_home(m, dv)
        mujoco.mj_step(m, dv, 500)          # settle under gravity first
        dv.ctrl[:7] = dp.qpos[:7]
        st.update(phase="track", t0=dv.time)

    def physics_frame():
        if dv.time - st["t0"] >= TRACK_T:
            st["phase"] = "done"
            return
        mujoco.mj_step(m, dv, 10)           # 10 x 2 ms = 20 ms
        err = np.linalg.norm(TARGETS[st["tgt"]] - dv.site_xpos[ee])
        st["err"] = err
        viz.add_point(fig_tr, 0, dv.time - st["t0"], err * 1e3)

    def advance(single):
        if st["phase"] == "plan":
            if single:
                ik_iteration()
            else:
                st["clock"] += frame_dt
                if st["clock"] >= ITER_DT:
                    st["clock"] = 0.0
                    ik_iteration()
        elif st["phase"] == "track":
            physics_frame()

    def info_panel():
        tgt = TARGETS[st["tgt"]]
        left = ["DLS IK (slide 12)", "lambda", "phase"]
        right = ["dq = J^T (J J^T + lambda^2 I)^-1 e",
                 f"{LAMBDAS[st['lam']]}", st["phase"]]
        if st["phase"] == "plan":
            left += ["iteration", "|e|", "|dq| last step"]
            right += [f"{st['it']}", f"{st['err'] * 1e3:.3f} mm",
                      f"{st['dq']:.3f} rad"]
        else:
            sag = dv.site_xpos[ee][2] - tgt[2]
            left += ["IK iterations", "time since command",
                     "tcp error", "of which z (sag)"]
            right += [f"{st['it']}", f"{dv.time - st['t0']:.2f} s",
                      f"{st['err'] * 1e3:.1f} mm", f"{sag * 1e3:+.1f} mm"]
        return "\n".join(left), "\n".join(right)

    frame_dt = 0.02
    with mujoco.viewer.launch_passive(m, dv, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.35, 0.05, 0.35]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 145, -20
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            n_single = keys.take_single()
            with v.lock():
                if not keys.paused:
                    advance(False)
                for _ in range(n_single):
                    advance(True)
                if st["phase"] == "plan":
                    mujoco.mj_forward(m, dv)   # also after a viewer reset
                tgt = TARGETS[st["tgt"]]
                x = dv.site_xpos[ee]
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_sphere(scn, tgt, 0.015, (0.1, 0.9, 0.2, 0.9))
                viz.add_line(scn, x, tgt, 4, (1, 0.2, 0.2, 1))
                if st["phase"] == "plan":
                    # The step the linearisation predicts for the next
                    # iteration: J dq with the DLS dq.
                    mujoco.mj_jacSite(m, dv, J, None, ee)
                    lam = LAMBDAS[st["lam"]]
                    e = tgt - x
                    dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), e)
                    viz.add_arrow(scn, x, x + J @ dq, 0.004, (1, 1, 1, 0.8))
                else:
                    viz.add_ghost(scn, m, dp, v.opt, v.perturb,
                                  (0.2, 0.9, 0.3, 0.3))
            v.sync()

            # Overlays OUTSIDE v.lock() (inside, they freeze the viewer).
            if st["phase"] == "done":
                status = "done: Backspace or 1-5 to rerun"
            else:
                status = "PAUSED" if keys.paused else "running"
            viz.overlay(v, [
                ("topleft", *info_panel()),
                ("bottomleft", *viz.help_panel(status, [
                    ("Space", "pause / resume"),
                    ("Right", "one IK iteration (paused)"),
                    ("Backspace", "restart from home"),
                    ("1-5", "lambda 0 / 0.01 / 0.05 / 0.2 / 0.5"),
                    ("T", "other target"),
                ])),
            ], [fig_tr, fig_it])
            viz.pace(frame_start, frame_dt)


if not args.no_window:
    print("\nOpening the viewer (close it to quit).")
    show_viewer()
