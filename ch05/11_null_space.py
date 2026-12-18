"""Lecture 5, slide 14: the spare joint. Null-space motion of the Panda.

The Panda has 7 arm joints, and a hand pose (position + orientation) has 6
numbers. So the 6 x 7 Jacobian of the arm has a one-dimensional null space:
one joint motion that does not move the hand at all. The elbow swings on a
circle while the hand stays put ("self-motion").

    dq = J+ e  +  (I - J+ J) z

    J+ e          moves the hand toward its target (here: keeps it in place)
    (I - J+ J) z  any joint motion z, with the part that would move the
                  hand removed: the null-space projection

Start pose: a bent pose with joint 2 at 0.5 rad (at HOME joint 2 is 0, joints 1 and 3
line up and the self-motion is invisible).

This is the "posture term" of slide 13: there z pulls the joints toward
home, here z pushes along the null space so the elbow sweeps.

Kinematics only (mj_forward, mj_jacSite), no physics: each frame takes one
small step and we measure how far the hand drifts.

Printed: the rank of J, the null-space direction at home, the elbow sweep,
the hand drift with and without the J+ e correction, and what one joint
alone would do. Saved: outputs/null_space.mp4 (the elbow sweeping with the
hand fixed, elbow path in orange) and outputs/null_space.png.
Then a MuJoCo viewer: the same motion live.
  Space pause / resume, Right arrow one step while paused,
  Backspace restart, C correction term J+ e on / off.

Run:   python 11_null_space.py
       python 11_null_space.py --no-window   (terminal, PNG, MP4 only)
macOS: mjpython 11_null_space.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import (OUT, load_model, make_camera,
                         orientation_error, save_video)

STEP = 0.01          # rad of null-space motion per frame
# Start pose: a bent pose with joint 2 at 0.5 rad. At HOME joint 2 is 0,
# so the axes of joints 1 and 3 line up and the null-space motion is just
# joint 1 and joint 3 turning against each other: nothing visible moves.
Q_START = np.array([0.0, 0.5, 0.0, -1.8, 0.0, 2.3, -0.7853])
N_FRAMES = 240       # one sweep out and back: 120 + 120 frames


def big_frames(spec):
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720


m = load_model(edit=big_frames)
d = mujoco.MjData(m)
ee = m.site("tcp").id
ARM = np.arange(7)                     # dof indices of the 7 arm joints
LO, HI = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
ELBOW = m.body("link4").id             # the body after joint 4 (the elbow)


Q_HAND = np.zeros(4)                   # hand orientation at the start pose


def arm_jacobian():
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, ee)
    return np.vstack([jacp, jacr])[:, ARM]          # 6 x 7


def start_pose():
    mujoco.mj_resetData(m, d)
    d.qpos[:7] = Q_START
    d.qpos[7:9] = 0.04
    mujoco.mj_forward(m, d)
    mujoco.mju_mat2Quat(Q_HAND, d.site_xmat[ee])     # hand orientation to hold
    return d.site_xpos[ee].copy()


def null_direction(J):
    """Unit vector spanning the null space of J (6 x 7, rank 6)."""
    _, s, vt = np.linalg.svd(J)
    return vt[-1], s


def sweep(correct=True, n_frames=N_FRAMES, frame_cb=None):
    """Move along the null space: out for half the frames, back for the rest.

    Returns time series of hand drift [mm], angle drift [deg], elbow pos.
    """
    p0 = start_pose()
    sign_ref = None
    out = {"drift": [], "angle": [], "elbow": [], "q": []}
    for f in range(n_frames):
        J = arm_jacobian()
        n, _ = null_direction(J)
        if sign_ref is None:
            sign_ref = n                       # keep a consistent direction
        n = n if n @ sign_ref >= 0 else -n
        sign_ref = n
        z = (STEP if f < n_frames // 2 else -STEP) * n
        J_pinv = np.linalg.pinv(J)
        dq = (np.eye(7) - J_pinv @ J) @ z
        if correct:
            e = np.concatenate([p0 - d.site_xpos[ee],
                                orientation_error(m, d, ee, Q_HAND)])
            dq += J_pinv @ e
        d.qpos[:7] = np.clip(d.qpos[:7] + dq, LO, HI)
        mujoco.mj_forward(m, d)
        out["drift"].append(np.linalg.norm(d.site_xpos[ee] - p0) * 1e3)
        out["angle"].append(np.degrees(np.linalg.norm(
            orientation_error(m, d, ee, Q_HAND))))
        out["elbow"].append(d.xpos[ELBOW].copy())
        out["q"].append(d.qpos[:7].copy())
        if frame_cb is not None:
            frame_cb(f)
    return {k: np.array(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output, PNG and MP4 only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    start_pose()
    J = arm_jacobian()
    n, s = null_direction(J)
    print("=== The spare joint: null-space motion of the Panda ===")
    print(f"arm Jacobian J: {J.shape[0]} x {J.shape[1]}, rank "
          f"{np.linalg.matrix_rank(J)} -> null space of dimension "
          f"{7 - np.linalg.matrix_rank(J)}")
    print(f"start pose q = {Q_START.round(2)} (joint 2 = 0.5 rad: joints 1 and 3 not aligned)")
    print(f"singular values of J: {s.round(3)}")
    print(f"null-space direction (joint rates, unit length):\n  "
          f"{n.round(3)}")
    print(f"check: |J n| = {np.linalg.norm(J @ n):.1e}  (zero: the hand does "
          f"not move)")

    with_c = sweep(correct=True)
    without = sweep(correct=False)
    el = with_c["elbow"]
    half = N_FRAMES // 2
    print(f"\nSweep of {half} steps of {STEP} rad along the null space, then back:")
    print(f"  elbow moved {np.linalg.norm(el[half - 1] - el[0]) * 100:.1f} cm"
          f" (straight-line distance at the turning point)")
    dq_max = np.abs(with_c["q"][half - 1] - with_c["q"][0])
    print(f"  joint changes at the turning point [deg]: "
          f"{np.degrees(with_c['q'][half - 1] - with_c['q'][0]).round(1)}")
    print(f"  largest joint change: joint {int(np.argmax(dq_max)) + 1}, "
          f"{np.degrees(dq_max.max()):.1f} deg")
    print(f"  hand drift with J+ e correction:   max {with_c['drift'].max():.3f} mm,"
          f" angle {with_c['angle'].max():.3f} deg")
    print(f"  hand drift without the correction: max {without['drift'].max():.1f} mm,"
          f" angle {without['angle'].max():.2f} deg")
    print("  (the projection is exact only for an infinitely small step; the"
          " J+ e term pulls back what each finite step leaks)")

    # What one joint alone would do: the same joint change, joint 1 only.
    start_pose()
    q1_change = with_c["q"][half - 1][0] - with_c["q"][0][0]
    p0 = d.site_xpos[ee].copy()
    d.qpos[0] += q1_change
    mujoco.mj_forward(m, d)
    print(f"  turning joint 1 alone by the same {np.degrees(q1_change):.1f} deg"
          f" moves the hand {np.linalg.norm(d.site_xpos[ee] - p0) * 1e3:.0f} mm")

    # Video: the sweep with correction, elbow path drawn.
    frames = []
    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = make_camera(lookat=(0.3, 0.0, 0.35), distance=1.45, azimuth=150,
                      elevation=-18)
    trail = []

    def record(f):
        trail.append(d.xpos[ELBOW].copy())
        renderer.update_scene(d, camera=cam)
        scn = renderer.scene
        viz.add_polyline(scn, trail[::2] + [trail[-1]], 4, (1.0, 0.55, 0.1, 1))
        viz.add_sphere(scn, d.site_xpos[ee], 0.012, (0.2, 1.0, 0.3, 0.9))
        frames.append(renderer.render())

    res = sweep(correct=True, frame_cb=record)
    renderer.close()
    import cv2
    for i, fr in enumerate(frames):
        img = np.ascontiguousarray(fr)
        cv2.putText(img, "null-space motion: the elbow sweeps, the hand stays",
                    (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(img, f"hand drift {res['drift'][i]:.3f} mm   "
                         f"elbow path in orange", (24, 690),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        frames[i] = img
    video = OUT / "null_space.mp4"
    save_video(video, frames, fps=30)
    print(f"\nSaved {video}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    t = np.arange(N_FRAMES)
    ax[0].plot(t, np.degrees(with_c["q"] - with_c["q"][0]))
    ax[0].set(xlabel="step", ylabel="joint change [deg]",
              title="Joint angles during the sweep (7 joints)")
    ax[1].semilogy(t, np.maximum(with_c["drift"], 1e-6), label="with J+ e")
    ax[1].semilogy(t, np.maximum(without["drift"], 1e-6), label="without")
    ax[1].set(xlabel="step", ylabel="hand drift [mm]", title="Hand drift")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "null_space.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'null_space.png'}")

    if not args.no_window:
        show_viewer()


def show_viewer():
    import mujoco.viewer

    st = {"correct": True, "f": 0, "trail": []}
    keys = viz.Keys({viz.key("C"): lambda: st.update(correct=not st["correct"])})
    gen = {}

    def restart():
        p0 = start_pose()
        st.update(f=0, trail=[], p0=p0, ref=None)

    def step():
        J = arm_jacobian()
        n, _ = null_direction(J)
        if st["ref"] is None:
            st["ref"] = n
        n = n if n @ st["ref"] >= 0 else -n
        st["ref"] = n
        z = (STEP if (st["f"] // (N_FRAMES // 2)) % 2 == 0 else -STEP) * n
        J_pinv = np.linalg.pinv(J)
        dq = (np.eye(7) - J_pinv @ J) @ z
        if st["correct"]:
            e = np.concatenate([st["p0"] - d.site_xpos[ee],
                                orientation_error(m, d, ee, Q_HAND)])
            dq += J_pinv @ e
        d.qpos[:7] = np.clip(d.qpos[:7] + dq, LO, HI)
        mujoco.mj_forward(m, d)
        st["f"] += 1
        st["trail"] = (st["trail"] + [d.xpos[ELBOW].copy()])[-400:]

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.3, 0.0, 0.35]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 150, -18
        with v.lock():
            restart()
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                for _ in range((0 if keys.paused else 1) + keys.take_single()):
                    step()
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_polyline(scn, st["trail"][::3], 3, (1.0, 0.55, 0.1, 1))
                viz.add_sphere(scn, st["p0"], 0.012, (0.2, 1.0, 0.3, 0.9))
            v.sync()
            drift = np.linalg.norm(d.site_xpos[ee] - st["p0"]) * 1e3
            viz.overlay(v, [
                ("topleft", "step\ncorrection J+ e\nhand drift",
                 f"{st['f']}\n{'on' if st['correct'] else 'off'}\n{drift:.3f} mm"),
                ("bottomleft", *viz.help_panel(
                    "PAUSED" if keys.paused else "running",
                    [("Space, Right", "pause, one step"),
                     ("Backspace", "restart"),
                     ("C", "correction term on / off"),
                     ("orange", "elbow path; green = hand target")]))])
            viz.pace(t0, 1 / 30)


if __name__ == "__main__":
    main()
