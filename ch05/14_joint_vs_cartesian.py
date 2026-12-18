"""Lecture 5, slide 23: a straight line in joint space is not a straight line
for the hand.

The state machine of slides 21-22 solves IK once per state and then walks
the servos along a straight line in JOINT space (panda_scene.interpolate).
Both ends are exact, but in between the hand follows a curve, and its
orientation wanders. The alternative is a straight line in CARTESIAN space:
solve IK at every point along the hand's straight path, warm-started from
the previous point.

Here: the "move" state of the pick-and-place, from 10 cm above the box to
10 cm above the goal (both with the hand pointing down), 300 points.

Printed: path length, largest distance from the straight segment, lowest
hand height, largest tilt from pointing down, IK cost. Saved:
outputs/joint_vs_cartesian.png (both hand paths drawn on the Panda) and
outputs/joint_vs_cartesian_plot.png (deviation and tilt along the path).
Then a MuJoCo viewer: the arm walks both paths, one after the other.
  Space pause, Right arrow one point while paused, Backspace restart,
  J joint-space / C Cartesian path.

Run:   python 14_joint_vs_cartesian.py
       python 14_joint_vs_cartesian.py --no-window   (terminal + PNGs only)
macOS: mjpython 14_joint_vs_cartesian.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import (DOWN, OUT, interpolate, load_model, make_camera,
                         orientation_error, reset_home, solve_ik_pose)

N_POINTS = 300


def big_frames(spec):
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720


m = load_model(edit=big_frames)
d = mujoco.MjData(m)
ee = m.site("tcp").id


def endpoints():
    reset_home(m, d)
    mujoco.mj_step(m, d, 250)
    obj = d.body("box").xpos.copy()
    goal = m.site("goal").pos.copy()
    a = obj + [0, 0, 0.10]
    b = np.array([goal[0], goal[1], obj[2]]) + [0, 0, 0.10]
    return a, b


def tcp_of(q):
    d.qpos[:7] = q
    mujoco.mj_forward(m, d)
    tilt = np.degrees(np.linalg.norm(orientation_error(m, d, ee, DOWN)))
    return d.site_xpos[ee].copy(), tilt


def joint_path(a, b):
    d_plan = mujoco.MjData(m)
    mujoco.mj_copyData(d_plan, m, d)
    qa, _, _ = solve_ik_pose(m, d_plan, a, DOWN, ee)
    qb, _, _ = solve_ik_pose(m, d_plan, b, DOWN, ee)
    return [qa[:7]] + list(interpolate(qa[:7], qb[:7], N_POINTS))


def cartesian_path(a, b):
    d_plan = mujoco.MjData(m)
    mujoco.mj_copyData(d_plan, m, d)
    qs, iters_t = [], time.perf_counter()
    for s in np.linspace(0, 1, N_POINTS + 1):
        q, _, _ = solve_ik_pose(m, d_plan, (1 - s) * a + s * b, DOWN, ee)
        qs.append(q[:7])                  # d_plan keeps q: warm start
    return qs, (time.perf_counter() - iters_t) * 1e3


def measure(qs, a, b):
    pts, tilts = zip(*(tcp_of(q) for q in qs))
    pts = np.array(pts)
    u = (b - a) / np.linalg.norm(b - a)
    rel = pts - a
    dev = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
    length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    jlen = np.sum(np.linalg.norm(np.diff(np.array(qs), axis=0), axis=1))
    return dict(pts=pts, dev=dev, tilt=np.array(tilts), length=length,
                jlen=jlen, zmin=pts[:, 2].min())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNGs only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    a, b = endpoints()
    t0 = time.perf_counter()
    qj = joint_path(a, b)
    t_joint = (time.perf_counter() - t0) * 1e3
    qc, t_cart = cartesian_path(a, b)
    J, C = measure(qj, a, b), measure(qc, a, b)
    print("=== The 'move' state: 10 cm above the box -> 10 cm above the goal ===")
    print(f"from {a.round(3)} to {b.round(3)}: straight distance "
          f"{np.linalg.norm(b - a) * 1e3:.0f} mm, {N_POINTS} points")
    print(f"{'':22} {'joint-space line':>17} {'Cartesian line':>15}")
    print(f"{'hand path length':22} {J['length'] * 1e3:14.0f} mm {C['length'] * 1e3:12.0f} mm")
    print(f"{'max off the segment':22} {J['dev'].max() * 1e3:14.1f} mm {C['dev'].max() * 1e3:12.2f} mm")
    print(f"{'lowest hand height':22} {J['zmin'] * 1e3:14.0f} mm {C['zmin'] * 1e3:12.0f} mm")
    print(f"{'max tilt from down':22} {J['tilt'].max():14.1f} deg {C['tilt'].max():11.2f} deg")
    print(f"{'joint path length':22} {J['jlen']:14.3f} rad {C['jlen']:11.3f} rad")
    print(f"{'IK solves':22} {2:17d} {N_POINTS + 1:15d}")
    print(f"{'IK time':22} {t_joint:14.1f} ms {t_cart:12.1f} ms")
    print("\nThe joint-space line reaches both ends exactly, but in between the"
          " hand bows away from the straight path and tilts; a Cartesian line"
          " costs one IK per point.")

    # Picture: the arm halfway along the joint path, both hand paths drawn.
    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = make_camera(lookat=(0.36, -0.12, 0.18), distance=1.15, azimuth=30,
                      elevation=-42)
    d.qpos[:7] = qj[0]
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera=cam)
    scn = renderer.scene
    scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False     # no shadow artefacts
    for pts, col in ((J["pts"], (0.95, 0.3, 0.0, 1)), (C["pts"], (0.15, 0.45, 1.0, 1))):
        for p, q in zip(pts[:-1:5], pts[5::5]):
            g = viz.add_capsule(scn, p, q, 0.005, col)
            if g is not None:
                g.emission = 0.2          # less shading on the thin tubes
    for p in (a, b):
        g = viz.add_sphere(scn, p, 0.012, (1, 1, 1, 1))
    img = renderer.render()
    renderer.close()
    import cv2
    img = np.ascontiguousarray(img)
    cv2.rectangle(img, (12, 12), (700, 62), (30, 40, 35), -1)
    cv2.putText(img, "orange: joint-space line   blue: Cartesian line",
                (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                cv2.LINE_AA)
    plt.imsave(OUT / "joint_vs_cartesian.png", img)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    s = np.linspace(0, 1, N_POINTS + 1)
    ax[0].plot(s, J["dev"] * 1e3, color="tab:orange", label="joint-space line")
    ax[0].plot(s, C["dev"] * 1e3, color="tab:blue", label="Cartesian line")
    ax[0].set(xlabel="fraction of the move", ylabel="distance from segment [mm]")
    ax[1].plot(s, J["tilt"], color="tab:orange")
    ax[1].plot(s, C["tilt"], color="tab:blue")
    ax[1].set(xlabel="fraction of the move", ylabel="tilt from down [deg]")
    ax[0].legend(fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "joint_vs_cartesian_plot.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'joint_vs_cartesian.png'} and "
          f"{OUT / 'joint_vs_cartesian_plot.png'}")

    if not args.no_window:
        show_viewer(qj, qc, J, C)


def show_viewer(qj, qc, J, C):
    import mujoco.viewer

    st = {"which": "J", "i": 0}
    keys = viz.Keys({viz.key("J"): lambda: st.update(which="J", i=0),
                     viz.key("C"): lambda: st.update(which="C", i=0)})
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.42, -0.17, 0.12]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.2, 200, -35
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset():
                st["i"] = 0
            qs, R = (qj, J) if st["which"] == "J" else (qc, C)
            n = (0 if keys.paused else 1) + keys.take_single()
            st["i"] = (st["i"] + n) % len(qs)
            with v.lock():
                d.qpos[:7] = qs[st["i"]]
                mujoco.mj_forward(m, d)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_polyline(scn, J["pts"][::6], 4, (1.0, 0.55, 0.1, 1))
                viz.add_polyline(scn, C["pts"][::6], 4, (0.35, 0.6, 1.0, 1))
            v.sync()
            i = st["i"]
            viz.overlay(v, [
                ("topleft", "path\npoint\noff the segment\ntilt from down",
                 f"{'joint-space' if st['which'] == 'J' else 'Cartesian'}\n"
                 f"{i} / {len(qs) - 1}\n{R['dev'][i] * 1e3:.1f} mm\n"
                 f"{R['tilt'][i]:.1f} deg"),
                ("bottomleft", *viz.help_panel(
                    "PAUSED" if keys.paused else "running",
                    [("Space, Right", "pause, one point"),
                     ("Backspace", "restart"),
                     ("J / C", "joint-space / Cartesian line"),
                     ("orange / blue", "hand path of each")]))])
            viz.pace(t0, 0.01)


if __name__ == "__main__":
    main()
