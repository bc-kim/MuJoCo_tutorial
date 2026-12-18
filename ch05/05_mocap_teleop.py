"""Lecture 5, slides 16 and 37 (demo 1, run 3): mocap bodies and teleoperation.

A mocap body is moved by your code, not by physics; a weld equality
constraint then pulls the hand toward it. No IK is needed.

  1. The weld of slide 16 as written (no relpose) vs relpose="0 0 0 1 0 0 0".
  2. Tracking lag: the target moves on a circle, slowly and quickly.
  3. Pick-and-place by moving the mocap target (slide 37, run 3).
     With a window: drag the orange target yourself, or press P to let the
     scripted path drive it. Without: the scripted path drives the target,
     the lift is checked and an MP4 is saved.

Viewer: the red line joins the hand to the target (the weld's lag), the
yellow dot is where the target asks the tcp to be. Panels show the gap,
the box height, the finger forces and the gripper; the plots show the
hand-target gap and the box height over the last 10 s.
  double-click the orange sphere, then Ctrl + right-drag to move it
  (Ctrl + left-drag rotates it); Enter closes / opens the gripper;
  P runs / stops the scripted pick-and-place; Space pause / resume;
  Right arrow 20 ms of physics while paused; Backspace reset.

Run:   python 05_mocap_teleop.py               (parts 1-2, then the viewer)
       python 05_mocap_teleop.py --no-window   (scripted part 3, saves an MP4;
                                                --headless does the same)
macOS: mjpython 05_mocap_teleop.py
"""

import argparse
import time

import mujoco
import numpy as np

import viz
from panda_scene import (CLOSED, HERE, OPEN, OUT, PANDA_DIR, finger_forces,
                         make_camera, reset_home, save_video)

TCP_OFFSET = 0.1034    # the weld holds the HAND frame; the TCP is 10.34 cm
                       # further along the hand's z axis (pointing down)


def load(relpose=True):
    text = (HERE / "mocap_scene.xml").read_text()
    text = text.replace("PANDA_DIR", PANDA_DIR.as_posix())
    if not relpose:                       # exactly the weld of slide 16
        text = text.replace(' relpose="0 0 0 1 0 0 0"', "")
    return mujoco.MjModel.from_xml_string(text)


def start(m, d):
    """Home pose; put the mocap target exactly on the hand."""
    reset_home(m, d)
    hand = m.body("hand").id
    d.mocap_pos[0] = d.xpos[hand]
    d.mocap_quat[0] = d.xquat[hand]       # hand pointing down
    return hand


def step(m, d):
    # The arm's position servos would pull back toward their old ctrl and
    # fight the weld. Setting ctrl to the current joint angles makes them
    # follow instead (they still add damping).
    d.ctrl[:7] = d.qpos[:7]
    mujoco.mj_step(m, d)


def part1_relpose():
    print("=== 1. Slide-13 weld with and without relpose ===")
    for relpose in (False, True):
        m = load(relpose)
        d = mujoco.MjData(m)
        hand = start(m, d)
        while d.time < 2.0:
            step(m, d)
        gap = np.linalg.norm(d.xpos[hand] - d.mocap_pos[0])
        name = 'relpose="0 0 0 1 0 0 0"' if relpose else "slide 16 (no relpose)"
        print(f"{name:26}: hand is {gap * 1e3:6.1f} mm from the target "
              f"after 2 s")
    print("Without relpose the weld keeps the hand-target offset of the")
    print("model's reference pose qpos0 (arm straight up), so the hand never")
    print("reaches the target.")
    print("Also: slide 16 sets d.mocap_quat[0] = [1, 0, 0, 0]. With relpose")
    print("identity this asks the hand to point UP; for a top-down grasp use")
    print(f"the hand's home orientation instead, e.g. {np.round(d.mocap_quat[0], 4)}.")


def part2_lag():
    print("\n=== 2. Tracking lag: target on a 10 cm circle ===")
    m = load()
    d = mujoco.MjData(m)
    for period in (4.0, 1.0):
        hand = start(m, d)
        c = d.mocap_pos[0].copy()
        errs = []
        while d.time < 2 * period:
            w = 2 * np.pi / period
            d.mocap_pos[0] = c + 0.1 * np.array([np.cos(w * d.time) - 1,
                                                 np.sin(w * d.time), 0])
            step(m, d)
            if d.time > period:                # skip the start-up
                errs.append(np.linalg.norm(d.xpos[hand] - d.mocap_pos[0]))
        speed = 0.1 * 2 * np.pi / period
        print(f"period {period:.0f} s (target speed {speed:.2f} m/s): "
              f"mean lag {np.mean(errs) * 1e3:5.1f} mm, max "
              f"{np.max(errs) * 1e3:5.1f} mm")
    print("The weld is soft: the hand follows with a small lag that grows")
    print("with speed. The constraint forces act directly on the hand, not")
    print("through the motors, so this is not a model of a real controller.")


def scripted_targets(m, d):
    """Hand positions for a pick-and-place, as (name, position, grip)."""
    box = d.body("box").xpos.copy()
    goal = m.site("goal").pos.copy()
    up = np.array([0, 0, TCP_OFFSET])
    at_obj, at_goal = box + up, np.array([goal[0], goal[1], box[2]]) + up
    lift = np.array([0, 0, 0.10])
    return [("approach", at_obj + lift, OPEN), ("descend", at_obj, OPEN),
            ("close", at_obj, CLOSED), ("lift", at_obj + lift, CLOSED),
            ("move", at_goal + lift, CLOSED), ("place", at_goal, CLOSED),
            ("release", at_goal, OPEN), ("retreat", at_goal + lift, OPEN)]


def scripted_run(m, d):
    """Drive the mocap target through scripted_targets, one physics step per
    iteration. Yields (phase name, phase finished?) after every step."""
    for name, target, grip in scripted_targets(m, d):
        p0 = d.mocap_pos[0].copy()
        t0 = d.time
        while d.time < t0 + 2.0:                   # 1.5 s move, 0.5 s wait
            s = min(1.0, (d.time - t0) / 1.5)
            d.mocap_pos[0] = (1 - s) * p0 + s * target
            d.ctrl[7] = grip
            step(m, d)
            yield name, d.time >= t0 + 2.0


def part3_headless():
    print("\n=== 3. Pick-and-place by moving the mocap target (scripted) ===")
    m = load()
    d = mujoco.MjData(m)
    hand = start(m, d)
    z0 = d.body("box").xpos[2]
    frames, fps = [], 30
    cam = make_camera()
    lags, heights = [], {}
    with mujoco.Renderer(m, height=480, width=640) as renderer:
        for name, done in scripted_run(m, d):
            lags.append(np.linalg.norm(d.xpos[hand] - d.mocap_pos[0]))
            if len(frames) < d.time * fps:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
            if done:
                heights[name] = d.body("box").xpos[2]
                print(f"{name:9} t = {d.time:5.2f} s  box z = "
                      f"{heights[name] * 1e3:6.1f} mm  hand-target gap = "
                      f"{lags[-1] * 1e3:5.1f} mm")
    goal = m.site("goal").pos
    err = np.linalg.norm(d.body("box").xpos[:2] - goal[:2])
    print(f"box raised {(heights['lift'] - z0) * 1e3:.1f} mm by the lift, "
          f"{(heights['move'] - z0) * 1e3:.1f} mm at the end of the move; "
          f"placed {err * 1e3:.1f} mm from the goal centre")
    print(f"hand-target gap over the whole task: mean "
          f"{np.mean(lags) * 1e3:.1f} mm, max {np.max(lags) * 1e3:.1f} mm")
    video = OUT / "mocap_teleop.mp4"
    save_video(video, frames, fps)
    print(f"Saved {video}")


def part3_viewer(speed=1.0):
    import mujoco.viewer

    print("\n=== 3. Teleoperation: drag the orange target ===")
    print("Double-click the target, Ctrl + right-drag to move it.")
    print("Enter toggles the gripper, P runs the scripted pick-and-place.")
    print("Close the window to quit.")
    m = load()
    d = mujoco.MjData(m)
    hand = start(m, d)
    st = {"grip": OPEN, "script": None, "phase": "manual", "z0": 0.0}
    fig_gap = viz.make_figure("hand-target gap [mm]", "", [0, 10], [0, 30],
                              [], yformat="%.0f")
    fig_z = viz.make_figure("box height [mm]", "", [0, 10], [0, 150], [],
                            yformat="%.0f")
    fig_gap.linergb[0] = (1.0, 0.35, 0.3)
    fig_z.linergb[0] = (0.85, 0.3, 0.2)
    scopes = [viz.Scope(fig_gap, 10.0), viz.Scope(fig_z, 10.0)]

    def toggle_grip():
        if st["script"] is None:
            st["grip"] = CLOSED if st["grip"] == OPEN else OPEN
            print("gripper", "closing" if st["grip"] == CLOSED else "opening")

    def toggle_script():
        st["want_script"] = not st.get("want_script", False)

    keys = viz.Keys({viz.KEY_ENTER: toggle_grip, viz.key("P"): toggle_script})

    def restart():
        start(m, d)
        st.update(grip=OPEN, script=None, phase="manual", want_script=False,
                  z0=d.body("box").xpos[2])
        for sc in scopes:
            sc.clear()

    def physics_frame():
        """20 ms of physics, manual or scripted."""
        for _ in range(10):                        # 10 x 2 ms
            if st["script"] is not None:
                try:
                    st["phase"], _ = next(st["script"])
                except StopIteration:
                    st["script"], st["phase"] = None, "script finished"
                    st["want_script"] = False
                    st["grip"] = d.ctrl[7]
            else:
                d.ctrl[7] = st["grip"]
                step(m, d)
        gap = np.linalg.norm(d.xpos[hand] - d.mocap_pos[0])
        scopes[0].add(0, d.time, gap * 1e3)
        scopes[1].add(0, d.time, d.body("box").xpos[2] * 1e3)

    def panel():
        gap = np.linalg.norm(d.xpos[hand] - d.mocap_pos[0])
        fl, fr = finger_forces(m, d)
        goal = m.site("goal").pos
        to_goal = np.linalg.norm(d.body("box").xpos[:2] - goal[:2])
        left = ["mode", "time", "hand-target gap", "box height",
                "box to goal (xy)", "finger forces", "gripper ctrl"]
        right = [st["phase"], f"{d.time:.2f} s", f"{gap * 1e3:.1f} mm",
                 f"{d.body('box').xpos[2] * 1e3:.1f} mm",
                 f"{to_goal * 1e3:.1f} mm", f"{fl:.2f} N, {fr:.2f} N",
                 f"{d.ctrl[7]:.0f}  ({'open' if d.ctrl[7] > 127 else 'closed'})"]
        return "\n".join(left), "\n".join(right)

    frame_dt = 0.02 / speed
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        v.cam.lookat[:] = [0.35, -0.1, 0.0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 60, -35
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                if st.get("want_script") and st["script"] is None:
                    st["script"] = scripted_run(m, d)
                elif not st.get("want_script") and st["script"] is not None:
                    st["script"], st["phase"] = None, "manual"
                    st["grip"] = d.ctrl[7]
                n = (0 if keys.paused else 1) + keys.take_single()
                for _ in range(n):
                    physics_frame()
                if n == 0:
                    mujoco.mj_forward(m, d)
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, d.mocap_quat[0])
                tcp_goal = d.mocap_pos[0] + TCP_OFFSET * R.reshape(3, 3)[:, 2]
                viz.add_line(scn, d.xpos[hand], d.mocap_pos[0], 4,
                             (1, 0.2, 0.2, 1))
                viz.add_sphere(scn, tcp_goal, 0.008, (1, 0.9, 0.1, 0.9))
                viz.add_frame(scn, d.mocap_pos[0], R, 0.06, 0.003, 0.7)
            v.sync()                               # also applies your drag

            for sc in scopes:
                sc.update()
            status = "PAUSED" if keys.paused else f"running {speed:g}x"
            viz.overlay(v, [
                ("topleft", *panel()),
                ("bottomleft", *viz.help_panel(status, [
                    ("Ctrl+R-drag", "move target (dbl-click it first)"),
                    ("Enter, P", "gripper, scripted run on / off"),
                    ("Space, Right", "pause, 20 ms step"),
                    ("Backspace", "reset"),
                ])),
            ], [fig_z, fig_gap])
            viz.pace(frame_start, frame_dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", dest="no_window",
                        action="store_true",
                        help="no window: scripted teleoperation + MP4")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    part1_relpose()
    part2_lag()
    if args.no_window:
        part3_headless()
    else:
        part3_viewer(args.speed)


if __name__ == "__main__":
    main()
