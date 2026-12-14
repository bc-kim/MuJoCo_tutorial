"""Lecture 5, slides 9 and 19 (demo 1, run 3): mocap bodies and teleoperation.

A mocap body is moved by your code, not by physics; a weld equality
constraint then pulls the hand toward it. No IK is needed.

  1. The weld of slide 9 as written (no relpose) vs relpose="0 0 0 1 0 0 0".
  2. Tracking lag: the target moves on a circle, slowly and quickly.
  3. Pick-and-place by moving the mocap target (slide 19, run 3).
     With a window: drag the orange target yourself. Without: a scripted
     path drives the target, and the lift is checked.

Viewer controls: double-click the orange sphere to select it, then
Ctrl + right-drag to move it (Ctrl + left-drag rotates it).
Press Enter to close/open the gripper.

Run:   python 05_mocap_teleop.py              (parts 1-2, then the viewer)
       python 05_mocap_teleop.py --headless   (scripted part 3, saves an MP4)
macOS: mjpython 05_mocap_teleop.py
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from panda_scene import (CLOSED, HERE, OPEN, OUT, PANDA_DIR, make_camera,
                         reset_home, save_video)

TCP_OFFSET = 0.1034    # the weld holds the HAND frame; the TCP is 10.34 cm
                       # further along the hand's z axis (pointing down)


def load(relpose=True):
    text = (HERE / "mocap_scene.xml").read_text()
    text = text.replace("PANDA_DIR", PANDA_DIR.as_posix())
    if not relpose:                       # exactly the weld of slide 9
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
    print("=== 1. Slide-9 weld with and without relpose ===")
    for relpose in (False, True):
        m = load(relpose)
        d = mujoco.MjData(m)
        hand = start(m, d)
        while d.time < 2.0:
            step(m, d)
        gap = np.linalg.norm(d.xpos[hand] - d.mocap_pos[0])
        name = 'relpose="0 0 0 1 0 0 0"' if relpose else "slide 9 (no relpose)"
        print(f"{name:26}: hand is {gap * 1e3:6.1f} mm from the target "
              f"after 2 s")
    print("Without relpose the weld keeps the hand-target offset of the")
    print("model's reference pose qpos0 (arm straight up), so the hand never")
    print("reaches the target.")
    print("Also: slide 9 sets d.mocap_quat[0] = [1, 0, 0, 0]. With relpose")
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
        for name, target, grip in scripted_targets(m, d):
            p0 = d.mocap_pos[0].copy()
            t0 = d.time
            while d.time < t0 + 2.0:               # 1.5 s move, 0.5 s wait
                s = min(1.0, (d.time - t0) / 1.5)
                d.mocap_pos[0] = (1 - s) * p0 + s * target
                d.ctrl[7] = grip
                step(m, d)
                lags.append(np.linalg.norm(d.xpos[hand] - d.mocap_pos[0]))
                if len(frames) < d.time * fps:
                    renderer.update_scene(d, camera=cam)
                    frames.append(renderer.render())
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


def part3_viewer():
    print("\n=== 3. Teleoperation: drag the orange target ===")
    print("Double-click the target, Ctrl + right-drag to move it.")
    print("Enter toggles the gripper. Close the window to quit.")
    m = load()
    d = mujoco.MjData(m)
    start(m, d)
    grip = {"cmd": OPEN}

    def key_callback(keycode):
        if keycode == 257:                         # GLFW code of Enter
            grip["cmd"] = CLOSED if grip["cmd"] == OPEN else OPEN
            print("gripper", "closing" if grip["cmd"] == CLOSED else "opening")

    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as v:
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        while v.is_running():
            t_wall = time.perf_counter()
            d.ctrl[7] = grip["cmd"]
            for _ in range(10):                    # 10 x 2 ms = 20 ms
                step(m, d)
            v.sync()                               # also applies your drag
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - t_wall)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="no window: scripted teleoperation + MP4")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    part1_relpose()
    part2_lag()
    if args.headless:
        part3_headless()
    else:
        part3_viewer()


if __name__ == "__main__":
    main()
