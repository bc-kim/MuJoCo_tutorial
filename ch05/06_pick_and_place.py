"""Lecture 5, slides 18-22 and 37 (demo 1, run 1): pick-and-place with a Panda.

The scripted state machine of slide 22 on the Menagerie Franka Panda:

    approach -> descend -> close -> lift -> move -> place -> release -> retreat

Each state: solve IK on a planning copy d_plan (slides 12/15), then walk the
position actuators to the answer along a straight line in joint space
(interpolate), stepping the real simulation d. Contact forces between the
fingers and the box are printed during close and lift (speaker notes), and
the script checks at the end whether the grasp and the placement worked.

Grasp settings (slide 18) are set in pick_place_scene.xml / panda_scene.py:
elliptic cone, impratio 10, condim 4 and friction 1 on the fingertip pads.

Viewer (default): the run in real time with contact points and forces.
The waypoints of the state machine are drawn as spheres (the current one
large, with a line from the tcp to it); a panel lists the states with the
current one marked, plus box height, finger forces and gap; the plots show
the box and tcp height and the two finger forces. At the end the check
results stay on screen. After the viewer closes, the matplotlib plot of the
same run opens.
  Space pause / resume, Right arrow one interpolation point (10 ms) while
  paused, Backspace restart the run.

Run:   python 06_pick_and_place.py              (viewer, real time, then plot)
       python 06_pick_and_place.py --speed 0.5  (slow motion)
       python 06_pick_and_place.py --no-window  (no window; saves an MP4 and
                                                 a plot to outputs/;
                                                 --headless does the same)
macOS: mjpython 06_pick_and_place.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import (CLOSED, DOWN, OPEN, OUT, finger_forces, interpolate,
                         load_model, make_camera, reset_home, save_video,
                         solve_ik_pose)

STEPS = 300        # interpolation points per state (slide 22)
NSTEP = 5          # physics steps per point: 5 x 2 ms = 10 ms -> 3 s per state


def pick_and_place(m, d=None, grasp_offset=(0.0, 0.0, 0.0), hold_steps=100,
                   on_step=None, verbose=True, on_state=None):
    """Run the slide-22 state machine once. Returns a log dict.

    grasp_offset  shifts the grasp point from the box centre (used in 07).
    hold_steps    extra interpolation points spent holding the box in the
                  air after the lift, to watch for slip.
    on_step       called as on_step(d) after every point (viewer, video).
                  Returning False stops the run (returns None).
    on_state      called as on_state(i, waypoints) when state i starts.
    """
    d = mujoco.MjData(m) if d is None else d
    d_plan = mujoco.MjData(m)          # second MjData, used only for IK
    ee = m.site("tcp").id
    reset_home(m, d)
    mujoco.mj_step(m, d, 250)          # let the box and the arm settle

    # Poses. The hand points straight down (quaternion DOWN), so each pose
    # is a position plus this fixed orientation.
    obj = d.body("box").xpos.copy()
    goal = m.site("goal").pos.copy()
    at_obj = obj + np.asarray(grasp_offset)
    above_obj = at_obj + [0, 0, 0.10]                 # 10 cm above (slide 21)
    at_goal = np.array([goal[0], goal[1], obj[2]]) + [0, 0, grasp_offset[2]]
    above_goal = at_goal + [0, 0, 0.10]

    # Slide 22. Two additions: "hold" (pause in the air to watch for slip)
    # and "retreat" (slide 21: "open the gripper and retreat upward"), which
    # the slide's list leaves out.
    waypoints = [("approach", above_obj, OPEN), ("descend", at_obj, OPEN),
                 ("close", at_obj, CLOSED), ("lift", above_obj, CLOSED),
                 ("hold", above_obj, CLOSED),
                 ("move", above_goal, CLOSED), ("place", at_goal, CLOSED),
                 ("release", at_goal, OPEN), ("retreat", above_goal, OPEN)]

    log = {k: [] for k in ["t", "box_z", "tcp_z", "f_left", "f_right",
                           "box_angle", "state"]}
    q_box0 = d.body("box").xquat.copy()   # to measure how far the box turns
    box_in_hand = {}      # box position in the TCP frame at the end of states
    if verbose:
        print(f"{'state':9} {'time':>6} {'box z':>7} {'tcp z':>7} "
              f"{'F_left':>7} {'F_right':>7} {'finger gap':>10}")
    for k, (name, pose, grip) in enumerate(waypoints):
        if on_state is not None:
            on_state(k, waypoints)
        # Copy the current state into d_plan, so the IK starts from where the
        # arm is (speaker notes). The running simulation d is not touched.
        mujoco.mj_copyData(d_plan, m, d)
        # The slide calls solve_ik(m, d_plan, pose, ee), the position-only IK
        # of slide 12. Here that tilts the gripper and a finger lands on top
        # of the box, so we use the 6-D version of slide 15 (position + DOWN).
        q_goal, _, _ = solve_ik_pose(m, d_plan, pose, DOWN, ee)
        n = hold_steps if name == "hold" else STEPS
        # Two changes from slide 22:
        # * the slide passes the whole q_goal (all nq = 16 entries: arm,
        #   fingers and the box's free joint); the arm needs only q_goal[:7].
        # * the slide starts the line at d.qpos[:7], the measured angles.
        #   Under gravity these sag a little below the previous command, so
        #   every new state would start with a small jump down (about 4 mm at
        #   the hand). Starting from the previous command d.ctrl[:7] keeps
        #   the targets continuous.
        for i, q in enumerate(interpolate(d.ctrl[:7], q_goal[:7], steps=n)):
            d.ctrl[:7] = q
            d.ctrl[7] = grip
            mujoco.mj_step(m, d, nstep=NSTEP)
            fl, fr = finger_forces(m, d)
            log["t"].append(d.time)
            log["box_z"].append(d.body("box").xpos[2])
            log["tcp_z"].append(d.site_xpos[ee][2])
            log["f_left"].append(fl)
            log["f_right"].append(fr)
            # Rotation of the box since the start [deg]. The hand keeps the
            # same orientation, so while carrying this is rotation in the hand.
            cos_half = min(1.0, abs(q_box0 @ d.body("box").xquat))
            log["box_angle"].append(np.rad2deg(2 * np.arccos(cos_half)))
            log["state"].append(name)
            if on_step is not None and on_step(d) is False:
                return None                       # viewer closed
            # Print contact forces during close and lift (speaker notes).
            if verbose and name in ("close", "lift") and (i + 1) % 60 == 0:
                gap = d.qpos[7] + d.qpos[8]
                print(f"{name:9} {d.time:6.2f} {d.body('box').xpos[2]:7.3f} "
                      f"{d.site_xpos[ee][2]:7.3f} {fl:7.2f} {fr:7.2f} "
                      f"{gap * 1e3:8.1f} mm")
        R = d.site_xmat[ee].reshape(3, 3)
        box_in_hand[name] = R.T @ (d.body("box").xpos - d.site_xpos[ee])
        if verbose and name not in ("close", "lift"):
            print(f"{name:9} {d.time:6.2f} {d.body('box').xpos[2]:7.3f} "
                  f"{d.site_xpos[ee][2]:7.3f} {fl:7.2f} {fr:7.2f} "
                  f"{(d.qpos[7] + d.qpos[8]) * 1e3:8.1f} mm")

    log = {k: np.array(v) for k, v in log.items()}
    log["box_in_hand"] = box_in_hand
    log["box_final"] = d.body("box").xpos.copy()
    log["goal"] = goal
    log["z0"] = obj[2]
    return log


def check(log, verbose=True):
    """Slide 21, state 'Check': did it work? Returns a dict of numbers."""
    z0 = log["z0"]
    carry = np.isin(log["state"], ["lift", "hold", "move"])
    in_air = np.isin(log["state"], ["hold", "move"])
    end_lift = np.flatnonzero(log["state"] == "lift")[-1]
    end_close = np.flatnonzero(log["state"] == "close")[-1]
    r = {
        "lifted": log["box_z"][end_lift] - z0,           # height gained [m]
        "min_air_z": log["box_z"][in_air].min(),         # lowest while carried
        "slip": np.linalg.norm(log["box_in_hand"]["move"]
                               - log["box_in_hand"]["lift"]),
        "turn_lift": log["box_angle"][end_lift] - log["box_angle"][end_close],
        "turn_carry": np.ptp(log["box_angle"][in_air]),
        "place_err": np.linalg.norm(log["box_final"][:2] - log["goal"][:2]),
        "force": (log["f_left"][carry] + log["f_right"][carry]).mean(),
    }
    r["ok"] = bool(r["lifted"] > 0.08 and r["min_air_z"] > 0.08
                   and r["slip"] < 0.005 and r["place_err"] < 0.02)
    if verbose:
        print("\n=== Check ===")
        print(f"box height: start {z0 * 1e3:.1f} mm, after lift "
              f"{log['box_z'][end_lift] * 1e3:.1f} mm (raised "
              f"{r['lifted'] * 1e3:.1f} mm), lowest while carried "
              f"{r['min_air_z'] * 1e3:.1f} mm")
        print(f"slip in the gripper between lift and end of move: "
              f"{r['slip'] * 1e3:.2f} mm")
        print(f"box rotation in the hand: {r['turn_lift']:.1f} deg during the "
              f"lift, {r['turn_carry']:.1f} deg more while carried")
        print(f"finger normal force while carrying: mean {r['force']:.2f} N"
              f" (left + right); box weight 0.98 N")
        print(f"final box position {log['box_final'].round(4)}, "
              f"{r['place_err'] * 1e3:.1f} mm from the goal centre")
        print("RESULT:", "success" if r["ok"] else "FAILED")
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", dest="no_window",
                        action="store_true",
                        help="no window; save a video and a plot")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    m = load_model()

    if args.no_window:
        matplotlib.use("Agg")
        frames, fps = [], 30
        renderer = mujoco.Renderer(m, height=480, width=640)
        cam = make_camera()

        def on_step(d):
            if len(frames) < d.time * fps:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())

        t0 = time.perf_counter()
        log = pick_and_place(m, on_step=on_step)
        wall = time.perf_counter() - t0
        renderer.close()
        check(log)
        video = OUT / "pick_and_place.mp4"
        save_video(video, frames, fps)
        print(f"\n{log['t'][-1]:.1f} s simulated in {wall:.1f} s wall time "
              f"(with rendering; other jobs share this machine)")
        print(f"Saved {video} ({len(frames)} frames)")
        plot(log)
    else:
        log = show_viewer(m, args.speed)
        if log is not None:
            import matplotlib.pyplot as plt
            plot(log)
            plt.show()


# ==========================================================================
# Viewer: the state machine, live
# ==========================================================================
class Restart(Exception):
    """Raised inside on_step to start the run again (Backspace)."""


def show_viewer(m, speed):
    """Run pick_and_place in the viewer. Returns the last complete log."""
    import mujoco.viewer

    d = mujoco.MjData(m)
    ee = m.site("tcp").id
    keys = viz.Keys()
    st = {"k": 0, "waypoints": [], "result": None, "wall0": 0.0,
          "t_run0": 0.0}
    T_RUN = 26.0
    fig_z = viz.make_figure("height [cm]", "", [0, T_RUN], [0, 25],
                            [("box", (0.9, 0.35, 0.25)),
                             ("tcp", (0.6, 0.8, 1.0))],
                            xformat="%.0f", yformat="%.0f")
    fig_f = viz.make_figure("finger force [N]", "", [0, T_RUN], [0, 3],
                            [("left", (1.0, 0.75, 0.2)),
                             ("right", (0.4, 0.9, 0.4))],
                            xformat="%.0f", yformat="%.1f")

    def on_state(k, waypoints):
        st["k"], st["waypoints"] = k, waypoints

    def state_panel():
        left, right = ["state"], [f"t = {d.time:5.2f} s"]
        for k, (name, _, grip) in enumerate(st["waypoints"]):
            done = k < st["k"] or st["result"] is not None
            left.append(("> " if k == st["k"] and st["result"] is None
                         else "   ") + name)
            right.append(("done" if done else "now" if k == st["k"]
                          else "") + ("" if grip == OPEN else "  (closed)"))
        return "\n".join(left), "\n".join(right)

    def info_panel():
        fl, fr = finger_forces(m, d)
        left = ["box height", "tcp height", "finger forces",
                "finger gap", "box to goal (xy)"]
        goal = m.site("goal").pos
        right = [f"{d.body('box').xpos[2] * 1e3:.1f} mm",
                 f"{d.site_xpos[ee][2] * 1e3:.1f} mm",
                 f"{fl:.2f} N, {fr:.2f} N",
                 f"{(d.qpos[7] + d.qpos[8]) * 1e3:.1f} mm",
                 f"{np.linalg.norm(d.body('box').xpos[:2] - goal[:2]) * 1e3:.1f}"
                 " mm"]
        r = st["result"]
        if r is not None:
            left += ["CHECK: " + ("success" if r["ok"] else "FAILED"), ""]
            right += [f"raised {r['lifted'] * 1e3:.1f} mm, "
                      f"slip {r['slip'] * 1e3:.2f} mm",
                      f"placed {r['place_err'] * 1e3:.1f} mm off goal"]
        return "\n".join(left), "\n".join(right)

    def draw(v):
        with v.lock():
            keys.guard(v)                   # undo the viewer's own toggles
            scn = v.user_scn
            scn.ngeom = 0
            for k, (_, pose, grip) in enumerate(st["waypoints"]):
                cur = k == st["k"] and st["result"] is None
                rgb = (0.3, 0.7, 1.0) if grip == OPEN else (1.0, 0.5, 0.2)
                viz.add_sphere(scn, pose, 0.012 if cur else 0.006,
                               (*rgb, 0.9 if cur else 0.4))
                if cur:
                    viz.add_line(scn, d.site_xpos[ee], pose, 3, (*rgb, 1))
        v.sync()
        if st["result"] is not None:
            status = "finished: Backspace replays"
        else:
            status = "PAUSED" if keys.paused else f"running {speed:g}x"
        viz.overlay(v, [
            ("topleft", *state_panel()),
            ("topright", *info_panel()),
            ("bottomleft", *viz.help_panel(status, [
                ("Space", "pause / resume"),
                ("Right", "one point = 10 ms (paused)"),
                ("Backspace", "restart the run"),
                ("spheres", "waypoints: blue open, orange closed"),
            ])),
        ], [fig_f, fig_z])

    def on_step(dd):
        if not v.is_running():
            return False
        st["n"] = st.get("n", 0) + 1
        if st["n"] % 4 == 0:              # every 40 ms: 1000 points max
            t = dd.time - st["t_run0"]
            fl, fr = finger_forces(m, dd)
            viz.add_point(fig_z, 0, t, dd.body("box").xpos[2] * 100)
            viz.add_point(fig_z, 1, t, dd.site_xpos[ee][2] * 100)
            viz.add_point(fig_f, 0, t, fl)
            viz.add_point(fig_f, 1, t, fr)
        draw(v)
        if keys.take_reset():
            raise Restart
        # Real-time pacing: wall time follows simulated time / speed.
        lag = (dd.time / speed) - (time.perf_counter() - st["wall0"])
        if lag > 0:
            time.sleep(lag)
        if keys.paused:
            while v.is_running():
                if keys.take_reset():
                    raise Restart
                if keys.take_single() or not keys.paused:
                    break
                draw(v)
                time.sleep(0.02)
            st["wall0"] = time.perf_counter() - dd.time / speed
        return None

    last_log = None
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        # Show contact points and forces (slide 37 notes).
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        v.cam.lookat[:] = [0.4, -0.15, 0.0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 60, -35
        while v.is_running():
            viz.clear(fig_z, fig_f)
            st.update(k=0, waypoints=[], result=None, n=0)
            # pick_and_place settles for 0.5 s before the first state; the
            # plots start there.
            st["t_run0"] = 250 * m.opt.timestep
            st["wall0"] = time.perf_counter() - st["t_run0"] / speed
            try:
                log = pick_and_place(m, d, on_step=on_step,
                                     on_state=on_state)
            except Restart:
                continue
            if log is None:                       # window closed
                break
            st["result"] = check(log)
            last_log = log
            while v.is_running() and not keys.take_reset():
                draw(v)                           # hold the final state
                time.sleep(0.03)
    return last_log


def plot(log):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(log["t"], log["box_z"] * 100, label="box centre")
    ax1.plot(log["t"], log["tcp_z"] * 100, "--", label="tool centre point")
    ax2.plot(log["t"], log["f_left"], label="left finger")
    ax2.plot(log["t"], log["f_right"], label="right finger")
    # Shade and label the states.
    states = log["state"]
    edges = np.flatnonzero(states[1:] != states[:-1]) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(states)]
    for k, (a, b) in enumerate(zip(starts, ends)):
        for ax in (ax1, ax2):
            if k % 2:
                ax.axvspan(log["t"][a], log["t"][b - 1], color="0.92", lw=0)
        ax1.text((log["t"][a] + log["t"][b - 1]) / 2, 21, states[a],
                 ha="center", fontsize=8)
    ax1.set(ylabel="height [cm]", ylim=(0, 23),
            title="Pick-and-place: the box rises with the hand and stays in it")
    ax2.set(xlabel="time [s]", ylabel="finger normal force [N]")
    ax1.legend(loc="center right")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    png = OUT / "pick_and_place.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")


if __name__ == "__main__":
    main()
