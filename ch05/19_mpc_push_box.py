"""Lecture 5, slide 39 (Demo 3): MPC pushes the box to a goal.

Demo 1 needed a hand-written state machine to move the box. Here the same
Panda pushes the box across the table to a goal with no state machine and
no IK: only a cost, and the predictive-sampling planner of slide 28
(17_planners.py's SamplingPlanner, gripper closed). Pushing is a contact
task: whether the box moves depends on contacts the planner can only find by
simulating them, which sampling planners do without any derivatives.

The goal is off the line of the start, so the box must be steered.

Cost per step (slide 33's recipe):
  box - goal          w = 1    smooth-abs: get the box to the goal
  hand - behind box   w = 0.3  hand 4.5 cm behind the box, on the far side
                               from the goal (a hint, not a rule; it fades
                               out within 3 cm of the goal)
  hand height - 1 cm  w = 20   push low, fingertips just above the table:
                               pushing higher up, the hand ends up pressing
                               the box into the table (soft contact)
  effort, velocity    w = 0.01, 0.001  as in slide 33

Printed: box error over time and the result over 3 seeds. Saved:
outputs/mpc_push_box.mp4 (seed 0, imagined tcp paths in white, the best in
yellow, goal in green) and outputs/mpc_push_box.png.
Then a MuJoCo viewer: the planner live.
  Space pause, Right arrow one control step while paused, Backspace
  restart, G another goal.

Run:   python 19_mpc_push_box.py
       python 19_mpc_push_box.py --no-window   (terminal, PNG, MP4 only)
macOS: mjpython 19_mpc_push_box.py
"""

import argparse
import importlib
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import (CLOSED, DOWN, OUT, load_model, make_camera,
                         reset_home, save_video, solve_ik_pose)

ps = importlib.import_module("09_predictive_sampling")
pl = importlib.import_module("17_planners")

GOAL = np.array([0.60, 0.15])           # box goal in the x-y plane [m]
START_TCP = np.array([0.50, -0.08, 0.04])   # hand behind the box, low
T_END = 6.0
BOX = slice(9, 11)                      # qpos of the box's x, y (free joint)


class PushPlanner(pl.SamplingPlanner):
    grip = CLOSED                       # closed fingers make a pusher
    z_push = 0.01                       # push low: fingertips 1 cm above the table

    def cost(self, state, sens, ctrl, goal):
        qpos = state[:, :, 1:1 + self.nq]
        qvel = state[:, :, 1 + self.nq:1 + self.nq + self.nv]
        box, tcp = qpos[:, :, BOX], sens[:, :, 0:3]
        r_box = np.linalg.norm(box - goal, axis=-1)
        p = 0.01
        task = np.sqrt(r_box**2 + p**2) - p
        to_goal = goal - box
        dirn = to_goal / (np.linalg.norm(to_goal, axis=-1, keepdims=True) + 1e-9)
        # the hint fades out near the goal, where "behind" is undefined
        reach = (np.linalg.norm(tcp[:, :, :2] - (box - 0.045 * dirn), axis=-1)
                 * np.minimum(1.0, r_box / 0.03))
        height = (tcp[:, :, 2] - self.z_push) ** 2
        effort = np.sum((ctrl[:, :, :7] - qpos[:, :, :7]) ** 2, axis=-1)
        vel = np.sum(qvel[:, :, :7] ** 2, axis=-1)
        per = (task + 0.3 * reach + 20 * height + 0.01 * effort + 0.001 * vel)
        return per.sum(axis=1) * self.m.opt.timestep


def big_frames(spec):
    ps.add_sensors(spec)
    spec.site("goal").rgba = [0, 0, 0, 0]         # hide the pick-place goal
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.worldbody.add_site(name="push_goal", pos=[*GOAL, 0.001],
                            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            size=[0.03, 0.001, 0], rgba=[0.1, 0.8, 0.2, 0.6])


m_real = load_model(edit=big_frames)
m_plan = load_model(edit=ps.add_sensors, timestep=0.01)
ee = m_real.site("tcp").id


def start(d):
    reset_home(m_real, d)
    d_plan = mujoco.MjData(m_real)
    mujoco.mj_copyData(d_plan, m_real, d)
    q, _, _ = solve_ik_pose(m_real, d_plan, START_TCP, DOWN, ee)
    d.qpos[:7] = d.ctrl[:7] = q[:7]
    d.qpos[7:9] = 0.0
    d.ctrl[7] = CLOSED
    mujoco.mj_forward(m_real, d)
    mujoco.mj_step(m_real, d, 200)        # settle: fingers closed, box at rest


def run(seed, goal=GOAL, record=None):
    d = mujoco.MjData(m_real)
    start(d)
    t_start = d.time
    mpc = PushPlanner(m_plan, horizon=0.6, seed=seed)
    n_sub = int(round(ps.CTRL_DT / m_real.opt.timestep))
    log = {"t": [], "err": [], "box": [], "plan_ms": []}
    while d.time - t_start < T_END:
        t0 = time.perf_counter()
        u = mpc.action(d, goal)
        log["plan_ms"].append((time.perf_counter() - t0) * 1e3)
        d.ctrl[:7], d.ctrl[7] = u, CLOSED
        for _ in range(n_sub):
            mujoco.mj_step(m_real, d)
            if record is not None:
                record(d, mpc, d.time - t_start)
        log["t"].append(d.time - t_start)
        log["err"].append(np.linalg.norm(d.qpos[BOX] - goal))
        log["box"].append(d.qpos[9:16].copy())
    return {k: np.array(v) for k, v in log.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output, PNG and MP4 only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    d = mujoco.MjData(m_real)
    start(d)
    dist0 = np.linalg.norm(d.qpos[BOX] - GOAL)
    print("=== Demo 3: predictive sampling pushes the box to a goal ===")
    print(f"box at {d.qpos[BOX].round(3)}, goal {GOAL}: {dist0 * 1e3:.0f} mm away,"
          f" {np.degrees(np.arctan2(*(GOAL - d.qpos[BOX])[::-1])):.0f} deg off"
          f" the x axis; the hand starts 8 cm behind it")
    print("planner: 32 + 1 candidates, 0.6 s horizon at h = 10 ms, 4 knots,"
          " 50 Hz; gripper closed; no state machine, no IK after the start")

    frames, fps = [], 30
    renderer = mujoco.Renderer(m_real, height=720, width=1280)
    cam = make_camera(lookat=(0.56, 0.06, 0.04), distance=0.72, azimuth=215,
                      elevation=-50)

    def record(dd, mpc, t):
        if len(frames) < t * fps:
            renderer.update_scene(dd, camera=cam)
            scn = renderer.scene
            sens = getattr(mpc, "last_sens", None)
            if sens is not None:
                every = max(1, mpc.nstep // 12)
                for k in range(sens.shape[0]):
                    if k != mpc.last_best:
                        viz.add_polyline(scn, sens[k, ::every, 0:3], 2,
                                         (0.85, 0.9, 1.0, 0.5))
                viz.add_polyline(scn, sens[mpc.last_best, ::every, 0:3], 5,
                                 (1.0, 0.9, 0.1, 1.0))
            frames.append(renderer.render())

    logs = []
    for seed in ps.SEEDS:
        log = run(seed, record=record if seed == ps.SEEDS[0] else None)
        logs.append(log)
        t, err = log["t"], log["err"]
        within = np.flatnonzero(err < 0.01)
        q0, q1 = log["box"][0, 3:7], log["box"][-1, 3:7]
        turn = np.degrees(2 * np.arccos(min(1.0, abs(q0 @ q1))))
        print(f"seed {seed}: box within 10 mm after "
              + (f"{t[within[0]]:.2f} s" if len(within) else "never")
              + f", final error {err[-1] * 1e3:.1f} mm, box turned {turn:.0f} deg,"
              f" lowest box height {log['box'][:, 2].min() * 1e3:.1f} mm"
              f" (25 = flat on the table), plan {np.median(log['plan_ms']):.0f} ms")
    renderer.close()
    print("The box is steered by contact alone: the planner simulates pushes and"
          " keeps the ones that move the box toward the goal.")
    print("plan time: per cycle on this 2-core machine; above 20 ms it is not"
          " real time here, but the result is the same at any speed.")

    import cv2
    log0 = logs[0]
    for i, fr in enumerate(frames):
        k = min(int(i / fps / ps.CTRL_DT), len(log0["err"]) - 1)
        img = np.ascontiguousarray(fr)
        cv2.rectangle(img, (12, 12), (900, 62), (30, 40, 35), -1)
        cv2.putText(img, "MPC pushes the box to the green goal (no state machine)",
                    (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.rectangle(img, (12, 662), (640, 708), (30, 40, 35), -1)
        cv2.putText(img, f"t = {log0['t'][k]:.1f} s   box to goal "
                         f"{log0['err'][k] * 1e3:.0f} mm",
                    (24, 695), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
        frames[i] = img
    video = OUT / "mpc_push_box.mp4"
    save_video(video, frames, fps)
    print(f"Saved {video}")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for seed, log in zip(ps.SEEDS, logs):
        ax.plot(log["t"], log["err"] * 1000, label=f"seed {seed}")
    ax.axhline(10, color="0.5", ls=":", lw=1)
    ax.set(xlabel="time [s]", ylabel="box to goal [mm]",
           title="Predictive sampling pushing the box", ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "mpc_push_box.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'mpc_push_box.png'}")

    if not args.no_window:
        show_viewer()


def show_viewer():
    import mujoco.viewer

    d = mujoco.MjData(m_real)
    goals = [GOAL, np.array([0.45, 0.20]), np.array([0.62, -0.05])]
    st = {"g": 0}
    keys = viz.Keys({viz.key("G"): lambda: st.update(g=(st["g"] + 1) % 3)})
    n_sub = int(round(ps.CTRL_DT / m_real.opt.timestep))
    gsite = m_real.site("push_goal").id
    with mujoco.viewer.launch_passive(m_real, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.55, 0.05, 0.05]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.0, 200, -38

        def restart():
            start(d)
            st["mpc"] = PushPlanner(m_plan, horizon=0.6, seed=0)

        with v.lock():
            restart()
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            goal = goals[st["g"]]
            with v.lock():
                m_real.site_pos[gsite][:2] = goal
                for _ in range((0 if keys.paused else 1) + keys.take_single()):
                    d.ctrl[:7], d.ctrl[7] = st["mpc"].action(d, goal), CLOSED
                    mujoco.mj_step(m_real, d, n_sub)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                mpc = st["mpc"]
                sens = getattr(mpc, "last_sens", None)
                if sens is not None:
                    every = max(1, mpc.nstep // 12)
                    for k in range(sens.shape[0]):
                        if k != mpc.last_best:
                            viz.add_polyline(scn, sens[k, ::every, 0:3], 2,
                                             (0.8, 0.85, 1.0, 0.4))
                    viz.add_polyline(scn, sens[mpc.last_best, ::every, 0:3], 5,
                                     (1.0, 0.9, 0.1, 1.0))
            v.sync()
            viz.overlay(v, [
                ("topleft", "time\nbox to goal",
                 f"{d.time:.2f} s\n{np.linalg.norm(d.qpos[BOX] - goal) * 1e3:.0f} mm"),
                ("bottomleft", *viz.help_panel(
                    "PAUSED" if keys.paused else "running",
                    [("Space, Right", "pause, one control step"),
                     ("Backspace", "restart"), ("G", "another goal"),
                     ("lines", "imagined tcp paths, yellow = best")]))])
            viz.pace(t0, ps.CTRL_DT)


if __name__ == "__main__":
    main()
