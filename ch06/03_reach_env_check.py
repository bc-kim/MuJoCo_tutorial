"""Lecture 6, slides 20, 21 and 24: check a custom environment before training it.

The ReachEnv of slide 20 lives in reach_env.py. Before spending minutes of
training on it, run the cheap checks that catch most failures (slide 24):

  1. Stable-Baselines3's check_env: does it follow the Gymnasium contract?
  2. The observation (slide 21): 7 + 7 + 3 = 17 numbers, and their scales.
  3. A random-policy baseline: what reward does doing nothing useful earn,
     and how often is the 1 cm goal reached by chance? If the answer is
     "never", a reward that pays only on success would stay flat forever
     (slide 24, first card). That is why the reward is -distance, which says
     "warmer / colder" at every step.
  4. make_vec_env accepts the class instead of a name (slide 32).

The script prints the checks to the terminal, then opens:
  1. MuJoCo viewer: the ReachEnv itself, one env.step (20 ms) per frame.
     Green sphere = goal (the env moves it at every reset), white line =
     the distance the reward measures. The panel shows the 17 observation
     numbers, reward, terminated and truncated; plots show the distance
     with the 1 cm success line, and joint 2's angle vs its velocity (the
     observation scales of check 2).
     Space pauses, Right arrow does one env.step while paused, Backspace
     resets (new goal), C switches between the random policy and a simple
     hand-written controller (inverse kinematics + integral action) that
     shows the dense reward rising and terminated = True at 1 cm.
  2. Matplotlib: observation scales and the random baseline's closest
     approach to the goal.

Run:   python 03_reach_env_check.py
       python 03_reach_env_check.py --no-window   (terminal output only)
"""

import argparse
import warnings
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from reach_env import FRAME_SKIP, SUCCESS_DIST, ReachEnv, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")

    # ----------------------------------------------------------------------
    # 1. check_env
    # ----------------------------------------------------------------------
    print("=== 1. stable_baselines3 check_env ===")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(ReachEnv())
    print("check_env passed (no errors).")
    for w in caught:
        print(f"  warning: {str(w.message).splitlines()[0][:150]}")
    # SB3 recommends actions in [-1, 1]. ReachEnv keeps the slide's choice of
    # action = ctrlrange in radians (about [-2.8, 2.8]); training uses
    # make_reach_env, which adds gymnasium's RescaleAction wrapper.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(make_reach_env())
    print("check_env(make_reach_env()) passed; the action-range warning is gone.")
    for w in caught:   # Gymnasium's own Box float64 -> float32 notes: harmless
        print(f"  note: {str(w.message).splitlines()[0][:100]}")

    # ----------------------------------------------------------------------
    # 2. The observation (slide 21)
    # ----------------------------------------------------------------------
    print("\n=== 2. Observation: 7 joint angles + 7 joint velocities + 3 goal ===")
    env = ReachEnv()
    obs_log = []
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            obs_log.append(obs)
            done = term or trunc
    obs_log = np.array(obs_log)
    names = [f"q{i + 1}" for i in range(7)] + [f"qd{i + 1}" for i in range(7)] \
        + ["goal_x", "goal_y", "goal_z"]
    print(f"{'':8} {'mean':>8} {'std':>8} {'max |x|':>8}")
    for i, n in enumerate(names):
        col = obs_log[:, i]
        print(f"{n:8} {col.mean():8.2f} {col.std():8.2f} {np.abs(col).max():8.2f}")
    print("Angles and goal are O(1). Under random actions the velocities have a")
    print("std of 4-10 rad/s: about 10x larger, which PPO tolerates here (a trained")
    print("policy moves far more calmly). If the mismatch were 100x or more, wrap")
    print("the env in VecNormalize (slide 21: normalize to roughly unit size).")

    # ----------------------------------------------------------------------
    # 3. Random-policy baseline (slide 24, first card)
    # ----------------------------------------------------------------------
    print("\n=== 3. Random-policy baseline over 100 episodes ===")
    returns, successes, closest = [], 0, []
    for ep in range(100):
        obs, _ = env.reset(seed=1000 + ep)
        ret, dmin, done = 0.0, np.inf, False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            ret += r
            dmin = min(dmin, info["dist"])
            done = term or trunc
        returns.append(ret)
        successes += term
        closest.append(dmin)
    print(f"mean return {np.mean(returns):.1f} (episode of 250 steps x -distance)")
    print(f"goal reached within {SUCCESS_DIST * 100:.0f} cm by chance: {successes}/100 episodes")
    print(f"median closest approach: {np.median(closest) * 100:.1f} cm")
    print("A success-only reward would almost never fire: the curve would stay")
    print("flat. The dense -distance reward gives a signal from the first step.")

    # ----------------------------------------------------------------------
    # 4. Pass the class instead of the name (slide 32)
    # ----------------------------------------------------------------------
    vec = make_vec_env(ReachEnv, n_envs=8)
    print(f"\n=== 4. make_vec_env(ReachEnv, n_envs=8) -> {type(vec).__name__}, "
          f"{vec.num_envs} envs, obs {vec.observation_space.shape} ===")
    vec.close()

    scene_picture()
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer()
    plot_checks(names, obs_log, closest, show=not args.no_window)


def inverse_kinematics(m, ee, goal):
    """Joint angles that put the hand on the goal (kinematics only):
    damped least-squares steps q += J^T (J J^T + l I)^-1 (goal - hand)."""
    d_ik = mujoco.MjData(m)                        # scratch data for the IK
    q = np.array([0, 0.3, 0, -1.0, 0, 0.5, 0.0])
    for _ in range(200):
        d_ik.qpos[:] = q
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d_ik, jac, None, ee)
        err = goal - d_ik.site_xpos[ee]
        q += 0.5 * jac.T @ np.linalg.solve(jac @ jac.T + 1e-2 * np.eye(3), err)
        q = np.clip(q, *m.jnt_range.T)
    return q


# ==========================================================================
# Picture for slide 20: the environment at a glance
# ==========================================================================
def scene_picture(path=OUT / "reach_env.png"):
    """The arm on its way to a goal, with the goal marker, the 0.6 m cube the
    goals are drawn from, and the hand-goal line whose length is the reward."""
    from PIL import Image, ImageDraw

    from viz import add_line, font, text

    env = ReachEnv()
    env.reset(seed=4)
    m, d = env.m, env.d
    q_goal = inverse_kinematics(m, env.ee, env.goal)
    d.qpos[:] = 0.65 * q_goal                      # part of the way there
    mujoco.mj_forward(m, d)
    hand = d.site(env.ee).xpos.copy()

    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.42, 0.0, 0.38]
    cam.distance, cam.azimuth, cam.elevation = 2.0, 145, -20
    renderer.update_scene(d, camera=cam)
    scn = renderer.scene
    lo, hi = np.array([0.2, -0.3, 0.0]), np.array([0.8, 0.3, 0.6])   # goal cube
    corners = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
               for z in (lo[2], hi[2])]
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if np.sum(a != b) == 1:                # cube edges differ in one axis
                add_line(scn, a, b, [1, 1, 1, 0.35], width=0.003)
    add_line(scn, hand, env.goal, [1, 0.85, 0.2, 1], width=0.006)
    img = Image.fromarray(renderer.render())
    renderer.close()

    draw = ImageDraw.Draw(img)
    f, fb = font(26), font(30, bold=True)
    text(draw, (24, 22), "ReachEnv: a 7-joint arm reaching a random goal", fb)
    text(draw, (24, 72), "goal: random in a 0.6 m cube (white lines), obs[14:17]", f)
    text(draw, (24, 112), f"reward = -distance (yellow line): {np.linalg.norm(hand - env.goal):.2f} m now", f)
    text(draw, (24, 152), "action: 7 target angles for 7 position servos", f)
    text(draw, (24, 192), "terminated at 1 cm, truncated after 5 s", f)
    img.save(path)
    print(f"Saved {path}")


# ==========================================================================
# Viewer: the environment, its reward and its flags
# ==========================================================================
def show_viewer():
    from viz import (add_line, add_point, clear_figure, fmt, make_figure,
                     run_gym_viewer, set_hline)

    env = ReachEnv()
    m, d = env.m, env.d
    rng = np.random.default_rng(0)
    mode = {"ctrl": False, "q_goal": None, "integral": None, "tries": 0, "hits": 0}
    fig_d = make_figure("distance hand - goal [cm]", "time [s]",
                        names=["distance", "1 cm = success"],
                        xrange=(0, 5), yrange=(0, 60), yformat="%.0f")
    fig_q = make_figure("joint 2: obs[1] and obs[8]", "time [s]",
                        names=["angle [rad]", "velocity [rad/s]"],
                        xrange=(0, 5), yrange=(-10, 10), yformat="%.0f")

    def on_reset(ep):
        mode["q_goal"] = inverse_kinematics(m, env.ee, env.goal)
        mode["integral"] = np.zeros(m.nu)
        mode["tries"] += 1
        clear_figure(fig_d, xrange=(0, 5), yrange=(0, 60))
        clear_figure(fig_q, xrange=(0, 5), yrange=(-10, 10))
        set_hline(fig_d, 1, 0, 5, SUCCESS_DIST * 100)

    def on_step(ep):
        add_point(fig_d, 0, d.time, ep.info["dist"] * 100)
        add_point(fig_q, 0, d.time, ep.obs[1])
        add_point(fig_q, 1, d.time, ep.obs[8])
        mode["hits"] += int(ep.terminated)

    def policy(obs, ep):
        if not mode["ctrl"]:
            return env.action_space.sample()
        # Hand-written reacher: command the IK angles, plus an integral term
        # that removes the gravity sag of the soft servos (see arm.xml).
        mode["integral"] += 0.1 * (mode["q_goal"] - d.qpos)
        action = np.clip(mode["q_goal"] + mode["integral"], *m.actuator_ctrlrange.T)
        return action.astype(np.float32)

    def on_key(code, ep):                          # C: random <-> controller
        mode["ctrl"] = not mode["ctrl"]
        mode["tries"] = mode["hits"] = 0
        return True

    def panel(ep):
        o = ep.obs
        who = "hand-written controller" if mode["ctrl"] else "random policy"
        labels = [f"ReachEnv, {who}", "obs[0:7]   joint angles [rad]",
                  "obs[7:14]  joint velocities", "obs[14:17] goal [m]",
                  "reward = -distance", "terminated (dist < 1 cm)",
                  "truncated (t >= 5 s)", f"reached 1 cm ({who.split()[0]})"]
        values = [f"episode {ep.count}, step {ep.step}, t = {d.time:.2f} s",
                  fmt(o[0:7], 2, 5), fmt(o[7:14], 1, 5), fmt(o[14:17], 2, 5),
                  f"{ep.reward:+.3f}   return {ep.ret:+.1f}",
                  str(ep.terminated), str(ep.truncated),
                  f"{mode['hits']} of {mode['tries']} episodes"]
        return "\n".join(labels), "\n".join(values)

    def draw(scn, ep):
        add_line(scn, d.site(env.ee).xpos, env.goal, [1, 1, 1, 0.6])

    run_gym_viewer(env, policy, dt=m.opt.timestep * FRAME_SKIP, seed=0,
                   panel=panel, on_step=on_step, on_reset=on_reset, on_key=on_key,
                   extra_keys=[ord("C")], help_extra=[("C", "random / controller")],
                   figures=[fig_d, fig_q], draw=draw, hold=1.0,
                   camera=dict(distance=2.4, elevation=-22, azimuth=150,
                               lookat=[0.35, 0, 0.4]))
    env.close()


def plot_checks(names, obs_log, closest, show):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    std = obs_log.std(axis=0)
    colors = ["tab:blue"] * 7 + ["tab:orange"] * 7 + ["tab:green"] * 3
    ax1.bar(range(len(names)), std, color=colors)
    ax1.set_xticks(range(len(names)), names, rotation=60, fontsize=8)
    ax1.set_yscale("log")
    ax1.axhline(1, color="gray", lw=0.8)
    ax1.set(ylabel="std under random actions (log)",
            title="Observation scales: angles, velocities (~10x), goal")

    ax2.hist(np.array(closest) * 100, bins=25, color="tab:gray")
    ax2.axvline(SUCCESS_DIST * 100, color="tab:red", lw=2, label="1 cm = success")
    ax2.set_xlim(left=0)
    ax2.set(xlabel="closest approach in the episode [cm]", ylabel="episodes",
            title="Random policy, 100 episodes: success-only reward stays 0")
    ax2.legend()
    fig.tight_layout()
    png = OUT / "reach_env_check.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
