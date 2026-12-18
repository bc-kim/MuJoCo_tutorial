"""Lecture 6, slides 20-21: reward terms and episode ends in Gymnasium's Ant.

Part 1 (slide 20): Ant-v5 returns each reward term in `info`. We add them up
over random-policy episodes to see their sizes, and check that they sum to
the reward:  reward = forward + survive - ctrl - contact.

Part 2 (slide 21): terminated vs truncated.
  - Why did each Ant episode end? Torso height outside the "healthy" range
    0.2-1.0 m -> terminated. 1000 steps -> truncated (added by TimeLimit).
  - What the two flags mean for the critic: the value target of the last step
    with and without bootstrapping, and how Stable-Baselines3 tells them apart.

The script prints both parts to the terminal, then opens:
  1. MuJoCo viewer: Ant-v5 under random actions. A live plot shows each
     reward term of every step (forward, survive, ctrl, contact) and their
     sum; a second plot shows the torso height against the healthy window.
     The panel adds the terms up over the episode and says why it ended.
     Space pauses, Right arrow does one env.step while paused, Backspace
     resets, Enter switches between gentle (|a| <= 0.3) and full random actions.
  2. Matplotlib: the four terms of the 10 terminal episodes stacked per
     episode, and the torso height of each episode with the healthy window.

Run:   python 02_ant_reward_terms.py
       python 02_ant_reward_terms.py --no-window   (terminal output only)
"""

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
from stable_baselines3.common.env_util import make_vec_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TERMS = ["reward_forward", "reward_survive", "reward_ctrl", "reward_contact"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")

    # ----------------------------------------------------------------------
    # 1. Slide 20: the reward terms of Ant-v5
    # ----------------------------------------------------------------------
    env = gym.make("Ant-v5")
    u = env.unwrapped
    print("Ant-v5 reward weights:")
    print(f"  forward_reward_weight = {u._forward_reward_weight}  (x velocity of the torso)")
    print(f"  healthy_reward        = {u._healthy_reward}    (per step while healthy)")
    print(f"  ctrl_cost_weight      = {u._ctrl_cost_weight}  (x sum of squared actions)")
    print(f"  contact_cost_weight   = {u._contact_cost_weight} (x sum of squared cfrc_ext,"
          f" each clipped to {u._contact_force_range})")
    print(f"  healthy_z_range       = {u._healthy_z_range}  (torso height [m])")

    rng = np.random.default_rng(0)
    sums = {k: [] for k in TERMS}
    lengths, reasons = [], []
    heights = []                                  # torso z per step, for the plot
    actions = []                                  # per episode, for the video
    max_err = 0.0
    for ep in range(10):
        obs, info = env.reset(seed=ep)
        acc = dict.fromkeys(TERMS, 0.0)
        steps = 0
        heights.append([u.data.qpos[2]])
        actions.append([])
        while True:
            # Episodes 0-4: gentle random actions (|a| <= 0.3), which usually
            # last until the time limit. Episodes 5-9: full-range random
            # actions, whose kicks often bounce the torso out of range.
            scale = 0.3 if ep < 5 else 1.0
            action = rng.uniform(-scale, scale, 8)
            actions[-1].append(action)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            heights[-1].append(u.data.qpos[2])
            for k in TERMS:
                acc[k] += info[k]
            max_err = max(max_err, abs(reward - sum(info[k] for k in TERMS)))
            if terminated or truncated:
                break
        for k in TERMS:
            sums[k].append(acc[k])
        lengths.append(steps)
        z = u.data.qpos[2]                                    # torso height
        reasons.append(f"terminated, torso z = {z:.2f} m" if terminated
                       else "truncated at the time limit")
    env.close()

    print("\nPer-episode sums over 10 random episodes (mean):")
    for k in TERMS:
        print(f"  {k:15} {np.mean(sums[k]):9.2f}")
    print(f"  reward == sum of the four terms: max error {max_err:.1e}")
    print("Note: 'survive' is paid while the torso HEIGHT is in range; Ant does not")
    print("check that it is upright. A flipped ant at a healthy height still earns it.")

    # ----------------------------------------------------------------------
    # 2. Slide 21: terminated or truncated
    # ----------------------------------------------------------------------
    print("\nWhy each episode ended:")
    for i, (n, r) in enumerate(zip(lengths, reasons)):
        print(f"  episode {i}: {n:4d} steps, {r}")
    print("Random kicks end episodes by bouncing the torso ABOVE 1.0 m, not by a fall:")
    print("the 'healthy' check is a height window, both ends count.")

    # What the flag changes for the critic. Value target of the last step:
    #   terminated:  target = r                       (no future reward)
    #   truncated:   target = r + gamma * V(s_next)   (the robot could go on)
    gamma, r = 0.99, 1.0            # Ant earns about +1 per step just by surviving
    v_next = r / (1 - gamma)        # value of an endless stream of +1 rewards
    print(f"\nValue target of the last step (gamma = {gamma}, r = {r}, V(s') = {v_next:.0f}):")
    print(f"  treated as terminated: {r:.0f}")
    print(f"  treated as truncated : {r + gamma * v_next:.0f}")
    print("The critic cannot see the clock, so if time limits were marked as")
    print("terminated it would learn that ordinary states are sometimes worth ~1")
    print("instead of ~100: a cliff that is not there.")

    # Stable-Baselines3 keeps the two apart: its VecEnv stores the flag in info,
    # and PPO bootstraps r + gamma * V(terminal_observation) for truncated steps.
    venv = make_vec_env("Ant-v5", n_envs=1, seed=0,
                        env_kwargs={"max_episode_steps": 5})  # tiny limit for the demo
    venv.reset()
    for _ in range(5):
        _, _, dones, infos = venv.step(np.zeros((1, 8)))
    print("\nSB3 VecEnv after a 5-step time limit:")
    print(f"  done = {dones[0]}, info['TimeLimit.truncated'] = {infos[0]['TimeLimit.truncated']},"
          f" 'terminal_observation' in info: {'terminal_observation' in infos[0]}")
    print("  (VecEnv merges both flags into one 'done'; the info key keeps them apart.)")
    venv.close()

    # The video for slide 21: episode 9 again, frame by frame.
    termination_video(actions[9], seed=9)
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot of the 10 episodes.")
        show_viewer()
    plot_episodes(sums, lengths, reasons, heights, u._healthy_z_range,
                  show=not args.no_window)


# ==========================================================================
# Video for slide 21: how an Ant episode really ends
# ==========================================================================
def termination_video(actions, seed, path=OUT / "ant_terminated.mp4", fps=50):
    """Replay one random-action episode and film every physics step (100 Hz,
    played at 50 fps: half speed). The torso height is drawn against the
    healthy window 0.2-1.0 m; the episode ends when it leaves the window.

    Each env.step runs frame_skip = 5 physics steps. To film all of them, the
    same steps run first on a copy of the data (the physics is deterministic,
    so the copy and the environment stay identical)."""
    import mediapy as media
    import mujoco
    from PIL import Image, ImageDraw

    from viz import add_geom, font, text

    env = gym.make("Ant-v5")
    u = env.unwrapped
    m, d = u.model, u.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    lo, hi = u._healthy_z_range
    env.reset(seed=seed)
    d2 = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("torso").id
    cam.distance, cam.azimuth, cam.elevation = 3.6, 90, -8
    f, fb = font(26), font(30, bold=True)
    frames = []

    def frame(data, k, flags, done_text=None):
        renderer.update_scene(data, camera=cam)
        x, y = data.qpos[0], data.qpos[1]
        for z, rgba in ((hi, [0.9, 0.2, 0.2, 0.8]), (lo, [0.2, 0.7, 0.3, 0.8])):
            add_geom(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [1.6, 0.012, 0.012],
                     [x, y + 0.5, z], rgba)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        z = data.qpos[2]
        text(draw, (24, 22), "Ant-v5, full-range random actions (half speed)", fb)
        text(draw, (24, 72), f"step {k:3d}   t = {data.time:5.2f} s   torso z = {z:.2f} m", f)
        text(draw, (24, 112), f"healthy window {lo} - {hi} m (red and green lines)", f)
        text(draw, (24, 152), flags, f)
        # height gauge on the right: 0 - 1.3 m
        gx, gy0, gy1 = 1190, 660, 140
        def ypix(h):
            return gy0 - (gy0 - gy1) * h / 1.3
        draw.rounded_rectangle((gx - 26, gy1 - 30, gx + 56, gy0 + 34), radius=8, fill=(255, 255, 255))
        draw.rectangle((gx, ypix(hi), gx + 30, ypix(lo)), fill=(200, 235, 205))
        draw.rectangle((gx, gy1, gx + 30, gy0), outline=(90, 90, 90), width=2)
        draw.line((gx - 8, ypix(z), gx + 38, ypix(z)), fill=(200, 40, 40), width=5)
        draw.text((gx + 15, gy0 + 8), "z", font=f, fill=(30, 30, 30), anchor="ma")
        for h in (lo, hi):
            draw.text((gx - 12, ypix(h)), f"{h:.1f}", font=font(18), fill=(30, 30, 30), anchor="rm")
        if done_text:
            text(draw, (24, 650), done_text, fb, fill=(255, 255, 255), box=(192, 57, 43))
        return np.asarray(img)

    frames.append(frame(d, 0, "terminated = False   truncated = False"))
    for k, a in enumerate(actions, 1):
        mujoco.mj_copyData(d2, m, d)
        d2.ctrl[:] = a
        for _ in range(u.frame_skip):
            mujoco.mj_step(m, d2)
            frames.append(frame(d2, k, "terminated = False   truncated = False"))
        obs, reward, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            flags = f"terminated = {terminated}   truncated = {truncated}"
            why = (f"terminated: torso z = {d.qpos[2]:.2f} m is above {hi} m" if d.qpos[2] > hi
                   else f"terminated: torso z = {d.qpos[2]:.2f} m" if terminated
                   else "truncated: time limit")
            last = frame(d, k, flags, why)
            frames[-1] = last
            frames += [last] * int(1.5 * fps)
            break
    renderer.close()
    env.close()
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    media.write_video(str(path), frames, fps=fps)
    print(f"Saved {path} ({len(frames)} frames: episode {seed}, {k} steps, "
          f"torso z = {d.qpos[2]:.2f} m at the end)")


# ==========================================================================
# Viewer: the reward terms of every step, live
# ==========================================================================
LABELS = ["forward", "survive", "ctrl", "contact"]


def show_viewer():
    from viz import (COLORS, KEY_ENTER, add_point, clear_figure, make_figure,
                     run_gym_viewer, scroll_x, set_hline)

    env = gym.make("Ant-v5")
    u = env.unwrapped
    lo, hi = u._healthy_z_range
    rng = np.random.default_rng(1)
    width = 150                                   # steps shown in the plots
    colors = COLORS[:4] + [(1.0, 1.0, 1.0)]
    fig_r = make_figure("reward terms per step", "step", names=LABELS + ["reward"],
                        colors=colors, xrange=(0, width), yrange=(-2, 2),
                        xformat="%.0f", grid=(3, 5))
    fig_z = make_figure("torso height z [m]", "step",
                        names=["z", "healthy min", "healthy max"],
                        xrange=(0, width), yrange=(0, 1.4), xformat="%.0f", grid=(3, 3))
    mode = {"scale": 1.0}

    def on_reset(ep):
        ep.mode["acc"] = dict.fromkeys(TERMS, 0.0)
        clear_figure(fig_r, xrange=(0, width), yrange=(-2, 2))
        clear_figure(fig_z, xrange=(0, width))

    def on_step(ep):
        for i, k in enumerate(TERMS):
            ep.mode["acc"][k] += ep.info[k]
            add_point(fig_r, i, ep.step, ep.info[k])
        add_point(fig_r, 4, ep.step, ep.reward)
        add_point(fig_z, 0, ep.step, u.data.qpos[2])
        for f in (fig_r, fig_z):
            scroll_x(f, ep.step, width)
        x0, x1 = fig_z.range[0]
        set_hline(fig_z, 1, x0, x1, lo)
        set_hline(fig_z, 2, x0, x1, hi)

    def policy(obs, ep):
        s = mode["scale"]
        return rng.uniform(-s, s, 8)

    def on_key(code, ep):                         # Enter: gentle / full actions
        mode["scale"] = 0.3 if mode["scale"] == 1.0 else 1.0
        return True                               # start a new episode

    def panel(ep):
        acc = ep.mode["acc"]
        z = u.data.qpos[2]
        if ep.terminated:
            why = f"TERMINATED: torso z = {z:.2f} m, outside {lo}-{hi}"
        elif ep.truncated:
            why = "TRUNCATED: time limit of 1000 steps"
        else:
            why = "running"
        labels = [f"random actions |a| <= {mode['scale']}", "term       weight"]
        values = [f"episode {ep.count}, step {ep.step}",
                  "this step     sum over episode"]
        weights = [f"{u._forward_reward_weight} x vx", f"{u._healthy_reward} if healthy",
                   f"-{u._ctrl_cost_weight} x |a|^2", f"-{u._contact_cost_weight} x |F|^2"]
        for k, name, w in zip(TERMS, LABELS, weights):
            labels.append(f"{name:9}  {w}")
            values.append(f"{ep.info.get(k, 0.0):+8.3f}      {acc[k]:+9.2f}")
        labels += ["reward = sum of the 4", "torso z", "episode"]
        values += [f"{ep.reward:+8.3f}      {ep.ret:+9.2f}", f"{z:.3f} m", why]
        return "\n".join(labels), "\n".join(values)

    run_gym_viewer(env, policy, dt=u.dt, seed=0, panel=panel, on_step=on_step,
                   on_reset=on_reset, on_key=on_key, extra_keys=[KEY_ENTER],
                   help_extra=[("Enter", "gentle / full random actions")],
                   figures=[fig_r, fig_z], hold=1.5,
                   camera=dict(distance=4.5, elevation=-20, azimuth=120),
                   track_body="torso", title_text="Ant-v5 reward terms")
    env.close()


def plot_episodes(sums, lengths, reasons, heights, z_range, show):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    n = len(lengths)
    x = np.arange(n)
    pos, neg = np.zeros(n), np.zeros(n)
    for k, name in zip(TERMS, LABELS):          # stack: gains up, costs down
        vals = np.array(sums[k])
        base = np.where(vals >= 0, pos, neg)
        ax1.bar(x, vals, bottom=base, label=name)
        pos += np.maximum(vals, 0)
        neg += np.minimum(vals, 0)
    total = sum(np.array(sums[k]) for k in TERMS)
    ax1.plot(x, total, "k_", ms=18, mew=2, label="return (sum)")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_xticks(x, [f"{i}\n{n_}\n{'term' if r.startswith('term') else 'trunc'}"
                       for i, (n_, r) in enumerate(zip(lengths, reasons))], fontsize=8)
    ax1.set(xlabel="episode / steps / how it ended  (0-4 gentle, 5-9 full random)",
            ylabel="sum over the episode", title="Ant-v5: the four reward terms")
    ax1.legend(fontsize=8)

    for i, h in enumerate(heights):
        ax2.plot(np.arange(1, len(h) + 1), h, lw=1,
                 label="gentle" if i == 0 else "full range" if i == 5 else None,
                 color="tab:blue" if i < 5 else "tab:red", alpha=0.8)
    ax2.axhspan(*z_range, color="tab:green", alpha=0.1, label="healthy window")
    ax2.set_xscale("log")
    ax2.set(xlabel="step (log scale)", ylabel="torso z [m]",
            title="Why episodes end: torso height per episode")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "ant_reward_terms.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
