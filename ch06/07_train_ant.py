"""Lecture 6, slide 19: the slide's PPO code on Gymnasium's Ant-v5.

The slide trains for 2,000,000 steps, which takes tens of minutes. The default
here is a shorter run (about 10 minutes on a 24-thread desktop CPU) that
already shows the reward curve rising; pass --timesteps 2_000_000 for the
full slide run. Everything else is the slide code with PPO's defaults, plus:

  - vec_env_cls=SubprocVecEnv, so the 8 copies really run in parallel
    processes (make_vec_env alone steps them one after the other);
  - device="cpu", which is faster than the GPU for these small networks
    (10_throughput.py measures it);
  - a CSV log and a plot of the curves, like 06_train_reach.py.

Outputs: outputs/ppo_ant.zip, outputs/log_ant/ (TensorBoard events and
         progress.csv), outputs/curves_ant.png,
         outputs/ant.mp4 (a video of the trained policy)

Training runs without any window. When it is done, two windows open:
  1. Matplotlib: the learning curves (reward, episode length, spread, value loss).
  2. MuJoCo viewer: the trained Ant (deterministic actions), episode after
     episode. The panel shows the return, the distance walked and why the
     episode ended; plots show the reward per step and the x position.
     Space pauses, Right arrow does one env.step while paused, Backspace resets.

Run:   python 07_train_ant.py
       python 07_train_ant.py --timesteps 2_000_000      (the slide's run)
       python 07_train_ant.py --no-window                (no windows at the end)
       python 07_train_ant.py --watch                    (no training: open the
                                                          windows for outputs/ppo_ant.zip)
       tensorboard --logdir outputs                       (curves, live)
"""

import argparse
import importlib
import shutil
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
import mediapy as media
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# Reuse the CSV reader and the 4-panel plot of 06_train_reach.py
# (a module name cannot start with a digit, so import it by string).
train_reach = importlib.import_module("06_train_reach")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=float, default=1_500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="ant",
                        help="run name: outputs/ppo_<name>.zip, log_<name>/, curves_<name>.png")
    parser.add_argument("--no-window", action="store_true",
                        help="no windows at the end (curves and video are still saved)")
    parser.add_argument("--watch", action="store_true",
                        help="skip training: show the curves and the saved policy")
    parser.add_argument("--show", action="store_true",
                        help="(old flag, ignored: windows open unless --no-window)")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    timesteps = int(args.timesteps)
    show = not args.no_window
    log_dir = OUT / f"log_{args.name}"
    if args.watch:
        if (log_dir / "progress.csv").exists():
            train_reach.plot_curves(log_dir / "progress.csv", None,
                                    f"PPO on Ant-v5 ({args.name})", show,
                                    length_note="Longer = the ant stays healthy longer")
        if show:
            play_ant(PPO.load(OUT / f"ppo_{args.name}", device="cpu"))
        return

    # ---- slide 19 -----------------------------------------------------------
    env = make_vec_env("Ant-v5", n_envs=args.n_envs, seed=0,
                       vec_env_cls=SubprocVecEnv)     # 8 copies in parallel
    model = PPO("MlpPolicy", env, verbose=1, device=args.device)
    model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))
    start = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    minutes = (time.perf_counter() - start) / 60
    model.save(OUT / f"ppo_{args.name}")
    env.close()

    model = PPO.load(OUT / f"ppo_{args.name}", device=args.device)
    # -------------------------------------------------------------------------

    df = train_reach.read_progress(log_dir / "progress.csv")
    rew = df["rollout/ep_rew_mean"][~np.isnan(df["rollout/ep_rew_mean"])]
    ln = df["rollout/ep_len_mean"][~np.isnan(df["rollout/ep_len_mean"])]
    print(f"\nTrained {timesteps:,} steps in {minutes:.1f} min "
          f"({timesteps / minutes / 60:,.0f} steps/s)")
    print(f"mean episode reward: {rew[0]:.0f} -> {rew[-1]:.0f}, "
          f"mean episode length: {ln[0]:.0f} -> {ln[-1]:.0f} steps")
    train_reach.plot_curves(log_dir / "progress.csv", OUT / f"curves_{args.name}.png",
                            f"PPO on Ant-v5, {timesteps:,} steps, {minutes:.1f} min",
                            False, length_note="Longer = the ant stays healthy longer")

    # Watch it (slide 20): one deterministic episode, rendered off-screen.
    env = gym.make("Ant-v5", render_mode="rgb_array", width=640, height=480)
    obs, _ = env.reset(seed=1)
    frames, ret, x0 = [], 0.0, env.unwrapped.data.qpos[0]
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
        frames.append(env.render())
        if terminated or truncated:
            break
    dx = env.unwrapped.data.qpos[0] - x0
    env.close()
    print(f"test episode: return {ret:.0f}, {len(frames)} steps, walked {dx:.2f} m in x")
    fps = env.metadata["render_fps"]                  # 20 Hz control for Ant
    video = OUT / f"{args.name}.mp4"
    media.write_video(str(video), frames, fps=fps)
    print(f"Saved {video}")

    if show:                                          # windows only after training
        import matplotlib.pyplot as plt

        print("Close the plot to watch the trained Ant in the viewer.")
        plt.show()                                    # the curves of plot_curves
        play_ant(model)


def play_ant(model):
    """The trained Ant in the viewer, deterministic actions, live panels."""
    from viz import add_point, clear_figure, make_figure, run_gym_viewer, scroll_x

    env = gym.make("Ant-v5")
    u = env.unwrapped
    width = 300
    fig_r = make_figure("reward per step", "step", names=["reward"],
                        xrange=(0, width), yrange=(-1, 3), xformat="%.0f", grid=(4, 5))
    fig_x = make_figure("distance walked in x [m]", "step", names=["x"],
                        xrange=(0, width), yrange=(-0.5, 2), xformat="%.0f", grid=(4, 6))

    def on_reset(ep):
        ep.mode["x0"] = u.data.qpos[0]
        clear_figure(fig_r, xrange=(0, width), yrange=(-1, 3))
        clear_figure(fig_x, xrange=(0, width), yrange=(-0.5, 2))

    def on_step(ep):
        add_point(fig_r, 0, ep.step, ep.reward)
        add_point(fig_x, 0, ep.step, u.data.qpos[0] - ep.mode["x0"])
        for f in (fig_r, fig_x):
            scroll_x(f, ep.step, width)

    def policy(obs, ep):
        action, _ = model.predict(obs, deterministic=True)
        return action

    def panel(ep):
        z = u.data.qpos[2]
        end = ("TERMINATED: torso z out of 0.2-1.0" if ep.terminated else
               "TRUNCATED: 1000-step time limit" if ep.truncated else "running")
        labels = ["trained PPO policy (deterministic)", "return so far",
                  "walked in x", "x velocity", "torso z", "episode"]
        values = [f"episode {ep.count}, step {ep.step}", f"{ep.ret:+.1f}",
                  f"{u.data.qpos[0] - ep.mode['x0']:+.2f} m",
                  f"{ep.info.get('x_velocity', 0.0):+.2f} m/s", f"{z:.2f} m", end]
        returns = [r for _, r in ep.ended]
        if returns:
            labels.append("finished episodes")
            values.append(f"{len(returns)}, mean return {np.mean(returns):.0f}")
        return "\n".join(labels), "\n".join(values)

    print("Opening the viewer: the trained Ant (close it to end).")
    run_gym_viewer(env, policy, dt=u.dt, seed=1, panel=panel, on_step=on_step,
                   on_reset=on_reset, figures=[fig_r, fig_x], hold=1.5,
                   camera=dict(distance=5.0, elevation=-20, azimuth=120),
                   track_body="torso")
    env.close()


if __name__ == "__main__":
    main()
