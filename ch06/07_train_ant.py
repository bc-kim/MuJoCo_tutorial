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

Outputs: outputs/ppo_ant.zip, outputs/runs/ant_*/ (TensorBoard),
         outputs/log_ant/progress.csv, outputs/curves_ant.png,
         outputs/ant.mp4 (a video of the trained policy)

Run:   python 07_train_ant.py
       python 07_train_ant.py --timesteps 2_000_000      (the slide's run)
       tensorboard --logdir outputs/runs                  (curves, live)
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
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    timesteps = int(args.timesteps)

    # ---- slide 19 -----------------------------------------------------------
    env = make_vec_env("Ant-v5", n_envs=args.n_envs, seed=0,
                       vec_env_cls=SubprocVecEnv)     # 8 copies in parallel
    model = PPO("MlpPolicy", env, verbose=1, device=args.device,
                tensorboard_log=str(OUT / "runs"))
    model.set_logger(configure(str(OUT / "log_ant"), ["stdout", "csv", "tensorboard"]))
    start = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    minutes = (time.perf_counter() - start) / 60
    model.save(OUT / "ppo_ant")
    env.close()

    model = PPO.load(OUT / "ppo_ant", device=args.device)
    # -------------------------------------------------------------------------

    df = train_reach.read_progress(OUT / "log_ant" / "progress.csv")
    rew = df["rollout/ep_rew_mean"][~np.isnan(df["rollout/ep_rew_mean"])]
    ln = df["rollout/ep_len_mean"][~np.isnan(df["rollout/ep_len_mean"])]
    print(f"\nTrained {timesteps:,} steps in {minutes:.1f} min "
          f"({timesteps / minutes / 60:,.0f} steps/s)")
    print(f"mean episode reward: {rew[0]:.0f} -> {rew[-1]:.0f}, "
          f"mean episode length: {ln[0]:.0f} -> {ln[-1]:.0f} steps")
    train_reach.plot_curves(OUT / "log_ant" / "progress.csv", OUT / "curves_ant.png",
                            f"PPO on Ant-v5, {timesteps:,} steps, {minutes:.1f} min",
                            args.show,
                            length_note="Longer = the ant stays healthy longer")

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
    media.write_video(str(OUT / "ant.mp4"), frames, fps=fps)
    print(f"Saved {OUT / 'ant.mp4'}")


if __name__ == "__main__":
    main()
