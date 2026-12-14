"""Lecture 6, slides 19-20: load a saved policy, measure it, and watch it.

Slide 20: "numbers are not enough ... render a short video of the policy and
look at it." This script loads a model saved by 06_train_reach.py, runs it
with deterministic=True (the action you would deploy, slide 19), prints the
success rate and final distance, and writes an MP4 of a few episodes.

Run:   python 08_evaluate.py                          (outputs/ppo_reach_fixed.zip)
       python 08_evaluate.py --model dr               (outputs/ppo_reach_dr.zip)
       python 08_evaluate.py --episodes 100 --video-episodes 0
       python 08_evaluate.py --viewer                 (watch live in the MuJoCo viewer)
Linux server without a display:  MUJOCO_GL=egl python 08_evaluate.py
"""

import argparse
import shutil
import time
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np

from reach_env import load_policy, make_reach_env

# mediapy writes videos with ffmpeg. If ffmpeg is not on PATH (common on
# Windows), use the copy bundled with the imageio-ffmpeg package.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"


def run_episode(policy, env, seed, frames=None, viewer=None, deterministic=True):
    """One episode with the policy. Returns (success, final distance)."""
    obs, _ = env.reset(seed=seed)
    while True:
        action = policy(obs, deterministic)   # see load_policy in reach_env.py
        obs, reward, terminated, truncated, info = env.step(action)
        if frames is not None:
            frames.append(env.render())       # one frame per 20 ms policy step = 50 fps
        if viewer is not None:
            viewer.sync()
            time.sleep(0.02)                  # play in real time
        if terminated or truncated:
            if frames is not None:            # hold the last frame for 0.5 s
                frames.extend([frames[-1]] * 25)
            return terminated, info["dist"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="fixed",
                        help="run name (outputs/ppo_reach_<name>.zip) or a path to a .zip")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--video-episodes", type=int, default=5)
    parser.add_argument("--viewer", action="store_true",
                        help="also play episodes in the interactive viewer")
    parser.add_argument("--headless", action="store_true",
                        help="never open a window (overrides --viewer)")
    args = parser.parse_args()

    path = Path(args.model)
    if not path.suffix:
        path = OUT / f"ppo_reach_{args.model}.zip"
    policy = load_policy(path)                # PPO.load + observation normalizer
    print(f"Loaded {path}")

    # ----------------------------------------------------------------------
    # 1. Numbers: success rate and final distance on the nominal model
    # ----------------------------------------------------------------------
    env = make_reach_env()
    results = [run_episode(policy, env, seed=10_000 + k) for k in range(args.episodes)]
    succ = np.array([r[0] for r in results])
    dist = np.array([r[1] for r in results])
    print(f"{args.episodes} test episodes (new goals, deterministic policy):")
    print(f"  success (within 1 cm) : {succ.mean() * 100:.0f}%")
    print(f"  final distance        : median {np.median(dist) * 100:.1f} cm, "
          f"90th percentile {np.percentile(dist, 90) * 100:.1f} cm")

    # The training curve's success rate comes from the SAMPLED actions. Compare:
    stoch = [run_episode(policy, env, seed=10_000 + k, deterministic=False)[0]
             for k in range(args.episodes)]
    print(f"  same goals, sampled actions (deterministic=False): "
          f"{np.mean(stoch) * 100:.0f}% success")
    print("  The 1 cm success test ends the episode the first time the hand passes")
    print("  inside 1 cm. Exploration noise jiggles the hand through that sphere;")
    print("  the deterministic policy may settle a few mm outside it and never touch.")

    # ----------------------------------------------------------------------
    # 2. A video: look at the behaviour, not just the numbers
    # ----------------------------------------------------------------------
    if args.video_episodes > 0:
        env = make_reach_env(render_mode="rgb_array")
        frames = []
        for k in range(args.video_episodes):
            ok, d = run_episode(policy, env, seed=20_000 + k, frames=frames)
            print(f"  video episode {k}: {'reached' if ok else 'missed'}, "
                  f"final distance {d * 100:.1f} cm")
        env.close()
        video = OUT / f"eval_{path.stem}.mp4"
        media.write_video(str(video), frames, fps=50)
        print(f"Saved {video} ({len(frames)} frames)")

    # ----------------------------------------------------------------------
    # 3. Optional: the interactive viewer
    # ----------------------------------------------------------------------
    if args.viewer and not args.headless:
        import mujoco.viewer

        env = make_reach_env()
        env.reset(seed=0)
        with mujoco.viewer.launch_passive(env.unwrapped.m, env.unwrapped.d) as viewer:
            k = 0
            while viewer.is_running():
                run_episode(policy, env, seed=30_000 + k, viewer=viewer)
                k += 1


if __name__ == "__main__":
    main()
