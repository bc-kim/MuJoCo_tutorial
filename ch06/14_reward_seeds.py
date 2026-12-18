"""Lecture 6, slide 25: reward design, measured: dense against sparse, three seeds each.

Slides 22 and 24 chose a dense reward for ReachEnv, -distance at every step
("warmer, colder"), because a random policy never comes within 1 cm of the
goal (03_reach_env_check.py). The obvious alternative is sparse: 1 when the
hand reaches the goal (within 1 cm), 0 otherwise. Here both are trained with
the same PPO settings as 06_train_reach.py (16 environments, VecNormalize,
n_steps 1024, batch 256), for 1 M steps, three seeds each, and every 250 k
steps the deterministic policy is tested on the same 50 new goals.

Two lessons in one run:
  * the sparse reward gives PPO nothing to follow: all three runs stay at 0 %;
  * the same settings with another seed give a different result: one run is
    not a result.

Printed: success and median distance per seed and checkpoint. Saved:
outputs/14_reward_seeds_dense.json and _sparse.json (all numbers) and
outputs/14_reward_seeds.png.
Then the plot window.

The full run trains 6 policies of 1 M steps: about 20 minutes on a 2-core
machine, a few minutes on a desktop. Two terminals can share the work:
       python 14_reward_seeds.py --reward dense
       python 14_reward_seeds.py --reward sparse
       python 14_reward_seeds.py --plot-only     (table and plot from the JSON)

Run:   python 14_reward_seeds.py
       python 14_reward_seeds.py --timesteps 300_000   (quicker, weaker policies)
       python 14_reward_seeds.py --no-window           (terminal + files only)
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

from reach_env import make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
def results_file(reward):
    return OUT / f"14_reward_seeds_{reward}.json"
SEEDS = [0, 1, 2]


class SparseReward(gym.Wrapper):
    """1 when the goal is reached (the episode terminates), else 0."""

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        return obs, float(terminated), terminated, truncated, info


def make_env(reward):
    def f():
        env = make_reach_env()
        return SparseReward(env) if reward == "sparse" else env
    return f


def evaluate(model, vecnorm, episodes=50):
    env = make_reach_env()
    succ, dist = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=50_000 + k)            # the goals of 08/09
        while True:
            a, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        succ.append(terminated)
        dist.append(info["dist"])
    return float(np.mean(succ)), float(np.median(dist))


def train(reward, seed, timesteps, every):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = make_vec_env(make_env(reward), n_envs=16, seed=seed, vec_env_cls=DummyVecEnv)
    env = VecNormalize(env, norm_obs=True, norm_reward=False)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, seed=seed,
                verbose=0, device="cpu")
    curve = []

    class Checkpoint(BaseCallback):
        def _on_step(self):
            # every `every` steps, but not just before the final evaluation
            if (self.num_timesteps % every < env.num_envs
                    and self.num_timesteps <= timesteps - every // 2):
                env.training = False
                curve.append((self.num_timesteps, *evaluate(model, env)))
                env.training = True
            return True

    start = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=Checkpoint())
    env.training = False
    if not curve or curve[-1][0] < model.num_timesteps:
        curve.append((model.num_timesteps, *evaluate(model, env)))
    return curve, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--every", type=int, default=250_000)
    parser.add_argument("--reward", choices=["dense", "sparse", "both"], default="both")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not args.plot_only:
        rewards = ["dense", "sparse"] if args.reward == "both" else [args.reward]
        for reward in rewards:
            for seed in SEEDS:
                curve, secs = train(reward, seed, args.timesteps, args.every)
                f = results_file(reward)
                data = json.loads(f.read_text()) if f.exists() else {}
                data.setdefault(reward, {})[str(seed)] = {"curve": curve, "seconds": secs}
                f.write_text(json.dumps(data, indent=1))
                last = curve[-1]
                print(f"  {reward:6s} seed {seed}: {last[0]:,} steps in {secs / 60:.1f} min ->"
                      f" success {last[1] * 100:3.0f} %, median distance {last[2] * 100:5.1f} cm")

    data = {}
    for reward in ("dense", "sparse"):
        if results_file(reward).exists():
            data.update(json.loads(results_file(reward).read_text()))
    for reward in ("dense", "sparse"):              # drop a checkpoint just before the end
        for run in data.get(reward, {}).values():
            c = run["curve"]
            run["curve"] = [p for p in c[:-1] if c[-1][0] - p[0] > 0.05 * c[-1][0]] + c[-1:]
    print("\n  reward   seed   " + "   ".join(f"{c[0] // 1000:>5d} k" for c in
                                            next(iter(data["dense"].values()))["curve"]))
    for reward in ("dense", "sparse"):
        for seed, run in sorted(data.get(reward, {}).items()):
            print(f"  {reward:6s}   {seed}    " + "   ".join(
                f"{c[1] * 100:3.0f}%/{c[2] * 100:4.1f}" for c in run["curve"]))
    print("  (success within 1 cm / median final distance in cm, 50 new goals)")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for reward, col in (("dense", "#2E4E3F"), ("sparse", "#C0392B")):
        for k, (seed, run) in enumerate(sorted(data.get(reward, {}).items())):
            c = np.array(run["curve"])
            lab = f"{reward}, 3 seeds" if k == 0 else None
            ax[0].plot(c[:, 0] / 1e6, c[:, 1] * 100, "o-", color=col, alpha=0.8, label=lab)
            ax[1].plot(c[:, 0] / 1e6, c[:, 2] * 100, "o-", color=col, alpha=0.8, label=lab)
    ax[0].set(xlabel="training steps [million]", ylabel="within 1 cm [%]",
              title="Success, 50 new goals")
    ax[1].set(xlabel="training steps [million]", ylabel="distance [cm]",
              title="Median final distance", yscale="log")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "14_reward_seeds.png", dpi=150)
    print(f"\nSaved {OUT / '14_reward_seeds.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
