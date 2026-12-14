"""Lecture 6, slides 19-21: train PPO (Stable-Baselines3) on the custom ReachEnv.

Slide 19 says "the same lines train the custom ReachEnv: pass the class
instead of the name". This script does that, with two additions that the
slide 11/14 advice calls for and that made the difference between a slow and
a fast run in our tests (1 M steps: 3% -> 67% success):
  - actions scaled to [-1, 1] (make_reach_env, see reach_env.py);
  - observations normalized by VecNormalize (slide 11: "normalize to roughly
    unit size"; slide 14: "normalize").
It saves:

  outputs/ppo_reach_<name>.zip          the trained policy (load with PPO.load)
  outputs/vecnormalize_<name>.pkl       the observation normalizer it needs
  outputs/runs/<name>_1/                TensorBoard logs (tensorboard --logdir outputs/runs)
  outputs/log_<name>/progress.csv       the same curves as a CSV file
  outputs/curves_<name>.png             the four curves of slide 20

Two policies are needed for the slide 21 demo:
  --name fixed       a fixed simulator (default)
  --name dr --randomize   domain randomization (masses, motor strength,
                          delay, noise, pushes; see reach_env.py)

The default 3 M steps took about 7 minutes on a 24-thread desktop CPU.

Run:   python 06_train_reach.py                          (fixed simulator)
       python 06_train_reach.py --randomize --name dr    (domain randomization)
       python 06_train_reach.py --timesteps 10_000_000   (longer, better policy)
       python 06_train_reach.py --show                   (open the plot at the end)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from reach_env import load_policy, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def read_progress(csv_path: Path) -> dict:
    """Read SB3's progress.csv into {column: float array} (NaN where empty)."""
    import csv

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r.get(k) else np.nan for r in rows])
            for k in rows[0]}


def plot_curves(csv_path: Path, png_path: Path, title: str, show: bool,
                length_note="Shorter = goal reached sooner (episode ends at 1 cm)"):
    """Slide 20: reward, episode length, action spread (entropy), value loss."""
    import matplotlib.pyplot as plt

    df = read_progress(csv_path)
    x = df["time/total_timesteps"] / 1e6
    panels = [
        ("rollout/ep_rew_mean", "mean episode reward", "Is the policy improving?"),
        ("rollout/ep_len_mean", "mean episode length [steps]", length_note),
        ("train/std", "action spread (policy std, actions in [-1, 1])",
         "Falls as the policy grows confident"),
        ("train/value_loss", "value loss", "How well the critic predicts"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (key, ylabel, note) in zip(axes.flat, panels):
        if key in df:
            ok = ~np.isnan(df[key])
            ax.plot(x[ok], df[key][ok])
        ax.set(xlabel="environment steps [millions]", ylabel=ylabel, title=note)
        ax.grid(alpha=0.3)
    if "train/value_loss" in df:
        axes[1, 1].set_yscale("log")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    print(f"Saved {png_path}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=float, default=3_000_000)
    parser.add_argument("--randomize", action="store_true",
                        help="domain randomization (slides 15-18)")
    parser.add_argument("--name", default=None,
                        help="run name (default: 'dr' with --randomize, else 'fixed')")
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu",
                        help="cpu is faster than cuda for these small MLPs (see 10_throughput.py)")
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    name = args.name or ("dr" if args.randomize else "fixed")
    timesteps = int(args.timesteps)

    # ----------------------------------------------------------------------
    # Slide 19: make_vec_env + PPO("MlpPolicy", ...) + learn + save
    # ----------------------------------------------------------------------
    # make_vec_env alone gives a DummyVecEnv, which steps the copies one
    # after the other in this process. SubprocVecEnv runs each copy in its own
    # process, which is what "in parallel" on slides 19 and 22 means.
    env = make_vec_env(make_reach_env, n_envs=args.n_envs, seed=args.seed,
                       env_kwargs={"randomize": args.randomize},
                       vec_env_cls=SubprocVecEnv)
    # Running mean/std of each observation number -> roughly unit size.
    # Only observations: the reward stays in metres so the curve is readable.
    env = VecNormalize(env, norm_obs=True, norm_reward=False)

    model = PPO(
        "MlpPolicy", env, verbose=1, seed=args.seed, device=args.device,
        tensorboard_log=str(OUT / "runs"),
        # Defaults, except two settings that make each update cheaper:
        n_steps=1024,     # 1024 steps x 16 envs = 16384 samples per update
        batch_size=256,   # default 64 -> 4x fewer gradient steps per update
    )
    # Log to the screen, to TensorBoard and to a CSV file we can plot.
    log_dir = OUT / f"log_{name}"
    model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))

    print(f"Training '{name}' (randomize={args.randomize}) for {timesteps:,} steps "
          f"with {args.n_envs} environments on {args.device}")
    start = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    minutes = (time.perf_counter() - start) / 60
    path = OUT / f"ppo_reach_{name}"
    model.save(path)
    env.save(str(OUT / f"vecnormalize_{name}.pkl"))   # the policy needs these stats
    env.close()

    df = read_progress(log_dir / "progress.csv")
    rew = df["rollout/ep_rew_mean"][~np.isnan(df["rollout/ep_rew_mean"])]
    succ = df["rollout/success_rate"][~np.isnan(df["rollout/success_rate"])]
    print(f"\nTrained in {minutes:.1f} min ({timesteps / minutes / 60:,.0f} steps/s)")
    print(f"mean episode reward: first update {rew[0]:.1f} -> last update {rew[-1]:.1f}")
    print(f"success rate (reached 1 cm): first {succ[0]:.2f} -> last {succ[-1]:.2f}")
    print(f"Saved {path}.zip")

    plot_curves(log_dir / "progress.csv", OUT / f"curves_{name}.png",
                f"PPO on ReachEnv ({name}), {timesteps:,} steps, {minutes:.1f} min",
                args.show)

    # Slide 19: load the saved policy and query it. load_policy (reach_env.py)
    # is PPO.load plus the saved observation normalizer.
    policy = load_policy(path.with_suffix(".zip"))
    obs, _ = make_reach_env().reset(seed=123)
    print(f"PPO.load + predict(deterministic=True): action = {np.round(policy(obs), 2)}")


if __name__ == "__main__":
    main()
