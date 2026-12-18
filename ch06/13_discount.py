"""Lecture 6, slide 15: how far ahead the policy looks: the discount factor gamma.

Slides 13-14 used gamma = 0.99 without comment. Every return and value is a
discounted sum, so gamma decides how much a reward k steps later counts:

    weight of a reward k steps ahead = gamma^k,   horizon ~ 1 / (1 - gamma) steps

and a step is a policy step, not a second: ReachEnv acts at 50 Hz (20 ms),
so gamma = 0.99 looks about 100 steps = 2 s ahead. Change the control rate and
the same gamma means a different horizon in seconds:

    gamma_new = gamma_old ^ (h_new / h_old)      keeps the horizon in seconds

Here, without training: the weights and horizons for gamma 0.9 ... 0.999, and
the trained 10 M policy of slide 33 (outputs/ppo_reach_fixed_10m.zip) on one
episode: how much of its reward sequence each gamma takes into account.

Printed: the table and the episode's discounted returns. Saved:
outputs/13_discount.png. Then the plot window.

Run:   python 13_discount.py
       python 13_discount.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

H = 0.02                       # ReachEnv policy step: 10 x 2 ms
GAMMAS = [0.9, 0.95, 0.99, 0.999]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("  gamma   horizon 1/(1-gamma)   at 50 Hz   at 500 Hz   weight 1 s ahead   3 s ahead")
    for g in GAMMAS:
        n = 1 / (1 - g)
        print(f"  {g:5.3f}   {n:8.0f} steps        {n * H:6.2f} s   {n * H / 10:6.3f} s   "
              f"   {g ** (1 / H):10.3g}       {g ** (3 / H):9.3g}")
    g500 = 0.99 ** (0.002 / H)
    print(f"\n  same 2 s horizon at 500 Hz: gamma = 0.99^(0.002/0.02) = {g500:.4f}")

    try:
        from reach_env import load_policy, make_reach_env
        policy = load_policy("fixed_10m")
        env = make_reach_env()
        obs, _ = env.reset(seed=50_000)
        rewards = []
        while True:
            obs, r, terminated, truncated, info = env.step(policy(obs))
            rewards.append(r)
            if terminated or truncated:
                break
        rewards = np.array(rewards)
        print(f"\n  trained policy, goal of episode 1: {len(rewards)} steps ({len(rewards) * H:.2f} s),"
              f" reward -distance from {rewards[0]:.3f} to {rewards[-1]:.3f}")
        print("  discounted return from the start (what the critic must predict):")
        for g in GAMMAS:
            ret = np.sum(rewards * g ** np.arange(len(rewards)))
            print(f"    gamma {g:5.3f}: {ret:8.3f}   (undiscounted sum {rewards.sum():.3f})")
        print("  the whole approach fits inside the 2 s horizon of gamma = 0.99; with 0.9 the")
        print("  critic and the advantages only see the next 0.2 s.")
    except Exception as e:                                  # policy not trained yet
        rewards = None
        print(f"\n  (no trained policy: {e}; run 06_train_reach.py --timesteps 10_000_000 --name fixed_10m)")

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    t = np.linspace(0, 6, 601)
    cols = ["#C0392B", "#D98A26", "#2E4E3F", "#5B8BD0"]
    for g, c in zip(GAMMAS, cols):
        ax.plot(t, g ** (t / H), color=c, label=f"gamma {g} (horizon {H / (1 - g):.2f} s)")
    if rewards is not None:
        ax.axvspan(0, len(rewards) * H, color="0.9", zorder=0)
        ax.text(0.03, 0.05, "the trained\nreach", fontsize=8, color="0.35")
    ax.set(xlabel="time ahead [s] (policy at 50 Hz)", ylabel="weight of a reward",
           title="How much a future reward counts")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "13_discount.png", dpi=150)
    print(f"\nSaved {OUT / '13_discount.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
