"""Lecture 6, slide 36: how many test episodes? A success rate is an estimate.

Slide 34 reads "92 %" and "86 %" from 50 episodes each. Is the heavier arm
really worse, or is that chance? A success rate p measured on n episodes has
a 95 % confidence interval; the Wilson interval works also near 0 % and 100 %:

    center = (p + z^2/2n) / (1 + z^2/n)
    half   = z / (1 + z^2/n) * sqrt( p(1-p)/n + z^2/4n^2 ),   z = 1.96

Here the fixed 10 M policy is tested on 500 goals (the first 50 are those of
slide 34), on the nominal arm and with masses +20 %:
  * the interval for 50 and for 500 episodes,
  * the 10 separate batches of 50: how much "the same test" varies,
  * the same goals in both conditions (paired): how many outcomes change, and
    a sign test on those changes (if both arms were equally good, each change
    would go either way with probability 1/2),
  * which failures are goals the arm cannot reach at all (closest_reach in
    reach_env.py): no policy can succeed there.

Printed: all of the above. Saved: outputs/16_test_episodes.png. Then the plot window.

Run:   python 16_test_episodes.py               (about 1 min)
       python 16_test_episodes.py --no-window   (terminal + PNG only)
"""

import argparse
from math import comb
from pathlib import Path

import matplotlib
import numpy as np

from reach_env import closest_reach, load_policy, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
Z = 1.96


def wilson(k, n):
    p = k / n
    center = (p + Z ** 2 / (2 * n)) / (1 + Z ** 2 / n)
    half = Z / (1 + Z ** 2 / n) * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2))
    return center - half, center + half


def run(policy, episodes, **env_kwargs):
    env = make_reach_env(**env_kwargs)
    succ, goals = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=50_000 + k)
        goals.append(env.unwrapped.goal.copy())
        while True:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            if terminated or truncated:
                break
        succ.append(terminated)
    return np.array(succ), np.array(goals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="fixed_10m")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policy = load_policy(args.policy)
    nominal, goals = run(policy, args.episodes)
    heavy, _ = run(policy, args.episodes, mass_scale=1.2)
    reach = np.array([closest_reach(g) for g in goals])
    reachable = reach < 0.005

    print(f"Fixed policy ({args.policy}), success within 1 cm, 95 % Wilson interval")
    print(f"  {'':16s} {'first 50 goals':>24s} {'all ' + str(args.episodes) + ' goals':>26s}")
    for name, s in (("nominal arm", nominal), ("masses +20 %", heavy)):
        lo50, hi50 = wilson(s[:50].sum(), 50)
        lo, hi = wilson(s.sum(), len(s))
        print(f"  {name:16s} {s[:50].mean() * 100:5.0f} %  [{lo50 * 100:4.0f}, {hi50 * 100:4.0f}] %"
              f"     {s.mean() * 100:5.1f} %  [{lo * 100:4.1f}, {hi * 100:4.1f}] %")

    batches = {name: s[: len(s) // 50 * 50].reshape(-1, 50).mean(axis=1)
               for name, s in (("nominal", nominal), ("heavy", heavy))}
    for name, b in batches.items():
        print(f"  {name:8s} batches of 50: " + " ".join(f"{x * 100:.0f}" for x in b)
              + f"   (range {b.min() * 100:.0f}-{b.max() * 100:.0f} %)")

    only_nom = int(np.sum(nominal & ~heavy))
    only_heavy = int(np.sum(~nominal & heavy))
    n_ch = only_nom + only_heavy
    k = max(only_nom, only_heavy)
    p_sign = min(1.0, 2 * sum(comb(n_ch, i) for i in range(k, n_ch + 1)) / 2 ** n_ch)
    print(f"  same goals: {only_nom} succeed only on the nominal arm, {only_heavy} only on the"
          f" heavy arm, {len(nominal) - n_ch} the same in both")
    print(f"  sign test on the {n_ch} changes: p = {p_sign:.4f}"
          f" ({'a real difference' if p_sign < 0.05 else 'could be chance'} at the 5 % level)")

    print(f"\n  goals the arm can reach at all (inverse kinematics within 5 mm):"
          f" {reachable.sum()} of {len(reach)} ({reachable.mean() * 100:.1f} %)")
    fail = ~nominal
    print(f"  nominal failures: {fail.sum()}, of which unreachable: {np.sum(fail & ~reachable)}")
    print(f"  success on reachable goals only: nominal {nominal[reachable].mean() * 100:.1f} %,"
          f" heavy {heavy[reachable].mean() * 100:.1f} %")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.1]})
    rng = np.random.default_rng(0)
    for x, (name, s) in enumerate((("nominal arm", nominal), ("masses +20 %", heavy))):
        b = batches["nominal" if x == 0 else "heavy"] * 100
        ax[0].scatter(x - 0.18 + rng.uniform(-0.05, 0.05, len(b)), b, s=14, color="0.55",
                      label="10 batches of 50" if x == 0 else None, zorder=3)
        for dx, (k_, n_), col, lab in ((0.05, (s[:50].sum(), 50), "#D98A26", "first 50 goals (slide 34)"),
                                       (0.22, (s.sum(), len(s)), "#2E4E3F", f"all {len(s)} goals")):
            lo, hi = wilson(k_, n_)
            ax[0].errorbar(x + dx, k_ / n_ * 100, yerr=[[(k_ / n_ - lo) * 100], [(hi - k_ / n_) * 100]],
                           fmt="o", color=col, capsize=4, lw=2, label=lab if x == 0 else None)
    ax[0].set(xticks=[0, 1], xticklabels=["nominal arm", "masses +20 %"], xlim=(-0.5, 1.5),
              ylabel="within 1 cm [%]", title="95 % intervals, fixed policy")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ns = np.array([10, 20, 50, 100, 200, 500, 1000, 2000])
    p = nominal.mean()
    for p_, col, lab in ((p, "#2E4E3F", f"p = {p * 100:.0f} %"),
                         (0.5, "#9A9A9A", "p = 50 %")):
        lo, hi = np.array([wilson(p_ * n, n) for n in ns]).T
        ax[1].fill_between(ns, (lo - p_) * 100, (hi - p_) * 100, color=col, alpha=0.25, label=lab)
    for x, name in ((50, "slide 34"), (500, "here")):
        ax[1].axvline(x, color="#C0392B", lw=1, ls="--")
        ax[1].text(x * 1.05, 17, name, color="#C0392B", fontsize=8)
    ax[1].set(xscale="log", xlabel="test episodes n", ylabel="95 % interval [points]",
              title="Width of the interval", ylim=(-25, 25))
    ax[1].legend(fontsize=8, loc="lower right")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "16_test_episodes.png", dpi=150)
    print(f"\nSaved {OUT / '16_test_episodes.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
