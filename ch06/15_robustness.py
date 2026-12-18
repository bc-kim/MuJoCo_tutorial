"""Lecture 6, slide 35: robustness curves: sweep one change at a time.

Slide 34 tested the two 10 M policies at one point per change (mass +20 %,
motor -20 %, delay 40 ms). One point says little: does the fixed policy fail
just past 20 ms or only at 40 ms? Does the randomized one keep working beyond
its training range? Here each change is swept over a range, 50 episodes per
point, the same 50 goals as 09_compare_dr.py:

    action delay     0, 20, 40, 60, 80 ms   (training range of the DR policy: 0-40 ms)
    motor strength   x0.5 ... x1.5          (training range: x0.9-1.1)
    link masses      x0.6 ... x1.8          (training range: x0.8-1.2)

Printed: success within 1 cm and median final distance for both policies at
every point. Saved: outputs/15_robustness.json and outputs/15_robustness.png.
Then the plot window.

Run:   python 15_robustness.py                 (about 3 min on a laptop CPU)
       python 15_robustness.py --episodes 20   (quicker, coarser)
       python 15_robustness.py --no-window     (terminal + files only)
       python 15_robustness.py --plot-only     (the plot again, from the saved JSON)
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

import reach_env
from reach_env import load_policy, make_reach_env

reach_env.MAX_DELAY = 4          # a longer delay buffer, to test beyond the training range

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

SWEEPS = {
    "delay": ("action delay [ms]", "delay_steps", [0, 1, 2, 3, 4], 20, (0, 40)),
    "strength": ("motor strength [x nominal]", "strength_scale",
                 [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5], 1, (0.9, 1.1)),
    "mass": ("link masses [x nominal]", "mass_scale",
             [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8], 1, (0.8, 1.2)),
}


def evaluate(policy, env_kwargs, episodes):
    env = make_reach_env(**env_kwargs)
    succ, dist = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=50_000 + k)
        while True:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            if terminated or truncated:
                break
        succ.append(terminated)
        dist.append(info["dist"])
    return float(np.mean(succ)), float(np.median(dist))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", default="fixed_10m")
    parser.add_argument("--dr", default="dr_10m")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--plot-only", action="store_true", help="plot the saved JSON")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.plot_only:
        results = json.loads((OUT / "15_robustness.json").read_text())
        SWEEPS_RUN = {}
    else:
        policies = {"fixed": load_policy(args.fixed), "randomized": load_policy(args.dr)}
        results = {}
        SWEEPS_RUN = SWEEPS
    for key, (label, arg, values, unit, _) in SWEEPS_RUN.items():
        print(f"\n{label}:   success within 1 cm (median final distance), {args.episodes} episodes")
        print(f"  {'value':>6s}   {'fixed':>14s}   {'randomized':>14s}")
        results[key] = {name: [] for name in policies}
        for v in values:
            row = []
            for name, pol in policies.items():
                s, d = evaluate(pol, {arg: v}, args.episodes)
                results[key][name].append((v, s, d))
                row.append(f"{s * 100:3.0f}% ({d * 100:4.1f} cm)")
            print(f"  {v * unit:6g}   {row[0]:>14s}   {row[1]:>14s}")
    if not args.plot_only:
        (OUT / "15_robustness.json").write_text(json.dumps(results, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    for a, (key, (label, _, values, unit, rng)) in zip(ax, SWEEPS.items()):
        a.axvspan(rng[0], rng[1], color="#F2C14E", alpha=0.25, label="DR training range")
        for name, col in (("fixed", "#5B8BD0"), ("randomized", "#D98A26")):
            r = np.array(results[key][name])
            a.plot(r[:, 0] * unit, r[:, 1] * 100, "o-", color=col, label=name)
        a.set(xlabel=label, ylim=(-3, 103))
        a.grid(alpha=0.3)
    ax[0].set_ylabel("success within 1 cm [%]")
    ax[0].legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "15_robustness.png", dpi=150)
    print(f"\nSaved {OUT / '15_robustness.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
