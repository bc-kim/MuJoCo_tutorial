"""Lecture 6, slide 37: goals outside the training range.

ReachEnv draws every training goal from a 0.6 m cube in front of the robot
(slide 20). The policy has only ever seen goals in that cube. What happens
with a goal 10 cm outside it, which the arm can still reach?

Goals are drawn in shells around the training cube (distance outside the cube
along the worst axis), and only goals the arm can reach at all are kept
(closest_reach in reach_env.py, inverse kinematics within 5 mm) and above
the floor (z > 2 cm):

    inside the cube      the training range
    0-10 cm outside
    10-20 cm outside
    20-30 cm outside

The fixed 10 M policy is tested on 100 reachable goals per shell.

Printed: success within 1 cm and median final distance per shell. Saved:
outputs/17_goal_range.json and outputs/17_goal_range.png (success per shell,
and a side view of the goals; a goal outside the cube only sideways, in y,
appears inside the square there). Then the plot window.

Run:   python 17_goal_range.py               (about 2 min)
       python 17_goal_range.py --goals 40    (quicker)
       python 17_goal_range.py --no-window   (terminal + files only)
       python 17_goal_range.py --plot-only   (table and plot again, from the saved JSON)
"""

import argparse
import json
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from reach_env import closest_reach, load_policy, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

CENTER = np.array([0.5, 0.0, 0.3])
HALF = 0.3                                   # training cube: CENTER +- 0.3 m
SHELLS = [(0.0, 0.0, "inside"), (0.0, 0.1, "0-10 cm"),
          (0.1, 0.2, "10-20 cm"), (0.2, 0.3, "20-30 cm")]


def sample_goals(rng, inner, outer, count):
    """Reachable goals whose distance outside the cube (worst axis) is in [inner, outer)."""
    goals = []
    while len(goals) < count:
        if outer == 0:
            g = CENTER + rng.uniform(-HALF, HALF, 3)
        else:
            g = CENTER + rng.uniform(-HALF - outer, HALF + outer, 3)
            out = np.max(np.abs(g - CENTER)) - HALF
            if not inner <= out < outer:
                continue
        if g[2] < 0.02 or closest_reach(g) > 0.005:
            continue
        goals.append(g)
    return np.array(goals)


def run(policy, env, goal, seed):
    env.reset(seed=seed)
    u = env.unwrapped
    u.goal = goal.copy()                     # replace the drawn goal
    u.d.mocap_pos[0] = goal
    mujoco.mj_forward(u.m, u.d)
    obs = u._obs()
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        if terminated or truncated:
            return terminated, info["dist"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="fixed_10m")
    parser.add_argument("--goals", type=int, default=100)
    parser.add_argument("--plot-only", action="store_true", help="plot the saved JSON")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.plot_only:
        results = json.loads((OUT / "17_goal_range.json").read_text())
    else:
        policy = load_policy(args.policy)
        env = make_reach_env()
        rng = np.random.default_rng(7)
        results = []
        for k, (inner, outer, name) in enumerate(SHELLS):
            goals = sample_goals(rng, inner, outer, args.goals)
            out = [run(policy, env, g, 60_000 + 1000 * k + i) for i, g in enumerate(goals)]
            results.append({"shell": name, "goals": goals.tolist(),
                            "success": [bool(o[0]) for o in out], "dist": [o[1] for o in out]})
        (OUT / "17_goal_range.json").write_text(json.dumps(results))
    print(f"Fixed policy ({args.policy}), {len(results[0]['goals'])} reachable goals per shell")
    print("  goals                success within 1 cm   median final distance")
    for r, (inner, outer, name) in zip(results, SHELLS):
        label = "inside the cube" if outer == 0 else f"{name} outside"
        print(f"  {label:20s} {np.mean(r['success']) * 100:8.0f} %"
              f"           {np.median(r['dist']) * 100:8.1f} cm")

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1, 1.15]})
    names = ["inside"] + [r["shell"].replace(" cm", "") for r in results[1:]]
    rates = [np.mean(r["success"]) * 100 for r in results]
    ax[0].bar(names, rates, color=["#2E4E3F", "#D98A26", "#D98A26", "#D98A26"])
    for x, v in enumerate(rates):
        ax[0].text(x, v + 2, f"{v:.0f} %", ha="center", fontsize=9)
    ax[0].set(ylabel="within 1 cm [%]", ylim=(0, 110), xlabel="cm outside the training cube",
              title="Reachable goals")
    for r in results:
        g = np.array(r["goals"])
        s = np.array(r["success"], bool)
        ax[1].scatter(g[s, 0], g[s, 2], s=9, color="#2E7D32")
        ax[1].scatter(g[~s, 0], g[~s, 2], s=12, color="#C0392B", marker="x")
    ax[1].add_patch(plt.Rectangle((CENTER[0] - HALF, CENTER[2] - HALF), 2 * HALF, 2 * HALF,
                                  fill=False, ec="0.3", lw=1.5, ls="--"))
    ax[1].text(CENTER[0] + HALF - 0.01, CENTER[2] - HALF + 0.015, "training cube", fontsize=8,
               color="0.2", ha="right", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax[1].scatter([], [], s=9, color="#2E7D32", label="reached")
    ax[1].scatter([], [], s=12, color="#C0392B", marker="x", label="missed")
    ax[1].plot([0, 0], [0, 0.33], color="0.5", lw=4)
    ax[1].set(xlabel="x [m] (forward)", ylabel="z [m] (up)", title="Side view",
              aspect="equal")
    ax[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "17_goal_range.png", dpi=150)
    print(f"\nSaved {OUT / '17_goal_range.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
