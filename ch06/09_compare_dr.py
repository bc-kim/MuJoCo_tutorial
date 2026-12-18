"""Lecture 6, slide 31: demo, policies trained with and without domain randomization.

Loads the two policies trained by 06_train_reach.py,
    outputs/ppo_reach_fixed.zip   trained on the nominal arm only
    outputs/ppo_reach_dr.zip      trained with randomization (--randomize)
and tests both on the nominal arm and on changed arms. Fills in the slide 31
table: success rate (goal reached within 1 cm) and median final distance over
the same episodes (same goals) for both policies.

Test conditions (slide 31, adapted to the reaching arm):
    Nominal model
    Body mass +20%           every link 20% heavier: the arm sags more
    Motor strength -20%      every servo's kp 20% lower (replaces the first
                             version's
                             "Friction x 0.5": this arm has no contacts, so
                             friction has no effect on it)
    Push of 30 N for 0.1 s   on the hand, 0.2 s into the episode
    Action delay 40 ms       2 policy steps, the top of the training range

After the table, two windows open:
  1. Matplotlib: the success rates as a bar chart (also saved as PNG).
  2. MuJoCo viewer: the fixed policy (blue) and the randomized policy
     (orange) side by side, on the same goal, under the condition you pick
     with keys 1-5 (1 nominal, 2 mass, 3 motor, 4 push, 5 delay). The panel
     counts the successes of each policy under each condition; the plot
     shows both distances against the 1 cm line. Press 5 to watch the
     fixed policy oscillate under a 40 ms delay.
     Space pauses, Right arrow does one policy step (20 ms) while paused,
     Backspace starts the next episode, D switches deterministic / sampled.

Run:   python 06_train_reach.py && python 06_train_reach.py --randomize --name dr
       python 09_compare_dr.py               (50 episodes per cell)
       python 09_compare_dr.py --episodes 10 (10 episodes per cell, quicker)
       python 09_compare_dr.py --fixed fixed_10m --dr dr_10m   (longer-trained pair)
       python 09_compare_dr.py --no-window   (table and saved plot only)
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from reach_env import load_policy, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"

CONDITIONS = {
    "Nominal model": {},
    "Body mass +20%": {"mass_scale": 1.2},
    "Motor strength -20%": {"strength_scale": 0.8},
    "Push of 30 N for 0.1 s": {"push_force": 30.0},
    "Action delay 40 ms": {"delay_steps": 2},
}


def evaluate(policy, env_kwargs, episodes):
    """Success rate and final distances of the deterministic policy."""
    env = make_reach_env(**env_kwargs)
    succ, dist = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=50_000 + k)      # same goals for every policy
        while True:
            action = policy(obs)                 # deterministic action
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        succ.append(terminated)
        dist.append(info["dist"])
    return np.mean(succ), np.median(dist)


def compare_video(models, path, goals=3, slot=3.0, fps=50):
    """Video for slide 31: both policies on the nominal arm (top) and with a
    40 ms action delay (bottom), on the same goals as the first episodes of
    the table. Each goal gets `slot` seconds; when the hand reaches 1 cm the
    episode ends and the arm holds still until the next goal."""
    import mediapy as media
    import mujoco
    from PIL import Image, ImageDraw

    from viz import add_line, font, text

    w, h = 640, 360
    rows = [("nominal arm", CONDITIONS["Nominal model"]),
            ("40 ms action delay", CONDITIONS["Action delay 40 ms"])]
    cols = [("fixed training", models["fixed"]), ("randomized training", models["dr"])]
    f, fb = font(18), font(20, bold=True)
    n_slot = int(slot * fps)
    tiles = []
    for row_name, kw in rows:
        for col_name, policy in cols:
            env = make_reach_env(**kw)
            u = env.unwrapped
            m, d = u.m, u.d
            renderer = mujoco.Renderer(m, height=h, width=w)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.38, 0.0, 0.4]
            cam.distance, cam.azimuth, cam.elevation = 1.55, 145, -18
            frames = []
            for g in range(goals):
                obs, _ = env.reset(seed=50_000 + g)      # as in evaluate()
                done, result = False, None
                for i in range(n_slot):
                    if not done:
                        obs, _, terminated, truncated, info = env.step(policy(obs))
                        if terminated:
                            done, result = True, (True, d.time)
                        elif truncated:
                            done, result = True, (False, info["dist"])
                    dist = np.linalg.norm(d.site(u.ee).xpos - u.goal)
                    renderer.update_scene(d, camera=cam)
                    add_line(renderer.scene, d.site(u.ee).xpos, u.goal, [1, 0.85, 0.2, 1])
                    img = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(img)
                    text(draw, (12, 10), f"{col_name}, {row_name}", fb)
                    text(draw, (12, 44), f"goal {g + 1} of {goals}   distance {dist * 100:5.1f} cm", f)
                    if result and result[0]:
                        text(draw, (12, h - 34), f"reached 1 cm at {result[1]:.2f} s", fb,
                             fill=(255, 255, 255), box=(46, 125, 80))
                    elif i == n_slot - 1 or (result and not result[0]):
                        text(draw, (12, h - 34), f"not reached in {slot:.0f} s: {dist * 100:.1f} cm", fb,
                             fill=(255, 255, 255), box=(192, 57, 43))
                    frames.append(np.asarray(img))
            renderer.close()
            env.close()
            tiles.append(frames)
    grid = [np.concatenate([np.concatenate([tiles[0][i], tiles[1][i]], axis=1),
                            np.concatenate([tiles[2][i], tiles[3][i]], axis=1)], axis=0)
            for i in range(len(tiles[0]))]
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    media.write_video(str(path), grid, fps=fps)
    print(f"Saved {path} ({len(grid)} frames: {goals} goals, {slot:.0f} s each)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--fixed", default="fixed", help="run name of the fixed policy")
    parser.add_argument("--dr", default="dr", help="run name of the randomized policy")
    parser.add_argument("--no-window", action="store_true",
                        help="table and saved plot only, no windows")
    parser.add_argument("--show", action="store_true",
                        help="(old flag, ignored: windows open unless --no-window)")
    args = parser.parse_args()
    tag = "" if (args.fixed, args.dr) == ("fixed", "dr") else f"_{args.fixed}_vs_{args.dr}"
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = {}
    for name, run in [("fixed", args.fixed), ("dr", args.dr)]:
        path = OUT / f"ppo_reach_{run}.zip"
        if not path.exists():
            raise SystemExit(f"{path} not found: run 06_train_reach.py first (see Run: above)")
        models[name] = load_policy(path)        # PPO.load + VecNormalize stats

    results = {}
    for cond, kw in CONDITIONS.items():
        for name, model in models.items():
            results[cond, name] = evaluate(model, kw, args.episodes)
        print(f"done: {cond}")

    lines = [f"Success rate within 1 cm (median final distance), {args.episodes} episodes each",
             "",
             "| Test condition | Fixed training | Randomized training |",
             "| --- | --- | --- |"]
    for cond in CONDITIONS:
        cells = [f"{results[cond, n][0] * 100:.0f}% ({results[cond, n][1] * 100:.1f} cm)"
                 for n in ["fixed", "dr"]]
        lines.append(f"| {cond} | {cells[0]} | {cells[1]} |")
    table = "\n".join(lines)
    print("\n" + table)
    md = OUT / f"compare_dr{tag}.md"
    md.write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved {md}")

    # Bar chart of the success rates
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CONDITIONS))
    for i, (name, label) in enumerate([("fixed", "fixed training"),
                                       ("dr", "randomized training")]):
        ax.bar(x + (i - 0.5) * 0.38, [results[c, name][0] * 100 for c in CONDITIONS],
               width=0.38, label=label)
    ax.set_xticks(x, list(CONDITIONS), rotation=12)
    ax.set(ylabel="success rate [%]", ylim=(0, 105),
           title=f"Reaching within 1 cm, {args.episodes} episodes per bar")
    ax.legend()
    fig.tight_layout()
    png = OUT / f"compare_dr{tag}.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    compare_video(models, OUT / f"compare_dr{tag}.mp4")
    if not args.no_window:
        print("\nClose the plot to watch both policies side by side in the viewer.")
        plt.show()
        from viz import play_reach

        play_reach([(f"fixed ({args.fixed})", models["fixed"]),
                    (f"randomized ({args.dr})", models["dr"])],
                   conditions=CONDITIONS, seed0=50_000,
                   title="slide 31: fixed (blue) vs randomized (orange)")


if __name__ == "__main__":
    main()
