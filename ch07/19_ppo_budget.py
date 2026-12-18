"""Lecture 7, slide 27: one PPO iteration of Playground's Go1, in numbers.

Reads Playground's tuned PPO settings for Go1JoystickFlatTerrain (the
configuration 07_train_ppo.py trains with) and works out where the
200 M steps go: how much experience one iteration collects, how many
gradient steps it takes, and how much robot time the whole run simulates.
No training here: only the bookkeeping that Brax's PPO does.

It also draws outputs/training_time_split.png (slide 39): where the time of
GPU training goes, from the README table of 10_warp_torch_ppo.py measured
on the course PC (RTX 5090, 4,096 cart-poles): physics only 12.5 M env
steps/s, rollout with policy and resets 1.8 M, full loop with the PPO
update 380,000. Not re-run here (no GPU).

Run:   python 19_ppo_budget.py
       python 19_ppo_budget.py --no-window
"""

import argparse
from pathlib import Path

from mujoco_playground import registry
from mujoco_playground.config import locomotion_params

ENV = "Go1JoystickFlatTerrain"
OUT = Path(__file__).parent / "outputs"
# README of 10_warp_torch_ppo.py, course PC, 4,096 worlds [env steps/s]
PHYSICS, ROLLOUT, FULL = 12.5e6, 1.8e6, 380e3


def time_split(show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    per_m = {"physics": 1e6 / PHYSICS,
             "policy + resets": 1e6 / ROLLOUT - 1e6 / PHYSICS,
             "PPO update": 1e6 / FULL - 1e6 / ROLLOUT}
    total = sum(per_m.values())
    print("\n=== Where the time goes (README numbers, PC) ===")
    for k, v in per_m.items():
        print(f"  {k:16s} {v:.2f} s per million env steps ({100 * v / total:.0f} %)")
    fig, ax = plt.subplots(figsize=(6.8, 2.2))
    left = 0.0
    for (k, v), c in zip(per_m.items(), ("#2E4E3F", "#5B8BD0", "#C0392B")):
        ax.barh([0], [v], left=left, color=c)
        label = f"{k}\n{100 * v / total:.0f} %"
        if v / total > 0.1:
            ax.text(left + v / 2, 0, label, ha="center", va="center",
                    color="white", fontsize=9)
        else:                                   # too thin: label above
            ax.annotate(label, (left + v / 2, 0.4), (left + 0.12, 0.75),
                        fontsize=9, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color="0.3"))
        left += v
    ax.set(xlabel="seconds per million env steps (course PC, 4,096 worlds)",
           yticks=[], xlim=(0, total), ylim=(-0.5, 1.0))
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "training_time_split.png", dpi=150)
    print(f"Saved {OUT / 'training_time_split.png'}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    cfg = locomotion_params.brax_ppo_config(ENV)
    env_cfg = registry.get_default_config(ENV)
    n_env, unroll = cfg.num_envs, cfg.unroll_length
    batch, n_mb, epochs = cfg.batch_size, cfg.num_minibatches, cfg.num_updates_per_batch
    per_iter = batch * n_mb * unroll * cfg.action_repeat     # Brax's bookkeeping
    iters = cfg.num_timesteps / per_iter
    grad_steps = n_mb * epochs
    substeps = round(env_cfg.ctrl_dt / env_cfg.sim_dt)
    print(f"=== {ENV}: Playground's PPO settings ===")
    for k in ("num_envs", "unroll_length", "batch_size", "num_minibatches",
              "num_updates_per_batch", "num_timesteps", "episode_length",
              "discounting", "learning_rate"):
        print(f"  {k:22s} {cfg[k]}")
    print(f"  networks               policy {tuple(cfg.network_factory.policy_hidden_layer_sizes)}"
          f" on '{cfg.network_factory.policy_obs_key}',"
          f" critic on '{cfg.network_factory.value_obs_key}'")
    print(f"  control {env_cfg.ctrl_dt * 1e3:.0f} ms = {substeps} physics steps of"
          f" {env_cfg.sim_dt * 1e3:.0f} ms")
    print("\n=== One iteration ===")
    print(f"collect: {n_env:,} envs x {unroll} steps = {per_iter:,} transitions"
          f" ({unroll * env_cfg.ctrl_dt:.1f} s of robot time per env)")
    print(f"update:  {n_mb} minibatches of {per_iter // n_mb:,} transitions x"
          f" {epochs} passes = {grad_steps} gradient steps")
    print(f"\n=== The whole run: {cfg.num_timesteps / 1e6:.0f} M steps ===")
    print(f"{iters:,.0f} iterations, {iters * grad_steps:,.0f} gradient steps")
    print(f"{cfg.num_timesteps * substeps / 1e9:.1f} billion physics steps")
    robot_s = cfg.num_timesteps * env_cfg.ctrl_dt
    print(f"{robot_s / 3600:,.0f} hours = {robot_s / 86400:.0f} days of robot time")
    print(f"at 15 M physics steps/s (slide 22, PC): physics alone "
          f"{cfg.num_timesteps * substeps / 15e6 / 60:.1f} min")
    time_split(not args.no_window)


if __name__ == "__main__":
    main()
