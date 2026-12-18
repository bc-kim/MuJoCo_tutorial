"""Lecture 6, slides 10, 12, 13: the actor, the critic, the advantage and PPO's clipping.

Looks inside a Stable-Baselines3 PPO model for the ReachEnv:

  1. The two networks (slide 10): actor = observation -> mean action + spread,
     critic = observation -> one number, the expected reward still to come.
  2. Exploration: sampling from the spread vs the deterministic action.
  3. One round of collect / judge / nudge (slide 12), then measure how much
     each action's probability actually changed. The clip range of 0.2 is
     the "about 20%" of slide 12.
  4. If 06_train_reach.py has been run: the spread after training.

The script prints all four parts to the terminal, then opens a matplotlib
window with four panels:
  a. The actor's action distribution for one observation: a Gaussian per
     joint (mean = what you deploy, spread = exploration), new vs trained.
  b. The spread (std) of all 7 action dimensions, new vs trained.
  c. PPO's nudge: probability ratio new/old of each of the 2048 samples
     against its advantage, with the clip band 0.8-1.2.
  d. The critic: its value V(s) along one episode of the trained policy,
     against the discounted reward that actually followed.

Run:   python 04_actor_critic.py
       python 04_actor_critic.py --no-window   (terminal output + saved plot)
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from reach_env import load_policy, make_reach_env

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--model", default="fixed",
                        help="run name of the trained policy for part 4, e.g. fixed_10m")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    torch.manual_seed(0)
    env = make_vec_env(make_reach_env, n_envs=8, seed=0)   # actions in [-1, 1]
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=256, seed=0,
                device="cpu", verbose=0)
    policy = model.policy

    # ----------------------------------------------------------------------
    # 1. Two networks (slide 10)
    # ----------------------------------------------------------------------
    print("=== 1. Actor and critic in SB3's MlpPolicy ===")
    print("actor : obs(17) -> policy_net -> action_net -> mean of 7 actions")
    print(f"        policy_net = {policy.mlp_extractor.policy_net}")
    print(f"        action_net = {policy.action_net}")
    print(f"        plus a learned spread: log_std = {policy.log_std.data.numpy()}")
    print("critic: obs(17) -> value_net -> 1 number")
    print(f"        value_net  = {policy.mlp_extractor.value_net}  -> {policy.value_net}")
    print("Two separate 64-64 networks. Only the actor is deployed on the robot.")

    # ----------------------------------------------------------------------
    # 2. Exploration: sampling vs the most likely action
    # ----------------------------------------------------------------------
    print("\n=== 2. One observation, five sampled actions (first 3 joints, clipped to [-1, 1]) ===")
    obs = env.reset()[:1]
    for _ in range(5):
        a, _ = model.predict(obs, deterministic=False)
        print(f"  sampled       {np.round(a[0, :3], 2)}")
    a, _ = model.predict(obs, deterministic=True)
    print(f"  deterministic {np.round(a[0, :3], 2)}   <- the mean, what you deploy")
    with torch.no_grad():
        v = policy.predict_values(torch.as_tensor(obs, dtype=torch.float32))
    print(f"critic's value of this state before training: {v.item():.2f}"
          " (meaningless until trained)")
    with torch.no_grad():                      # the Gaussian behind the samples
        dist0 = policy.get_distribution(torch.as_tensor(obs, dtype=torch.float32))
        mean0 = dist0.distribution.mean[0].numpy()
        std0 = dist0.distribution.stddev[0].numpy()

    # ----------------------------------------------------------------------
    # 3. Collect, judge, nudge: one PPO iteration (slide 12)
    # ----------------------------------------------------------------------
    print("\n=== 3. One PPO iteration: 8 envs x 256 steps = 2048 samples ===")
    model.learn(total_timesteps=2048)          # one collect + one update
    buf = model.rollout_buffer                 # the experience just used
    adv = buf.advantages.flatten()
    # The untrained critic predicts about 0 while every reward is negative, so
    # the raw advantages are almost all negative. PPO (normalize_advantage=True)
    # centres them per batch, so "better or worse" is relative to the batch.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    print(f"Judge: normalized advantage > 0 (better than expected) for "
          f"{(adv > 0).mean() * 100:.0f}% of the actions")

    obs_t = torch.as_tensor(buf.observations.reshape(-1, 17), dtype=torch.float32)
    act_t = torch.as_tensor(buf.actions.reshape(-1, 7), dtype=torch.float32)
    with torch.no_grad():
        _, logp_new, _ = policy.evaluate_actions(obs_t, act_t)
    ratio = torch.exp(logp_new - torch.as_tensor(buf.log_probs.flatten())).numpy()
    better = adv > 0
    print(f"Nudge: probability ratio new/old policy, clip range = {model.clip_range(1):.1f}")
    print(f"  better-than-expected actions: mean ratio {ratio[better].mean():.3f}")
    print(f"  worse-than-expected actions : mean ratio {ratio[~better].mean():.3f}")
    print(f"  ratio range {ratio.min():.2f} .. {ratio.max():.2f}; "
          f"outside [0.8, 1.2]: {np.mean(np.abs(ratio - 1) > 0.2) * 100:.1f}% of samples")
    print("Clipping removes the incentive to push a ratio beyond 1 +- 0.2; it is not")
    print("a hard limit, so some ratios end outside the band (watch train/clip_fraction")
    print("and train/approx_kl in the SB3 log).")

    # ----------------------------------------------------------------------
    # 4. The spread after training (slide 10 notes)
    # ----------------------------------------------------------------------
    trained = OUT / f"ppo_reach_{args.model}.zip"
    print("\n=== 4. Action spread (std) before and after training ===")
    print(f"  new policy    : {np.exp(policy.log_std.data.numpy()).round(2)}")
    if trained.exists():
        m2 = PPO.load(trained, device="cpu")
        print(f"  trained policy: {np.exp(m2.policy.log_std.data.numpy()).round(2)}")
        print("  The policy became confident and explores much less.")
    else:
        print("  (run 06_train_reach.py first to compare with a trained policy)")
    env.close()

    # ----------------------------------------------------------------------
    # 5. Judging one action with the trained critic (slide 13)
    # ----------------------------------------------------------------------
    if trained.exists():
        judge_one_action(trained)

    plot_actor_critic(mean0, std0, adv, ratio, model.clip_range(1), trained,
                      show=not args.no_window)


def judge_one_action(trained, seed=3):
    """One episode of the trained policy with SAMPLED actions (as in training).
    For every step: delta = r + gamma V(s') - V(s), the one-step advantage.
    delta > 0: the action did better than the critic expected (PPO makes it
    more likely); delta < 0: worse. PPO's GAE (lambda = 0.95) averages these
    one-step deltas over the following steps; the idea is the same."""
    pol = load_policy(trained)
    net, vn, gamma = pol.model.policy, pol.vecnormalize, pol.model.gamma
    env = make_reach_env()
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)

    def value(o):
        with torch.no_grad():
            x = torch.as_tensor(vn.normalize_obs(o)[None], dtype=torch.float32)
            return net.predict_values(x).item()

    rows = []
    while True:
        v = value(obs)
        obs2, r, term, trunc, _ = env.step(pol(obs, deterministic=False))
        v2 = 0.0 if term else value(obs2)     # no future after a real ending
        rows.append((r, v, v2, r + gamma * v2 - v))
        obs = obs2
        if term or trunc:
            break
    env.close()
    d = np.array([x[3] for x in rows])
    print(f"\n=== 5. Judging single actions with the trained critic (gamma = {gamma}) ===")
    picks = [int(np.argmax(d[5:30] > 0)) + 5, int(np.argmax(d[5:30] < 0)) + 5]
    for t in picks:
        r, v, v2, dl = rows[t]
        print(f"step {t}: reward r = {r:.3f}, critic V(s) = {v:.3f}, V(s') = {v2:.3f}")
        print(f"   delta = r + gamma V(s') - V(s) = {r:.3f} + {gamma} x ({v2:.3f}) - ({v:.3f})"
              f" = {dl:+.3f}  -> {'better' if dl > 0 else 'worse'} than expected")
    print(f"episode of {len(rows)} steps: {np.mean(d > 0) * 100:.0f}% of the sampled actions"
          f" better than expected; mean |delta| = {np.abs(d).mean():.3f}")


# ==========================================================================
# Matplotlib: the actor's distribution, the ratio and the critic
# ==========================================================================
def plot_actor_critic(mean0, std0, adv, ratio, clip, trained, show):
    import matplotlib.pyplot as plt

    # The trained policy (if any): its Gaussian for a fresh observation, and
    # one deterministic episode with the critic's value at every step.
    tr = None
    if trained.exists():
        pol = load_policy(trained)              # PPO.load + VecNormalize stats
        net = pol.model.policy
        env = make_reach_env()
        obs, _ = env.reset(seed=0)
        values, rewards = [], []
        with torch.no_grad():
            x = torch.as_tensor(pol.vecnormalize.normalize_obs(obs)[None],
                                dtype=torch.float32)
            dist = net.get_distribution(x).distribution
            tr = dict(mean=dist.mean[0].numpy(), std=dist.stddev[0].numpy())
            while True:
                x = torch.as_tensor(pol.vecnormalize.normalize_obs(obs)[None],
                                    dtype=torch.float32)
                values.append(net.predict_values(x).item())
                obs, r, term, trunc, _ = env.step(pol(obs))
                rewards.append(r)
                if term or trunc:
                    break
        gamma = pol.model.gamma
        ret, g = np.zeros(len(rewards)), 0.0
        for t in reversed(range(len(rewards))):   # discounted reward still to come
            g = rewards[t] + gamma * g
            ret[t] = g
        tr.update(values=np.array(values), ret=ret, term=term, gamma=gamma)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    lo, hi = -4.0, 4.0
    if tr is not None:                         # a trained mean can lie outside
        lo = min(lo, (tr["mean"][:3] - 4 * tr["std"][:3]).min())   # [-1, 1]:
        hi = max(hi, (tr["mean"][:3] + 4 * tr["std"][:3]).max())   # it is clipped
    a = np.linspace(lo, hi, 800)
    for j, col in zip(range(3), ["tab:blue", "tab:orange", "tab:green"]):
        pdf = np.exp(-0.5 * ((a - mean0[j]) / std0[j]) ** 2) / (std0[j] * np.sqrt(2 * np.pi))
        ax.plot(a, pdf, color=col, ls="--", label=f"joint {j + 1}, new")
        if tr is not None:
            m, sd = tr["mean"][j], tr["std"][j]
            pdf = np.exp(-0.5 * ((a - m) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            ax.plot(a, pdf, color=col, label=f"joint {j + 1}, trained")
            ax.axvline(m, color=col, lw=0.8)
    ax.axvspan(-1, 1, color="gray", alpha=0.1, label="action range [-1, 1]")
    ax.set(xlabel="action (before clipping)", ylabel="probability density",
           title="a. Actor: a Gaussian per joint (line = mean, deployed;\n"
                 "outside [-1, 1] the action is clipped)")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    j = np.arange(1, 8)
    ax.bar(j - 0.2, std0, width=0.4, label="new policy")
    if tr is not None:
        ax.bar(j + 0.2, tr["std"], width=0.4, label="trained policy")
    ax.set(xlabel="joint", ylabel="std of the action",
           title="b. Exploration: the learned spread shrinks")
    ax.legend()

    ax = axes[1, 0]
    better = adv > 0
    ax.axhspan(1 - clip, 1 + clip, color="gray", alpha=0.15,
               label=f"clip band 1 +- {clip:.1f}")
    ax.scatter(adv[better], ratio[better], s=4, color="tab:green",
               label="better than expected (pushed up)")
    ax.scatter(adv[~better], ratio[~better], s=4, color="tab:red",
               label="worse than expected (pushed down)")
    ax.axhline(1, color="k", lw=0.8)
    ax.set(xlabel="normalized advantage", ylabel="probability ratio new / old",
           title="c. One PPO update: each sample's probability ratio")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    if tr is not None:
        t = np.arange(len(tr["values"])) * 0.02
        ax.plot(t, tr["values"], label="critic V(s)")
        ax.plot(t, tr["ret"], "--", label=f"actual discounted return (gamma {tr['gamma']})")
        end = "goal reached (terminated)" if tr["term"] else "time limit (truncated)"
        ax.set(xlabel="time in the episode [s]", ylabel="reward still to come",
               title=f"d. Critic along one trained episode, {end}")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "run 06_train_reach.py first\nto see a trained critic",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("d. Critic along one trained episode")
    fig.tight_layout()
    png = OUT / "actor_critic.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
