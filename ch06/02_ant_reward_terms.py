"""Lecture 6, slides 12-13: reward terms and episode ends in Gymnasium's Ant.

Part 1 (slide 12): Ant-v5 returns each reward term in `info`. We add them up
over random-policy episodes to see their sizes, and check that they sum to
the reward:  reward = forward + survive - ctrl - contact.

Part 2 (slide 13): terminated vs truncated.
  - Why did each Ant episode end? Torso height outside the "healthy" range
    0.2-1.0 m -> terminated. 1000 steps -> truncated (added by TimeLimit).
  - What the two flags mean for the critic: the value target of the last step
    with and without bootstrapping, and how Stable-Baselines3 tells them apart.

Run:   python 02_ant_reward_terms.py
"""

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_vec_env

TERMS = ["reward_forward", "reward_survive", "reward_ctrl", "reward_contact"]


def main():
    # ----------------------------------------------------------------------
    # 1. Slide 12: the reward terms of Ant-v5
    # ----------------------------------------------------------------------
    env = gym.make("Ant-v5")
    u = env.unwrapped
    print("Ant-v5 reward weights:")
    print(f"  forward_reward_weight = {u._forward_reward_weight}  (x velocity of the torso)")
    print(f"  healthy_reward        = {u._healthy_reward}    (per step while healthy)")
    print(f"  ctrl_cost_weight      = {u._ctrl_cost_weight}  (x sum of squared actions)")
    print(f"  contact_cost_weight   = {u._contact_cost_weight} (x sum of squared cfrc_ext,"
          f" each clipped to {u._contact_force_range})")
    print(f"  healthy_z_range       = {u._healthy_z_range}  (torso height [m])")

    rng = np.random.default_rng(0)
    sums = {k: [] for k in TERMS}
    lengths, reasons = [], []
    max_err = 0.0
    for ep in range(10):
        obs, info = env.reset(seed=ep)
        acc = dict.fromkeys(TERMS, 0.0)
        steps = 0
        while True:
            # Episodes 0-4: gentle random actions (|a| <= 0.3), which usually
            # last until the time limit. Episodes 5-9: full-range random
            # actions, whose kicks often bounce the torso out of range.
            scale = 0.3 if ep < 5 else 1.0
            action = rng.uniform(-scale, scale, 8)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            for k in TERMS:
                acc[k] += info[k]
            max_err = max(max_err, abs(reward - sum(info[k] for k in TERMS)))
            if terminated or truncated:
                break
        for k in TERMS:
            sums[k].append(acc[k])
        lengths.append(steps)
        z = u.data.qpos[2]                                    # torso height
        reasons.append(f"terminated, torso z = {z:.2f} m" if terminated
                       else "truncated at the time limit")
    env.close()

    print("\nPer-episode sums over 10 random episodes (mean):")
    for k in TERMS:
        print(f"  {k:15} {np.mean(sums[k]):9.2f}")
    print(f"  reward == sum of the four terms: max error {max_err:.1e}")
    print("Note: 'survive' is paid while the torso HEIGHT is in range; Ant does not")
    print("check that it is upright. A flipped ant at a healthy height still earns it.")

    # ----------------------------------------------------------------------
    # 2. Slide 13: terminated or truncated
    # ----------------------------------------------------------------------
    print("\nWhy each episode ended:")
    for i, (n, r) in enumerate(zip(lengths, reasons)):
        print(f"  episode {i}: {n:4d} steps, {r}")
    print("Random kicks end episodes by bouncing the torso ABOVE 1.0 m, not by a fall:")
    print("the 'healthy' check is a height window, both ends count.")

    # What the flag changes for the critic. Value target of the last step:
    #   terminated:  target = r                       (no future reward)
    #   truncated:   target = r + gamma * V(s_next)   (the robot could go on)
    gamma, r = 0.99, 1.0            # Ant earns about +1 per step just by surviving
    v_next = r / (1 - gamma)        # value of an endless stream of +1 rewards
    print(f"\nValue target of the last step (gamma = {gamma}, r = {r}, V(s') = {v_next:.0f}):")
    print(f"  treated as terminated: {r:.0f}")
    print(f"  treated as truncated : {r + gamma * v_next:.0f}")
    print("The critic cannot see the clock, so if time limits were marked as")
    print("terminated it would learn that ordinary states are sometimes worth ~1")
    print("instead of ~100: a cliff that is not there.")

    # Stable-Baselines3 keeps the two apart: its VecEnv stores the flag in info,
    # and PPO bootstraps r + gamma * V(terminal_observation) for truncated steps.
    venv = make_vec_env("Ant-v5", n_envs=1, seed=0,
                        env_kwargs={"max_episode_steps": 5})  # tiny limit for the demo
    venv.reset()
    for _ in range(5):
        _, _, dones, infos = venv.step(np.zeros((1, 8)))
    print("\nSB3 VecEnv after a 5-step time limit:")
    print(f"  done = {dones[0]}, info['TimeLimit.truncated'] = {infos[0]['TimeLimit.truncated']},"
          f" 'terminal_observation' in info: {'terminal_observation' in infos[0]}")
    print("  (VecEnv merges both flags into one 'done'; the info key keeps them apart.)")
    venv.close()


if __name__ == "__main__":
    main()
