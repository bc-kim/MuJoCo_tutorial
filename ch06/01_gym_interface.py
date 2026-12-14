"""Lecture 6, slides 8-9: the Gymnasium interface and the built-in MuJoCo environments.

Part 1 (slide 8): the reset/step loop with a random policy on Ant-v5.
Part 2 (slide 9): the built-in MuJoCo environments, with their real action and
observation sizes read from the installed Gymnasium.

Run:   python 01_gym_interface.py              (Ant in a viewer window)
       python 01_gym_interface.py --headless   (no window; prints only)
"""

import argparse

import gymnasium as gym  # pip install "gymnasium[mujoco]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no viewer window")
    args = parser.parse_args()

    # ----------------------------------------------------------------------
    # 1. Slide 8: two calls are the whole contract, reset and step
    # ----------------------------------------------------------------------
    env = gym.make("Ant-v5", render_mode=None if args.headless else "human")
    obs, info = env.reset(seed=0)
    print(f"Ant-v5: observation {obs.shape}, action space {env.action_space}")

    episodes, ret, returns, ends = 0, 0.0, [], []
    for _ in range(1000):
        action = env.action_space.sample()        # a random policy
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
        if terminated or truncated:
            returns.append(ret)
            ends.append("terminated (unhealthy)" if terminated else "truncated (time limit)")
            ret = 0.0
            obs, info = env.reset()
    env.close()
    print(f"1000 random steps: {len(returns)} episode(s) ended")
    for r, e in list(zip(returns, ends))[:5]:
        print(f"  return {r:8.1f}  {e}")
    if len(returns) > 5:
        print(f"  ... mean return of all {len(returns)}: {sum(returns) / len(returns):.1f}")
    # Ant's time limit is 1000 steps, so in 1000 random steps an episode can
    # only end early: random kicks bounce the torso out of its "healthy"
    # height range of 0.2-1.0 m (02_ant_reward_terms.py looks at why).

    # ----------------------------------------------------------------------
    # 2. Slide 9: the built-in environments
    # ----------------------------------------------------------------------
    print("\n=== Built-in MuJoCo environments (slide 9) ===")
    print(f"{'Environment':24} {'actions':>7} {'observations':>12} {'time limit':>10}")
    for env_id in ["InvertedPendulum-v5", "Hopper-v5", "HalfCheetah-v5",
                   "Walker2d-v5", "Ant-v5", "Humanoid-v5",
                   # Not on the slide, but useful: the arm tasks
                   "Reacher-v5", "Pusher-v5"]:
        e = gym.make(env_id)
        print(f"{env_id:24} {e.action_space.shape[0]:7d} "
              f"{e.observation_space.shape[0]:12d} {e.spec.max_episode_steps:10d}")
        e.close()
    print("Each one is a short Python file that wraps an MJCF model:")
    print(f"  {gym.envs.mujoco.ant_v5.__file__}")


if __name__ == "__main__":
    main()
