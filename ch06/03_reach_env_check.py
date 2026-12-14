"""Lecture 6, slides 10, 11 and 14: check a custom environment before training it.

The ReachEnv of slide 10 lives in reach_env.py. Before spending minutes of
training on it, run the cheap checks that catch most failures (slide 14):

  1. Stable-Baselines3's check_env: does it follow the Gymnasium contract?
  2. The observation (slide 11): 7 + 7 + 3 = 17 numbers, and their scales.
  3. A random-policy baseline: what reward does doing nothing useful earn,
     and how often is the 1 cm goal reached by chance? If the answer is
     "never", a reward that pays only on success would stay flat forever
     (slide 14, first row). That is why the reward is -distance, which says
     "warmer / colder" at every step.
  4. make_vec_env accepts the class instead of a name (slide 19).

Run:   python 03_reach_env_check.py
"""

import warnings

import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from reach_env import SUCCESS_DIST, ReachEnv, make_reach_env


def main():
    # ----------------------------------------------------------------------
    # 1. check_env
    # ----------------------------------------------------------------------
    print("=== 1. stable_baselines3 check_env ===")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(ReachEnv())
    print("check_env passed (no errors).")
    for w in caught:
        print(f"  warning: {str(w.message).splitlines()[0][:150]}")
    # SB3 recommends actions in [-1, 1]. ReachEnv keeps the slide's choice of
    # action = ctrlrange in radians (about [-2.8, 2.8]); training uses
    # make_reach_env, which adds gymnasium's RescaleAction wrapper.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(make_reach_env())
    print("check_env(make_reach_env()) passed; the action-range warning is gone.")
    for w in caught:   # Gymnasium's own Box float64 -> float32 notes: harmless
        print(f"  note: {str(w.message).splitlines()[0][:100]}")

    # ----------------------------------------------------------------------
    # 2. The observation (slide 11)
    # ----------------------------------------------------------------------
    print("\n=== 2. Observation: 7 joint angles + 7 joint velocities + 3 goal ===")
    env = ReachEnv()
    obs_log = []
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            obs_log.append(obs)
            done = term or trunc
    obs_log = np.array(obs_log)
    names = [f"q{i + 1}" for i in range(7)] + [f"qd{i + 1}" for i in range(7)] \
        + ["goal_x", "goal_y", "goal_z"]
    print(f"{'':8} {'mean':>8} {'std':>8} {'max |x|':>8}")
    for i, n in enumerate(names):
        col = obs_log[:, i]
        print(f"{n:8} {col.mean():8.2f} {col.std():8.2f} {np.abs(col).max():8.2f}")
    print("Angles and goal are O(1). Under random actions the velocities have a")
    print("std of 4-10 rad/s: about 10x larger, which PPO tolerates here (a trained")
    print("policy moves far more calmly). If the mismatch were 100x or more, wrap")
    print("the env in VecNormalize (slide 11: normalize to roughly unit size).")

    # ----------------------------------------------------------------------
    # 3. Random-policy baseline (slide 14, row 1)
    # ----------------------------------------------------------------------
    print("\n=== 3. Random-policy baseline over 100 episodes ===")
    returns, successes, closest = [], 0, []
    for ep in range(100):
        obs, _ = env.reset(seed=1000 + ep)
        ret, dmin, done = 0.0, np.inf, False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            ret += r
            dmin = min(dmin, info["dist"])
            done = term or trunc
        returns.append(ret)
        successes += term
        closest.append(dmin)
    print(f"mean return {np.mean(returns):.1f} (episode of 250 steps x -distance)")
    print(f"goal reached within {SUCCESS_DIST * 100:.0f} cm by chance: {successes}/100 episodes")
    print(f"median closest approach: {np.median(closest) * 100:.1f} cm")
    print("A success-only reward would almost never fire: the curve would stay")
    print("flat. The dense -distance reward gives a signal from the first step.")

    # ----------------------------------------------------------------------
    # 4. Pass the class instead of the name (slide 19)
    # ----------------------------------------------------------------------
    vec = make_vec_env(ReachEnv, n_envs=8)
    print(f"\n=== 4. make_vec_env(ReachEnv, n_envs=8) -> {type(vec).__name__}, "
          f"{vec.num_envs} envs, obs {vec.observation_space.shape} ===")
    vec.close()


if __name__ == "__main__":
    main()
