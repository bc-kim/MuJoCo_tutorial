"""Lecture 6, slides 19 and 22: experience per second, and CPU vs GPU for PPO.

Measures, for the ReachEnv:
  1. Raw environment speed: one env in this process, then 16 envs stepped one
     after another (DummyVecEnv, what make_vec_env gives by default), then
     16 envs in separate processes (SubprocVecEnv).
  2. Whole PPO training speed (collect + update) with the policy on the CPU
     and on the GPU. For small MLP policies the CPU usually wins: the network
     is tiny, so copying data to the GPU and launching kernels costs more than
     the arithmetic it saves.

Timings depend on the machine and on whatever else is running.

Run:   python 10_throughput.py
"""

import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from reach_env import ReachEnv

N_ENVS = 16


def env_steps_per_second(venv, n=300):
    venv.reset()
    actions = np.zeros((venv.num_envs, 7), dtype=np.float32)
    start = time.perf_counter()
    for _ in range(n):
        venv.step(actions)
    return n * venv.num_envs / (time.perf_counter() - start)


def ppo_steps_per_second(device, iterations=3):
    env = make_vec_env(ReachEnv, n_envs=N_ENVS, seed=0, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, device=device,
                seed=0, verbose=0)
    model.learn(1024 * N_ENVS)                     # warm-up: CUDA init, process start
    steps = iterations * 1024 * N_ENVS
    start = time.perf_counter()
    model.learn(steps, reset_num_timesteps=False)
    sps = steps / (time.perf_counter() - start)
    env.close()
    return sps


def main():
    # ----------------------------------------------------------------------
    # 1. Environment steps per second (no learning)
    # ----------------------------------------------------------------------
    print("=== 1. Environment steps per second (zero actions, no policy) ===")
    env = ReachEnv()
    env.reset(seed=0)
    a = np.zeros(7, dtype=np.float32)
    start = time.perf_counter()
    for _ in range(5000):
        env.step(a)
    print(f"1 env, plain loop          : {5000 / (time.perf_counter() - start):9,.0f} steps/s")

    dummy = DummyVecEnv([ReachEnv] * N_ENVS)
    print(f"{N_ENVS} envs, DummyVecEnv      : {env_steps_per_second(dummy):9,.0f} steps/s"
          "   (one process, one after another)")
    dummy.close()
    sub = SubprocVecEnv([ReachEnv] * N_ENVS)
    print(f"{N_ENVS} envs, SubprocVecEnv    : {env_steps_per_second(sub):9,.0f} steps/s"
          "   (one process each)")
    sub.close()
    print("A ReachEnv step (10 physics steps of a contact-free arm) is so cheap that")
    print("sending actions and observations between processes costs as much as it saves.")

    # The same comparison for Ant-v5: contacts make each step more expensive.
    for cls in (DummyVecEnv, SubprocVecEnv):
        venv = make_vec_env("Ant-v5", n_envs=N_ENVS, vec_env_cls=cls)
        venv.reset()
        start = time.perf_counter()
        for _ in range(300):
            venv.step(np.zeros((N_ENVS, 8)))
        sps = 300 * N_ENVS / (time.perf_counter() - start)
        print(f"Ant-v5, {N_ENVS} envs, {cls.__name__:13}: {sps:9,.0f} steps/s")
        venv.close()
    print("Parallel processes pay off when each step is expensive (slide 22).")

    # ----------------------------------------------------------------------
    # 2. Whole PPO training speed: CPU vs GPU policy
    # ----------------------------------------------------------------------
    print(f"\n=== 2. PPO training steps per second, {N_ENVS} SubprocVecEnv envs ===")
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, "
          f"CUDA available: {torch.cuda.is_available()}")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        print(f"policy on {dev:4}: {ppo_steps_per_second(dev):7,.0f} steps/s")
    print("That is why the training scripts use device='cpu'. The GPU pays off when")
    print("the simulation itself runs on it as well, with thousands of envs (Lecture 7).")


if __name__ == "__main__":
    main()
