"""Lecture 6, slides 32 and 38: experience per second, and CPU vs GPU for PPO.

Measures, for the ReachEnv:
  1. Raw environment speed: one env in this process, then 16 envs stepped one
     after another (DummyVecEnv, what make_vec_env gives by default), then
     16 envs in separate processes (SubprocVecEnv).
  2. Whole PPO training speed (collect + update) with the policy on the CPU
     and on the GPU. For small MLP policies the CPU usually wins: the network
     is tiny, so copying data to the GPU and launching kernels costs more than
     the arithmetic it saves.

Timings depend on the machine and on whatever else is running.

After the measurements a matplotlib window shows them as bar charts
(also saved as outputs/throughput.png).

Run:   python 10_throughput.py
       python 10_throughput.py --quick       (fewer steps: a rough check in seconds)
       python 10_throughput.py --no-window   (terminal output + saved plot only)
"""

import argparse
import os
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from reach_env import ReachEnv

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--quick", action="store_true",
                        help="far fewer steps: rough numbers, for a quick check")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    n_plain, n_vec, n_iter = (500, 30, 1) if args.quick else (5000, 300, 3)
    reach, ant, ppo = {}, {}, {}                 # the numbers for the plot

    # ----------------------------------------------------------------------
    # 1. Environment steps per second (no learning)
    # ----------------------------------------------------------------------
    print("=== 1. Environment steps per second (zero actions, no policy) ===")
    env = ReachEnv()
    env.reset(seed=0)
    a = np.zeros(7, dtype=np.float32)
    start = time.perf_counter()
    for _ in range(n_plain):
        env.step(a)
    reach["1 env,\nplain loop"] = sps = n_plain / (time.perf_counter() - start)
    print(f"1 env, plain loop          : {sps:9,.0f} steps/s")

    dummy = DummyVecEnv([ReachEnv] * N_ENVS)
    reach[f"{N_ENVS} envs,\nDummyVecEnv"] = sps = env_steps_per_second(dummy, n_vec)
    print(f"{N_ENVS} envs, DummyVecEnv      : {sps:9,.0f} steps/s"
          "   (one process, one after another)")
    dummy.close()
    sub = SubprocVecEnv([ReachEnv] * N_ENVS)
    reach[f"{N_ENVS} envs,\nSubprocVecEnv"] = sps = env_steps_per_second(sub, n_vec)
    print(f"{N_ENVS} envs, SubprocVecEnv    : {sps:9,.0f} steps/s"
          "   (one process each)")
    sub.close()
    print("A ReachEnv step (10 physics steps of a contact-free arm) is so cheap that")
    print("sending actions and observations between processes costs as much as it saves.")

    # The same comparison for Ant-v5: contacts make each step more expensive.
    for cls in (DummyVecEnv, SubprocVecEnv):
        venv = make_vec_env("Ant-v5", n_envs=N_ENVS, vec_env_cls=cls)
        venv.reset()
        start = time.perf_counter()
        for _ in range(n_vec):
            venv.step(np.zeros((N_ENVS, 8)))
        sps = n_vec * N_ENVS / (time.perf_counter() - start)
        ant[f"{N_ENVS} envs,\n{cls.__name__}"] = sps
        print(f"Ant-v5, {N_ENVS} envs, {cls.__name__:13}: {sps:9,.0f} steps/s")
        venv.close()
    gain = ant[f"{N_ENVS} envs,\nSubprocVecEnv"] / ant[f"{N_ENVS} envs,\nDummyVecEnv"]
    if gain > 1.2:
        print(f"Separate processes are {gain:.1f}x faster here: parallel processes pay off")
        print("when each step is expensive (slide 38).")
    else:
        print(f"Separate processes are {gain:.1f}x as fast here: with only {os.cpu_count()} CPU")
        print("cores the processes compete for the same cores. With more cores they pay off")
        print("when each step is expensive (slide 38).")

    # ----------------------------------------------------------------------
    # 2. Whole PPO training speed: CPU vs GPU policy
    # ----------------------------------------------------------------------
    print(f"\n=== 2. PPO training steps per second, {N_ENVS} SubprocVecEnv envs ===")
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, "
          f"CUDA available: {torch.cuda.is_available()}")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        ppo[f"policy on\n{dev}"] = sps = ppo_steps_per_second(dev, n_iter)
        print(f"policy on {dev:4}: {sps:7,.0f} steps/s")
    if len(ppo) > 1:
        print("That is why the training scripts use device='cpu'. The GPU pays off when")
        print("the simulation itself runs on it as well, with thousands of envs (Lecture 7).")
    else:
        print("No GPU on this machine, so only the CPU was measured.")

    plot_throughput(reach, ant, ppo, show=not args.no_window)


def plot_throughput(reach, ant, ppo, show):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"width_ratios": [3, 2, 2]})
    def note(data, what):                        # describe what was measured
        v = list(data.values())
        return f"{what}: processes {'pay off' if v[-1] > 1.2 * v[-2] else 'do not pay off'}"
    gpu = len(ppo) > 1
    panels = [(reach, "ReachEnv: environment steps only", note(reach, "cheap step")),
              (ant, "Ant-v5: environment steps only", note(ant, f"{os.cpu_count()} CPU cores")),
              (ppo, f"PPO training, {N_ENVS} SubprocVecEnv envs",
               "small MLP" + (": the CPU wins" if gpu and ppo["policy on\ncpu"] >
                              ppo["policy on\ncuda"] else ", no GPU here" if not gpu else ""))]
    for ax, (data, title, note) in zip(axes, panels):
        bars = ax.bar(list(data), list(data.values()),
                      color=["tab:gray", "tab:blue", "tab:orange"][-len(data):])
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in data.values()], padding=2)
        ax.set(title=f"{title}\n({note})", ylabel="steps per second")
        ax.margins(y=0.15)
    fig.tight_layout()
    png = OUT / "throughput.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
