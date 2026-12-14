# Lecture 6: Reinforcement Learning with MuJoCo

Example code for Lecture 6. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `arm.xml` | 10 | A self-written 7-joint arm with position servos and an end-effector site `ee` |
| `reach_env.py` | 10, 11, 17, 18 | `ReachEnv`: the slide 10 Gymnasium env (17 observations), with domain randomization and action delay |
| `01_gym_interface.py` | 8, 9 | The `reset`/`step` loop on Ant-v5 with a random policy; action/observation sizes of the built-in envs |
| `02_ant_reward_terms.py` | 12, 13 | Ant's four reward terms from `info`; why episodes end; terminated vs truncated for the critic and in SB3 |
| `03_reach_env_check.py` | 10, 11, 14, 19 | `check_env`, observation scales, random-policy baseline (why a success-only reward stays flat) |
| `04_actor_critic.py` | 5, 6 | Actor and critic networks, sampled vs deterministic actions, advantages, the PPO probability ratio and clipping |
| `05_randomization.py` | 15-18 | What a randomized reset changes, the "scale from nominal" bug, motor strength for position servos, the delay buffer, encoder noise |
| `06_train_reach.py` | 19-21 | Train PPO on `ReachEnv` (fixed or `--randomize`), save model + curves |
| `07_train_ant.py` | 19, 20 | The slide 19 code on Ant-v5, with curves and a video |
| `08_evaluate.py` | 19, 20 | Load a saved policy, success rate, record a video (`--viewer` for the live viewer) |
| `09_compare_dr.py` | 21 | Demo: fixed vs randomized policy on nominal, heavier, weaker, pushed and delayed arms |
| `10_throughput.py` | 19, 22 | Steps per second: DummyVecEnv vs SubprocVecEnv, PPO on CPU vs GPU |

Outputs (models, logs, plots, videos, tables) go to `outputs/`.

## Setup

Tested with MuJoCo 4.1.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.14 and Python 3.12
on Windows 11. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --extra rl
cd ch06
uv run python 06_train_reach.py
```

With pip:

```bash
pip install mujoco "gymnasium[mujoco]" stable-baselines3 tensorboard torch mediapy matplotlib imageio-ffmpeg
```

## Running

```bash
python 01_gym_interface.py                 # --headless: no window
python 02_ant_reward_terms.py
python 03_reach_env_check.py
python 04_actor_critic.py
python 05_randomization.py
python 06_train_reach.py                   # fixed simulator, ~7 min  -> outputs/ppo_reach_fixed.zip
python 06_train_reach.py --randomize       # randomized,       ~7 min  -> outputs/ppo_reach_dr.zip
python 07_train_ant.py                     # Ant-v5, ~10 min; --timesteps 2_000_000 for the slide's run
python 08_evaluate.py --model fixed        # success rate + outputs/eval_ppo_reach_fixed.mp4
python 09_compare_dr.py                    # the slide 21 table -> outputs/compare_dr.md
python 10_throughput.py
tensorboard --logdir outputs/runs          # the curves of slide 20, live
```

Every training script takes `--timesteps` for longer runs, e.g.
`python 06_train_reach.py --randomize --name dr_10m --timesteps 10_000_000` (~20 min), then
`python 09_compare_dr.py --fixed fixed_10m --dr dr_10m`.
Each script saves its plots to `outputs/`; add `--show` to open them.
On a Linux server without a display, set `MUJOCO_GL=egl` for the videos.

## What to look for

Numbers from one run on a 24-thread desktop CPU with an RTX 5090, with other jobs running
at the same time, so the timings are rough.

- **Training is fast on the CPU (10):** PPO with 16 environments ran at 8,700 steps/s with the
  policy on the CPU and 4,300 steps/s on the GPU. The 64-64 networks are too small for the GPU
  to help. Parallel processes help when a step is expensive: Ant-v5 ran at 7,600 steps/s with
  `DummyVecEnv` and 22,300 with `SubprocVecEnv`; the cheap arm step gains nothing (≈ 31,000 both).
- **Reach, fixed simulator (06):** 3 M steps in 6.8 min. Mean episode reward −239 → −6.0,
  success rate during training 0 → 96 %. The episode length falls from 250 to ≈ 50 steps
  (1 s to reach the goal), the action spread falls from 1.0 to 0.3, the value loss falls by 1000×.
- **Deterministic is not the same as the curve (08):** on 50 new goals the deterministic policy
  reached within 1 cm in 70 % of episodes (median final distance 0.9 cm), sampled actions in 96 %.
  The episode ends the first time the hand passes inside 1 cm; exploration noise jiggles it
  through, the mean action can settle a few millimetres outside.
- **Reach, randomized (06 --randomize):** 3 M steps in 6.2 min, reward −234 → −19,
  training success 0 → 56 %. Randomization makes the task harder, so learning is slower:
  the price on slide 15.
- **Slide 21 demo (09), 3 M-step policies, 50 episodes per cell:**

  | Test condition | Fixed training | Randomized training |
  | --- | --- | --- |
  | Nominal model | 72% (0.9 cm) | 8% (3.2 cm) |
  | Body mass +20% | 66% (0.9 cm) | 12% (3.4 cm) |
  | Motor strength −20% | 54% (1.0 cm) | 12% (3.7 cm) |
  | Push of 30 N for 0.1 s | 64% (0.9 cm) | 8% (3.7 cm) |
  | Action delay 40 ms | 6% (19.5 cm) | 38% (6.3 cm) |

  Success within 1 cm (median final distance). The fixed policy is more precise on the
  nominal arm and copes with mass, strength and pushes, but a 40 ms delay makes it oscillate
  (watch the video): this is the slide 18 failure. The randomized policy is less precise
  (it also sees encoder noise) but keeps working under delay.
- **Longer training (10 M steps each; fixed 20.3 min, randomized 19.4 min):**

  | Test condition | Fixed training | Randomized training |
  | --- | --- | --- |
  | Nominal model | 92% (0.9 cm) | 30% (3.2 cm) |
  | Body mass +20% | 86% (0.9 cm) | 30% (3.2 cm) |
  | Motor strength −20% | 84% (0.9 cm) | 24% (3.0 cm) |
  | Push of 30 N for 0.1 s | 92% (0.9 cm) | 36% (2.9 cm) |
  | Action delay 40 ms | 2% (21.5 cm) | 54% (1.0 cm) |

  The pattern holds: mass, strength and short pushes barely matter for this stiff servo arm,
  delay is what breaks the fixed policy. The randomized policy's deterministic success stays
  low (its sampled actions reach 82 % on the nominal arm); it needs more training to become
  precise, which is the price of randomization. Run several seeds before drawing conclusions.
- **Ant (07):** 1.5 M steps in 9.5 min (2,600 steps/s). Mean episode reward −93 → 71 and
  episode length 89 → 155 steps: clearly learning, but not yet walking well. With PPO's defaults
  Ant needs well beyond the slide's 2 M steps; a test episode walked 1.2 m before ending.
- **Ant's terminations (02):** random kicks end Ant episodes by bouncing the torso *above*
  1.0 m, not by falling: "healthy" is a height window, and an upside-down ant inside it still
  earns the survival bonus.
- **Clipping is soft (04):** after one PPO update, 12 % of the samples had a probability ratio
  outside 0.8-1.2 (range 0.6-1.5). In the Ant run SB3 logged `clip_fraction` ≈ 0.4.
- **Randomization details (05):** scaling a mass by U(0.8, 1.2) from its current value instead
  of the nominal one random-walks to 1e-6 kg after 1000 episodes. Scaling `actuator_gear` of a
  position servo by 1.1 moves its target (the shoulder settles at 0.970 instead of 1.079 rad);
  scaling `gainprm[0]` and `biasprm[1]` changes only the stiffness (sag 0.079 → 0.071 rad).
