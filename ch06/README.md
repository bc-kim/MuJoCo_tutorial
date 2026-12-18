# Lecture 6: Reinforcement Learning with MuJoCo
[한국어](README.ko.md)

Example code for Lecture 6. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `arm.xml` | 18 | A self-written 7-joint arm with position servos and an end-effector site `ee` |
| `reach_env.py` | 18, 19, 26, 27 | `ReachEnv`: the slide 18 Gymnasium env (17 observations), with domain randomization and action delay |
| `viz.py` | - | Window helpers shared by the scripts (viewer keys, text panels, live plots, side-by-side worlds) |
| `01_gym_interface.py` | 15, 16 | The `reset`/`step` loop on Ant-v5 with a random policy; action/observation sizes of the built-in envs. **Viewer:** Ant under random actions, a panel with what each `step()` returns (action, parts of the observation, reward, terminated, truncated), plots of reward and torso height with the healthy window. **Plot:** action/observation sizes of the built-in envs |
| `02_ant_reward_terms.py` | 20, 21 | Ant's four reward terms from `info`; why episodes end; terminated vs truncated for the critic and in SB3. **Viewer:** live plot of the four terms and their sum per step, torso height against the healthy window, episode sums and why the episode ended (`Enter`: gentle / full random actions). **Plot:** the terms of the 10 episodes stacked, torso height per episode |
| `03_reach_env_check.py` | 18, 19, 22, 29 | `check_env`, observation scales, random-policy baseline (why a success-only reward stays flat). **Viewer:** the ReachEnv with goal marker and hand-goal line, panel with the 17 observations, reward and flags, distance plot with the 1 cm line (`C`: random policy / a hand-written IK controller that reaches the goal). **Plot:** observation scales, closest approach of the random policy |
| `04_actor_critic.py` | 9, 11, 12 | Actor and critic networks, sampled vs deterministic actions, advantages, the PPO probability ratio and clipping. **Plot:** the actor's Gaussians new vs trained, the action spread, ratio vs advantage with the clip band, the critic's value along a trained episode vs the actual return Also judges single actions of the trained ReachEnv policy with its critic: delta = r + gamma V(s') - V(s) (slide 12). |
| `05_randomization.py` | 23, 25-27 | What a randomized reset changes, the "scale from nominal" bug, motor strength for position servos, the delay buffer, encoder noise. **Viewer:** a nominal arm and four randomized arms side by side, same commands, panel with each arm's mass, kp, delay and push (red arrow), joint-2 plot. **Plot:** the compounding bug, gear vs kp, the delay buffer |
| `06_train_reach.py` | 29-31 | Train PPO on `ReachEnv` (fixed or `--randomize`), save model + curves. Training is headless; **afterwards** the learning curves and the trained policy in the viewer (`--watch` reopens them for a saved run) |
| `07_train_ant.py` | 29, 30 | The slide 29 code on Ant-v5, with curves and a video. **Afterwards:** curves, then the trained Ant in the viewer (return, distance walked, reward and x plots; `--watch` for a saved run) |
| `08_evaluate.py` | 29, 30 | Load a saved policy, success rate, record a video. **Viewer:** the policy live on new goals with a success counter and distance plot (`D`: deterministic / sampled) |
| `09_compare_dr.py` | 31 | Demo: fixed vs randomized policy on nominal, heavier, weaker, pushed and delayed arms. **Plot:** success-rate bars. **Viewer:** both policies side by side on the same goal, keys `1`-`5` pick the test condition, success counters per condition |
| `10_throughput.py` | 29, 32 | Steps per second: DummyVecEnv vs SubprocVecEnv, PPO on CPU vs GPU. **Plot:** the numbers as bar charts (`--quick` for a fast rough run) |
| `11_policy_gradient_basics.py` | 8, 10, 13 | The ideas under PPO on a one-joint arm with a two-number linear policy: three estimates of the policy gradient (whole return, reward to go, minus a baseline) and their noise; one batch optimized without a limit vs with PPO's clip (promised vs actual gain); Monte Carlo vs TD vs GAE targets with a good and a 20 % wrong critic. **Plots:** gradient clouds and learning curves, promised vs actual, target histograms |
| `12_friction_range.py` | 24 | The tilt test as a measurement (mu = tan of the slip angle); MuJoCo's friction combination (max of the two geoms, or the higher priority); a randomized block friction that is silently overridden. **Viewer:** three blocks on a slowly tilting floor (mu 0.3, mu 0.3 with priority, mu 0.7) |

Outputs (models, logs, plots, videos, tables) go to `outputs/`.

Every numbered script prints its results to the terminal first and then opens its windows.
Add `--no-window` to any script to skip every window (it still saves its plots and videos).
In the viewers: **Space** pauses / resumes, **Right arrow** does one step while paused,
**Backspace** resets the episode; a key-help panel in the lower left lists the extra keys.
The side UI panels are hidden; Tab and Shift+Tab show them. Training scripts never render
while training.

## Setup

Tested with MuJoCo 4.1.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.14 and Python 3.12
on Windows 11. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch06
uv run python 06_train_reach.py
```

With pip:

```bash
pip install mujoco "gymnasium[mujoco]" stable-baselines3 tensorboard torch mediapy matplotlib imageio-ffmpeg
```

## Running

```bash
python 01_gym_interface.py                 # add --no-window to any script: no windows
python 02_ant_reward_terms.py
python 03_reach_env_check.py
python 04_actor_critic.py
python 05_randomization.py
python 06_train_reach.py                   # fixed simulator, ~7 min  -> outputs/ppo_reach_fixed.zip
python 06_train_reach.py --randomize       # randomized,       ~7 min  -> outputs/ppo_reach_dr.zip
python 07_train_ant.py                     # Ant-v5, ~10 min; --timesteps 2_000_000 for a longer run
python 06_train_reach.py --watch --name fixed   # no training: curves + viewer of a saved run
python 08_evaluate.py --model fixed        # success rate + outputs/eval_ppo_reach_fixed.mp4
python 09_compare_dr.py                    # the slide 31 table -> outputs/compare_dr.md
python 10_throughput.py                    # --quick: a rough run in seconds
python 11_policy_gradient_basics.py        # seconds: gradient noise, step size, MC vs TD
python 12_friction_range.py                # tilt test and MuJoCo's friction rule
tensorboard --logdir outputs               # the curves of slide 30, live
```

Every training script takes `--timesteps` for longer runs, e.g.
`python 06_train_reach.py --randomize --name dr_10m --timesteps 10_000_000` (~20 min), then
`python 09_compare_dr.py --fixed fixed_10m --dr dr_10m`.
Each script saves its plots to `outputs/` and also shows them, unless `--no-window`.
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
  the price on slide 23.
- **Slide 31 demo (09), 3 M-step policies, 50 episodes per cell:**

  | Test condition | Fixed training | Randomized training |
  | --- | --- | --- |
  | Nominal model | 72% (0.9 cm) | 8% (3.2 cm) |
  | Body mass +20% | 66% (0.9 cm) | 12% (3.4 cm) |
  | Motor strength −20% | 54% (1.0 cm) | 12% (3.7 cm) |
  | Push of 30 N for 0.1 s | 64% (0.9 cm) | 8% (3.7 cm) |
  | Action delay 40 ms | 6% (19.5 cm) | 38% (6.3 cm) |

  Success within 1 cm (median final distance). The fixed policy is more precise on the
  nominal arm and copes with mass, strength and pushes, but a 40 ms delay makes it oscillate
  (watch the video): this is the slide 27 failure. The randomized policy is less precise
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
  Ant needs well beyond 2 M steps; a test episode walked 1.2 m before ending.
- **Ant's terminations (02):** random kicks end Ant episodes by bouncing the torso *above*
  1.0 m, not by falling: "healthy" is a height window, and an upside-down ant inside it still
  earns the survival bonus.
- **Clipping is soft (04):** after one PPO update, 12 % of the samples had a probability ratio
  outside 0.8-1.2 (range 0.6-1.5). In the Ant run SB3 logged `clip_fraction` ≈ 0.4.
- **Randomization details (05):** scaling a mass by U(0.8, 1.2) from its current value instead
  of the nominal one random-walks to 1e-6 kg after 1000 episodes. Scaling `actuator_gear` of a
  position servo by 1.1 moves its target (the shoulder settles at 0.970 instead of 1.079 rad);
  scaling `gainprm[0]` and `biasprm[1]` changes only the stiffness (sag 0.079 → 0.071 rad).
- **Policy gradient (11):** from the same 16-episode batches, the gradient's noise was 3.2× its mean
  with the whole return, 2.1× with the reward to go and 0.77× with a baseline. With the same step
  size, only the baseline version improved at every check (return −10.5 → −6.4); the others fell as
  low as −143. One batch optimized 1000 steps without a limit promised +1.23 and gave −1.19 on fresh
  episodes (ratios up to 38); with PPO's clip it promised +0.03 and gave +0.02. For the first step,
  the Monte Carlo target spread 0.37, TD 0.008 (bias +0.95 with a critic 20 % off), GAE (0.95) 0.23
  (bias +0.25).
- **Friction (12):** the tilt test recovers mu within 0.01 (0.5 slides at 26.97°, atan 0.5 = 26.57°;
  the soft contact creeps a little below the limit). On a mu 0.5 floor a mu 0.3 block slides at the
  floor's 27.0° unless the block has the higher priority (17.1°). Of 8 block mus drawn from U(0.3, 0.7),
  none below 0.5 survived with equal priority; with priority all 8 did.
