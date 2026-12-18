# Lecture 6: Reinforcement Learning with MuJoCo
[한국어](README.ko.md)

Example code for Lecture 6. Each script matches one or more slides. Run every command from this folder (`ch06`).

## Setup and running

Tested with MuJoCo 4.1.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.14 and Python 3.12
on Windows 11. This lecture needs the `rl` extra (Gymnasium, Stable-Baselines3, TensorBoard, PyTorch).
With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --extra rl          # or: uv sync --all-extras  (the extras of every lecture)
cd ch06
uv run 01_gym_interface.py
```

- `python 01_gym_interface.py` also works once the `.venv` is activated.
- On macOS, viewer windows need `mjpython` instead of `python`, e.g. `uv run mjpython 12_friction_range.py`.
- On a Linux server without a display, set `MUJOCO_GL=egl` for the videos, e.g.
  `MUJOCO_GL=egl uv run 08_evaluate.py --no-window`.

With pip:

```bash
pip install mujoco "gymnasium[mujoco]" stable-baselines3 tensorboard torch mediapy matplotlib imageio-ffmpeg
```

Every numbered script prints its results to the terminal first and then opens its windows.
Add `--no-window` to any script to skip every window (it still saves its plots and videos).
Each script saves its plots to `outputs/` and also shows them, unless `--no-window`.
Outputs (models, logs, plots, videos, tables) go to `outputs/`.
Training scripts never render while training.

Run order: `08`, `09` and `04` (part 4) use the policies that `06` saves; `13`, `15`, `16` and `17`
use the 10 M-step policies `fixed_10m` and `dr_10m` (see `06_train_reach.py` below).

## Viewer keys

All viewer windows (scripts 01, 02, 03, 05, 06, 07, 08, 09, 12) start running and share these keys:

| Key | What it does |
|---|---|
| **Space** | pause / resume |
| **Right arrow** | one step while paused (one `env.step`, i.e. one 20 ms policy step for the arm) |
| **Backspace** | reset the episode (in 06/08/09: next episode with a new goal; in 05: new randomized parameters; in 12: tilt again) |
| Close the window | the script goes on to its next window, or ends |

- A key-help panel in the lower left lists the extra keys of each script.
- The side UI panels are hidden; Tab and Shift+Tab show them.
- In the Ant and ReachEnv viewers (01-03, 06-09), the last frame of an episode is held for a moment, then the next episode starts.

## Scripts

### `01_gym_interface.py` · slides 17, 18
**Try:** just run it; press **Space** to pause and **Right arrow** to call `step()` once and read the panel.

- The `reset`/`step` loop on Ant-v5 with a random policy.
- Action/observation sizes of the built-in envs.

**Window (viewer):** Ant under random actions, a panel with what each `step()` returns (action, parts of the
observation, reward, terminated, truncated), plots of reward and torso height with the healthy window.
**Window (plot):** action/observation sizes of the built-in envs.

### `02_ant_reward_terms.py` · slides 22, 23
**Try:** press **Enter** to switch between gentle and full random actions.

- Ant's four reward terms from `info`.
- Why episodes end.
- Terminated vs truncated for the critic and in SB3.

**Window (viewer):** live plot of the four terms and their sum per step, torso height against the healthy
window, episode sums and why the episode ended.
**Window (plot):** the terms of the 10 episodes stacked, torso height per episode.

### `03_reach_env_check.py` · slides 20, 21, 24, 32
**Try:** press **C** to switch between the random policy and a hand-written IK controller that reaches the goal.

- `check_env`, observation scales.
- Random-policy baseline (why a success-only reward stays flat).

**Window (viewer):** the ReachEnv with goal marker and hand-goal line, panel with the 17 observations,
reward and flags, distance plot with the 1 cm line.
**Window (plot):** observation scales, closest approach of the random policy.

### `04_actor_critic.py` · slides 10, 12, 13
**Try:** `--model fixed_10m` uses another trained policy for the "trained" parts (default: `fixed`;
those parts are skipped if `06_train_reach.py` has not been run).

- Actor and critic networks, sampled vs deterministic actions, advantages.
- The PPO probability ratio and clipping.
- Also judges single actions of the trained ReachEnv policy with its critic:
  delta = r + gamma V(s') - V(s) (slide 13).

**Window (plot):** the actor's Gaussians new vs trained, the action spread, ratio vs advantage with the
clip band, the critic's value along a trained episode vs the actual return.

### `05_randomization.py` · slides 26, 28-30
**Try:** press **Backspace** to draw new randomized parameters at once (each 5 s episode also draws new ones).

- What a randomized reset changes.
- The "scale from nominal" bug.
- Motor strength for position servos.
- The delay buffer, encoder noise.

**Window (viewer):** a nominal arm and four randomized arms side by side, same commands, panel with each
arm's mass, kp, delay and push (red arrow), joint-2 plot.
**Window (plot):** the compounding bug, gear vs kp, the delay buffer.

### `06_train_reach.py` · slides 32-34
**Try:** training takes minutes and opens no window; the windows open **afterwards**. In the viewer,
**D** switches between deterministic and sampled actions.

```bash
uv run 06_train_reach.py                          # fixed simulator, ~7 min  -> outputs/ppo_reach_fixed.zip
uv run 06_train_reach.py --randomize              # randomized,       ~7 min  -> outputs/ppo_reach_dr.zip
uv run 06_train_reach.py --watch --name fixed     # no training: curves + viewer of a saved run
uv run 06_train_reach.py --name fixed_10m --timesteps 10_000_000
uv run 06_train_reach.py --randomize --name dr_10m --timesteps 10_000_000   # ~20 min
uv run tensorboard --logdir outputs               # the curves of slide 33, live
```

- Train PPO on `ReachEnv` (fixed or `--randomize`), save model + curves.
- Every training script takes `--timesteps` for longer runs.

**Window:** afterwards, the learning curves (plot), then the trained policy in the viewer
(`--watch` reopens them for a saved run).

### `07_train_ant.py` · slides 32, 33
**Try:** training takes ~10 min and opens no window; the windows open **afterwards**.
`--watch` shows a saved run without training.

```bash
uv run 07_train_ant.py                     # Ant-v5, ~10 min; --timesteps 2_000_000 for a longer run
uv run 07_train_ant.py --watch             # no training: curves + viewer of outputs/ppo_ant.zip
uv run 07_train_ant.py --video             # no training: film outputs/ppo_ant.zip again
```

- The slide 32 code on Ant-v5, with curves and a video.

**Window:** afterwards, the curves, then the trained Ant in the viewer (return, distance walked,
reward and x plots).

### `08_evaluate.py` · slides 32, 33
**Try:** run `06_train_reach.py` first. In the viewer, press **D** to switch between deterministic and
sampled actions.

```bash
uv run 08_evaluate.py --model fixed        # success rate + outputs/eval_ppo_reach_fixed.mp4
```

- Load a saved policy, success rate, record a video.
- `--episodes` and `--video-episodes` set the number of test and video episodes.

**Window (viewer):** the policy live on new goals with a success counter and distance plot.

### `09_compare_dr.py` · slide 34
**Try:** needs both policies of `06_train_reach.py` (`fixed` and `--randomize`). In the viewer, keys
**1**-**5** pick the test condition (1 nominal, 2 mass, 3 motor, 4 push, 5 delay; press **5** to see the
fixed policy oscillate), **D** switches deterministic / sampled.

```bash
uv run 09_compare_dr.py                             # the slide 34 table -> outputs/compare_dr.md
uv run 09_compare_dr.py --fixed fixed_10m --dr dr_10m   # the longer-trained pair
```

- Demo: fixed vs randomized policy on nominal, heavier, weaker, pushed and delayed arms.
- `--episodes 10` for a quicker run (default 50 per cell).

**Window (plot):** success-rate bars.
**Window (viewer):** both policies side by side on the same goal, success counters per condition.

### `10_throughput.py` · slides 32, 38
**Try:** `--quick` for a fast rough run (seconds). The GPU measurement runs only if CUDA is available.

- Steps per second: DummyVecEnv vs SubprocVecEnv, PPO on CPU vs GPU.

**Window (plot):** the numbers as bar charts.

### `11_policy_gradient_basics.py` · slides 9, 11, 14
Runs in seconds: gradient noise, step size, MC vs TD.

- The ideas under PPO on a one-joint arm with a two-number linear policy.
- Three estimates of the policy gradient (whole return, reward to go, minus a baseline) and their noise.
- One batch optimized without a limit vs with PPO's clip (promised vs actual gain).
- Monte Carlo vs TD vs GAE targets with a good and a 20 % wrong critic.

**Window (plots):** gradient clouds and learning curves, promised vs actual, target histograms.

### `12_friction_range.py` · slide 27
**Try:** watch the panel for the angle at which each block slides; **Backspace** tilts again.

- The tilt test as a measurement (mu = tan of the slip angle).
- MuJoCo's friction combination (max of the two geoms, or the higher priority).
- A randomized block friction that is silently overridden.

**Window (viewer):** three blocks on a slowly tilting floor (mu 0.3, mu 0.3 with priority, mu 0.7).

### `13_discount.py` · slide 15
Runs in seconds: the horizon of gamma. The episode part needs `fixed_10m` (otherwise it is skipped).

- The discount factor: the weight of a reward k steps ahead.
- The horizon 1/(1-gamma) in steps and in seconds at 50 Hz and 500 Hz.
- The discounted returns of one trained episode.

**Window (plot):** weight against time ahead for four values of gamma.

### `14_reward_seeds.py` · slide 25
**Try:** a long run: 6 runs of 1 M steps, ~25 min on 2 cores. `--reward dense` / `--reward sparse`
split it (e.g. over two terminals), `--plot-only` redraws from the saved JSON, `--timesteps 300_000`
is quicker.

- Dense (-distance) against sparse (1 within 1 cm) reward.
- The same PPO, 1 M steps, three seeds each, tested every 250 k steps on the same 50 new goals.

**Window (plot):** success and median final distance against training steps.

### `15_robustness.py` · slide 35
**Try:** needs `fixed_10m` and `dr_10m`; ~3 min. `--episodes 20` is quicker, `--plot-only` redraws from the saved JSON.

- The two 10 M policies under a swept action delay (0-80 ms), motor strength (x0.5-1.5) and
  link masses (x0.6-1.8), 50 episodes per point.

**Window (plot):** success against each change, with the training range of the randomized policy shaded.

### `16_test_episodes.py` · slide 36
**Try:** needs `fixed_10m`; 500 goals, ~1 min.

- Wilson 95 % intervals for a success rate, 50 against 500 episodes, ten batches of 50.
- A paired sign test on the same goals.
- Which failures are goals the arm cannot reach.

**Window (plot):** intervals per condition, interval width against the number of episodes.

### `17_goal_range.py` · slide 37
**Try:** needs `fixed_10m`; ~2 min. `--goals 40` is quicker, `--plot-only` redraws from the saved JSON.

- The fixed 10 M policy on reachable goals inside and 0-30 cm outside the training cube.
- Reachability by inverse kinematics (`closest_reach` in `reach_env.py`).

**Window (plot):** success per shell, side view of the goals.

## Other files

| File | Slides | What it is |
|---|---|---|
| `reach_env.py` | 20, 21, 29, 30, 36, 37 | `ReachEnv`: the slide 20 Gymnasium env (17 observations), with domain randomization and action delay |
| `viz.py` | - | Window helpers shared by the scripts (viewer keys, text panels, live plots, side-by-side worlds) |
| `arm.xml` | 20 | A self-written 7-joint arm with position servos and an end-effector site `ee` |

## What to look for

Numbers from one run on a 24-thread desktop CPU with an RTX 5090, with other jobs running
at the same time, so the timings are rough.

- **Ant's terminations (02):** random kicks end Ant episodes by bouncing the torso *above*
  1.0 m, not by falling: "healthy" is a height window, and an upside-down ant inside it still
  earns the survival bonus.
- **Clipping is soft (04):** after one PPO update, 12 % of the samples had a probability ratio
  outside 0.8-1.2 (range 0.6-1.5). In the Ant run SB3 logged `clip_fraction` ≈ 0.4.
- **Randomization details (05):** scaling a mass by U(0.8, 1.2) from its current value instead
  of the nominal one random-walks to 1e-6 kg after 1000 episodes. Scaling `actuator_gear` of a
  position servo by 1.1 moves its target (the shoulder settles at 0.970 instead of 1.079 rad);
  scaling `gainprm[0]` and `biasprm[1]` changes only the stiffness (sag 0.079 → 0.071 rad).
- **Reach, fixed simulator (06):** 3 M steps in 6.8 min. Mean episode reward −239 → −6.0,
  success rate during training 0 → 96 %. The episode length falls from 250 to ≈ 50 steps
  (1 s to reach the goal), the action spread falls from 1.0 to 0.3, the value loss falls by 1000×.
- **Reach, randomized (06 --randomize):** 3 M steps in 6.2 min, reward −234 → −19,
  training success 0 → 56 %. Randomization makes the task harder, so learning is slower:
  the price on slide 26.
- **Ant (07):** 1.5 M steps in 9.5 min (2,600 steps/s). Mean episode reward −93 → 71 and
  episode length 89 → 155 steps: clearly learning, but not yet walking well. With PPO's defaults
  Ant needs well beyond 2 M steps; a test episode walked 1.2 m before ending.
- **Deterministic is not the same as the curve (08):** on 50 new goals the deterministic policy
  reached within 1 cm in 70 % of episodes (median final distance 0.9 cm), sampled actions in 96 %.
  The episode ends the first time the hand passes inside 1 cm; exploration noise jiggles it
  through, the mean action can settle a few millimetres outside.
- **Slide 34 demo (09), 3 M-step policies, 50 episodes per cell:**

  | Test condition | Fixed training | Randomized training |
  | --- | --- | --- |
  | Nominal model | 72% (0.9 cm) | 8% (3.2 cm) |
  | Body mass +20% | 66% (0.9 cm) | 12% (3.4 cm) |
  | Motor strength −20% | 54% (1.0 cm) | 12% (3.7 cm) |
  | Push of 30 N for 0.1 s | 64% (0.9 cm) | 8% (3.7 cm) |
  | Action delay 40 ms | 6% (19.5 cm) | 38% (6.3 cm) |

  Success within 1 cm (median final distance). The fixed policy is more precise on the
  nominal arm and copes with mass, strength and pushes, but a 40 ms delay makes it oscillate
  (watch the video): this is the slide 30 failure. The randomized policy is less precise
  (it also sees encoder noise) but keeps working under delay.
- **Longer training (09 with `--fixed fixed_10m --dr dr_10m`; 10 M steps each; fixed 20.3 min, randomized 19.4 min):**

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
- **Training is fast on the CPU (10):** PPO with 16 environments ran at 8,700 steps/s with the
  policy on the CPU and 4,300 steps/s on the GPU. The 64-64 networks are too small for the GPU
  to help. Parallel processes help when a step is expensive: Ant-v5 ran at 7,600 steps/s with
  `DummyVecEnv` and 22,300 with `SubprocVecEnv`; the cheap arm step gains nothing (≈ 31,000 both).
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
- **Discount (13):** with gamma = 0.99 a reward 1 s ahead still counts 0.61 at 50 Hz (horizon
  100 steps = 2 s); 0.9 looks only 0.2 s ahead, 0.999 20 s. The same 2 s at 500 Hz needs
  gamma = 0.99^(0.002/0.02) = 0.999. The trained reach ends after 12 steps (0.24 s).
- **Dense vs sparse (14), 1 M steps, three seeds, on a 2-core machine:** dense: success 12 / 16 / 14 %,
  median final distance 4.5 / 5.8 / 5.0 cm (from 19-24 cm at 250 k steps); sparse: 0 % in every test,
  the hand ends 62-81 cm away. At 750 k steps the dense seeds gave 6, 4 and 0 %.
- **Robustness sweeps (15), 10 M policies, 50 episodes per point:** delay 0/20/40/60/80 ms: fixed
  92/50/2/0/0 %, randomized 30/74/58/36/2 %. Motor strength x0.5-1.5: fixed 78-92 %, randomized
  10-38 %. Masses x0.6-1.8: fixed 64-92 %, randomized 8-32 %. The randomized policy is best in
  the middle of its delay range, not at the nominal 0 ms.
- **Test episodes (16), fixed 10 M policy:** first 50 goals 92 % [81, 97] nominal, 86 % [74, 93]
  with masses +20 %; 500 goals 92.6 % [90.0, 94.6] and 89.0 % [86.0, 91.5]; batches of 50: 88-100 %.
  On the same goals 29 succeed only on the nominal arm, 11 only on the heavy one (sign test
  p = 0.006). 480 of the 500 goals are reachable; 19 of the 37 nominal failures are not.
- **Goal range (17), fixed 10 M policy, 100 reachable goals per shell:** inside the training cube
  98 % (median 0.8 cm), 0-10 cm outside 55 % (1.0 cm), 10-20 cm 3 % (6.1 cm), 20-30 cm 0 % (12.7 cm).
