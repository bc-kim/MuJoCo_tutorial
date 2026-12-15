# Lecture 7: GPU Parallel Simulation with MJX and MuJoCo Warp

Example code for Lecture 7. Each script matches one or more slides.

Every script prints its results to the terminal first, then opens a window that shows the same idea
(a MuJoCo viewer, a matplotlib figure, or both). **`--no-window` skips all windows** (terminal and saved
files only, e.g. on a server). Training scripts open their windows only after training, so drawing never
slows the training down.

| Script | Slides | What it shows | Window (skip with `--no-window`) |
|---|---|---|---|
| `01_jax_basics.py` | 5, 6 | `jit`, `vmap`, `grad` on the pendulum energy; compile once, recompile on a new shape; `x.at[i].set(v)`; jit vs no jit for batch sizes 1 to 1 M | Matplotlib: time per call (compile vs reuse), jit vs no jit vs NumPy (log-log), `E(q)` and `jax.grad` against `9.81 sin q` |
| `02_mjx_batch_step.py` | 4, 7, 8 | `mjx.put_model`/`put_data`, a batch with randomized `qpos`, `jit(vmap(mjx.step))`, check against CPU MuJoCo; `--impl warp` for MJX's Warp back end | Viewer: the batch live, 9 robots side by side (their `qpos` copied into CPU `mjData`), gold ghost = CPU float64 robot 0; panel with throughput and the difference, torso-height plot |
| `03_mjx_slowdowns.py` | 9, 18 | Contact slots of the full Menagerie Go1 vs Playground's MJX Go1, recompiling, host copies, one exploding world (detect and reset), memory per world | Matplotlib: bar charts of A-E (steps/s, compile times, host copies, the NaN world before/after reset, MiB for 4,096 worlds) |
| `04_warp_basics.py` | 10, 11 | MuJoCo Warp from Python: 4,096 humanoids, CUDA graph capture, per-world start states, float32 vs float64 | Viewer: all worlds stepped on the GPU, 9 drawn side by side, gold ghost = CPU float64 world 0; plots of torso heights and % of all worlds fallen |
| `05_throughput.py` | 4, 12, 19 | Demo 1: steps/s from 1 to 65,536 Go1s, CPU (1 and 24 threads) vs Warp GPU vs MJX; plot and CSV | Matplotlib: log-log throughput chart with the GPU/CPU crossover and peak marked, speed-up over one CPU thread (`--max-envs 512` for a quick run) |
| `06_playground_rollout.py` | 13, 20 | Playground registry, `Go1JoystickFlatTerrain`, jit'd reset/step rollout with a random, zero or trained policy, video, vmapped batch | Viewer following the Go1 live: panel with the policy source (trained / smoke / random / zero), command and measured velocity, arrows on the robot, plots of commanded vs measured speed and yaw rate; Up/Down change the command |
| `07_train_ppo.py` | 14, 20 | Brax PPO on Go1 joystick with Playground's tuned settings; `--smoke` for a tiny CPU run | Matplotlib after training: eval reward vs steps, steps vs wall time (compile time shaded) |
| `train_go1_colab.ipynb` | 14, 20 | The full Go1 training run on a free Colab GPU (no install); download the policy into `policies/` | |
| `policies/` | 13, 17, 20 | Trained policy committed to the repository; `06` and `09` use it automatically | |
| `08_sysid.py` | 15, 16 | System identification with `least_squares` (slide code), per joint, excitation, 1,024 candidates in parallel | Viewer: 4 arms replay the same log side by side ('real', initial guess, one-value fit, per-joint fit) with parameters and live error; then matplotlib: fitted vs 'real' angles (`--no-viewer`: plot only) |
| `09_sim_to_sim.py` | 17, 20 | Run the policy in CPU MuJoCo (float64) with full collisions, low friction, pushes and delay; observation check against Playground | Viewer: the same policy in the training simulator (MJX, left) and in CPU MuJoCo (orange, right) side by side; keys 1-6 pick the CPU scenario; speed plot vs command, falls per side |
| `10_warp_torch_ppo.py` | (advanced) | GPU RL on native Windows without JAX: MuJoCo Warp physics + PyTorch PPO, cart-pole balance or `--task swingup`, all on the GPU | After training: viewer with the trained policy on 5 GPU worlds side by side (P pushes the carts), learning curve and pole angles as plots; then the matplotlib learning curve |
| `go1.py`, `policy.py` | | Helpers: load the Go1 models, load a saved PPO policy | |
| `vis.py` | | Helper for the windows: viewer keys, panels, live plots, drawing extra worlds into one viewer | |
| `warp_env.py` | | Helper for 10: batched cart-pole on MuJoCo Warp seen through zero-copy torch views (obs, reward, GPU resets, CUDA graph) | |

Viewer keys (all viewers): **Space** pause / resume, **Right arrow** one step while paused, **Backspace** reset.
A key-help panel in the bottom-left corner lists them and any script-specific keys. The side UI panels are
hidden to leave room for the overlays; Tab / Shift+Tab show them. On macOS run viewer scripts with `mjpython`.

Outputs (plots, CSV, videos, policy weights) go to `outputs/`.

## Platform support

| | MJX (JAX) | MuJoCo Warp | Playground training |
|---|---|---|---|
| **Windows (native)** | **CPU only**: JAX has no CUDA wheels for Windows | **GPU** (warp-lang ships CUDA for Windows) | `--smoke` only |
| **Linux / WSL2** | GPU with `pip install "jax[cuda12]"` (or `jax[cuda13]`) | GPU | Full run on one GPU |

- All scripts run on Windows. MJX scripts (01-03, 06, 07) use a small default batch so they finish on the CPU.
  On Linux with CUDA JAX the same code runs on the GPU; raise `--batch` to 4096 as on the slides.
- `mjx.put_model(m, impl="warp")` (MJX's Warp back end, slides 7 and 10) **works on Windows too**, but with CPU-only
  JAX it runs Warp's *CPU* kernels, not the GPU: the arrays live where JAX puts them. It needs contact
  and constraint buffer sizes (`naconmax`, `njmax`) in `put_data`.
- For real GPU numbers on Windows use MuJoCo Warp directly (04, 05).

## Training the walking policy without a Linux PC (Colab)

On native Windows JAX has no GPU, so the full PPO run of `07_train_ppo.py` would take days.
Train on a free Colab GPU instead; nothing needs to be installed:

1. Open `train_go1_colab.ipynb` in [Google Colab](https://colab.research.google.com/)
   (*File → Upload notebook*, or from GitHub once the repository is public).
2. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. About an hour on a free T4.
3. The last cell downloads `Go1JoystickFlatTerrain_params.pkl`. Put it in `ch07/policies/`.
4. On your PC, Windows included:

```bash
uv run python 06_playground_rollout.py   # the trained Go1 walking: viewer + video
uv run python 09_sim_to_sim.py           # the same policy under pushes, low friction, delay (viewer: MJX vs CPU)
```

The notebook pins the same versions as `uv.lock` (MuJoCo 4.1.0, playground 0.2.0, brax 0.14.2, JAX 0.12.1),
so the saved file loads with `policy.py`. Running the policy needs only the CPU.
Set `SMOKE = True` in the notebook for a 1-minute check that does not learn to walk.

Policy search order in `06` and `09`: `policies/` (committed), then your own full run in `outputs/`,
then the `--smoke` policy, then `random` (06) or `zero` (09).

## Setup

Tested with MuJoCo 4.1.0, mujoco-mjx 4.1.0, mujoco-warp 4.1.0, warp-lang 1.20.1, JAX 0.12.1, playground 0.2.0,
brax 0.14.2 and Python 3.12, on Windows 11 with an RTX 5090. With [uv](https://docs.astral.sh/uv/), from the
repository root:

```bash
uv sync --all-extras
cd ch07
uv run python 05_throughput.py
```

Linux / WSL2 GPU: also install CUDA JAX into the same environment, e.g. `uv pip install "jax[cuda12]"`.

The first `registry.load` of a Playground environment downloads MuJoCo Menagerie (about a minute).
The first MuJoCo Warp step of a new model compiles GPU kernels (10-25 s); they are cached on disk.

## Running

```bash
python 01_jax_basics.py
python 02_mjx_batch_step.py                # --impl warp, --batch 4096 on a GPU
python 03_mjx_slowdowns.py                 # --skip-full skips the slow full model
python 04_warp_basics.py                   # NVIDIA GPU
python 05_throughput.py                    # Demo 1, about 1-2 minutes
python 06_playground_rollout.py            # --policy zero | random | outputs/<...>_params.pkl
python 07_train_ppo.py --smoke             # Windows / CPU: pipeline check, ~1 minute
python 07_train_ppo.py                     # Linux GPU: the full 200 M-step run
python 08_sysid.py
python 09_sim_to_sim.py                    # trained policy if present (search order above)
```

Add `--no-window` to any of them for terminal output and saved files only. The old `--show` flag of
05, 07, 08 and 10 is still accepted; showing the window is now the default.

Linux server without a display: `MUJOCO_GL=egl python 06_playground_rollout.py --no-window` (also 09).

## What to look for

Numbers below are from one machine (24-thread Intel CPU, RTX 5090) while other jobs were running, so treat
them as rough; run twice before quoting.

**Demo 1, throughput (05)**: Playground's Go1, random actions, total physics steps per second.

| Environments | CPU, 1 thread | CPU, 24 threads | MuJoCo Warp, RTX 5090 | MJX (JAX on CPU) |
|---:|---:|---:|---:|---:|
| 1 | 107,000 | 83,000 | 4,100 | 120 |
| 64 | 142,000 | 1,600,000 | 270,000 | 6,000 |
| 512 | 132,000 | 1,940,000 | 1,850,000 | 8,300 |
| 4,096 | 132,000 | 2,120,000 | 8,380,000 | 7,100 |
| 16,384 | 114,000 | 2,130,000 | 14,600,000 | - |
| 65,536 | 111,000 | 1,940,000 | 14,300,000 | - |

- One environment: the GPU is about 25x **slower** than one CPU core (slide 4, first row).
- The GPU overtakes all 24 CPU threads at about 512 environments and levels off near 15 M steps/s
  from 16k environments: about 16 hours of robot time per second of wall time.
- First call, not in the table: Warp kernel compile 12 s (first run of a model, then cached); MJX jit 2-4 s
  per batch size on the CPU.
- MJX on a Windows CPU is far below CPU MuJoCo. That column is the point of the platform table above, not
  a property of MJX on a GPU.

**MJX (02, 03)**
- `jit(vmap(mjx.step))` with 64 Go1s on the CPU: about 12,000 steps/s; world 0 agrees with CPU MuJoCo to
  about 1e-5 after 1,000 steps (float32 vs float64).
- Contacts (slide 9): the Menagerie Go1 has 43 collision geoms and 1,112 contact slots per world; Playground's
  MJX Go1 has 5 geoms (four sphere feet and the floor) and 4 slots. MJX steps it 400-1,000x faster
  (about 9 vs 3,000-12,000 steps/s).
- A new batch size compiles again (3 s); the same size reuses the compiled code (6 ms).
- One exploding world stays in its own row (physics worlds are independent) but turns the batch mean into NaN.

**MuJoCo Warp (04)**: 4,096 humanoids, 1,000 steps: about 0.7-1.3 M steps/s with a plain loop, 7-12 M
steps/s with a CUDA graph (5-10x). World 0 matches CPU MuJoCo to about 1e-6.

**Playground (06, 07)**: the random policy falls within about 1 s; the zero policy stands.
`--smoke` training (16 envs, 20k steps) takes about 1 minute on the CPU and does not learn to walk; it only
checks the pipeline and saves weights that 06 and 09 can load.

**System identification (08)**: per-joint fit recovers all six values to within 0.1 % (RMS error 1 mrad,
equal to the noise). The slide's version (one value for all joints) cannot fit both joints (60 mrad).
A slow sine determines the armature about 7x less precisely than sweeps and steps. 1,024 candidate
parameter sets on 24 threads with `mujoco.rollout`: 0.3 s instead of about 5 s.

**Sim-to-sim (09)**: our NumPy observation matches Playground's to 1e-5. With the smoke or zero policy the
robot survives the nominal, full-collision, low-friction and delay runs only because it stands still, and
falls under pushes. A trained policy must survive every row and track the commanded speed.

## Advanced: GPU RL on native Windows (Warp + PyTorch)

`10_warp_torch_ppo.py` builds the loop that Playground and Isaac Lab hide, from parts that all have CUDA on
native Windows: MuJoCo Warp for physics and PyTorch for the policy and the PPO update (no JAX).

```
mjw.step x 2 (one CUDA graph, 4,096 worlds)
  -> wp.to_torch(d.qpos), wp.to_torch(d.qvel)    zero-copy views: obs, reward, termination, resets as torch ops
  -> policy MLP (torch)                          Gaussian actions
  -> ctrl_view.copy_(action)                     writes straight into d.ctrl
  ... 32 steps, then GAE + clipped PPO update on the same GPU
```

```bash
uv run --all-extras python 10_warp_torch_ppo.py                  # cart-pole balance
uv run --all-extras python 10_warp_torch_ppo.py --task swingup   # swing up from hanging, then balance
uv run --all-extras python 10_warp_torch_ppo.py --envs 16384 --iterations 30
```

Outputs: `outputs/warp_ppo_<task>.pt` (weights + observation statistics), `_reward.png`, `.mp4` (world 0,
rendered with CPU MuJoCo from the GPU qpos). After training a viewer shows the trained policy live on 5 of the
GPU worlds (P pushes the carts), then the learning curve opens. Flags: `--envs`, `--iterations`, `--rollout`,
`--seed`, `--device`, `--no-window`.

Numbers from the RTX 5090 (other jobs may have been using the machine; run twice before quoting):

| | balance (default) | swing-up |
|---|---:|---:|
| Physics only, CUDA graph, 4,096 worlds | 12-13 M env steps/s (25 M `mj_step`/s) | same |
| Rollout (policy + physics + resets) | 1.8 M env steps/s | 1.7 M env steps/s |
| Full training loop incl. PPO update | 380,000 env steps/s | 380,000 env steps/s |
| Training | 100 iterations, 13 M steps, 34 s | 150 iterations, 20 M steps, 52 s |
| Mean episode return (max 500) | 22 -> 500 (reaches 500 at about 7 M steps) | 0 -> 428 |
| Deterministic evaluation, 4,096 worlds | all balance 10 s | all swing up and stay upright |

- First run of a new machine: Warp compiles the kernels in about 16 s (then cached); the whole balance run
  took 53 s cold and 36 s warm.
- The PPO update, not the physics, is the bottleneck: it is many small kernel launches. With
  `--envs 16384` the full loop runs at 1.4 M env steps/s (physics 41 M env steps/s) and balance is solved in
  30 iterations (11 s).
- Swing-up has no failure termination, only the time limit, and the rail has end stops (a joint limit).
  With "episode ends when the cart leaves the rail" PPO learns to crash on purpose after 40 steps: while
  the pole hangs the reward is near 0, so ending the episode costs nothing. Reward design matters.
- The joint limit costs physics speed: without it (no constraints at all) the same graph ran at 18 M env
  steps/s.
