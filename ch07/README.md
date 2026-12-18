# Lecture 7: GPU Parallel Simulation with MJX and MuJoCo Warp
[한국어](README.ko.md)

Example code for Lecture 7. Each script matches one or more slides.

Every script prints its results to the terminal first, then opens a window that shows the same idea
(a MuJoCo viewer, a matplotlib figure, or both). **`--no-window` skips all windows** (terminal and saved
files only, e.g. on a server). Training scripts open their windows only after training, so drawing never
slows the training down.

| Script | Slides | What it shows | Window (skip with `--no-window`) |
|---|---|---|---|
| `01_jax_basics.py` | 9, 10 | `jit`, `vmap`, `grad` on the pendulum energy; compile once, recompile on a new shape; `x.at[i].set(v)`; jit vs no jit for batch sizes 1 to 1 M | Matplotlib: time per call (compile vs reuse), jit vs no jit vs NumPy (log-log), `E(q)` and `jax.grad` against `9.81 sin q` |
| `12_jit_control_flow.py` | 11 | Inside `jit`: an `if` on a value fails (`jnp.where`, `lax.cond` instead, also under `vmap`); static arguments compile again for every value; a Python loop is unrolled (compile time vs `lax.fori_loop`) | Matplotlib: compile time against loop length, Python loop vs `lax.fori_loop` (log-log) |
| `16_compile_cost.py` | 12 | The first call of the batched Go1 step split into trace, lower and compile, each in a fresh process; the persistent compilation cache (`outputs/jax_cache/`) | Matplotlib: seconds before the first step, no cache / cold cache / warm cache |
| `02_mjx_batch_step.py` | 7, 13, 14 | `mjx.put_model`/`put_data`, a batch with randomized `qpos`, `jit(vmap(mjx.step))`, check against CPU MuJoCo; `--impl warp` for MJX's Warp back end | Viewer: the batch live, 9 robots side by side (their `qpos` copied into CPU `mjData`), gold ghost = CPU float64 robot 0; panel with throughput and the difference, torso-height plot |
| `13_mjx_randomize.py` | 15 | Domain randomization on the device: `geom_friction` gets a world axis (256 frictions), `vmap` with `in_axes` maps model and data together; checked against Coulomb `v0² / (2 mu g)` | Matplotlib: slide distance against friction, one dot per world, Coulomb curve |
| `03_mjx_slowdowns.py` | 8, 16, 34 | Contact slots of the full Menagerie Go1 vs Playground's MJX Go1, recompiling, host copies, one exploding world (detect and reset), memory per world | Matplotlib: bar charts of A-E (steps/s, compile times, host copies, the NaN world before/after reset, MiB for 4,096 worlds) |
| `15_mjx_grad.py` | 17, 18 | `jax.grad` through 250 `mjx.step` calls tunes a throw (checked against finite differences); a wall makes the gradient wrong (`jax.jacfwd`, since the contact solver loops) | Matplotlib: miss distance per gradient step; end point against launch speed with the gradients drawn as slopes |
| `04_warp_basics.py` | 19, 20 | MuJoCo Warp from Python: 4,096 humanoids, CUDA graph capture, per-world start states, float32 vs float64 | Viewer: all worlds stepped on the GPU, 9 drawn side by side, gold ghost = CPU float64 world 0; plots of torso heights and % of all worlds fallen |
| `17_float32_chaos.py` | 21 | Double pendulum: CPU float64, CPU float64 started 1e-9 rad off, MJX float32; when they part, and the energy; writes `outputs/float32_chaos.mp4` | Matplotlib: angle difference from the float64 run (log), energy against time |
| `05_throughput.py` | 7, 8, 22, 36 | Demo 1: steps/s from 1 to 65,536 Go1s, CPU (1 and 24 threads) vs Warp GPU vs MJX; plot and CSV | Matplotlib: log-log throughput chart with the GPU/CPU crossover and peak marked, speed-up over one CPU thread (`--max-envs 512` for a quick run) |
| `06_playground_rollout.py` | 24, 37 | Playground registry, `Go1JoystickFlatTerrain`, jit'd reset/step rollout with a random, zero or trained policy, video, vmapped batch | Viewer following the Go1 live: panel with the policy source (trained / smoke / random / zero), command and measured velocity, arrows on the robot, plots of commanded vs measured speed and yaw rate; Up/Down change the command |
| `14_auto_reset.py` | 25 | 1,024 cart-poles reset with a mask inside one compiled scan, against copying to NumPy every step | Matplotlib: episode lengths, when each of the first 40 worlds reset |
| `07_train_ppo.py` | 26, 37 | Brax PPO on Go1 joystick with Playground's tuned settings; `--smoke` for a tiny CPU run | Matplotlib after training: eval reward vs steps, steps vs wall time (compile time shaded) |
| `train_go1_colab.ipynb` | 26, 37 | The full Go1 training run on a free Colab GPU (no install); download the policy into `policies/` | |
| `policies/` | 24, 33, 37 | Trained policy committed to the repository; `06` and `09` use it automatically | |
| `19_ppo_budget.py` | 27, 39 | One PPO iteration of Playground's Go1 in numbers (transitions, minibatches, gradient steps, robot time); draws where the training time goes from the Demo 3 numbers below | Matplotlib: time per million env steps, physics / policy + resets / PPO update |
| `08_sysid.py` | 30, 31 | System identification with `least_squares` (slide code), per joint, excitation, 1,024 candidates in parallel | Viewer: 4 arms replay the same log side by side ('real', initial guess, one-value fit, per-joint fit) with parameters and live error; then matplotlib: fitted vs 'real' angles (`--no-viewer`: plot only) |
| `18_delay_id.py` | 32 | A 20 ms command delay in a simulated stand-in joint: fitting damping without it, then sweeping the model's delay | Matplotlib: the step response with both fits, RMS error against the model's delay |
| `09_sim_to_sim.py` | 33, 37 | Run the policy in CPU MuJoCo (float64) with full collisions, low friction, pushes and delay; observation check against Playground | Viewer: the same policy in the training simulator (MJX, left) and in CPU MuJoCo (orange, right) side by side; keys 1-6 pick the CPU scenario; speed plot vs command, falls per side |
| `11_contact_gap.py` | 28, 29 | A finger pushes a tall box: 1 mm of push height (39 vs 41 mm) or 10 % of friction flips sliding into tipping (h* = w / 2mu); then sim vs 20 simulated stand-in "real" trials measured by outcome, trajectory and force, and mu recovered from the force; writes `outputs/contact_gap.mp4` and `contact_gap.png` | Viewer: the three pushes of the video side by side at half speed, panel with outcome, tilt and push force, live tilt plot |
| `10_warp_torch_ppo.py` | 38 | GPU RL on native Windows without JAX: MuJoCo Warp physics + PyTorch PPO, cart-pole balance or `--task swingup`, all on the GPU | After training: viewer with the trained policy on 5 GPU worlds side by side (P pushes the carts), learning curve and pole angles as plots; then the matplotlib learning curve |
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
- `mjx.put_model(m, impl="warp")` (MJX's Warp back end, slides 13 and 19) **works on Windows too**, but with CPU-only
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
python 11_contact_gap.py                   # CPU only: push height, friction, three gap measures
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
| 1 | 141,920 | 98,101 | 4,329 | 127 |
| 64 | 112,251 | 1,679,592 | 276,661 | 6,034 |
| 512 | 111,041 | 2,133,670 | 1,934,197 | 7,655 |
| 4,096 | 123,780 | 2,188,544 | 9,171,022 | 8,656 |
| 16,384 | 112,128 | 2,155,129 | 15,194,775 | - |
| 65,536 | 112,986 | 2,196,876 | 14,035,423 | - |

(The last run, `outputs/throughput.csv`, as on slides 7, 22 and 36; an earlier run differed by up to 25 %.)

- One environment: the GPU is about 33x **slower** than one CPU core (slide 7).
- The GPU overtakes all 24 CPU threads between 512 and 4,096 environments and levels off near 15 M steps/s
  from 16k environments: about 17 hours of robot time per second of wall time.
- First call, not in the table: Warp kernel compile 12 s (first run of a model, then cached); MJX jit 2-4 s
  per batch size on the CPU.
- MJX on a Windows CPU is far below CPU MuJoCo. That column is the point of the platform table above, not
  a property of MJX on a GPU.

**MJX (02, 03)**
- `jit(vmap(mjx.step))` with 64 Go1s on the CPU: about 12,000 steps/s; world 0 agrees with CPU MuJoCo to
  about 1e-5 after 1,000 steps (float32 vs float64).
- Contacts (slide 16): the Menagerie Go1 has 43 collision geoms and 1,112 contact slots per world; Playground's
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
- **Contact gap (11, CPU only):** a 40 × 40 × 120 mm box pushed at 50 mm/s slides when pushed at
  30-40 mm and tips at 41 mm and above (theory h* = w / 2mu = 40 mm for mu 0.5); at 38 mm, mu 0.55
  tips it. In free space the same 1 mm moves the finger 1 mm. Against 20 stand-in "real" trials
  (height 38 ± 1 mm, mu 0.45-0.6) the simulator's outcome matched 11 of 20; the sliding force
  (0.881 N sim, 0.866 ± 0.072 N "real") recovers each trial's mu within 0.04 when calibrated
  through the simulator (F / mg alone reads 0.45 for mu 0.5: MuJoCo's soft friction slides below mu N).

**Inside jit (12, 16)**: `jit(reset_python)` raises `TracerBoolConversionError`; with `jnp.where` 1,365 of
4,096 test worlds reset in about 15 µs. A static `h_fall` compiles again for every new value (25-46 ms), an
array argument once. A 3,000-step Python loop takes 24 s to compile, `lax.fori_loop` 0.09 s, with the same
result. Go1 with 256 worlds: trace 1.9 s, lower 0.5 s, compile 7.6 s; with a warm persistent cache the
compile takes 0.3 s (0.7 MB on disk), and tracing and lowering still run.

**Randomized worlds (13)**: 256 frictions in one compiled step (5 s to compile, about 9,600 world-steps/s on
the CPU). Below mu 0.75 every box slides the Coulomb distance within 0.6 %; 41 boxes with mu ≥ 0.76 tip onto
the next face instead.

**Gradients (15)**: `jax.grad` (-0.700, 0, -1.031) vs finite differences (-0.699, 0, -1.032); loss and
gradient cost 7.5x the loss alone; 32 descent steps take the miss from 1,246 mm to 0.99 mm. With the wall:
slope +1 before contact, then the gradient says -1.9 s at 0.8 m/s while the curve's slope is -0.11 s.

**float32 (17)**: MJX float32 leaves CPU float64 by 0.1 rad after 4.4 s, the float64 run started 1e-9 rad off
after 7.8 s; the energy (22.56 J) drifts 1.4e-4 J in float32 and 5e-5 J in float64.

**Auto-reset (14)**: 37,060 episodes of 0.17-2.40 s in 20 s of simulated time; 3.3 ms per step for all 1,024
worlds on the device, 35 ms with a copy to NumPy every step (10.6x).

**PPO budget (19)**: 8,192 envs × 20 steps = 163,840 transitions per iteration, 128 gradient steps, 1,221
iterations, 1.0 billion physics steps (46 days of robot time).

**Delay (18)**: without a delay in the model, damping fits to 0.77 (true 0.40) with 98 mrad RMS; the sweep finds
20 ms exactly (0.99 mrad, the noise level), and damping 0.400.

## Demo 3 (slide 38): GPU RL on native Windows (Warp + PyTorch)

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
