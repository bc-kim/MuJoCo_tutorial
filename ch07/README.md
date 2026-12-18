# Lecture 7: GPU Parallel Simulation with MJX and MuJoCo Warp
[한국어](README.ko.md)

Example code for Lecture 7. Each script matches one or more slides. Run every command from this folder (`ch07`).

Every script prints its results to the terminal first, then opens a window that shows the same idea
(a MuJoCo viewer, a matplotlib figure, or both). **`--no-window` skips all windows** (terminal and saved
files only, e.g. on a server). Training scripts open their windows only after training, so drawing never
slows the training down. Outputs (plots, CSV, videos, policy weights) go to `outputs/`.

## Setup and running

Tested with MuJoCo 4.1.0, mujoco-mjx 4.1.0, mujoco-warp 4.1.0, warp-lang 1.20.1, JAX 0.12.1, playground 0.2.0,
brax 0.14.2 and Python 3.12, on Windows 11 with an RTX 5090. With [uv](https://docs.astral.sh/uv/), from the
repository root:

```bash
uv sync --extra gpu          # JAX, MJX, MuJoCo Warp, Playground (all scripts except 10)
uv sync --all-extras         # everything, also PyTorch for 10_warp_torch_ppo.py (the tested setup)
cd ch07
uv run 05_throughput.py
```

- Run each script with `uv run 01_jax_basics.py` and so on. `python 01_jax_basics.py` also works when the
  `.venv` is activated.
- macOS: run the viewer scripts with `mjpython` instead of `python` (e.g. `uv run mjpython 11_contact_gap.py`).
- Linux / WSL2 GPU: also install CUDA JAX into the same environment, e.g. `uv pip install "jax[cuda12]"`.
- Linux server without a display: `MUJOCO_GL=egl uv run 06_playground_rollout.py --no-window` (also 09).
- The first `registry.load` of a Playground environment downloads MuJoCo Menagerie (about a minute).
- The first MuJoCo Warp step of a new model compiles GPU kernels (10-25 s); they are cached on disk.
- The old `--show` flag of 05, 07, 08 and 10 is still accepted; showing the window is now the default.

Quick reference:

```bash
uv run 01_jax_basics.py
uv run 02_mjx_batch_step.py                # --impl warp, --batch 4096 on a GPU
uv run 03_mjx_slowdowns.py                 # --skip-full skips the slow full model
uv run 04_warp_basics.py                   # NVIDIA GPU
uv run 05_throughput.py                    # Demo 1, about 1-2 minutes
uv run 06_playground_rollout.py            # --policy zero | random | outputs/<...>_params.pkl
uv run 07_train_ppo.py --smoke             # Windows / CPU: pipeline check, ~1 minute
uv run 07_train_ppo.py                     # Linux GPU: the full 200 M-step run
uv run 08_sysid.py
uv run 09_sim_to_sim.py                    # trained policy if present (search order below)
uv run 11_contact_gap.py                   # CPU only: push height, friction, three gap measures
```

Add `--no-window` to any of them for terminal output and saved files only.

### Platform support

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

## Viewer keys

All viewer windows (02, 04, 06, 08, 09, 10, 11) share these keys (`vis.py`). Every viewer starts **running**,
not paused.

| Key | Action |
|---|---|
| **Space** | pause / resume |
| **Right arrow** | one step while paused (06, 09, 10: one control step; 08: 10 ms of the log) |
| **Backspace** | reset (what it resets is listed per script below) |

- A key-help panel in the bottom-left corner lists these keys and any script-specific keys.
- The side UI panels are hidden to leave room for the overlays; Tab / Shift+Tab show them.
- Closing the viewer window continues the script: 08 and 10 then open their matplotlib window; 02, 04, 06, 09
  and 11 end.

## Scripts

### `01_jax_basics.py` · slides 9, 10
**Try:** just run it; close the matplotlib window to end.

- `jit`, `vmap`, `grad` on the pendulum energy.
- Compile once, recompile on a new shape; `x.at[i].set(v)`.
- jit vs no jit for batch sizes 1 to 1 M.

**Window:** matplotlib: time per call (compile vs reuse), jit vs no jit vs NumPy (log-log), `E(q)` and `jax.grad`
against `9.81 sin q`. Also saved to `outputs/jax_basics.png`.

### `02_mjx_batch_step.py` · slides 7, 13, 14
**Try:** the viewer opens running; Space pauses, Right arrow steps once, Backspace restarts the batch.
Options: `--impl warp` (MJX's Warp back end), `--batch 4096` (Linux GPU), `--full` (Menagerie Go1, about
1,000x slower in MJX).

- `mjx.put_model`/`put_data`, a batch with randomized `qpos`, `jit(vmap(mjx.step))`.
- Check against CPU MuJoCo.

**Window:** viewer: the batch live, 9 robots side by side (their `qpos` copied into CPU `mjData`), gold ghost =
CPU float64 robot 0; panel with throughput and the difference, torso-height plot.

### `03_mjx_slowdowns.py` · slides 8, 16, 34
**Try:** `--skip-full` skips the slow full model.

- Contact slots of the full Menagerie Go1 vs Playground's MJX Go1.
- Recompiling, host copies.
- One exploding world (detect and reset).
- Memory per world.

**Window:** matplotlib: bar charts of A-E (steps/s, compile times, host copies, the NaN world before/after reset,
MiB for 4,096 worlds). Also saved to `outputs/mjx_slowdowns.png`.

### `04_warp_basics.py` · slides 19, 20
**Try:** needs an NVIDIA GPU (without one Warp falls back to its CPU device and is slow). The viewer opens
running; Backspace draws new random start states. `--nworld 16384` for more worlds.

- MuJoCo Warp from Python: 4,096 humanoids.
- CUDA graph capture, per-world start states.
- float32 vs float64.

**Window:** viewer: all worlds stepped on the GPU, 9 drawn side by side, gold ghost = CPU float64 world 0; plots
of torso heights and % of all worlds fallen.

### `05_throughput.py` · slides 7, 8, 22, 36
**Try:** the full run takes about 1-2 minutes and the window opens only after all measurements.
`--max-envs 512` for a quick run, `--no-mjx` skips the slow MJX-on-CPU column.

- Demo 1: steps/s from 1 to 65,536 Go1s.
- CPU (1 and 24 threads) vs Warp GPU vs MJX.
- Plot and CSV (`outputs/throughput.png`, `outputs/throughput.csv`).

**Window:** matplotlib: log-log throughput chart with the GPU/CPU crossover and peak marked, speed-up over one
CPU thread.

### `06_playground_rollout.py` · slides 24, 37
**Try:** **Up / Down arrows** change the forward command (±0.25 m/s per press). Backspace resets the robot (a
fallen robot is reset automatically). `--policy zero | random | outputs/<...>_params.pkl` picks the policy;
default: the trained policy if present (search order in the Colab section). Close the viewer to exit.

- Playground registry, `Go1JoystickFlatTerrain`.
- jit'd reset/step rollout with a random, zero or trained policy, video (`outputs/playground_go1_<policy>.mp4`).
- vmapped batch.

**Window:** viewer following the Go1 live: panel with the policy source (trained / smoke / random / zero),
command and measured velocity, arrows on the robot (white command, green measured), plots of commanded vs
measured speed and yaw rate.

### `07_train_ppo.py` · slides 26, 37
**Try:** on Windows / CPU run `uv run 07_train_ppo.py --smoke` (~1 minute). Without `--smoke` it is the full
200 M-step run for a Linux GPU (`--timesteps 20000000` for a shorter one).

- Brax PPO on Go1 joystick with Playground's tuned settings.
- `--smoke` for a tiny CPU run.
- Saves `outputs/<env>_params.pkl` (for 06 and 09) and `outputs/<env>_reward.png`.

**Window:** matplotlib after training: eval reward vs steps, steps vs wall time (compile time shaded).

### `08_sysid.py` · slides 30, 31
**Try:** the viewer replays the log once at real speed; **Backspace replays the log**, Right arrow (while
paused) steps 10 ms of the log. Close the viewer to see the plot. `--no-viewer`: plot only.

- System identification with `least_squares` (slide code).
- Per joint, excitation.
- 1,024 candidates in parallel.

**Window:** viewer: 4 arms replay the same log side by side ('real', initial guess, one-value fit, per-joint fit)
with parameters and live error; then matplotlib: fitted vs 'real' angles (also saved to `outputs/sysid.png`).

### `09_sim_to_sim.py` · slides 33, 37
**Try:** **keys 1-6** pick the scenario of the right (CPU) robot; the viewer starts with 6 (all of the above).
Backspace resets both robots (a robot that falls is reset on its own). `--policy zero` or `--policy PATH`
picks the policy.

- Run the policy in CPU MuJoCo (float64) with full collisions, low friction, pushes and delay.
- Observation check against Playground.
- Saves a video of the "all of the above" scenario (`outputs/sim_to_sim_<policy>.mp4`).

**Window:** viewer: the same policy in the training simulator (MJX, left) and in CPU MuJoCo (orange, right) side
by side; speed plot vs command, falls per side.

### `10_warp_torch_ppo.py` · slide 38 (Demo 3)
**Try:** needs PyTorch (`uv sync --all-extras`, or run with `uv run --all-extras`). Training runs first (well
under a minute on the RTX 5090); then in the viewer **P pushes the carts**, Backspace resets all worlds. Close
the viewer to see the learning curve.

```bash
uv run --all-extras 10_warp_torch_ppo.py                  # cart-pole balance
uv run --all-extras 10_warp_torch_ppo.py --task swingup   # swing up from hanging, then balance
uv run --all-extras 10_warp_torch_ppo.py --envs 16384 --iterations 30
```

- GPU RL on native Windows without JAX: MuJoCo Warp physics + PyTorch PPO, cart-pole balance or
  `--task swingup`, all on the GPU.
- It builds the loop that Playground and Isaac Lab hide, from parts that all have CUDA on native Windows:
  MuJoCo Warp for physics and PyTorch for the policy and the PPO update (no JAX).

```
mjw.step x 2 (one CUDA graph, 4,096 worlds)
  -> wp.to_torch(d.qpos), wp.to_torch(d.qvel)    zero-copy views: obs, reward, termination, resets as torch ops
  -> policy MLP (torch)                          Gaussian actions
  -> ctrl_view.copy_(action)                     writes straight into d.ctrl
  ... 32 steps, then GAE + clipped PPO update on the same GPU
```

- Outputs: `outputs/warp_ppo_<task>.pt` (weights + observation statistics), `_reward.png`, `.mp4` (world 0,
  rendered with CPU MuJoCo from the GPU qpos).
- Flags: `--envs`, `--iterations`, `--rollout`, `--seed`, `--device`, `--no-window`.

**Window:** after training: viewer with the trained policy live on 5 GPU worlds side by side (P pushes the
carts), learning curve and pole angles as plots; then the matplotlib learning curve.

### `11_contact_gap.py` · slides 28, 29
**Try:** CPU only. The viewer plays the three pushes once at half speed; **Backspace replays** them.
`--no-video` skips writing the video.

- A finger pushes a tall box: 1 mm of push height (39 vs 41 mm) or 10 % of friction flips sliding into tipping
  (h* = w / 2mu).
- Then sim vs 20 simulated stand-in "real" trials measured by outcome, trajectory and force, and mu recovered
  from the force.
- Writes `outputs/contact_gap.mp4` and `contact_gap.png`.

**Window:** viewer: the three pushes of the video side by side at half speed, panel with outcome, tilt and push
force, live tilt plot.

### `12_jit_control_flow.py` · slide 11
**Try:** just run it; close the plot window to end.

- Inside `jit`: an `if` on a value fails (`jnp.where`, `lax.cond` instead, also under `vmap`).
- Static arguments compile again for every value.
- A Python loop is unrolled (compile time vs `lax.fori_loop`).

**Window:** matplotlib: compile time against loop length, Python loop vs `lax.fori_loop` (log-log). Also saved to
`outputs/jit_control_flow.png`.

### `13_mjx_randomize.py` · slide 15
**Try:** just run it; close the plot window to end.

- Domain randomization on the device: `geom_friction` gets a world axis (256 frictions).
- `vmap` with `in_axes` maps model and data together.
- Checked against Coulomb `v0² / (2 mu g)`.

**Window:** matplotlib: slide distance against friction, one dot per world, Coulomb curve. Also saved to
`outputs/mjx_randomize.png`.

### `14_auto_reset.py` · slide 25
**Try:** just run it; close the plot window to end.

- 1,024 cart-poles reset with a mask inside one compiled scan.
- Compared with copying to NumPy every step.

**Window:** matplotlib: episode lengths, when each of the first 40 worlds reset. Also saved to
`outputs/auto_reset.png`.

### `15_mjx_grad.py` · slides 17, 18
**Try:** just run it; close the plot window to end.

- `jax.grad` through 250 `mjx.step` calls tunes a throw (checked against finite differences).
- A wall makes the gradient wrong (`jax.jacfwd`, since the contact solver loops).

**Window:** matplotlib: miss distance per gradient step; end point against launch speed with the gradients drawn
as slopes. Also saved to `outputs/mjx_grad.png`.

### `16_compile_cost.py` · slide 12
**Try:** just run it; each measurement starts a fresh Python process, so it takes a while before the plot.

- The first call of the batched Go1 step split into trace, lower and compile, each in a fresh process.
- The persistent compilation cache (`outputs/jax_cache/`).

**Window:** matplotlib: seconds before the first step, no cache / cold cache / warm cache. Also saved to
`outputs/compile_cost.png`.

### `17_float32_chaos.py` · slide 21
**Try:** just run it; close the plot window to end.

- Double pendulum: CPU float64, CPU float64 started 1e-9 rad off, MJX float32.
- When they part, and the energy.
- Writes `outputs/float32_chaos.mp4` (and `float32_chaos.png`).

**Window:** matplotlib: angle difference from the float64 run (log), energy against time.

### `18_delay_id.py` · slide 32
**Try:** just run it; close the plot window to end.

- A 20 ms command delay in a simulated stand-in joint.
- Fitting damping without it, then sweeping the model's delay.

**Window:** matplotlib: the step response with both fits, RMS error against the model's delay. Also saved to
`outputs/delay_id.png`.

### `19_ppo_budget.py` · slides 27, 39
**Try:** just run it; no training and no GPU needed.

- One PPO iteration of Playground's Go1 in numbers (transitions, minibatches, gradient steps, robot time).
- Draws where the training time goes from the Demo 3 numbers below (10).

**Window:** matplotlib: time per million env steps, physics / policy + resets / PPO update. Also saved to
`outputs/training_time_split.png`.

## Other files

| File | Slides | What it is |
|---|---|---|
| `go1.py`, `policy.py` | | Helpers: load the Go1 models, load a saved PPO policy |
| `vis.py` | | Helper for the windows: viewer keys, panels, live plots, drawing extra worlds into one viewer |
| `warp_env.py` | | Helper for 10: batched cart-pole on MuJoCo Warp seen through zero-copy torch views (obs, reward, GPU resets, CUDA graph) |
| `train_go1_colab.ipynb` | 26, 37 | The full Go1 training run on a free Colab GPU (no install); download the policy into `policies/` |
| `policies/` | 24, 33, 37 | Trained policy committed to the repository; `06` and `09` use it automatically |

The models come from packages (Playground's Go1, MuJoCo Menagerie, the humanoid of mujoco-warp) or are built in
the scripts; there are no XML files in this folder.

## Training the walking policy without a Linux PC (Colab)

On native Windows JAX has no GPU, so the full PPO run of `07_train_ppo.py` would take days.
Train on a free Colab GPU instead; nothing needs to be installed:

1. Open `train_go1_colab.ipynb` in [Google Colab](https://colab.research.google.com/)
   (*File → Upload notebook*, or from GitHub once the repository is public).
2. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. About an hour on a free T4.
3. The last cell downloads `Go1JoystickFlatTerrain_params.pkl`. Put it in `ch07/policies/`.
4. On your PC, Windows included:

```bash
uv run 06_playground_rollout.py   # the trained Go1 walking: viewer + video
uv run 09_sim_to_sim.py           # the same policy under pushes, low friction, delay (viewer: MJX vs CPU)
```

The notebook pins the same versions as `uv.lock` (MuJoCo 4.1.0, playground 0.2.0, brax 0.14.2, JAX 0.12.1),
so the saved file loads with `policy.py`. Running the policy needs only the CPU.
Set `SMOKE = True` in the notebook for a 1-minute check that does not learn to walk.

Policy search order in `06` and `09`: `policies/` (committed), then your own full run in `outputs/`,
then the `--smoke` policy, then `random` (06) or `zero` (09).

## What to look for

Numbers below are from one machine (24-thread Intel CPU, RTX 5090) while other jobs were running, so treat
them as rough; run twice before quoting.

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

**Demo 3, GPU RL on native Windows (10)**: numbers from the RTX 5090 (other jobs may have been using the
machine; run twice before quoting):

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

**Contact gap (11, CPU only)**: a 40 × 40 × 120 mm box pushed at 50 mm/s slides when pushed at
30-40 mm and tips at 41 mm and above (theory h* = w / 2mu = 40 mm for mu 0.5); at 38 mm, mu 0.55
tips it. In free space the same 1 mm moves the finger 1 mm. Against 20 stand-in "real" trials
(height 38 ± 1 mm, mu 0.45-0.6) the simulator's outcome matched 11 of 20; the sliding force
(0.881 N sim, 0.866 ± 0.072 N "real") recovers each trial's mu within 0.04 when calibrated
through the simulator (F / mg alone reads 0.45 for mu 0.5: MuJoCo's soft friction slides below mu N).

**Inside jit (12)**: `jit(reset_python)` raises `TracerBoolConversionError`; with `jnp.where` 1,365 of
4,096 test worlds reset in about 15 µs. A static `h_fall` compiles again for every new value (25-46 ms), an
array argument once. A 3,000-step Python loop takes 24 s to compile, `lax.fori_loop` 0.09 s, with the same
result.

**Randomized worlds (13)**: 256 frictions in one compiled step (5 s to compile, about 9,600 world-steps/s on
the CPU). Below mu 0.75 every box slides the Coulomb distance within 0.6 %; 41 boxes with mu ≥ 0.76 tip onto
the next face instead.

**Auto-reset (14)**: 37,060 episodes of 0.17-2.40 s in 20 s of simulated time; 3.3 ms per step for all 1,024
worlds on the device, 35 ms with a copy to NumPy every step (10.6x).

**Gradients (15)**: `jax.grad` (-0.700, 0, -1.031) vs finite differences (-0.699, 0, -1.032); loss and
gradient cost 7.5x the loss alone; 32 descent steps take the miss from 1,246 mm to 0.99 mm. With the wall:
slope +1 before contact, then the gradient says -1.9 s at 0.8 m/s while the curve's slope is -0.11 s.

**Compile cost (16)**: Go1 with 256 worlds: trace 1.9 s, lower 0.5 s, compile 7.6 s; with a warm persistent
cache the compile takes 0.3 s (0.7 MB on disk), and tracing and lowering still run.

**float32 (17)**: MJX float32 leaves CPU float64 by 0.1 rad after 4.4 s, the float64 run started 1e-9 rad off
after 7.8 s; the energy (22.56 J) drifts 1.4e-4 J in float32 and 5e-5 J in float64.

**Delay (18)**: without a delay in the model, damping fits to 0.77 (true 0.40) with 98 mrad RMS; the sweep finds
20 ms exactly (0.99 mrad, the noise level), and damping 0.400.

**PPO budget (19)**: 8,192 envs × 20 steps = 163,840 transitions per iteration, 128 gradient steps, 1,221
iterations, 1.0 billion physics steps (46 days of robot time).
