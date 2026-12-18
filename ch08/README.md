# Lecture 8: Deformable Simulation with MuJoCo Flex and Genesis
[한국어](README.ko.md)

Example code for Lecture 8. Each script matches one or more slides. Run every command from this folder (`ch08`).

## Setup and running

Tested with MuJoCo 4.1.0, genesis-world 1.5.1, torch 2.14.1+cu130 and Python 3.12 on Windows 11 with an
RTX 5090. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --extra deformable      # MuJoCo + Genesis and torch for this lecture
cd ch08
uv run 01_sponge_flexcomp.py
```

`uv sync --all-extras` (the extras of every lecture) also works.

- `uv run` uses the project's `.venv`, so you do not need to activate it. If you have activated the `.venv`,
  `python 01_sponge_flexcomp.py` works too.
- On macOS, the MuJoCo viewer windows (01–05, 09) need `mjpython` instead of `python`
  (e.g. `uv run mjpython 01_sponge_flexcomp.py`).
- Scripts 06–08 need Genesis and a CUDA GPU (`gs.init(backend=gs.gpu)`).
  **The first Genesis run compiles GPU kernels, which took 1–3 minutes here** (longer on slower machines);
  later runs reuse the cache and build in a few seconds.
- Every script prints its results to the terminal first, then opens windows. `--no-window` skips all
  windows (terminal output and the files in `outputs/` only).
- The old flags still work: `--headless` = `--no-window`; `--show` and `--viewer` are now the default.
- Outputs (videos, plots, `05_flex_results.json`) go to `outputs/`.

Every script ran in under 2 minutes here with `--no-window` (01–03: 4–25 s, 04: ~50 s, 05: ~30 s, 06–08: 20–110 s after the
first-run compilation), except 14 (about 3.5 minutes on the slower cloud CPU used for 10–16). With the Genesis viewer open,
06–08 are paced to real time, so their printed timings are higher.
Timings below are from a machine that other jobs were using at the same time, so treat them as rough.

## Viewer keys

The MuJoCo viewers (01–05, 09) start running right away (not paused). A small panel at the bottom left lists the keys.

| Key | Action |
|---|---|
| **Space** | pause / resume |
| **Right arrow** | advance one frame while paused |
| **Backspace** | start again (drop / squeeze / throw again; also replays when the run has finished) |
| Close the window | 01, 04, 05: the Matplotlib plot opens next; 02, 03, 09: the script ends |

`--speed` sets the viewer's playback speed (01 defaults to 0.25x, 09 to 0.02x; the others to real time, which
04 and 05 cannot reach: they show the simulation time in the panel).

The Genesis viewer (06–08) uses the mouse: drag to orbit, right-drag to pan, scroll to zoom; Genesis prints its
key bindings in the window. Scripts 06–16 end with a Matplotlib window: close it to finish.

## Scripts

### `01_sponge_flexcomp.py` · slides 8, 9, 10, 13
**Try:** `uv run 01_sponge_flexcomp.py`. Wait for the terminal experiments; the viewer then opens in slow motion (0.25x).
Press **Space** to pause and **Right arrow** to step, **Backspace** to drop the cubes again, and
**Ctrl + right-drag** on the yellow cube to poke it. Close the viewer to get the stability plot.
`--speed 1` plays in real time; `--no-window` for terminal only.

- What `flexcomp` expands into.
- `discrete` settles stably; `Euler`/`RK4` blow up at 2 ms; `implicit`/`implicitfast` are refused.
- Euler time-step sweep.

**Window:** the sponge with three integrators side by side in slow motion (solid = `discrete`, red wireframe = Euler 2 ms,
freezes where it blows up in mid-air, blue = Euler 0.1 ms); panel with height, compression, contacts, vertex speed and
the material; live plots of compression and log10 vertex speed; then the stability plot.

### `02_cloth.py` · slides 12, 13, 17
**Try:** `uv run 02_cloth.py --speed 0.5` for slow motion. **Backspace** drops the cloth again; closing the viewer ends
the script. `--no-window` for terminal and videos only.

- Draping and the cost of self-collision.
- Hanging by two corners with `<pin>`; edge-constraint stretch.
- `<elasticity thickness>` and `elastic2d`.

**Window:** the draped cloth and the two hanging cloths (default vs stiff `solref`) together, stretched edges drawn red;
panel with mean/max stretch, lowest point and contacts; live plots of max stretch and sag.

### `03_cable.py` · slide 19
**Try:** `uv run 03_cable.py --speed 0.5` for slow motion. **Backspace** starts again; closing the viewer ends the
script. `--no-window` for terminal and videos only.

- The first version's cable stretches without limit; fixed with `<edge equality>`.
- Clamped cables vs beam theory for four values of `young`.

**Window:** the slide's cable (red, a separate world), the fixed one (blue) and the four clamped cables at once; panel
with length/stretch and tip sag vs beam theory; live plots of both cable lengths (the slide's grows to kilometres) and
the fixed cable's stretch.

### `04_material_and_contact.py` · slides 13, 17
**Try:** the terminal part takes about 50 s before the viewer opens. **Backspace** drops the plates again;
`--speed 0.25` for slow motion. Close the viewer to get the compression-vs-young plot. `--no-window` for terminal and
the saved plot only.

- Allowed `poisson` range and the contact radius.
- A press test (compression vs `young`).
- Calibrating `young` from a measured indentation.

**Window:** five cubes (four `young` values + the calibrated one) pressed by 2 kg plates side by side; panel with live
and 0.5 s-averaged compression vs F/(AE), floor sink; live compression plot; then the compression-vs-young plot.

### `05_flex_squeeze.py` · slide 32
**Try:** **Backspace** squeezes again; `--speed 0.25` for slow motion. Close the viewer to get the plot. Run this
before 08 so that 08 can print both columns. `--no-window` for terminal and files only.

- Demo, MuJoCo half: squeeze the cube to half its width with StVK, Neo-Hookean and elasto-plastic (`yield`) flex.

**Window:** A, B, C squeezed side by side; panel with pad gap, width × height, grip (contact) force and inverted
tetrahedra; live plots of grip force vs squeeze and width vs time; then the same curves from the terminal runs
(`05_flex_squeeze.png`).

### `06_genesis_scene.py` · slides 22, 23, 26, 27
**Try:** needs a CUDA GPU. The first run compiles GPU kernels (1–3 minutes here), so wait. In the Genesis viewer drag to
orbit, right-drag to pan, scroll to zoom. `--steps` sets the number of steps (default 1000); `--no-window` runs headless.

- The slide-26 Genesis scene (Panda + MPM cube).
- The MPM bound problem.
- Particle count vs `grid_density`.

**Windows:** the Genesis viewer during the run; then a plot of cube particle heights and hand height (`06_genesis_scene.png`).

### `07_genesis_control_parallel.py` · slide 29
**Try:** needs a CUDA GPU. `--with-cube --n-envs 16` adds an MPM cube per copy; `--n-envs` (default 256) and `--steps`
(default 500) change the run. The throughput printed with the viewer open is lower; use `--no-window` for the real number.

- `scene.build(n_envs=256)`, per-joint PD gains, batched `control_dofs_position`.
- Throughput and tracking error.

**Windows:** the Genesis viewer (first 4 copies); then target vs actual of joint 1 and RMS error over all copies for both
control calls (`07_genesis_tracking.png`).

### `08_genesis_squeeze.py` · slide 32
**Try:** needs a CUDA GPU. Run 05 first for the side-by-side table and curves. The GPU time printed with the viewer open is
higher; use `--no-window` for the real number.

- Demo, Genesis half: the same squeeze with `MPM.Elastic` and `MPM.ElastoPlastic`.
- Prints the slide-32 table next to the Flex results.

**Windows:** the Genesis viewer; then pad force vs squeeze and width vs time next to the Flex StVK curves from 05
(`08_genesis_squeeze.png`).

### `09_penetration_free_contact.py` · slides 36–38
**Try:** the viewer plays at 0.02x (50x slower) by default; `--speed 0.1` makes it faster. **Backspace** throws again;
closing the viewer ends the script. `--no-window` for terminal and files only.

- Advanced topic: a 1 cm ball against a 2 mm sheet at 0.5–10 m/s (stops but sinks 3 mm, pushed through, or skipped
  between steps), with default and stiffest contact.
- The IPC barrier push vs gap.
- A sketch of OGC's offset shell and move limit.

**Window:** the three balls in 50x slow motion with a grey dot at every step; panel with each ball's height above the sheet.

### `10_flex_timestep.py` · slide 11
**Try:** just run it; close the plot window to finish. `--no-window` for terminal + PNG only (same for 11–16).

- The largest stable Euler step for six values of `young` and three meshes (h_crit ~ dx / sqrt(E / rho)).
- CPU cost of Euler at its limit vs `discrete` at 2 ms.

**Window:** Matplotlib, h_crit vs young and the cost bars.

### `11_element_energy.py` · slide 14
- One 2 × 2 × 2 flex cube pushed to height s (also inside out).
- MuJoCo's elastic force vs the StVK and Stable Neo-Hookean (`elastic3d = 1`) formulas.

**Window:** Matplotlib, push-back vs height.

### `12_flex_resolution.py` · slide 15
- A cantilever from 16 to 925 points vs beam theory (locking of linear tetrahedra) and the CPU time.

**Window:** Matplotlib, sag (% of theory) and cost vs points.

### `13_cloth_bending.py` · slide 16
- Clamped strips with `elastic2d="both"` for four thicknesses vs plate theory (D ~ t³).
- One strip with the default `none`.

**Window:** Matplotlib, sag vs thickness (a render of the strips is saved).

### `14_flex_grasp.py` · slide 18
**Try:** be patient: about 3.5 minutes on a slow CPU before the plot appears.

- Squeeze, lift and hold the soft cube: default contact vs `cone="elliptic" impratio="10"`.
- The smallest grip force that lifts it vs Coulomb.
- Writes `outputs/14_flex_grasp.mp4`.

**Window:** Matplotlib, hand and cube height.

### `15_mpm_2d.py` · slides 24, 25
**Try:** NumPy MPM, no Genesis or GPU needed.

- Three blocks (elastic, snow, water) dropped into a box with `mpm2d.py`.
- Writes `outputs/15_mpm_three_materials.mp4` and a sketch of the transfers.

**Window:** Matplotlib, four moments of the drop.

### `16_mpm_resolution.py` · slide 28
- A rigid pad pressed into an elastic block on 32, 64 and 128 cells per metre.
- Pad force vs depth and the CPU time.

**Window:** Matplotlib, force vs depth and cost.

## Other files

| File | Slides | What it is |
|---|---|---|
| `viewer_helpers.py` | – | Shared by the MuJoCo viewers of 01–05 and 09: keys, live figures, panel layout, pacing |
| `mpm2d.py` | 24 | A 2D material point method in NumPy (MLS-MPM): P2G, grid, G2P; elastic, snow and water; a script-driven rigid pad. Used by 15 and 16 |
| `sponge.xml` | 9 | The slide's soft cube as a `flexcomp` (6 × 6 × 6 points, 10 cm) |
| `cloth.xml` | 12 | The slide's 24 × 24 cloth, dropped onto a ball |
| `cable.xml` | 19 | The 1 m cable (41 points) of the first version of slide 19, exactly as written (no edge constraint) |
| `squeeze_flex.xml`, `squeeze_gripper.xml` | 18, 32 | 8 cm soft cube between two position-controlled pads (MuJoCo); the same pads alone for Genesis |

## What to look for

- **flexcomp expands (01):** 216 points become 216 bodies with 3 slide joints each (nv = 648),
  750 tetrahedra and 1115 edges.
- **Integrator (01, slide 9):** with `integrator="discrete"` the sponge lands and comes to rest
  (top at 103 mm, vertex speeds ~1e-10 m/s after 3 s). With the default `Euler` at 2 ms it blows up at
  t ≈ 0.074 s, **in mid-air, before it touches the floor**: the elastic forces alone are too stiff.
  `RK4` blows up at t ≈ 0.016 s; `implicit` and `implicitfast` refuse to run flex elasticity.
  Euler needs 0.1 ms with the slide's damping (0.5 ms without damping), and even then the vertices
  keep vibrating instead of coming to rest.
- **Cloth (02):** the slide's cloth stretches 2 % on average when draped (21 % at the worst edge).
  Self-collision (`auto`) costs ~1.7× the time here. Hung by two corners, the default soft edge
  constraint lets the edges next to the pins stretch by 124 %; `solref="0.004 1"` brings that to 13 %.
  `<elasticity thickness=...>` alone does nothing: `elastic2d` defaults to `none`.
- **Cable (03):** the first version's cable grows from 1 m to kilometres within 3 s: 1D elasticity only resists
  bending and twisting. With `<edge equality="true" solref="0.003 1"/>` it stays at 1.00 m.
  Clamped (`<pin id="0 1"/>`), the sag matches beam theory q L⁴ / 8EI for stiff cables
  (young 1e10: 12.0 mm vs 11.3 mm; 1e9: 119 mm vs 113 mm); the slide's 1e7 hangs straight down.
- **Material and contact (04):** `poisson="0.5"` is refused (range [0, 0.5)). The cube rests one
  `radius` above the floor. Under a 2 kg plate the compression roughly follows F/(AE) but is 30–50 %
  stiffer (coarse linear tetrahedra), and the loaded cube sinks 5–8 mm into the floor contact: stiffen
  the contact `solref` for heavy loads. A "measured" 3 mm indentation calibrates young to ≈ 4.7e4 Pa.
- **Squeeze demo (05, 08, slide 32):**

  | Compare | MuJoCo Flex (StVK, slide material) | Genesis MPM Elastic |
  |---|---|---|
  | Shape under squeeze (w × h × d) | 3.5 × 8.3 × 9.6 cm | 5.0 × 8.1 × 8.2 cm (particle centres) |
  | Recovery after release | does **not** recover: 3.9 × 8.3 × 9.5 cm, 432 of 1296 tetrahedra inverted | recovers: 7.5 × 7.5 × 7.5 cm (start 7.45) |
  | Contact | point speed ≤ 0.04 m/s while holding; 1.7 mm into each pad | ≤ 0.002 m/s; ~7 mm into each pad (grid-cell resolution) |
  | Time per simulated second | ~1.5 s CPU (343 points) | ~10 s GPU for both cubes (2 × 4284 particles, 0.1 ms substeps) |

  The Neo-Hookean flex (`elastic3d = 1`, MjSpec only) never inverts and springs back to 8.1 cm, but
  pushes back so hard that the pads sink ~15 mm into it. With `yield="0.05"` the flex is elasto-plastic
  and keeps its dent (4.2 cm wide after release), like `MPM.ElastoPlastic` (6.3 cm wide, height 8.6 cm).
- **Genesis (06, 07):** the first version's slide-18 bounds (z = 0.0) are rejected; with `lower_bound` z = −0.1 the scene runs and
  the uncontrolled Panda falls onto the soft cube. 256 Pandas run at ~30 000 env-steps/s.
  `control_dofs_position` lags a moving target (4.5° RMS, phase lag kv/kp = 0.1 s);
  `control_dofs_position_velocity` tracks to 0.2°.
- **Penetration-free contact (09, slides 36–38):** with the default contact (h = 2 ms) the 1 cm ball stops on the 2 mm sheet
  at 0.5 m/s but sinks 3.0 mm into it; at 1, 2 and 5 m/s the overlap passes the sheet's middle and the contact pushes it
  through (deepest 6.0 mm at 1 m/s); at 10 m/s it moves 20 mm per step and no step sees a contact. With `solref="0.004 1"`
  (the stiffest allowed, 2h) it stops up to 5 m/s, but 10 m/s still skips. A 20 mm plate stops the 1 m/s ball (6.1 mm deep).
  IPC barrier, d̂ = 1 mm: the push at 0.1 mm is 10x the push at 0.5 mm, at 0.01 mm 90x, at 0.001 mm 848x.
- **Time step (10, slide 11):** Euler's largest stable step drops by sqrt(10) per factor 10 in `young`
  (slope -0.51) and with finer meshes: h_crit / (dx / c) = 0.46-0.49 in all 18 runs (c = sqrt(E / rho)).
  One `discrete` step costs about 11 Euler steps, but 2 ms works for all: Euler at its limit is cheaper for
  the soft, undamped sponge (0.35 vs 1.1 CPU s per simulated s), `discrete` is 2x cheaper with the slide's
  damping (Euler 0.09 ms) or young 1.5e6 Pa (Euler 0.10 ms).
- **One element (11, slide 14):** MuJoCo's force matches both formulas to 3e-11 Pa. StVK's push-back peaks
  at 58 % height (13 kPa), is zero when flat and again inside out (a second rest shape); Stable Neo-Hookean
  pushes back 67 kPa when flat and 135 kPa inside out. Formula source for `elastic3d = 1`: the MuJoCo flex
  benchmark paper arXiv:2611.24008, checked numerically here.
- **Resolution (12, slide 15):** the cantilever (theory 13.2 mm) sags 7.5 % of theory with 16 points, 54 %
  with 25 x 3 x 3 and 79 % with 37 x 5 x 5 (925 points), at 220x the CPU time.
- **Cloth bending (13, slide 16):** sag within 7-10 % of plate theory for 0.7-2 mm, slope -2.98; with the
  default `elastic2d="none"` the 1 mm strip hangs straight down (215 mm). MuJoCo refuses `young` together
  with edge constraints.
- **Grasp (14, slide 18):** with the default contact the held cube slides 18 mm/s at 16 N of grip (24 mm/s
  at 30 N); `cone="elliptic" impratio="10"` gives 0.5 mm/s at 1.7x the CPU time. `noslip_iterations` is
  refused for flexes with the discrete integrator. The cube lifts from 1.0 N of grip (Coulomb: 1.26 N,
  grip measured before the lift).
- **MPM (15, 16, slides 24, 25, 28):** 2,352 particles on a 64 x 64 grid, 3.7 ms per step in NumPy here.
  The elastic block bounces back to 14 of 20 cm, snow yields (98 % of particles) and stays flattened,
  water spreads keeping its volume to 1.4 %. Pad force at 3 cm: 3.1 / 5.3 / 6.3 kN/m on 32 / 64 / 128
  cells per metre; 1.5 / 7.5 / 52 CPU s per simulated s.
