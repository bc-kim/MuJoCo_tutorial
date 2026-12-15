# Lecture 8: Deformable Simulation with MuJoCo Flex and Genesis

Example code for Lecture 8. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `sponge.xml` | 6 | The slide's soft cube as a `flexcomp` (6 × 6 × 6 points, 10 cm) |
| `cloth.xml` | 7 | The slide's 24 × 24 cloth, dropped onto a ball |
| `cable.xml` | 10 | The slide's 1 m cable (41 points), exactly as written |
| `squeeze_flex.xml`, `squeeze_gripper.xml` | 18 | 8 cm soft cube between two position-controlled pads (MuJoCo); the same pads alone for Genesis |
| `01_sponge_flexcomp.py` | 5, 6, 8 | What `flexcomp` expands into; `discrete` settles stably, `Euler`/`RK4` blow up at 2 ms, `implicit`/`implicitfast` are refused; Euler time-step sweep. **Window:** the sponge with three integrators side by side in slow motion (solid = `discrete`, red wireframe = Euler 2 ms, freezes where it blows up in mid-air, blue = Euler 0.1 ms); panel with height, compression, contacts, vertex speed and the material; live plots of compression and log10 vertex speed; then the stability plot |
| `02_cloth.py` | 7, 8, 9 | Draping, cost of self-collision, hanging by two corners with `<pin>`, edge-constraint stretch, `<elasticity thickness>` and `elastic2d`. **Window:** the draped cloth and the two hanging cloths (default vs stiff `solref`) together, stretched edges drawn red; panel with mean/max stretch, lowest point and contacts; live plots of max stretch and sag |
| `03_cable.py` | 10 | The slide's cable stretches without limit; fixed with `<edge equality>`; clamped cables vs beam theory for four values of `young`. **Window:** the slide's cable (red, a separate world), the fixed one (blue) and the four clamped cables at once; panel with length/stretch and tip sag vs beam theory; live plots of both cable lengths (the slide's grows to kilometres) and the fixed cable's stretch |
| `04_material_and_contact.py` | 8, 9 | Allowed `poisson` range, contact radius, a press test (compression vs `young`), calibrating `young` from a measured indentation. **Window:** five cubes (four `young` values + the calibrated one) pressed by 2 kg plates side by side; panel with live and 0.5 s-averaged compression vs F/(AE), floor sink; live compression plot; then the compression-vs-young plot |
| `05_flex_squeeze.py` | 18 | Demo, MuJoCo half: squeeze the cube to half its width with StVK, Neo-Hookean and elasto-plastic (`yield`) flex. **Window:** A, B, C squeezed side by side; panel with pad gap, width × height, grip (contact) force and inverted tetrahedra; live plots of grip force vs squeeze and width vs time; then the same curves from the terminal runs (`05_flex_squeeze.png`) |
| `06_genesis_scene.py` | 12–15 | The slide-14 Genesis scene (Panda + MPM cube), the MPM bound problem, particle count vs `grid_density`. **Windows:** the Genesis viewer during the run; then a plot of cube particle heights and hand height (`06_genesis_scene.png`) |
| `07_genesis_control_parallel.py` | 16 | `scene.build(n_envs=256)`, per-joint PD gains, batched `control_dofs_position`; throughput and tracking error. **Windows:** the Genesis viewer (first 4 copies); then target vs actual of joint 1 and RMS error over all copies for both control calls (`07_genesis_tracking.png`) |
| `08_genesis_squeeze.py` | 18 | Demo, Genesis half: the same squeeze with `MPM.Elastic` and `MPM.ElastoPlastic`; prints the slide-18 table next to the Flex results. **Windows:** the Genesis viewer; then pad force vs squeeze and width vs time next to the Flex StVK curves from 05 (`08_genesis_squeeze.png`) |
| `viewer_helpers.py` | – | Shared by the MuJoCo viewers of 01–05: keys, live figures, panel layout, pacing |

Every script prints its results to the terminal first, then opens windows; `--no-window` skips all
windows (terminal output and the files in `outputs/` only). In the MuJoCo viewers (01–05):
**Space** pauses / resumes, **Right arrow** advances one frame while paused, **Backspace** starts again;
a small panel at the bottom left lists the keys. Close the viewer to get the Matplotlib plot.
`--speed` sets the viewer's playback speed (01 defaults to 0.25x; the others to real time, which
04 and 05 cannot reach: they show the simulation time in the panel).

Outputs (videos, plots, `05_flex_results.json`) go to `outputs/`.

## Setup

Tested with MuJoCo 4.1.0, genesis-world 1.5.1, torch 2.14.1+cu130 and Python 3.12 on Windows 11 with an
RTX 5090. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch08
uv run python 01_sponge_flexcomp.py
```

Scripts 06–08 need Genesis and a CUDA GPU (`gs.init(backend=gs.gpu)`).
**The first Genesis run compiles GPU kernels, which took 1–3 minutes here** (longer on slower machines);
later runs reuse the cache and build in a few seconds.

## Running

```bash
python 01_sponge_flexcomp.py            # experiments, viewer, plot; --no-window: terminal only
python 02_cloth.py                      # --no-window, --speed 0.5
python 03_cable.py                      # --no-window, --speed 0.5
python 04_material_and_contact.py       # --no-window
python 05_flex_squeeze.py               # --no-window
python 06_genesis_scene.py              # Genesis viewer, then the plot; --no-window: headless
python 07_genesis_control_parallel.py   # --with-cube --n-envs 16 adds an MPM cube per copy
python 08_genesis_squeeze.py            # run 05 first for the side-by-side table and curves
```

Every script ran in under 2 minutes here with `--no-window` (01–03: 4–25 s, 04: ~50 s, 05: ~30 s, 06–08: 20–110 s after the
first-run compilation). With the Genesis viewer open, 06–08 are paced to real time, so their printed timings are higher.
The old flags still work: `--headless` = `--no-window`; `--show` and `--viewer` are now the default.
Timings below are from a machine that other jobs were using at the same time, so treat them as rough.

## What to look for

- **Integrator (01, slide 6):** with `integrator="discrete"` the sponge lands and comes to rest
  (top at 103 mm, vertex speeds ~1e-10 m/s after 3 s). With the default `Euler` at 2 ms it blows up at
  t ≈ 0.074 s, **in mid-air, before it touches the floor**: the elastic forces alone are too stiff.
  `RK4` blows up at t ≈ 0.016 s; `implicit` and `implicitfast` refuse to run flex elasticity.
  Euler needs 0.1 ms with the slide's damping (0.5 ms without damping), and even then the vertices
  keep vibrating instead of coming to rest.
- **flexcomp expands (01):** 216 points become 216 bodies with 3 slide joints each (nv = 648),
  750 tetrahedra and 1115 edges.
- **Cloth (02):** the slide's cloth stretches 2 % on average when draped (21 % at the worst edge).
  Self-collision (`auto`) costs ~1.7× the time here. Hung by two corners, the default soft edge
  constraint lets the edges next to the pins stretch by 124 %; `solref="0.004 1"` brings that to 13 %.
  `<elasticity thickness=...>` alone does nothing: `elastic2d` defaults to `none`.
- **Cable (03):** the slide's cable grows from 1 m to kilometres within 3 s: 1D elasticity only resists
  bending and twisting. With `<edge equality="true" solref="0.003 1"/>` it stays at 1.00 m.
  Clamped (`<pin id="0 1"/>`), the sag matches beam theory q L⁴ / 8EI for stiff cables
  (young 1e10: 12.0 mm vs 11.3 mm; 1e9: 119 mm vs 113 mm); the slide's 1e7 hangs straight down.
- **Material and contact (04):** `poisson="0.5"` is refused (range [0, 0.5)). The cube rests one
  `radius` above the floor. Under a 2 kg plate the compression roughly follows F/(AE) but is 30–50 %
  stiffer (coarse linear tetrahedra), and the loaded cube sinks 5–8 mm into the floor contact: stiffen
  the contact `solref` for heavy loads. A "measured" 3 mm indentation calibrates young to ≈ 4.7e4 Pa.
- **Squeeze demo (05, 08, slide 18):**

  | Compare | MuJoCo Flex (StVK, slide material) | Genesis MPM Elastic |
  |---|---|---|
  | Shape under squeeze (w × h × d) | 3.5 × 8.3 × 9.6 cm | 5.0 × 8.1 × 8.2 cm (particle centres) |
  | Recovery after release | does **not** recover: 3.9 × 8.3 × 9.5 cm, 432 of 1296 tetrahedra inverted | recovers: 7.5 × 7.5 × 7.5 cm (start 7.45) |
  | Contact | point speed ≤ 0.04 m/s while holding; 1.7 mm into each pad | ≤ 0.002 m/s; ~7 mm into each pad (grid-cell resolution) |
  | Time per simulated second | ~1.5 s CPU (343 points) | ~10 s GPU for both cubes (2 × 4284 particles, 0.1 ms substeps) |

  The Neo-Hookean flex (`elastic3d = 1`, MjSpec only) never inverts and springs back to 8.1 cm, but
  pushes back so hard that the pads sink ~15 mm into it. With `yield="0.05"` the flex is elasto-plastic
  and keeps its dent (4.2 cm wide after release), like `MPM.ElastoPlastic` (6.3 cm wide, height 8.6 cm).
- **Genesis (06, 07):** the slide-14 bounds are rejected; with `lower_bound` z = −0.1 the scene runs and
  the uncontrolled Panda falls onto the soft cube. 256 Pandas run at ~30 000 env-steps/s.
  `control_dofs_position` lags a moving target (4.5° RMS, phase lag kv/kp = 0.1 s);
  `control_dofs_position_velocity` tracks to 0.2°.
