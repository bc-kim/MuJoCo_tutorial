# Lecture 2: MJCF Robot Modeling and Collision Geometry

Example code for Lecture 2. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `two_link.xml` | 8 | The two-link arm from slide 8 as a model file |
| `arm_classes.xml` | 9 | The slide 9 default classes (`arm`, `visual`, `collision`) on a two-link arm |
| `mug_single_hull.xml` | 17, 18, 23 | Model A: a mug whose mesh collides as one convex hull, with a ball dropped on it |
| `mug.py` | 16–23 | Helper: builds the mug mesh, runs CoACD (cached), and assembles Model A or B with mjSpec |
| `01_compiler_angle.py` | 3, 4 | Every top-level MJCF section in one file; `angle`, `autolimits` and `inertiafromgeom` in action. **Window:** three pointers compiled from the same `range="0 90"` (degree / radian / `limited="false"`) pushed by one torque: one stops at 90°, one after 14.3 turns, one never; limit lines, live `jnt_range` panel, q(t) plot |
| `02_joint_types.py` | 5, 6 | nq/nv for free, ball, slide and hinge joints; `mj_differentiatePos` vs a plain difference. **Window:** the four joint types moving side by side with live qpos/qvel (7 vs 6, 4 vs 3) and angular-velocity arrows; plot of true ω, `mj_differentiatePos` and the naive quaternion difference |
| `03_mass_inertia.py` | 7 | m = ρV and Iₓₓ = ⅓m(b² + c²) checked against MuJoCo; density, `shellinertia`, explicit `<inertial>`. **Window:** four equal boxes (water, aluminium, 1 mm shell, CAD values) get the same torque pulse; inertia boxes drawn, panel compares mass, I_zz and ω = τt/I_zz, plot of the spin rates |
| `04_two_link_arm.py` | 8 | The kinematic tree, values from `<default>`, the `ee` site against forward kinematics, free swing. **Window:** tree/default panel, site vs hand-FK ghost (difference live), end-effector trail, joint-velocity plot |
| `05_default_classes.py` | 9, 15 | Class inheritance, changing damping for the whole arm in one edit, visual vs collision groups. **Window:** slide version (sphere visual) / `arm_classes.xml` with a ball / damping 5, spinning side by side; class/group/contype panel, live ball contacts, j1 speed plot for damping 1 vs 5 |
| `06_menagerie_and_urdf.py` | 10, 11 | Menagerie Panda; the Panda URDF loaded, saved with `mj_saveLastXML` and compared with Menagerie. **Window:** Menagerie Panda (actuated, holds home) next to the converted URDF (no actuators, falls limp); comparison panel and link7 height plot |
| `07_mjspec.py` | 12, 13 | Slide 12 code; edit a loaded file; generate, randomize, attach (UR5e + Robotiq 2F-85), a small design search. **Window:** all results in one scene (terrain, 7-link arm, UR5e + 2F-85 with the gripper cycling, best design reaching both targets, a new random object every 2 s); design-search plot |
| `08_check_model.py` | 14 | Slide 14 numbers, `mj_printModel`, and pictures with collision geoms, inertia boxes, joint axes and frames. **Window:** Panda with those options on, next to the good and the broken (100× inertia) two-link arm; inertia-box panel per link, j2 speed plot |
| `09_collision_filtering.py` | 15 | The contype/conaffinity rule, predicted and then checked against MuJoCo's contacts. **Window:** the spheres dropped on each other (robots overlap, object rests on them, visual falls through the floor); rule table with “seen” column, live contact pairs, height plot |
| `10_convex_hull.py` | 16–18 | conv(S) in 2D, the mesh hull and `maxhullvert`, a ball on the single hull vs hand-placed primitives. **Windows:** viewer with single hull / 21 primitives / `maxhullvert=8` side by side, hulls drawn, balls dropped, height plot; then the 2D conv(S) plot |
| `11_coacd_decompose.py` | 19–22 | CoACD on the mug, threshold sweep, writing one mesh asset and one collision geom per piece. **Window:** single hull + four thresholds side by side, pieces coloured, a ball in each, handle-hole marker green (open) or red (closed), the sweep table live, ball-height plot |
| `12_mug_demo.py` | 23 | Demo: Model A vs Model B side by side (ball, handle, contacts, time per step), then other thresholds. **Window:** A and B with live ball height, lift and contacts next to µs/step; lift and contact-count plots |

Outputs (images, plots, meshes, saved XML, `model.txt`) go to `outputs/`.

Every numbered script prints its results to the terminal first and then opens a window that shows
the same idea (the MuJoCo viewer with text panels and live plots; script 10 also a matplotlib
plot). `--no-window` skips every window and keeps the terminal output and saved files. In the
viewers: **Space** pause/resume, **Right arrow** one step while paused, **Backspace** restart; the
side UI panels start hidden (Tab / Shift+Tab show them). Scripts with fast motion take `--speed`
(e.g. `--speed 0.25` for slow motion). `viz.py` holds the small helpers the viewers share.

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12. With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync --all-extras
cd ch02
uv run python 12_mug_demo.py
```

With pip:

```bash
pip install mujoco mediapy matplotlib numpy scipy trimesh coacd robot_descriptions
```

The Menagerie models and the Panda URDF are downloaded by `robot_descriptions` the first time
(to `~/.cache/robot_descriptions`). V-HACD (`pip install vhacdx`) and `obj2mjcf` are optional;
`11_coacd_decompose.py` uses them only if they are installed.

## Running

```bash
python -m mujoco.viewer --mjcf=two_link.xml        # open a model in the viewer
python -m mujoco.viewer --mjcf=arm_classes.xml     # keys 2 and 3 toggle visual / collision
python 01_compiler_angle.py                        # macOS: mjpython 01_compiler_angle.py
python 02_joint_types.py
python 03_mass_inertia.py
python 04_two_link_arm.py --speed 0.25             # slow motion
python 05_default_classes.py
python 06_menagerie_and_urdf.py                    # Menagerie vs URDF Panda at the end
python 07_mjspec.py
python 08_check_model.py                           # viewer with the check options on
python 09_collision_filtering.py
python 10_convex_hull.py                           # viewer, then the 2D plot
python 11_coacd_decompose.py                       # first run: CoACD, 1-3 min
python -m mujoco.viewer --mjcf=outputs/mug_coacd.xml
python 12_mug_demo.py                              # Model A left, Model B right
python 12_mug_demo.py --threshold 0.1
python 03_mass_inertia.py --no-window              # any script: terminal output only
```

On macOS start the scripts that open a viewer with `mjpython` instead of `python`.
`--headless` still works as another name for `--no-window` in 04, 06, 08 and 12.

`mug_single_hull.xml` needs `outputs/mug.obj`; run `python mug.py`
(or any of scripts 10–12) first.

CoACD takes 1–3 minutes per threshold on this mug, so `mug.py` caches the pieces in
`outputs/mug_coacd_<threshold>/`. The first run of `11_coacd_decompose.py` decomposes four
thresholds in parallel (about 3 minutes); later runs, and `12_mug_demo.py`, take seconds.

## What to look for

Numbers from our runs. Timings were measured while other jobs shared the machine, so treat them
as rough.

- **Angles (01):** `range="0 90"` compiles to 1.5708 rad by default, but to 90 rad (14.3 turns)
  under `angle="radian"`. A new `MjSpec()` also reads angles in degrees.
- **nq vs nv (02):** free 7/6, ball 4/3; the Go2 quadruped has nq = 19, nv = 18. For a free body
  spinning at 2 rad/s, `(q2 - q1)/dt` gives 1.0 in a quaternion slot; `mj_differentiatePos` returns 2.0.
- **Inertia (03):** the 0.2 × 0.1 × 0.04 m box weighs 0.800 kg, and MuJoCo's inertia matches
  ⅓m(b² + c²) exactly.
- **Default classes (05):** without `type="mesh"` in the visual class, the slide 9 visual geom becomes a
  sphere (r = 0.071 m) fitted to the mesh. A ball dropped on the arm touches only the collision capsule.
- **URDF (06):** the Panda URDF loads only with `strippath="true"` and `meshdir` in a `<mujoco>` block.
  It has 0 actuators (Menagerie: 8). Link1's inertia (0.71 kg m²) is the same in both, and its inertia box
  in 08 is 1.3 m long for a 0.3 m link: a value worth questioning.
- **mjSpec (07):** UR5e + 2F-85 attached with prefix `gripper/`: nq = 14, nu = 7. Design search:
  l1 = 0.25 m, l2 = 0.35 m is the lightest-torque split (8.07 N m) that still reaches 0.15 m.
- **Check the model (08):** `mj_printModel` writes 280 k lines (11.6 MB) for the Panda, mostly mesh data.
  A link2 inertia that is 100× too large shows up as a 2.8 m inertia box.
- **Single hull (10):** the mug's hull holds 3.7× the volume of the mug material. A ball comes to rest
  at 104.6 mm on top of the 90 mm rim; with 21 hand-placed primitives it falls in, to 22.6 mm.
  `maxhullvert` cuts the hull from 140 vertices to 8.
- **Decomposition (11):**

  | threshold | pieces k | volume / material | ball rests | handle hole | pairs for two mugs (k×k) |
  |---|---|---|---|---|---|
  | single hull | 1 | 3.73 | 104.6 mm (on top) | closed | 1 |
  | 0.05 | 35 | 1.43 | 23.2 mm (inside) | open | 1225 |
  | 0.1 | 14 | 1.62 | 23.3 mm (inside) | open | 196 |
  | 0.2 | 8 | 1.97 | 31.5 mm (inside) | closed | 64 |
  | 0.4 | 5 | 2.71 | 31.5 mm (inside) | closed | 25 |

  CoACD took 115–177 s per threshold here.
- **Demo (12):** Model A: 1 collision geom, the ball stays on top, and the rod cannot hook the handle
  (lift 0 mm), with 4.8 contacts per step on average. Model B (0.05): 35 geoms, the ball falls in, and the
  mug hangs from the rod (its centre of mass rises 77 mm), with 10.2 contacts per step (21 at most).
  `mj_step` took 6.3 µs (A) vs 13.3 µs (B). At threshold 0.1 (14 pieces) the handle still works; at
  0.2 and 0.4 it is closed again.
