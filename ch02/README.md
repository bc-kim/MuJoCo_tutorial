# Lecture 2: MJCF Robot Modeling and Collision Geometry
[한국어](README.ko.md)

Example code for Lecture 2. Each script matches one or more slides.

| Script | Slides | What it shows |
|---|---|---|
| `two_link.xml` | 10, 15 | The two-link arm from slide 15 as a model file; slide 10 draws it as a tree of bodies |
| `arm_classes.xml` | 16 | The slide 16 default classes (`arm`, `visual`, `collision`) on a two-link arm |
| `mug_single_hull.xml` | 28, 29 | Model A: a mug whose mesh collides as one convex hull, with a ball dropped on it |
| `mug.py` | 14, 24–38 | Helper: builds the mug mesh, runs CoACD (cached), and assembles Model A or B with mjSpec |
| `01_compiler_angle.py` | 6, 7, 8, 9 | The slide 6 pendulum file with all seven top-level sections and what each one created; the errors for a misspelled element and attribute; what is left of `compiler`, `default` and `option` after compiling (`m.compiler` / `m.default` raise AttributeError, an mjSpec still holds them); `angle`, `autolimits`, `inertiafromgeom` and `meshdir` in action. **Window:** three pointers compiled from the same `range="0 90"` (degree / radian / `limited="false"`) pushed by one torque: one stops at 90°, one after 14.3 turns, one never; limit lines, live `jnt_range` panel, q(t) plot |
| `02_joint_types.py` | 11, 12 | nq/nv for free, ball, slide and hinge joints; `mj_differentiatePos` vs a plain difference. **Window:** the four joint types moving side by side with live qpos/qvel (7 vs 6, 4 vs 3) and angular-velocity arrows; plot of true ω, `mj_differentiatePos` and the naive quaternion difference Also writes `outputs/joint_types.mp4` (the slide 11 video). |
| `03_mass_inertia.py` | 13 | m = ρV and Iₓₓ = ⅓m(b² + c²) checked against MuJoCo; density, `shellinertia`, explicit `<inertial>`. **Window:** four equal boxes (water, aluminium, 1 mm shell, CAD values) get the same torque pulse; inertia boxes drawn, panel compares mass, I_zz and ω = τt/I_zz, plot of the spin rates Also writes `outputs/inertia_spin.mp4` (the slide 13 video). |
| `04_two_link_arm.py` | 5, 10, 15 | The loop of section 4 is slide 5's picture of a simulation script; the kinematic tree, values from `<default>`, the `ee` site against forward kinematics, free swing. **Window:** tree/default panel, site vs hand-FK ghost (difference live), end-effector trail, joint-velocity plot Also writes `outputs/two_link_swing.mp4` (the slide 15 video). |
| `05_default_classes.py` | 16, 26 | Class inheritance, changing damping for the whole arm in one edit, visual vs collision groups. **Window:** slide version (sphere visual) / `arm_classes.xml` with a ball / damping 5, spinning side by side; class/group/contype panel, live ball contacts, j1 speed plot for damping 1 vs 5 |
| `06_menagerie_and_urdf.py` | 17, 18, 19 | Menagerie Panda; the Panda URDF loaded, saved with `mj_saveLastXML` and compared with Menagerie. **Window:** Menagerie Panda (actuated, holds home) next to the converted URDF (no actuators, falls limp); comparison panel and link7 height plot |
| `07_mjspec.py` | 20, 21 | Slide 20 code; edit a loaded file; generate, randomize, attach (UR5e + Robotiq 2F-85), a small design search. **Window:** all results in one scene (terrain, 7-link arm, UR5e + 2F-85 with the gripper cycling, best design reaching both targets, a new random object every 2 s); design-search plot Also writes `outputs/mjspec_scene.mp4` (the slide 21 video: the same scene, four cameras). |
| `08_check_model.py` | 22 | Slide 22 numbers, `mj_printModel`, and pictures with collision geoms, inertia boxes, joint axes and frames. **Window:** Panda with those options on, next to the good and the broken (100× inertia) two-link arm; inertia-box panel per link, j2 speed plot |
| `09_collision_filtering.py` | 26 | The contype/conaffinity rule, predicted and then checked against MuJoCo's contacts. **Window:** the spheres dropped on each other (robots overlap, object rests on them, visual falls through the floor); rule table with “seen” column, live contact pairs, height plot |
| `10_convex_hull.py` | 27, 28, 29 | conv(S) in 2D, the mesh hull and `maxhullvert`, a ball on the single hull vs hand-placed primitives; writes `outputs/ball_drop.mp4` (the slide 29 video). **Windows:** viewer with single hull / 21 primitives / `maxhullvert=8` side by side, hulls drawn, balls dropped, height plot; then the 2D conv(S) plot |
| `11_coacd_decompose.py` | 31, 32, 33, 35 | CoACD on the mug, threshold sweep, writing one mesh asset and one collision geom per piece; writes `outputs/coacd_pieces.png` (slide 32). **Window:** single hull + four thresholds side by side, pieces coloured, a ball in each, handle-hole marker green (open) or red (closed), the sweep table live, ball-height plot |
| `12_mug_demo.py` | 36 | Demo: Model A vs Model B side by side (ball, handle, contacts, time per step), then other thresholds; writes `outputs/mug_demo.mp4` (the slide 36 video). **Window:** A and B with live ball height, lift and contacts next to µs/step; lift and contact-count plots |
| `13_shapes_and_costs.py` | 24, 25 | A primitive is a few numbers, a mesh is vertices and faces: the mug's anatomy (watertight, normals, 2 shells), `outputs/primitives.png` and `outputs/mug_mesh.png`; then `mj_collision` timed for 50 touching pairs of each kind (sphere, capsule, box, cylinder, mug hull, on the floor and against each other). **Window:** one of each shape dropped on the floor, contact points shown and counted |
| `14_cad_checks.py` | 14, 34 | Part 1: mass and inertia from CAD for a PLA mug (g, mm, g·mm² → kg, m, kg·m²), the `<inertial>` line, and what MuJoCo infers from the same mesh (`inertia="legacy"` default vs `"exact"`); a unit slip; scaling by a weighed print (`--weighed`, the 61 g default is an example value). Part 2: check exported meshes with trimesh (watertight, bodies, extents, volume, faces) for `mug.obj`, the merged `mug_solid.obj` and `mug_solid_mm.stl`; the mm file in MuJoCo with and without `scale`; a STEP file; triangles vs volume error. **Window:** the millimetre mug next to the metre mug |
| `15_sdf_mug.py` | 37, 38 | The cup cross-section stored four ways (`outputs/alt_*.png`: SDF, voxel grid, primitive set, point cloud); the slide 36 demo with four collision models: single hull, CoACD, `type="sdf"` from `mug.obj` and from the merged `mug_solid.obj`; writes `outputs/sdf_mug.mp4` (the slide 38 video). **Window:** the two SDF mugs side by side with live ball height, lift and contacts, lift plot |

Outputs (images, plots, the slide videos, meshes, saved XML, `model.txt`) go to `outputs/`. Scripts 02, 03, 04, 07, 10, 12 and 15 render their videos on every run; this takes a few minutes on a machine without a GPU.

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
pip install mujoco mediapy matplotlib numpy scipy trimesh manifold3d coacd robot_descriptions
```

The Menagerie models and the Panda URDF are downloaded by `robot_descriptions` the first time
(to `~/.cache/robot_descriptions`). V-HACD (`pip install vhacdx`) and `obj2mjcf` are optional;
`11_coacd_decompose.py` uses them only if they are installed. `14_cad_checks.py` and
`15_sdf_mug.py` merge the mug's cup and handle into one solid with trimesh, which needs
`manifold3d` (a dependency of the repository, so `uv sync` installs it).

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
python 13_shapes_and_costs.py                      # mesh anatomy, collision cost per pair
python 14_cad_checks.py --weighed 61               # your scale reading of the printed mug, in g
python 15_sdf_mug.py                               # SDF mugs: two shells left, one solid right
python 03_mass_inertia.py --no-window              # any script: terminal output only
```

On macOS start the scripts that open a viewer with `mjpython` instead of `python`.
`--headless` still works as another name for `--no-window` in 04, 06, 08 and 12.

`mug_single_hull.xml` needs `outputs/mug.obj`; run `python mug.py`
(or any of scripts 10–12) first.

CoACD takes 1–3 minutes per threshold on this mug, so `mug.py` caches the pieces in
`outputs/mug_coacd_<threshold>/`. The first run of `11_coacd_decompose.py` decomposes four
thresholds in parallel (about 3 minutes); later runs, and `12_mug_demo.py`, take seconds.
`15_sdf_mug.py` uses the threshold-0.05 pieces too (it runs CoACD first if they are not cached).

## What to look for

Numbers from our runs. Timings were measured while other jobs shared the machine, so treat them
as rough.

- **Sections and names (01):** the slide 6 file compiles to nbody = 2 (world + pendulum), njnt = 1,
  ngeom = 1, nmat = 1, nu = 1, nsensor = 1; compiler, option and default create nothing you can count.
  Misspelling `joint` or `damping` stops the compile: "Schema violation: unrecognized element" /
  "unrecognized attribute: 'dampng'".
- **compiler, default, option (01):** after compiling, `mjModel` has no `compiler` and no `default`
  field (`m.compiler` and `m.default` raise AttributeError): `range="0 90"` is stored as 1.5708 rad and
  the default damping is copied into each joint (`[0.1 0.5]`, j2 keeps its own 0.5). `option` stays as
  `m.opt`: setting `m.opt.timestep = 0.001` between two steps advances `d.time` from 0.002 to 0.003.
  Before compiling, an `MjSpec` still holds all three: `spec.compiler.degree = True`,
  `spec.joint('j1').range = [0, 90]` (degrees), `spec.option.timestep = 0.002`.
- **Angles and limits (01):** `range="0 90"` compiles to 1.5708 rad by default, but to 90 rad
  (14.3 turns) under `angle="radian"`. With `autolimits="false"` a range alone does not compile
  ("joint has `range` but not `limited`"). A new `MjSpec()` also reads angles in degrees.
- **inertiafromgeom and meshdir (01):** a body with `<inertial mass="2.5">` and a 0.8 kg box of water
  weighs 2.5 kg under "auto" and "false", 0.8 kg under "true"; under "false" a moving body without
  `<inertial>` does not compile. `<mesh file="link1.obj">` loads from `assets/` with `meshdir="assets"`
  and fails with "Error opening file 'link1.obj'" without it.
- **nq vs nv (02):** free 7/6, ball 4/3; the Go2 quadruped has nq = 19, nv = 18. For a free body
  spinning at 2 rad/s, `(q2 - q1)/dt` gives 1.0 in a quaternion slot; `mj_differentiatePos` returns 2.0.
- **Inertia (03):** the 0.2 × 0.1 × 0.04 m box weighs 0.800 kg, and MuJoCo's inertia matches
  ⅓m(b² + c²) exactly.
- **Default classes (05):** without `type="mesh"` in the visual class, the visual geom becomes a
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
  `mj_step` took 7.2 µs (A) vs 16.7 µs (B) in our latest run (2.3×; noisy). At threshold 0.1 (14 pieces) the handle still works; at
  0.2 and 0.4 it is closed again.
- **Shapes and costs (13):** the mug mesh has 484 vertices and 960 faces in 2 shells (cup and handle
  overlap); for collision MuJoCo keeps its 140-vertex hull. Per touching pair, `mj_collision` took
  0.10–0.17 µs for primitives on the floor and 0.14–0.33 µs for primitive pairs, but 2.6 µs for two
  cylinders, 1.6 µs for the mug hull on a box and 2.7 µs for two mug hulls (the general convex
  routine). The mug hull on the floor: 0.87 µs.
- **CAD checks (14):** the PLA mug (1.24 g/cm³, one merged solid) is 180.7 g with I = 2.48, 2.80,
  2.40 × 10⁵ g·mm² about its centre of mass. From the same mesh MuJoCo infers 0.833 kg with the default
  mesh `inertia="legacy"` (4.6×, it overcounts non-convex volume), 0.631 kg with `"convex"` and
  0.181 kg with `"exact"`. Exported in millimetres the mug weighs 1.8 × 10⁸ kg until
  `scale="0.001 0.001 0.001"`; a STEP file gives "no decoder found". `mug.obj` has 2 bodies, and the
  overlap (1.1 cm³) is counted twice. The cup with 8 sections loses 10 % of its volume, with 48 sections 0.3 %.
- **SDF (15):** with `type="sdf"` the ball rests inside both SDF mugs (22.8 and 22.5 mm, CoACD 23.2 mm).
  From `mug.obj` (two overlapping shells) the rod slips out of the handle next to the wall (lift 0);
  from the merged `mug_solid.obj` it lifts the mug 76 mm (CoACD 77 mm). `mj_step` took 619 µs (C) and
  812 µs (D) against 16.4 µs for CoACD and 7.0 µs for the single hull: about 50× (noisy). A finer
  octree (`octree_maxdepth` 7 or 8) or more `sdf_initpoints` did not fix the two-shell mesh.
