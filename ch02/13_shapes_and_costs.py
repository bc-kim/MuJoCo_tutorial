"""Lecture 2, slides 24-25: how a simulator sees shape, and what each shape costs.

Part 1  Primitives and meshes. A primitive is a few numbers (a sphere is one
        radius). A mesh is a list of corner points (vertices) and triangles
        (faces) that wrap the surface; its normals point outward. We print the
        anatomy of the mug mesh: how many vertices and faces, whether it is
        watertight (closed, so it has a volume), and its size.
Part 2  What a contact costs. For each kind of pair we place 50 copies that
        touch and time MuJoCo's collision detection (mj_collision): sphere,
        capsule, box, cylinder and the mug (as its convex hull) on the floor,
        and pairs of shapes against each other. Primitive pairs use dedicated
        formulas; a mesh or a cylinder against another shape goes through the
        general convex routine and costs about ten times more.
        Timings are from the 2-core build machine and are noisy: compare
        them with each other, not with your PC.

Saves outputs/primitives.png and outputs/mug_mesh.png (slide 24). After the terminal output, a viewer
drops one of each shape on the floor with contact points shown and counted.
Space pauses, Right arrow steps once while paused, Backspace drops again.

Run:   python 13_shapes_and_costs.py
       python 13_shapes_and_costs.py --no-window   (terminal output and picture only)
macOS: mjpython 13_shapes_and_costs.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

import mug
import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output and picture only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

MUG = str(mug.write_mug())

# --------------------------------------------------------------------------
# Part 1: the anatomy of a mesh
# --------------------------------------------------------------------------
tm = mug.mug_mesh()
print("=== Part 1 (slide 24): the mug as a triangle mesh ===")
print(f"vertices {len(tm.vertices)}, faces {len(tm.faces)}, edges {len(tm.edges_unique)}")
print(f"watertight {tm.is_watertight}, consistent winding (normals outward) "
      f"{tm.is_winding_consistent}, {tm.body_count} shells (cup and handle; slide 34)")
print(f"size {np.round(tm.extents * 1e3, 1)} mm, volume {tm.volume * 1e6:.1f} cm^3, "
      f"surface {tm.area * 1e4:.1f} cm^2")
m = mujoco.MjModel.from_xml_string(
    f'<mujoco><asset><mesh name="mug" file="{MUG}"/></asset>'
    f'<worldbody><body><geom type="mesh" mesh="mug"/></body></worldbody></mujoco>')
print(f"MuJoCo keeps all {m.mesh_vertnum[0]} vertices for drawing; for collision it uses "
      f"the convex hull ({m.mesh_graph[m.mesh_graphadr[0]]} hull vertices; slide 28)")
print("A sphere, for comparison, is 1 number: its radius.")


def picture(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(4.8, 4.0), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    tris = tm.vertices[tm.faces] * 1e3
    ax.add_collection3d(Poly3DCollection(tris, facecolor=(0.36, 0.55, 0.82, 0.35),
                                         edgecolor=(0.18, 0.31, 0.25, 0.8), linewidth=0.3))
    ax.scatter(*(tm.vertices * 1e3).T, s=2, color="#C0392B")
    ax.set_xlim(-45, 75)
    ax.set_ylim(-60, 60)
    ax.set_zlim(-10, 100)
    ax.set_box_aspect((1, 1, 0.92))
    ax.view_init(elev=22, azim=-60)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.set_title(f"{len(tm.vertices)} vertices (red), {len(tm.faces)} triangles", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


picture(OUT / "mug_mesh.png")


def primitives_picture(path):
    """Sphere, box and capsule with the few numbers that define them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(4.6, 1.5), dpi=200)
    kw = dict(fc=(0.36, 0.55, 0.82, 0.35), ec="#2E4E3F", lw=1.2)
    ax.add_patch(Circle((0, 0), 1.0, **kw))
    ax.add_patch(Rectangle((2.0, -0.8), 2.4, 1.6, **kw))
    ax.add_patch(FancyBboxPatch((5.6, -0.6), 2.6, 1.2, boxstyle="round,pad=0,rounding_size=0.6",
                                **kw))
    arrow = dict(arrowstyle="<->", color="#C0392B", lw=1.0, shrinkA=0, shrinkB=0)
    ax.annotate("", (1.0, 0), (0, 0), arrowprops=arrow)
    ax.text(0.5, 0.12, "r", color="#C0392B", ha="center", fontsize=10)
    ax.annotate("", (4.4, 0), (3.2, 0), arrowprops=arrow)
    ax.annotate("", (3.2, 0.8), (3.2, 0), arrowprops=arrow)
    ax.text(3.8, 0.12, "a", color="#C0392B", ha="center", fontsize=10)
    ax.text(3.32, 0.35, "b", color="#C0392B", fontsize=10)
    ax.annotate("", (7.6, 0), (6.2, 0), arrowprops=arrow)
    ax.annotate("", (7.6, 0.6), (7.6, 0), arrowprops=arrow)
    ax.text(6.9, 0.12, "h", color="#C0392B", ha="center", fontsize=10)
    ax.text(7.72, 0.22, "r", color="#C0392B", fontsize=10)
    for x, name in [(0, "sphere: r"), (3.2, "box: a, b, c"), (6.9, "capsule: r, h")]:
        ax.text(x, -1.25, name, ha="center", va="top", fontsize=9, color="#2B2B2B")
    ax.set_xlim(-1.2, 8.4)
    ax.set_ylim(-1.7, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {path}")


primitives_picture(OUT / "primitives.png")

# --------------------------------------------------------------------------
# Part 2: what each pair costs in collision detection
# --------------------------------------------------------------------------
SHAPES = {
    "sphere": 'type="sphere" size="0.04"',
    "capsule": 'type="capsule" size="0.03 0.04"',
    "box": 'type="box" size="0.04 0.04 0.04"',
    "cylinder": 'type="cylinder" size="0.04 0.04"',
    "mug hull": 'type="mesh" mesh="mug"',
}
N = 50


FLOOR = '<geom type="plane" size="5 5 0.1"/>'


def model(xml_bodies, floor):
    ground = FLOOR if floor else ""
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><asset><mesh name="mug" file="{MUG}"/></asset><worldbody>'
        f'{ground}{xml_bodies}</worldbody></mujoco>')


def on_floor(shape):
    """50 copies dropped on the floor and left to settle: all touching."""
    bodies = "".join(f'<body pos="{(i % 10) * 0.4} {(i // 10) * 0.4} 0.15"><freejoint/>'
                     f'<geom {SHAPES[shape]}/></body>' for i in range(N))
    m = model(bodies, True)
    d = mujoco.MjData(m)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    return m, d


def side_by_side(a, b):
    """50 pairs a | b, gravity off, b moved along x until they overlap by 2 mm."""
    def pair(dx, n=1):
        bodies = "".join(
            f'<body pos="{(i % 10) * 0.5} {(i // 10) * 0.5} 0.5"><freejoint/>'
            f'<geom {SHAPES[a]}/></body>'
            f'<body pos="{(i % 10) * 0.5 + dx} {(i // 10) * 0.5} 0.5"><freejoint/>'
            f'<geom {SHAPES[b]}/></body>' for i in range(n))
        m = model(bodies, False)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return m, d

    def depth(dx):
        m, d = pair(dx)
        return -min((c.dist for c in d.contact[:d.ncon]), default=1.0)

    lo, hi = 0.0, 0.3                 # overlapping at lo, apart at hi
    for _ in range(40):               # bisection: 2 mm overlap
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if depth(mid) > 0.002 else (lo, mid)
    return pair(lo, N)


def time_collision(m, d, reps=3000):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    ncon = d.ncon
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            mujoco.mj_collision(m, d)
        best = min(best, (time.perf_counter() - t) / reps)
    return best / N * 1e6, ncon / N


print("\n=== Part 2 (slide 25): collision detection time per touching pair "
      "(50 pairs, best of 3) ===")
rows = []
for s in SHAPES:
    us, nc = time_collision(*on_floor(s))
    rows.append((f"{s} - floor", us, nc))
for a, b in [("sphere", "sphere"), ("capsule", "capsule"), ("box", "box"),
             ("cylinder", "cylinder"), ("mug hull", "box"), ("mug hull", "mug hull")]:
    us, nc = time_collision(*side_by_side(a, b))
    rows.append((f"{a} - {b}", us, nc))
for name, us, nc in rows:
    print(f"{name:22s} {us:6.2f} us per pair   {nc:.0f} contact(s)")
print("Primitives use dedicated formulas; cylinder-cylinder and anything with a mesh use the\n"
      "general convex routine (slide 28). Use meshes where the shape matters, primitives elsewhere.")


# --------------------------------------------------------------------------
# Viewer: one of each shape dropped on the floor
# --------------------------------------------------------------------------
def show_viewer(speed):
    import mujoco.viewer

    names = list(SHAPES)
    bodies = "".join(f'<body name="b{i}" pos="{i * 0.15 - 0.3} 0 0.15" euler="20 30 0">'
                     f'<freejoint/><geom {SHAPES[s]} rgba="0.36 0.55 0.82 1"/></body>'
                     for i, s in enumerate(names))
    m = model('<light pos="0 -1 2" dir="0 1 -1"/>' + bodies, True)
    d = mujoco.MjData(m)
    keys = viz.Keys()
    per_frame = 8
    frame_dt = per_frame * m.opt.timestep / speed

    def contacts(body):
        return sum(body in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
                   for c in d.contact[:d.ncon])

    def panel():
        values = [f"{contacts(i + 1)} contact(s) with the floor" for i in range(len(names))]
        return "\n".join(names), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        v.cam.lookat[:] = [0, 0, 0.02]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.9, 90, -25
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    mujoco.mj_resetData(m, d)
            for _ in range(keys.ticks(per_frame)):
                mujoco.mj_step(m, d)
            with v.lock():
                v.user_scn.ngeom = 0
                for i, s in enumerate(names):
                    viz.add_label(v.user_scn, [i * 0.15 - 0.3, -0.08, 0.0], s)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="drop again",
                                 extra=[("time", f"{d.time:.2f} s")])),
            ])
            viz.pace(frame_start, frame_dt)


if not args.no_window:
    print("\nOpening the viewer: sphere, capsule, box, cylinder and mug dropped on the floor.")
    show_viewer(args.speed)
