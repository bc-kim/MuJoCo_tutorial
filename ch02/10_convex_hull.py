"""Lecture 2, slides 16-18: the convex hull, and where a single hull fails.

  1. Slide 16: the cup cross-section S and conv(S) in 2D. Every convex
     combination sum(l_i x_i) of points of S lies in the hull.
  2. Slide 17: MuJoCo replaces a mesh by its convex hull for collision.
     Hull size of the mug mesh, and what maxhullvert does to it.
  3. Slide 18: drop a ball into the mug.
       single hull            the ball rests on top of the opening
       hand-placed primitives the ball falls inside (the first fix)

Run:   python 10_convex_hull.py          (saves plots/images to outputs/)
       python 10_convex_hull.py --show   (also opens the 2D plot)
Also:  python -m mujoco.viewer --mjcf=mug_single_hull.xml
"""

import argparse
from pathlib import Path

import matplotlib
import mediapy
import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, Delaunay

import mug

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def section_1_2d(plt):
    print("=== 1. Slide 16: conv(S) of the cup cross-section ===")
    R, W, H, B = mug.R_OUT, mug.WALL, mug.HEIGHT, mug.BOTTOM
    # U-shaped cross-section (outline, counter-clockwise)
    S = np.array([[-R, 0], [R, 0], [R, H], [R - W, H], [R - W, B],
                  [-R + W, B], [-R + W, H], [-R, H]])
    hull = ConvexHull(S)
    print(f"area of S = {polygon_area(S) * 1e4:.1f} cm^2, area of conv(S) = "
          f"{hull.volume * 1e4:.1f} cm^2  (2D 'volume' is area)")
    print(f"hull vertices: {len(hull.vertices)} of the {len(S)} corners "
          f"(the inner corners are not on the hull)")

    # The definition: random convex combinations of points of S
    rng = np.random.default_rng(0)
    pts_in_S = S[rng.integers(len(S), size=(2000, 3))]      # 3 points each
    lam = rng.dirichlet(np.ones(3), size=2000)             # l >= 0, sum = 1
    combos = np.einsum("nk,nkd->nd", lam, pts_in_S)
    inside = Delaunay(S[hull.vertices]).find_simplex(combos) >= 0
    in_opening = np.sum((np.abs(combos[:, 0]) < R - W) & (combos[:, 1] > B))
    print(f"2000 random convex combinations: {inside.sum()} inside conv(S); "
          f"{in_opening} of them in the cup's opening, which is not in S")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.fill(S[:, 0] * 100, S[:, 1] * 100, color="tab:blue", alpha=0.8,
            label="S (cup cross-section)")
    hv = np.append(hull.vertices, hull.vertices[0])
    ax.plot(S[hv, 0] * 100, S[hv, 1] * 100, "--", color="tab:orange", lw=2,
            label="conv(S)")
    ax.plot(combos[::10, 0] * 100, combos[::10, 1] * 100, ".", ms=2,
            color="gray", label=r"$\sum_i \lambda_i x_i$ samples")
    ax.set_aspect("equal")
    ax.set(xlabel="x [cm]", ylabel="z [cm]",
           title="The convex hull fills the cavity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    png = OUT / "convex_hull_2d.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")


def hull_counts(model, mesh_id=0):
    """Number of vertices and faces of a mesh's convex hull in mjModel.
    mesh_graph stores, per mesh: [numvert, numface, ...]."""
    adr = model.mesh_graphadr[mesh_id]
    return model.mesh_graph[adr], model.mesh_graph[adr + 1]


def section_2_hull():
    print("\n=== 2. Slide 17: a mesh geom collides as its convex hull ===")
    mesh = trimesh.load(mug.write_mug(), force="mesh")
    print(f"mug mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"cup volume {mug.cup_mesh().volume * 1e6:.0f} cm^3, hull volume "
          f"{mesh.convex_hull.volume * 1e6:.0f} cm^3 "
          f"(the hull is {mesh.convex_hull.volume / mug.cup_mesh().volume:.1f}x"
          f" the material)")
    print("maxhullvert   hull vertices   hull faces")
    for mhv in [-1, 64, 32, 16, 8]:
        spec = mujoco.MjSpec.from_file(str(HERE / "mug_single_hull.xml"))
        spec.mesh("mug").maxhullvert = mhv
        nv, nf = hull_counts(spec.compile())
        print(f"{mhv:11d}   {nv:13d}   {nf:10d}")
    print("Rendering keeps the full mesh; only the collision shape changes.")


def primitive_cup() -> mujoco.MjSpec:
    """The mug cavity approximated by hand-placed boxes (slide 18, fix 1)."""
    spec = mujoco.MjSpec.from_file(str(HERE / "mug_single_hull.xml"))
    spec.compiler.degree = False
    body = spec.body("mug")
    spec.delete(spec.geom("mug"))
    n = 20                                       # boxes around the wall
    r_mid = mug.R_OUT - mug.WALL / 2
    half_w = np.pi * r_mid / n * 1.05            # slight overlap
    for k in range(n):
        a = 2 * np.pi * k / n
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[mug.WALL / 2, half_w, mug.HEIGHT / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), mug.HEIGHT / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                      rgba=[0.95, 0.85, 0.6, 1])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[mug.R_OUT, mug.BOTTOM / 2, 0],
                  pos=[0, 0, mug.BOTTOM / 2], rgba=[0.95, 0.85, 0.6, 1])
    return spec


def drop_ball(model, t_end=1.5):
    d = mujoco.MjData(model)
    while d.time < t_end:
        mujoco.mj_step(model, d)
    return d


def section_3_ball():
    print("\n=== 3. Slide 18: drop a ball (r = 15 mm) into the mug ===")
    hull_model = mujoco.MjModel.from_xml_path(str(HERE / "mug_single_hull.xml"))
    prim_model = primitive_cup().compile()
    results = {}
    for name, model in [("single convex hull", hull_model),
                        ("primitives (21 geoms)", prim_model)]:
        d = drop_ball(model)
        z = d.body("ball").xpos[2]
        results[name] = (model, d)
        where = ("on top of the opening" if z > mug.HEIGHT
                 else "inside, on the bottom")
        print(f"{name:22s}: ball rests at z = {z * 1000:5.1f} mm, {where}")
    print(f"(rim at {mug.HEIGHT * 1000:.0f} mm, inner bottom at "
          f"{mug.BOTTOM * 1000:.0f} mm, ball radius 15 mm)")

    # Pictures: the hull is drawn with the convex-hull flag
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.01, 0, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.32, 60, -55
    images = []
    for name, (model, d) in results.items():
        opt = mujoco.MjvOption()
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
        with mujoco.Renderer(model, 400, 400) as r:
            r.update_scene(d, cam, scene_option=opt)
            images.append(r.render())
    png = OUT / "single_hull_vs_primitives.png"
    mediapy.write_image(png, np.concatenate(images, axis=1))
    print(f"Saved {png} (left: single hull, right: primitives)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    section_1_2d(plt)
    section_2_hull()
    section_3_ball()
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
