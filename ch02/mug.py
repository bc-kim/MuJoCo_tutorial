"""Lecture 2, slides 14 and 24-38: helper that builds the mug used in the collision demos.

The slides use "mug.obj" as the running example. So that every script runs
without downloading anything, this module builds a mug from simple pieces:

  body    a cup (outer wall, rim, inner wall, bottom) revolved around z
  handle  a C-shaped tube on the +x side whose ends sink into the wall

The two parts are concatenated, not merged with a boolean, so the mesh has
overlapping parts. MuJoCo does not care (it collides the convex hull), and
CoACD repairs the mesh in its preprocessing step before cutting it.

It also wraps CoACD (slide 35) and caches the convex pieces in outputs/, so
the demo scripts do not have to decompose the mug again every time.

Run:   python mug.py        (writes outputs/mug.obj and prints its size)
"""

import json
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).parent
OUT = HERE / "outputs"

# Mug dimensions [m]
R_OUT = 0.040     # outer radius of the cup
WALL = 0.005      # wall thickness
HEIGHT = 0.090    # cup height
BOTTOM = 0.008    # bottom thickness
HANDLE_R = 0.028  # radius of the handle arc (centre line)
HANDLE_T = 0.006  # radius of the handle tube


def cup_mesh(sections: int = 48) -> trimesh.Trimesh:
    """A closed cup: revolve the cross-section from slide 27 around z."""
    r_in = R_OUT - WALL
    # Half cross-section in the (r, z) plane, from the axis at the bottom,
    # out, up the outside, over the rim, down the inside, back to the axis.
    profile = np.array([
        [0.0, 0.0],
        [R_OUT, 0.0],
        [R_OUT, HEIGHT],
        [r_in, HEIGHT],
        [r_in, BOTTOM],
        [0.0, BOTTOM],
    ])
    return trimesh.creation.revolve(profile, sections=sections)


def handle_mesh(n_arc: int = 24, n_ring: int = 12) -> trimesh.Trimesh:
    """A C-shaped tube in the x-z plane, with capped ends inside the wall."""
    cx, cz = R_OUT - 0.004, HEIGHT / 2        # arc centre, just inside wall
    # Arc angles: from below to above the centre, through the +x side.
    phis = np.linspace(-np.pi / 2 - 0.15, np.pi / 2 + 0.15, n_arc)
    thetas = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    verts = []
    for phi in phis:
        centre = np.array([cx + HANDLE_R * np.cos(phi), 0.0,
                           cz + HANDLE_R * np.sin(phi)])
        radial = np.array([np.cos(phi), 0.0, np.sin(phi)])   # in x-z plane
        y_axis = np.array([0.0, 1.0, 0.0])
        for th in thetas:
            verts.append(centre + HANDLE_T * (np.cos(th) * radial
                                              + np.sin(th) * y_axis))
    verts = np.array(verts)
    faces = []
    for i in range(n_arc - 1):
        for j in range(n_ring):
            a = i * n_ring + j
            b = i * n_ring + (j + 1) % n_ring
            c = (i + 1) * n_ring + j
            d = (i + 1) * n_ring + (j + 1) % n_ring
            faces += [[a, c, b], [b, c, d]]
    # Caps: one centre vertex per end, fan of triangles
    for k, i in enumerate([0, n_arc - 1]):
        phi = phis[i]
        centre = [cx + HANDLE_R * np.cos(phi), 0.0, cz + HANDLE_R * np.sin(phi)]
        verts = np.vstack([verts, centre])
        ci = len(verts) - 1
        for j in range(n_ring):
            a = i * n_ring + j
            b = i * n_ring + (j + 1) % n_ring
            faces.append([ci, b, a] if k == 0 else [ci, a, b])
    mesh = trimesh.Trimesh(verts, np.array(faces), process=True)
    mesh.fix_normals()
    return mesh


def mug_mesh() -> trimesh.Trimesh:
    """Cup plus handle as one triangle mesh (base at z = 0)."""
    return trimesh.util.concatenate([cup_mesh(), handle_mesh()])


def write_mug(path: Path | None = None) -> Path:
    """Save the mug as an OBJ file (default: outputs/mug.obj)."""
    path = path or OUT / "mug.obj"
    path.parent.mkdir(exist_ok=True)
    mug_mesh().export(path)
    return path


def solid_mesh() -> trimesh.Trimesh:
    """Cup and handle merged into ONE closed solid, as CAD exports a part
    (slides 34 and 38). Needs a boolean backend: pip install manifold3d."""
    try:
        return trimesh.boolean.union([cup_mesh(), handle_mesh()])
    except Exception as err:  # no backend installed
        raise SystemExit("Merging cup and handle needs a boolean backend: "
                         "pip install manifold3d") from err


def write_solid(path: Path | None = None, scale: float = 1.0) -> Path:
    """Save the merged mug (default: outputs/mug_solid.obj). scale=1000
    writes it in millimetres, as many CAD tools export by default."""
    path = path or OUT / "mug_solid.obj"
    path.parent.mkdir(exist_ok=True)
    mesh = solid_mesh()
    mesh.apply_scale(scale)
    mesh.export(path)
    return path


def decompose(threshold: float = 0.05, seed: int = 0, verbose: bool = True):
    """Run CoACD on the mug, cached in outputs/mug_coacd_<threshold>/.

    Returns (parts, seconds): parts is a list of (vertices, faces), one per
    convex piece; seconds is the CoACD run time (from the cache if cached).
    """
    import coacd

    folder = OUT / f"mug_coacd_{threshold:g}"
    info_file = folder / "info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        parts = []
        for i in range(info["k"]):
            piece = trimesh.load(folder / f"piece_{i:02d}.obj", force="mesh",
                                 process=False)
            parts.append((np.asarray(piece.vertices), np.asarray(piece.faces)))
        if verbose:
            print(f"  (loaded {info['k']} CoACD pieces from {folder.name}/)")
        return parts, info["seconds"]

    # This is the slide 35 code, with the mesh built here instead of loaded.
    coacd.set_log_level("error")
    mesh = trimesh.load(write_mug(), force="mesh")
    start = time.perf_counter()
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces),
                            threshold=threshold, seed=seed)
    seconds = time.perf_counter() - start

    folder.mkdir(parents=True, exist_ok=True)
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).export(folder / f"piece_{i:02d}.obj")
    info_file.write_text(json.dumps({"k": len(parts), "seconds": seconds,
                                     "threshold": threshold}))
    if verbose:
        print(f"  (CoACD threshold {threshold}: {len(parts)} pieces "
              f"in {seconds:.1f} s, saved to {folder.name}/)")
    return [(np.asarray(v), np.asarray(f)) for v, f in parts], seconds


def mug_spec(threshold: float | None = None, free: bool = False,
             pos=(0.0, 0.0, 0.0), name: str = "mug",
             spec: mujoco.MjSpec | None = None) -> mujoco.MjSpec:
    """Add a mug to an MjSpec (a new one with floor and light by default).

    threshold=None  Model A: one mesh geom that renders the mesh and
                    collides as its convex hull.
    threshold=0.05  Model B: the mesh is visual only (contype = conaffinity
                    = 0, group 2); each CoACD piece is one mesh asset and one
                    collision geom (group 3) on the same body (slide 35).
    free=True gives the mug a free joint and the same explicit inertial in
    both models, so the two differ only in their collision geometry.
    """
    write_mug()
    if spec is None:
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        spec.meshdir = str(OUT)
        spec.option.timestep = 0.002
        spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0.5, 0.5, 0.01], rgba=[0.9, 0.9, 0.9, 1])
    spec.add_mesh(name=f"{name}_mesh", file="mug.obj")
    body = spec.worldbody.add_body(name=name, pos=list(pos))
    colour = [0.95, 0.85, 0.6, 1]
    if free:
        body.add_freejoint()
        cup = cup_mesh()
        body.explicitinertial = True
        body.mass = 0.30                                # a ceramic mug
        body.ipos = list(cup.center_mass)
        body.inertia = list(np.diag(cup.moment_inertia) * 0.30 / cup.mass)
    if threshold is None:
        body.add_geom(name=f"{name}_hull", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=f"{name}_mesh", rgba=colour)
        return spec
    body.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                  meshname=f"{name}_mesh", rgba=colour, contype=0,
                  conaffinity=0, group=2, density=0)
    parts, _ = decompose(threshold, verbose=False)
    folder = f"mug_coacd_{threshold:g}"
    rng = np.random.default_rng(1)
    for i in range(len(parts)):
        spec.add_mesh(name=f"{name}_piece{i}", file=f"{folder}/piece_{i:02d}.obj")
        body.add_geom(name=f"{name}_col{i}", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=f"{name}_piece{i}", group=3, density=0,
                      rgba=list(rng.uniform(0.2, 1.0, 3)) + [1])
    return spec


if __name__ == "__main__":
    mesh = mug_mesh()
    path = write_mug()
    hull = mesh.convex_hull
    print(f"Wrote {path}")
    print(f"vertices {len(mesh.vertices)}, faces {len(mesh.faces)}")
    print(f"bounding box: {mesh.bounds[0].round(3)} to {mesh.bounds[1].round(3)}")
    print(f"cup volume {cup_mesh().volume * 1e6:.1f} cm^3, "
          f"convex hull volume {hull.volume * 1e6:.1f} cm^3")
