"""Lecture 2, slides 19-22: convex decomposition with CoACD, mesh to MJCF.

  1. Slide 22, option 1: the CoACD code on the mug (threshold 0.05)
  2. Slide 20: vary the threshold. Fewer pieces = faster but less faithful.
     For each result: does the cavity stay open (a ball falls in)? Does the
     handle stay open (is the middle of the handle hole outside all pieces)?
     Candidate collision pairs grow as k1 x k2.
  3. Slide 22: write the MJCF. Each piece is one mesh asset and one
     collision geom on the same body; the original mesh is the visual geom.
  4. Slide 21: V-HACD and obj2mjcf, if they are installed.

CoACD takes 1-3 minutes per threshold on this mug (depending on load), so
the pieces are cached in outputs/mug_coacd_<threshold>/. The first run
decomposes the missing thresholds in parallel; later runs take seconds.
Delete those folders to decompose again.

Run:   python 11_coacd_decompose.py
Then:  python -m mujoco.viewer --mjcf=outputs/mug_coacd.xml
       (press 3 for the collision pieces, 2 to hide the visual mesh)
"""

import importlib.util
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import Delaunay

import mug

HERE = Path(__file__).parent
OUT = HERE / "outputs"
THRESHOLDS = [0.05, 0.1, 0.2, 0.4]
HOLE = np.array([0.049, 0.0, 0.045])    # middle of the handle opening


def handle_open(parts) -> bool:
    """True if the middle of the handle hole lies outside every piece."""
    return all(Delaunay(v).find_simplex(HOLE) < 0 for v, _ in parts)


def ball_rest_height(threshold) -> float:
    spec = mug.mug_spec(threshold)
    ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.2])
    ball.add_freejoint()
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0])
    m = spec.compile()
    d = mujoco.MjData(m)
    while d.time < 1.5:
        mujoco.mj_step(m, d)
    return d.body("ball").xpos[2]


def _decompose(threshold):
    return mug.decompose(threshold, verbose=False)[1]


def main():
    mesh_path = mug.write_mug()

    # ----------------------------------------------------------------------
    # 1. The slide 22 code. mug.decompose() runs exactly these lines:
    #      import coacd, trimesh
    #      mesh  = trimesh.load("mug.obj", force="mesh")
    #      parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces),
    #                              threshold=0.05)
    #    and caches the result.
    # ----------------------------------------------------------------------
    missing = [t for t in THRESHOLDS
               if not (OUT / f"mug_coacd_{t:g}" / "info.json").exists()]
    if missing:
        print(f"Running CoACD for thresholds {missing} in parallel "
              f"(1-3 min) ...")
        with ProcessPoolExecutor(len(missing)) as pool:
            list(pool.map(_decompose, missing))

    print("=== 1. CoACD on the mug, threshold 0.05 (the default) ===")
    parts, seconds = mug.decompose(0.05, verbose=False)
    print(f"parts is a list of (vertices, faces): {len(parts)} convex pieces")
    print(f"first piece: {parts[0][0].shape[0]} vertices, "
          f"{parts[0][1].shape[0]} faces")
    print(f"CoACD time: {seconds:.0f} s (machine shared with other jobs: noisy)")

    # ----------------------------------------------------------------------
    # 2. Threshold sweep
    # ----------------------------------------------------------------------
    print("\n=== 2. Lower threshold, more pieces (slide 20) ===")
    cup_volume = mug.cup_mesh().volume
    single_hull = trimesh.load(mesh_path, force="mesh").convex_hull.volume
    print(f"{'threshold':>9s} {'k':>3s} {'CoACD s':>7s} {'volume/cup':>10s} "
          f"{'ball rests':>11s} {'handle':>7s} {'pairs mug-mug':>13s}")
    print(f"{'1 hull':>9s} {1:3d} {'-':>7s} {single_hull / cup_volume:10.2f} "
          f"{ball_rest_height(None) * 1e3:8.1f} mm {'closed':>7s} {1:13d}")
    for t in THRESHOLDS:
        p, s = mug.decompose(t, verbose=False)
        vol = sum(trimesh.Trimesh(v, f).volume for v, f in p)
        k = len(p)
        print(f"{t:9.2f} {k:3d} {s:7.0f} {vol / cup_volume:10.2f} "
              f"{ball_rest_height(t) * 1e3:8.1f} mm "
              f"{'open' if handle_open(p) else 'closed':>7s} {k * k:13d}")
    print("volume/cup: total piece volume over the true material volume "
          "(1.00 = exact).")
    print("ball rests: 104.6 mm = on top of the rim; about 23 mm = on the "
          "bottom inside.")
    print("pairs mug-mug: candidate geom pairs when two such mugs touch, "
          "k1 x k2.")

    # ----------------------------------------------------------------------
    # 3. Write the MJCF (slide 22)
    # ----------------------------------------------------------------------
    print("\n=== 3. MJCF: one mesh asset and one collision geom per piece ===")
    spec = mug.mug_spec(0.05)
    m = spec.compile()
    print(f"ngeom = {m.ngeom} (floor + 1 visual mesh + {m.ngeom - 2} "
          f"collision pieces), nmesh = {m.nmesh}")
    xml = spec.to_xml().replace(f'meshdir="{OUT}"', 'meshdir="."')
    out = OUT / "mug_coacd.xml"
    out.write_text(xml)
    mujoco.MjModel.from_xml_path(str(out))          # check that it loads
    print(f"Saved {out}")
    for line in xml.splitlines():
        if "mug_col0" in line or "mug_visual" in line or 'name="mug_piece0"' in line:
            print("   " + line.strip())

    # ----------------------------------------------------------------------
    # 4. The other tools on slides 21-22
    # ----------------------------------------------------------------------
    print("\n=== 4. V-HACD and obj2mjcf ===")
    if importlib.util.find_spec("vhacdx"):
        pieces = trimesh.load(mesh_path).convex_decomposition()
        print(f"V-HACD (trimesh + vhacdx): {len(pieces)} pieces")
    else:
        print("V-HACD: not installed here. With `pip install vhacdx`, "
              "trimesh.Trimesh.convex_decomposition() runs it.")
    if shutil.which("obj2mjcf"):
        print("obj2mjcf found: obj2mjcf --obj-dir outputs --save-mjcf --decompose")
    else:
        print("obj2mjcf: not installed here (`pip install obj2mjcf`). Then: "
              "obj2mjcf --obj-dir . --save-mjcf --decompose")


if __name__ == "__main__":
    main()
