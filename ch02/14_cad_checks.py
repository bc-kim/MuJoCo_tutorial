"""Lecture 2, slides 14 and 34: from CAD to MJCF, checked.

Part 1 (slide 14)  Mass and inertia from CAD. CAD knows the material; MuJoCo
        only sees geometry. We play the CAD tool: the mug as one PLA solid
        (1.24 g/cm^3, a typical datasheet value) gives mass, centre of mass and
        inertia in g and mm, as a CAD report would. We convert them to kg, m and
        kg m^2 (g mm^2 x 1e-9), write the <inertial> element, and compare with
        what MuJoCo infers from the same mesh with density="1240". For a
        non-convex mesh the default (mesh inertia="legacy") overcounts the
        volume; inertia="exact" agrees with CAD. Last, the scale reading of a
        printed part rescales mass and inertia (the 61 g reading is an example
        value, not a measurement).
Part 2 (slide 34)  Check every exported mesh before writing MJCF:
        watertight, number of separate shells (bodies), extents (metres or
        millimetres?), volume and face count, for three files: mug.obj (cup and
        handle as two overlapping shells), mug_solid.obj (one merged solid) and
        mug_solid_mm.stl (the same solid exported in mm). Then what MuJoCo makes
        of the mm file with and without scale="0.001 0.001 0.001", what it says
        to a STEP file, and how the number of triangles sets the volume error.

After the terminal output, a viewer shows the mm mug next to the metre mug,
both made of PLA: the mm one is 1000 times larger and 10^9 times heavier.

Needs trimesh and manifold3d (pip install trimesh manifold3d).

Run:   python 14_cad_checks.py
       python 14_cad_checks.py --no-window   (terminal output only)
       python 14_cad_checks.py --weighed 61  (your own scale reading in g)
macOS: mjpython 14_cad_checks.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh

import mug
import viz

HERE = Path(__file__).parent
OUT = HERE / "outputs"
RHO_PLA = 1240.0                       # kg/m^3 = 1.24 g/cm^3 (typical PLA)

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--weighed", type=float, default=61.0,
                    help="scale reading of the printed mug in g (example value)")
args = parser.parse_args()

SOLID = mug.write_solid()                                     # metres
SOLID_MM = mug.write_solid(OUT / "mug_solid_mm.stl", 1000.0)  # millimetres
SHELLS = mug.write_mug()                                      # two shells


def model(mesh_file, inertia=None, scale=None, explicit=None):
    """A free body with one mesh geom; MuJoCo infers mass unless explicit."""
    spec = mujoco.MjSpec()
    mesh = spec.add_mesh(name="m", file=str(mesh_file))
    if inertia:
        mesh.inertia = getattr(mujoco.mjtMeshInertia, f"mjMESH_INERTIA_{inertia.upper()}")
    if scale:
        mesh.scale = [scale] * 3
    body = spec.worldbody.add_body(name="mug")
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", density=RHO_PLA)
    if explicit:
        body.explicitinertial = True
        body.mass, body.ipos, body.fullinertia = explicit
    return spec.compile()


# --------------------------------------------------------------------------
# Part 1: mass and inertia from CAD
# --------------------------------------------------------------------------
print("=== Part 1 (slide 14): mass and inertia from CAD ===")
cad = trimesh.load(SOLID_MM, force="mesh")         # the part, in mm
cad.density = RHO_PLA * 1e-6                       # g/mm^3
I = cad.moment_inertia                             # about the centre of mass
print(f"CAD report (PLA {RHO_PLA / 1000:.2f} g/cm^3, units g and mm):")
print(f"  mass {cad.mass:.1f} g, centre of mass {np.round(cad.center_mass, 2)} mm")
print(f"  inertia about the centre of mass [g mm^2]: Ixx {I[0, 0]:.4g}  "
      f"Iyy {I[1, 1]:.4g}  Izz {I[2, 2]:.4g}  Ixz {I[0, 2]:.4g}")

mass = cad.mass * 1e-3                             # g -> kg
pos = cad.center_mass * 1e-3                       # mm -> m
full = np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]) * 1e-9  # g mm^2 -> kg m^2
print("Converted (g x 1e-3, mm x 1e-3, g mm^2 x 1e-9):")
print(f'  <inertial pos="{pos[0]:.5f} {pos[1]:.0f} {pos[2]:.5f}" mass="{mass:.4f}"\n'
      f'            fullinertia="{full[0]:.4e} {full[1]:.4e} {full[2]:.4e} 0 {full[4]:.3e} 0"/>')
m_cad = model(SOLID, explicit=(mass, pos, full))
ref = m_cad.body_inertia[1].copy()
print(f"  MuJoCo with that <inertial>: mass {m_cad.body_mass[1]:.4f} kg, "
      f"principal inertia {np.round(ref * 1e6, 1)} x 1e-6 kg m^2")

print(f'MuJoCo from the same mesh, density="{RHO_PLA:.0f}", no <inertial>:')
for name, note in [(None, "the default"), ("convex", "the convex hull"),
                   ("exact", "needs a closed mesh")]:
    m = model(SOLID, inertia=name)
    label = f'inertia="{name or "legacy"}"'
    print(f"  {label:18s} mass {m.body_mass[1]:.3f} kg  ({m.body_mass[1] / mass:4.2f}x CAD, "
          f"{note})")
print("  The default overcounts the volume of a non-convex mesh: use the CAD values, "
      'or inertia="exact".')

m_bad = model(SOLID, explicit=(mass, pos, full * 1e9))
print(f"Units slip: g mm^2 pasted as kg m^2 -> largest inertia {m_bad.body_inertia[1][0]:.3g} "
      f"instead of {ref[0]:.3g} kg m^2;\n  MuJoCo compiles it without a warning.")

ratio = args.weighed / cad.mass
print(f"Weighed print: {args.weighed:.0f} g (example reading, e.g. 20% infill) / "
      f"{cad.mass:.1f} g CAD = {ratio:.3f}")
print(f'  -> mass="{mass * ratio:.4f}", fullinertia x {ratio:.3f} '
      "(assumes the missing material is spread evenly)")

# --------------------------------------------------------------------------
# Part 2: check every exported mesh
# --------------------------------------------------------------------------
print("\n=== Part 2 (slide 34): check each exported mesh before writing MJCF ===")
print(f"{'file':18s} {'watertight':>10s} {'bodies':>6s}   {'extents':22s} "
      f"{'volume':>10s} {'faces':>6s}")
for path in [SHELLS, SOLID, SOLID_MM]:
    t = trimesh.load(path, force="mesh")
    ext = " ".join(f"{e:.3f}" if e < 1 else f"{e:.1f}" for e in t.extents)
    print(f"{path.name:18s} {str(t.is_watertight):>10s} {t.body_count:6d}   {ext:22s} "
          f"{t.volume:10.3e} {len(t.faces):6d}")
shells = trimesh.load(SHELLS, force="mesh")
solid = trimesh.load(SOLID, force="mesh")
print("  extents about 0.1 -> metres; about 100 -> millimetres.")
print(f"  bodies 2: cup and handle are separate shells that overlap; the overlap "
      f"({(shells.volume - solid.volume) * 1e6:.1f} cm^3) is counted twice.")

print(f'MuJoCo, density="{RHO_PLA:.0f}", inertia="exact":')
for path, scale, note in [(SOLID, None, ""), (SOLID_MM, None, "  <- 1000^3 too heavy"),
                          (SOLID_MM, 0.001, "")]:
    m = model(path, inertia="exact", scale=scale)
    label = path.name + (' with scale="0.001 0.001 0.001"' if scale else "")
    print(f"  {label:48s} {m.body_mass[1]:10.4g} kg{note}")

step = OUT / "mug.step"
step.write_text("ISO-10303-21;\n")              # stands in for a STEP export
try:
    model(step)
except ValueError as err:
    print(f"STEP file: {str(err).splitlines()[0].replace(str(step), step.name)}")
step.unlink()

r_in = mug.R_OUT - mug.WALL
exact = np.pi * (mug.R_OUT ** 2 * mug.HEIGHT - r_in ** 2 * (mug.HEIGHT - mug.BOTTOM))
print(f"Resolution: the cup alone, exact volume {exact * 1e6:.1f} cm^3")
for n in [8, 16, 48, 192]:
    c = mug.cup_mesh(sections=n)
    print(f"  {n:4d} sections: {len(c.faces):5d} faces, volume {c.volume * 1e6:6.1f} cm^3 "
          f"({(c.volume / exact - 1) * 100:+5.1f}%)")


# --------------------------------------------------------------------------
# Viewer: the mm export next to the metre export
# --------------------------------------------------------------------------
def show_viewer():
    import mujoco.viewer

    spec = mujoco.MjSpec()
    for name, path in [("m", SOLID), ("mm", SOLID_MM)]:
        spec.add_mesh(name=name, file=str(path),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
    spec.worldbody.add_light(pos=[0, 0, 300], dir=[0, 0, -1],
                            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[300, 300, 1],
                            rgba=[0.9, 0.9, 0.9, 1])
    for name, x in [("m", -0.2), ("mm", 70.0)]:
        b = spec.worldbody.add_body(name=name, pos=[x, 0, 0])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, density=RHO_PLA,
                   rgba=[0.95, 0.85, 0.6, 1])
    spec.visual.map.zfar = 5000
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    keys = viz.Keys(step_key=False)
    labels = "\n".join(["metre file (left, tiny)", "millimetre file (right)", "",
                        "same file, scale 0.001"])
    values = "\n".join([f"{m.body_mass[m.body('m').id]:.3f} kg, 0.11 m wide",
                        f"{m.body_mass[m.body('mm').id]:.3g} kg, 110 m wide", "",
                        "back to the left mug"])
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [40, 0, 30]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 260, 90, -15
        while v.is_running():
            start = time.perf_counter()
            v.sync()
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, labels, values),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 "Zoom in on the left\nClose window", "to find the metre mug\nend the script"),
            ])
            viz.pace(start, 1 / 30)


if not args.no_window:
    print("\nOpening the viewer: the millimetre export next to the metre export.")
    show_viewer()
