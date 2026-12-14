"""Lecture 2, slide 7: mass and inertia.

Without an <inertial> element MuJoCo computes mass and inertia from the
geoms, with density rho = 1000 kg/m^3 (water) unless the geom sets another.

    m = rho V                          box volume V = (2a)(2b)(2c) = 8abc
    I_xx = 1/3 m (b^2 + c^2)           MJCF size = half-sizes (a, b, c)

(1/3 with half-sizes is the familiar 1/12 m (B^2 + C^2) with full lengths.)

Run:   python 03_mass_inertia.py
"""

import mujoco
import numpy as np

a, b, c = 0.10, 0.05, 0.02           # half-sizes [m]

# --------------------------------------------------------------------------
# 1. Inferred from the geom, default density
# --------------------------------------------------------------------------
xml = f"""<mujoco><worldbody>
  <body name="box"><freejoint/>
    <geom type="box" size="{a} {b} {c}"/>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)

rho = 1000.0
mass = rho * 8 * a * b * c
I = mass / 3 * np.array([b**2 + c**2, a**2 + c**2, a**2 + b**2])
print("=== 1. Box with half-sizes (0.10, 0.05, 0.02), no <inertial> ===")
print(f"formula : mass = {mass:.4f} kg, I = {I}")
print(f"MuJoCo  : mass = {m.body('box').mass[0]:.4f} kg, "
      f"I = {m.body('box').inertia}")
assert np.isclose(m.body("box").mass[0], mass)
assert np.allclose(m.body("box").inertia, I)
print("Match. (If you used full lengths with 1/3 you would be 4x too large.)")

# --------------------------------------------------------------------------
# 2. Density per geom: an aluminium link instead of water
# --------------------------------------------------------------------------
xml_al = xml.replace('<geom type="box"', '<geom type="box" density="2700"')
m = mujoco.MjModel.from_xml_string(xml_al)
print(f"\n=== 2. density=\"2700\" (aluminium): mass = "
      f"{m.body('box').mass[0]:.4f} kg ({2700 / rho:.1f}x) ===")

# --------------------------------------------------------------------------
# 3. Solid vs hollow: shellinertia (a thin-walled box from CAD is not solid)
# --------------------------------------------------------------------------
# With shellinertia the density is per unit AREA [kg/m^2]: a 1 mm aluminium
# sheet is 2700 kg/m^3 * 0.001 m = 2.7 kg/m^2. Keeping the default 1000
# would mean a 1 m thick water wall.
xml_shell = xml.replace('<geom type="box"',
                        '<geom type="box" shellinertia="true" density="2.7"')
m = mujoco.MjModel.from_xml_string(xml_shell)
area = 8 * (a * b + b * c + a * c)
print(f"=== 3. shellinertia=\"true\", 1 mm aluminium sheet: mass = "
      f"{m.body('box').mass[0]:.4f} kg (2.7 kg/m^2 x area {area:.4f} m^2) ===")

# --------------------------------------------------------------------------
# 4. Explicit inertial values from CAD override the geoms
# --------------------------------------------------------------------------
xml_cad = f"""<mujoco><worldbody>
  <body name="box"><freejoint/>
    <inertial pos="0.01 0 0" mass="0.35" diaginertia="2.1e-4 8.0e-4 9.5e-4"/>
    <geom type="box" size="{a} {b} {c}"/>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml_cad)
print("\n=== 4. <inertial mass=... diaginertia=...> (values from CAD) ===")
print(f"m.body_mass[1]    = {m.body_mass[1]}")
print(f"m.body_inertia[1] = {m.body_inertia[1]}")
print(f"m.body_ipos[1]    = {m.body_ipos[1]}  (centre of mass in body frame)")

# --------------------------------------------------------------------------
# 5. Other shapes the compiler handles for you
# --------------------------------------------------------------------------
print("\n=== 5. Inferred mass of other primitives (rho = 1000) ===")
r, h = 0.03, 0.1                     # radius, half-length
shapes = {
    "sphere":   (f'type="sphere" size="{r}"', 4 / 3 * np.pi * r**3),
    "cylinder": (f'type="cylinder" size="{r} {h}"', np.pi * r**2 * 2 * h),
    "capsule":  (f'type="capsule" size="{r} {h}"',
                 np.pi * r**2 * 2 * h + 4 / 3 * np.pi * r**3),
}
for name, (attrs, volume) in shapes.items():
    m = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody><body><freejoint/><geom {attrs}/></body>"
        f"</worldbody></mujoco>")
    print(f"{name:8s} MuJoCo {m.body_mass[1]:.4f} kg, rho*V = "
          f"{rho * volume:.4f} kg")
