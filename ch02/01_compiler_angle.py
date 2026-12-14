"""Lecture 2, slides 3-4: the parts of an MJCF file and the compiler element.

One small model uses every top-level section from the slide 3 table
(compiler, option, default, asset, worldbody, actuator, sensor). Then the
same joint range is compiled under different compiler settings to show the
"small settings, big consequences" of slide 4:

  angle            range="0 90" means 90 degrees by default, 90 rad with
                   angle="radian" (about 14 full turns)
  autolimits       a range alone switches the limit on
  inertiafromgeom  where mass and inertia come from

Run:   python 01_compiler_angle.py
"""

import mujoco
import numpy as np

# --------------------------------------------------------------------------
# 1. Every top-level section of slide 3 in one file
# --------------------------------------------------------------------------
ALL_SECTIONS = """
<mujoco model="sections">
  <compiler angle="radian" autolimits="true"/>          <!-- how to read the file -->
  <option timestep="0.002" gravity="0 0 -9.81"/>        <!-- how to simulate -->
  <default>                                             <!-- shared attribute values -->
    <joint damping="0.1"/>
  </default>
  <asset>                                               <!-- meshes, textures, materials -->
    <material name="blue" rgba=".2 .4 .8 1"/>
  </asset>
  <worldbody>                                           <!-- the kinematic tree -->
    <body name="pendulum" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" range="-1.57 1.57"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" material="blue"/>
    </body>
  </worldbody>
  <actuator>                                            <!-- motors (Lecture 4) -->
    <motor name="torque" joint="hinge" ctrlrange="-1 1"/>
  </actuator>
  <sensor>                                              <!-- measurements (Lecture 4) -->
    <jointpos name="angle" joint="hinge"/>
  </sensor>
</mujoco>
"""
m = mujoco.MjModel.from_xml_string(ALL_SECTIONS)
print("=== 1. All sections of slide 3 compile into one mjModel ===")
print(f"nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom} nmat={m.nmat} "
      f"nu={m.nu} nsensor={m.nsensor}")
print(f"joint damping from <default>: {m.dof_damping}")
print(f"actuator ctrlrange: {m.actuator_ctrlrange}  (ctrllimited switched on "
      f"by autolimits: {bool(m.actuator_ctrllimited[0])})")


# --------------------------------------------------------------------------
# 2. The angle attribute: the same "0 90" read two ways (slide 4)
# --------------------------------------------------------------------------
def hinge_model(compiler: str, joint_attrs: str = 'range="0 90"') -> str:
    return f"""
<mujoco>
  {compiler}
  <worldbody>
    <body name="link">
      <joint name="j" type="hinge" axis="0 0 1" {joint_attrs}/>
      <geom type="box" size="0.1 0.05 0.02"/>
    </body>
  </worldbody>
</mujoco>"""


print("\n=== 2. compiler angle: range=\"0 90\" ===")
for compiler in ['<compiler/>',                       # MJCF default: degrees
                 '<compiler angle="degree"/>',
                 '<compiler angle="radian"/>']:
    m = mujoco.MjModel.from_xml_string(hinge_model(compiler))
    upper = m.jnt_range[0, 1]          # always stored in radians
    print(f"{compiler:28s} -> jnt_range[upper] = {upper:8.4f} rad "
          f"= {np.degrees(upper):7.1f} deg = {upper / (2 * np.pi):5.2f} turns")
print("The compiled model (and the whole Python API) is always in radians.")

# Menagerie models set angle="radian": check before you mix files.
from robot_descriptions import panda_mj_description  # noqa: E402
spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)
unit = ("degree" if spec.compiler.degree else "radian")
print(f"Menagerie panda.xml compiler angle: {unit}")

# --------------------------------------------------------------------------
# 3. autolimits: does a range switch the limit on?
# --------------------------------------------------------------------------
print("\n=== 3. compiler autolimits ===")
for compiler in ['<compiler autolimits="true"/>',      # MJCF default
                 '<compiler autolimits="false"/>']:
    try:
        m = mujoco.MjModel.from_xml_string(hinge_model(compiler))
        print(f"{compiler:32s} -> jnt_limited = {bool(m.jnt_limited[0])}")
    except ValueError as e:
        # With autolimits="false" a range without limited="true" is an error
        first = str(e).splitlines()[0]
        print(f"{compiler:32s} -> compile error: {first}")
m = mujoco.MjModel.from_xml_string(
    hinge_model('<compiler autolimits="false"/>',
                'range="0 90" limited="true"'))
print(f"{'autolimits=false + limited=true':32s} -> jnt_limited = "
      f"{bool(m.jnt_limited[0])}")

# --------------------------------------------------------------------------
# 4. inertiafromgeom: where mass and inertia come from
# --------------------------------------------------------------------------
print("\n=== 4. compiler inertiafromgeom ===")
with_inertial = """
<mujoco>
  <compiler inertiafromgeom="{flag}"/>
  <worldbody>
    <body name="link">
      <joint type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.5" diaginertia="0.01 0.01 0.01"/>
      <geom type="box" size="0.1 0.05 0.02"/>
    </body>
  </worldbody>
</mujoco>"""
for flag in ["auto", "true"]:
    m = mujoco.MjModel.from_xml_string(with_inertial.format(flag=flag))
    print(f'inertiafromgeom="{flag}": body mass = {m.body_mass[1]:.3f} kg '
          f"(inertial says 2.5 kg, geom box at 1000 kg/m^3 gives "
          f"{1000 * 0.2 * 0.1 * 0.04:.3f} kg)")
print('"auto" (default) uses <inertial> when present, "true" always uses '
      "the geoms.")
print('"false" requires an <inertial> in every body that moves.')
