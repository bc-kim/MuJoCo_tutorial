"""Lecture 2, slides 6-9: elements and attributes, the seven top-level
sections of an MJCF file, compiler vs option vs default, and the compiler
element.

One small model (a pendulum, the file on slide 6) uses all seven top-level
sections of slide 7 (compiler, option, default, asset, worldbody, actuator,
sensor); the script prints what each section created, and the errors for a
misspelled element and attribute (slide 6). A second model shows where
compiler, option and default end up after compiling (slide 8): compiler and
default leave only numbers in mjModel (m.compiler and m.default do not
exist), option stays as m.opt, and an mjSpec still holds all three. Then the
same joint range is compiled under different compiler settings to show the
"small settings, big consequences" of slide 9:

  angle            range="0 90" means 90 degrees by default, 90 rad with
                   angle="radian" (about 14 full turns)
  autolimits       a range alone switches the limit on
  inertiafromgeom  where mass and inertia come from
  meshdir          the folder of the mesh file named in <asset>

The script prints everything to the terminal first, then opens a MuJoCo
viewer: three pointers on hinges, each compiled from range="0 90" under a
different compiler setting, all pushed by the same constant torque.
    blue    <compiler/> (degrees)          stops at 90 deg
    orange  <compiler angle="radian"/>     stops after 90 rad = 14.3 turns
    green   autolimits="false", limited="false": the range is ignored
Red lines mark each joint's upper limit. A panel shows jnt_range,
jnt_limited and the joint angle live; a plot shows q(t) in turns.
Space pauses, Right arrow steps once while paused, Backspace restarts.

Run:   python 01_compiler_angle.py
       python 01_compiler_angle.py --speed 0.5   (slow motion)
       python 01_compiler_angle.py --no-window   (terminal output only)
macOS: mjpython 01_compiler_angle.py            (the viewer needs mjpython)
"""

import argparse
import os
import tempfile
import time

import mujoco
import numpy as np

import viz

# --------------------------------------------------------------------------
# 1. The seven top-level sections of slide 7 in one file (slide 6 shows it)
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
print("=== 1. The seven top-level sections of slide 7 compile into one "
      "mjModel ===")
print(f"nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom} nmat={m.nmat} "
      f"nu={m.nu} nsensor={m.nsensor}")
print("What each section created:")
print("  compiler, option, default -> nothing to count; they set values "
      "(slide 8)")
print(f"  asset     -> nmat = {m.nmat}  (material \"blue\")")
print(f"  worldbody -> nbody = {m.nbody} (world + pendulum), njnt = {m.njnt}, "
      f"ngeom = {m.ngeom}")
print(f"  actuator  -> nu = {m.nu}  (motor \"torque\")")
print(f"  sensor    -> nsensor = {m.nsensor}  (jointpos \"angle\")")
print(f"joint damping from <default>: {m.dof_damping}")
print(f"actuator ctrlrange: {m.actuator_ctrlrange}  (ctrllimited switched on "
      f"by autolimits: {bool(m.actuator_ctrllimited[0])})")

# Elements and attributes (slide 6): MuJoCo checks every name against its
# schema, so a misspelled element or attribute stops the compile.
print("\nA misspelled name does not compile (slide 6):")
for wrong, right in [("<jiont ", "<joint "), ('dampng="', 'damping="')]:
    bad = ALL_SECTIONS.replace(right, wrong, 1)
    try:
        mujoco.MjModel.from_xml_string(bad)
    except ValueError as e:
        msg = str(e).splitlines()[0].replace("XML Error: ", "")
        name = wrong.strip(' =<"')
        print(f"  {name:7s} -> {msg}")


# --------------------------------------------------------------------------
# 2. compiler, option, default: where each one ends up (slide 8)
# --------------------------------------------------------------------------
THREE_JOBS = """
<mujoco>
  <compiler angle="degree"/>                 <!-- how to read the file -->
  <option timestep="0.002"/>                 <!-- how to run every step -->
  <default>                                  <!-- values elements leave out -->
    <joint damping="0.1"/>
  </default>
  <worldbody>
    <body name="link1">
      <joint name="j1" type="hinge" axis="0 0 1" range="0 90"/>
      <geom type="box" size="0.1 0.05 0.02"/>
      <body name="link2" pos="0.2 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" damping="0.5"/>
        <geom type="box" size="0.1 0.05 0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
m = mujoco.MjModel.from_xml_string(THREE_JOBS)
d = mujoco.MjData(m)


def lookup(obj, name):
    """'ok' if obj has the field, else the error Python raises."""
    try:
        getattr(obj, name)
        return "ok"
    except AttributeError:
        return "AttributeError"


print("\n=== 2. compiler, option, default: what is left after compiling "
      "(slide 8) ===")
print(f"compiler: m.jnt_range[0] = {m.jnt_range[0].round(4)}  "
      f"(range \"0 90\" read in degrees)   "
      f"m.compiler -> {lookup(m, 'compiler')}")
print(f"default:  m.dof_damping  = {m.dof_damping}  "
      f"(j1 from <default>, j2 its own)       "
      f"m.default  -> {lookup(m, 'default')}")
mujoco.mj_step(m, d)
t1 = d.time
m.opt.timestep = 0.001               # option can change between two steps
mujoco.mj_step(m, d)
print(f"option:   m.opt.timestep = 0.002;  set to {m.opt.timestep} between "
      f"steps: d.time {t1:.3f} -> {d.time:.3f}")
# Before compiling, an mjSpec (slide 20) still holds all three as written.
spec = mujoco.MjSpec.from_string(THREE_JOBS)
print(f"mjSpec:   spec.compiler.degree = {spec.compiler.degree}   "
      f"spec.joint('j1').range = {spec.joint('j1').range}  (still degrees)   "
      f"spec.option.timestep = {spec.option.timestep}")


# --------------------------------------------------------------------------
# 3. The angle attribute: the same "0 90" read two ways (slide 9)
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


print("\n=== 3. compiler angle: range=\"0 90\" (slide 9) ===")
print("jnt_range[upper] after compiling:")
for compiler in ['<compiler/>',                       # MJCF default: degrees
                 '<compiler angle="degree"/>',
                 '<compiler angle="radian"/>']:
    m = mujoco.MjModel.from_xml_string(hinge_model(compiler))
    upper = m.jnt_range[0, 1]          # always stored in radians
    print(f"{compiler:27s}-> {upper:7.4f} rad = {upper / (2 * np.pi):5.2f} "
          f"turns")
print("The compiled model (and the whole Python API) is always in radians.")

# Menagerie models set angle="radian": check before you mix files.
from robot_descriptions import panda_mj_description  # noqa: E402
spec = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)
unit = ("degree" if spec.compiler.degree else "radian")
print(f"Menagerie panda.xml compiler angle: {unit}")

# --------------------------------------------------------------------------
# 4. autolimits: does a range switch the limit on?
# --------------------------------------------------------------------------
print("\n=== 4. compiler autolimits (slide 9) ===")
for value in ["true", "false"]:                        # "true" is the default
    try:
        m = mujoco.MjModel.from_xml_string(
            hinge_model(f'<compiler autolimits="{value}"/>'))
        print(f'autolimits="{value}":{" " * (5 - len(value))} '
              f"-> jnt_limited = {bool(m.jnt_limited[0])}")
    except ValueError as e:
        # With autolimits="false" a range without limited="true" is an error;
        # print the first sentence of MuJoCo's message.
        first = str(e).splitlines()[0].replace("Error: ", "").split(". ")[0]
        print(f'autolimits="{value}":{" " * (5 - len(value))} '
              f"-> compile error: {first}")
m = mujoco.MjModel.from_xml_string(
    hinge_model('<compiler autolimits="false"/>',
                'range="0 90" limited="true"'))
print(f'autolimits="false" + limited="true" -> jnt_limited = '
      f"{bool(m.jnt_limited[0])}")

# --------------------------------------------------------------------------
# 5. inertiafromgeom: where mass and inertia come from
# --------------------------------------------------------------------------
print("\n=== 5. compiler inertiafromgeom (slide 9) ===")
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
print(f"<inertial> says 2.5 kg; the box of water gives "
      f"{1000 * 0.2 * 0.1 * 0.04:.3f} kg (0.2 x 0.1 x 0.04 m, 1000 kg/m^3)")
for flag in ["auto", "true", "false"]:
    m = mujoco.MjModel.from_xml_string(with_inertial.format(flag=flag))
    print(f'inertiafromgeom="{flag}":{" " * (5 - len(flag))} body mass = '
          f"{m.body_mass[1]:.3f} kg")
print('"auto" (default) uses <inertial> when present, "true" always uses '
      "the geoms.")
no_inertial = with_inertial.replace(
    '      <inertial pos="0 0 0" mass="2.5" diaginertia="0.01 0.01 0.01"/>\n',
    '')
try:
    mujoco.MjModel.from_xml_string(no_inertial.format(flag="false"))
except ValueError as e:
    first = str(e).splitlines()[0].replace("Error: ", "")
    print(f'"false", no <inertial> -> compile error: {first}')

# --------------------------------------------------------------------------
# 6. meshdir: the folder; the file name itself is in <asset>
# --------------------------------------------------------------------------
print("\n=== 6. compiler meshdir (slide 9) ===")
TETRA = ("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
         "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")      # a small tetrahedron
with tempfile.TemporaryDirectory() as folder:
    os.makedirs(os.path.join(folder, "assets"))
    with open(os.path.join(folder, "assets", "link1.obj"), "w") as f:
        f.write(TETRA)
    for compiler in ['<compiler meshdir="assets"/>', '<compiler/>']:
        xml = f"""
<mujoco>
  {compiler}
  <asset>
    <mesh name="link1" file="link1.obj"/>  <!-- the file name -->
  </asset>
  <worldbody>
    <body>
      <freejoint/>
      <geom type="mesh" mesh="link1"/>     <!-- refers to the mesh by name -->
    </body>
  </worldbody>
</mujoco>"""
        path = os.path.join(folder, "robot.xml")   # paths are relative to it
        with open(path, "w") as f:
            f.write(xml)
        try:
            mm = mujoco.MjModel.from_xml_path(path)
            print(f"{compiler:30s} -> opens assets/link1.obj "
                  f"({mm.mesh_vertnum[0]} vertices)")
        except ValueError as e:
            print(f"{compiler:30s} -> {str(e).splitlines()[0]}")


# ==========================================================================
# Window: the same range="0 90" compiled three ways, pushed by one torque
# ==========================================================================
T_END = 20.0           # simulated seconds, then the run stops
TORQUE = 0.3           # N m on every hinge; with damping 0.05 about 6 rad/s
WORLDS = [  # label, compiler, joint attributes, x position, colour
    ("<compiler/>  (degree)", "<compiler/>", 'range="0 90"', -0.6,
     (0.2, 0.45, 0.9)),
    ('angle="radian"', '<compiler angle="radian"/>', 'range="0 90"', 0.0,
     (0.95, 0.55, 0.1)),
    ('autolimits="false"', '<compiler autolimits="false"/>',
     'range="0 90" limited="false"', 0.6, (0.25, 0.7, 0.3)),
]


def pointer_model(compiler, joint_attrs, x, rgb, floor=False):
    """A pointer on a vertical hinge. Only the first world has the floor."""
    extra = ('<light pos="0 0 2"/><geom type="plane" size="1.2 0.6 0.1" '
             'rgba=".9 .9 .9 1"/>') if floor else ""
    xml = f"""
<mujoco>
  {compiler}
  <option gravity="0 0 0"/>
  <worldbody>{extra}
    <body name="link" pos="{x} 0 0.05">
      <joint name="j" type="hinge" axis="0 0 1" damping="0.05" {joint_attrs}/>
      <geom type="cylinder" size="0.03 0.03" rgba=".3 .3 .3 1"/>
      <geom type="box" size="0.12 0.02 0.02" pos="0.12 0 0"
            rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def show_viewer(speed: float):
    import mujoco.viewer

    worlds = []
    for i, (label, compiler, attrs, x, rgb) in enumerate(WORLDS):
        mw = pointer_model(compiler, attrs, x, rgb, floor=(i == 0))
        worlds.append(dict(label=label, x=x, rgb=rgb, m=mw,
                           d=mujoco.MjData(mw)))
    fig = viz.make_figure("joint angle q [turns]", [0, T_END], [0, 20],
                          [(w["label"], w["rgb"]) for w in worlds],
                          xformat="%.0f", yformat="%.0f", grid=(5, 5))
    keys = viz.Keys()

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            mujoco.mj_forward(w["m"], w["d"])
        viz.clear(fig)

    def tick():
        for w in worlds:
            if w["d"].time >= T_END:
                return
            w["d"].qfrc_applied[0] = TORQUE
            mujoco.mj_step(w["m"], w["d"])
        d0 = worlds[0]["d"]
        if round(d0.time / worlds[0]["m"].opt.timestep) % 25 == 0:
            for i, w in enumerate(worlds):
                viz.add_point(fig, i, w["d"].time,
                              w["d"].qpos[0] / (2 * np.pi))

    def decorate(scn):
        for w in worlds:
            m_, d_ = w["m"], w["d"]
            c = np.array([w["x"], 0, 0.05])
            viz.add_label(scn, c + [0, -0.2, 0], w["label"])
            if m_.jnt_limited[0]:
                hi = m_.jnt_range[0, 1]
                tip = c + 0.3 * np.array([np.cos(hi), np.sin(hi), 0])
                viz.add_line(scn, c + [0, 0, 0.03], tip + [0, 0, 0.03],
                             (1, 0.1, 0.1, 1), width=5)
                viz.add_label(scn, tip + [0, 0, 0.08],
                              f"limit {hi:.4g} rad", (1, 0.3, 0.3, 1))
            else:
                viz.add_label(scn, c + [0, -0.27, 0], "no limit",
                              (1, 0.3, 0.3, 1))

    def panel():
        labels = ["range=\"0 90\" compiled as", ""]
        values = ["jnt_range[upper]  limited   q now", ""]
        for w in worlds:
            m_, q = w["m"], w["d"].qpos[0]
            labels.append(w["label"])
            values.append(f"{m_.jnt_range[0, 1]:8.4f} rad   "
                          f"{'yes' if m_.jnt_limited[0] else 'no '}   "
                          f"{q:6.2f} rad = {q / (2 * np.pi):5.2f} turns")
        labels += ["", "time"]
        values += ["", f"{worlds[0]['d'].time:.2f} s  (torque {TORQUE} N m "
                   "on every hinge)"]
        return "\n".join(labels), "\n".join(values)

    m0, d0 = worlds[0]["m"], worlds[0]["d"]
    per_frame = 8
    frame_dt = per_frame * m0.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m0, d0, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.0, -50, 90
        v.cam.lookat[:] = [0, 0.05, 0.05]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                for w in worlds[1:]:
                    viz.add_world(v.user_scn, w["m"], w["d"], v.opt,
                                  v.perturb)
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            done = d0.time >= T_END
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, reset_text="start again",
                                 extra=[("status", "finished" if done
                                         else "pushing")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no window")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    if not args.no_window:
        print("\nOpening the viewer: three hinges, one range, three meanings.")
        show_viewer(args.speed)
