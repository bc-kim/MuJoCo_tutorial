"""Lecture 2, slides 3-4: the parts of an MJCF file and the compiler element.

One small model uses every top-level section from the slide 3 table
(compiler, option, default, asset, worldbody, actuator, sensor). Then the
same joint range is compiled under different compiler settings to show the
"small settings, big consequences" of slide 4:

  angle            range="0 90" means 90 degrees by default, 90 rad with
                   angle="radian" (about 14 full turns)
  autolimits       a range alone switches the limit on
  inertiafromgeom  where mass and inertia come from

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
import time

import mujoco
import numpy as np

import viz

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
