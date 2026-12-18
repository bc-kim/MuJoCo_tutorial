"""Helpers shared by the Lecture 7 scripts: the Go1 quadruped models.

Two versions of the same robot (slide 14, 'Models built for MJX are usually
simplified versions of the CPU model'):

  load_go1_mjx()   MuJoCo Playground's MJX-ready Go1: only the four feet
                   (spheres) collide with the floor. Used for GPU training.
  load_go1_full()  The Go1 from MuJoCo Menagerie (scene.xml), with all its
                   collision geoms. The 'go1/scene.xml' of slide 13.

Not meant to be run on its own.
"""

import mujoco


def load_go1_mjx(full_collisions: bool = False) -> mujoco.MjModel:
    """Playground's Go1 (flat terrain), with the same settings as its env.

    full_collisions=True loads Playground's variant in which the whole body
    collides, for the sim-to-sim check of slide 33.
    """
    # Imported here so scripts that only need the Menagerie model do not pay
    # for importing Playground (which imports JAX).
    from mujoco_playground._src.locomotion.go1 import base
    from mujoco_playground._src.locomotion.go1 import go1_constants as consts

    xml = (consts.FULL_COLLISIONS_FLAT_TERRAIN_XML if full_collisions
           else consts.FEET_ONLY_FLAT_TERRAIN_XML)
    m = mujoco.MjModel.from_xml_string(xml.read_text(),
                                       assets=base.get_assets())
    # The same changes Playground's Go1 environment makes (base.Go1Env):
    m.opt.timestep = 0.004          # sim_dt; the policy runs at 0.02 s
    m.dof_damping[6:] = 0.5         # Kd
    m.actuator_gainprm[:, 0] = 35.0  # Kp of the position actuators
    m.actuator_biasprm[:, 1] = -35.0
    return m


def load_go1_full() -> mujoco.MjModel:
    """Go1 from MuJoCo Menagerie (cached by robot_descriptions)."""
    from pathlib import Path

    from robot_descriptions import go1_mj_description

    scene = Path(go1_mj_description.PACKAGE_PATH) / "scene.xml"
    return mujoco.MjModel.from_xml_path(str(scene))


def n_collision_geoms(m: mujoco.MjModel) -> int:
    """Geoms that can take part in contacts (contype or conaffinity set)."""
    return int(((m.geom_contype | m.geom_conaffinity) > 0).sum())
