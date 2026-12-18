"""Helper for Lecture 4: a Franka Panda with torque (motor) actuators.

Not a lecture script; scripts 07-12 import it.

The Menagerie Panda (franka_emika_panda/panda.xml) ships with *position-like*
actuators: each is a <general> actuator with

    force = kp * ctrl - kp * q - kv * qdot        (kp = 4500 ... 2000)

so its ctrl is a target joint angle in radians. A controller written on top
of that would fight the built-in PD loop (slide 39). For our own control laws
we want ctrl to be a joint torque, so this helper:

  1. loads the Menagerie scene (floor, lights, Panda) with mujoco.MjSpec,
  2. removes the fingers, their tendon, equality and actuators, so that
     nq = nv = nu = 7 and the slide code `d.ctrl[:] = Kp * (q_des - d.qpos)`
     works without index juggling (the hand body and its mass stay),
  3. adds an "ee" site between the fingertips,
  4. adds 7 <motor> actuators with gear 1: ctrl[i] is the torque of joint i
     in N*m, clamped to the real Panda limits (87 N*m for joints 1-4,
     12 N*m for joints 5-7). Joint armature (0.1) and damping (1) from the
     Menagerie model are kept.
"""

import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

# Peak torques of the real Panda joints [N*m] (Franka datasheet, also the
# forcerange of the Menagerie actuators).
TORQUE_LIMIT = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)

# The "home" keyframe of the Menagerie model, arm joints only.
Q_HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])


def panda_torque_spec() -> mujoco.MjSpec:
    """Return an editable MjSpec of the 7-motor Panda (see module docstring)."""
    scene = panda_mj_description.MJCF_PATH.replace("panda.xml", "scene.xml")
    spec = mujoco.MjSpec.from_file(scene)

    # Remove everything that refers to the finger joints, then the fingers.
    for act in list(spec.actuators):
        spec.delete(act)
    for ten in list(spec.tendons):
        spec.delete(ten)
    for eq in list(spec.equalities):
        spec.delete(eq)
    for key in list(spec.keys):          # keyframe has 9 qpos entries
        spec.delete(key)
    for name in ["left_finger", "right_finger"]:
        spec.delete(spec.body(name))

    # End-effector site: on the hand, between the (removed) fingertips.
    hand = spec.body("hand")
    hand.add_site(name="ee", pos=[0, 0, 0.1034], size=[0.01] * 3,
                  rgba=[1, 0, 0, 1])

    # Torque-controlled motors: force = 1 * ctrl, joint torque = gear * force.
    for i in range(7):
        lim = TORQUE_LIMIT[i]
        spec.add_actuator(
            name=f"motor{i + 1}",
            target=f"joint{i + 1}",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gear=[1, 0, 0, 0, 0, 0],
            ctrllimited=True,
            ctrlrange=[-lim, lim],
            forcelimited=True,
            forcerange=[-lim, lim],
        )
    return spec


def load_panda_torque():
    """Compile the torque-controlled Panda. Returns (m, d) at the home pose."""
    m = panda_torque_spec().compile()
    d = mujoco.MjData(m)
    d.qpos[:] = Q_HOME
    mujoco.mj_forward(m, d)
    return m, d


if __name__ == "__main__":
    m, d = load_panda_torque()
    print(f"nq = {m.nq}, nv = {m.nv}, nu = {m.nu}, timestep = {m.opt.timestep}")
    for i in range(m.nu):
        a = m.actuator(i)
        print(f"{a.name}: gain {a.gainprm[0]:.0f}, bias {a.biasprm[:3]}, "
              f"ctrlrange {a.ctrlrange}")
    print("ee site at home:", d.site("ee").xpos)
