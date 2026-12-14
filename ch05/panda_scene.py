"""Shared helpers for the Lecture 5 scripts.

  load_model()       Menagerie Panda + box + goal marker, with grasp settings
  solve_ik()         slide 6: position-only damped least-squares IK
  solve_ik_pose()    slide 8: position + orientation (6-D) IK
  interpolate()      slide 12: straight line in joint space
  finger_forces()    normal contact force between each finger and the object
  video tools        make_camera(), save_video()

Import it from a script in this folder:   from panda_scene import load_model
"""

import shutil
from pathlib import Path

import mujoco
import numpy as np
from robot_descriptions import panda_mj_description

HERE = Path(__file__).parent
OUT = HERE / "outputs"
PANDA_DIR = Path(panda_mj_description.MJCF_PATH).parent

# Menagerie Panda: actuators 0-6 are position servos on the seven arm joints
# (ctrl is a joint angle in rad). Actuator 7 drives both fingers through a
# tendon, and its ctrl is NOT a width in metres: the range 0-0.04 m is remapped
# to 0-255, like the real Franka gripper command. So:
OPEN = 255.0       # fingers fully open (0.04 m each, 8 cm gap)
CLOSED = 0.0       # target "fully closed"; the object stops the fingers first

# The keyframe "home" in panda.xml: arm bent, hand pointing straight down.
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

# Hand orientation for a top-down grasp, as a quaternion (w, x, y, z).
# It is the TCP orientation in the home pose: the hand's z axis points down
# and the fingers close along the world x axis.
DOWN = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])


def load_model(xml="pick_place_scene.xml", *, cone="elliptic", impratio=10.0,
               pad_condim=4, pad_friction=1.0, timestep=None, edit=None):
    """Load a scene XML from this folder and return the compiled MjModel.

    The keyword arguments are the grasp settings of slide 10. MjSpec lets us
    change geoms that are defined inside the Menagerie file.
    """
    text = (HERE / xml).read_text().replace("PANDA_DIR", PANDA_DIR.as_posix())
    spec = mujoco.MjSpec.from_string(text)

    # Tool centre point between the fingertip pads (10.34 cm below the hand
    # frame origin). Menagerie's Panda has no such site, so we add one.
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034],
                               size=[0.006] * 3, rgba=[1, 1, 0, 0.6],
                               group=4)

    # Fingertip pads are the small box geoms on each finger (slide 10:
    # "flat pads give stable contact patches"). Set condim and friction.
    for finger in ("left_finger", "right_finger"):
        for g in spec.body(finger).geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_BOX:
                g.condim = pad_condim
                g.friction = [pad_friction, 0.005, 0.0001]

    spec.option.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
                        "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[cone]
    spec.option.impratio = impratio
    if timestep is not None:
        spec.option.timestep = timestep
    if edit is not None:
        edit(spec)                       # any further changes by the caller
    return spec.compile()


def reset_home(m, d):
    """Arm in the home pose, gripper open, box where the XML puts it."""
    mujoco.mj_resetData(m, d)
    d.qpos[:7] = HOME
    d.qpos[7:9] = 0.04
    d.ctrl[:7] = HOME
    d.ctrl[7] = OPEN
    mujoco.mj_forward(m, d)


def _arm_limits(m):
    """qpos indices and ranges of the 7 arm joints (hinges with limits)."""
    idx = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
    lo = np.array([m.joint(f"joint{i}").range[0] for i in range(1, 8)])
    hi = np.array([m.joint(f"joint{i}").range[1] for i in range(1, 8)])
    return idx, lo, hi


def solve_ik(m, d, target, ee, lam=0.05, iters=200, tol=1e-4):
    """Slide 6: position-only IK by damped least squares, on MjData d.

    Changed from the slide (MuJoCo 4.1, Panda + box scene):
    the slide clips ALL of qpos with m.jnt_range. With a free-joint object in
    the scene qpos has 16 entries but jnt_range only 10 rows, so NumPy raises
    a broadcast error; and an unlimited joint has range (0, 0), so it would be
    clamped to 0. We clip only the arm joints, which is what was intended.
    """
    idx, lo, hi = _arm_limits(m)
    J = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        e = target - d.site_xpos[ee]
        if np.linalg.norm(e) < tol:
            break
        mujoco.mj_jacSite(m, d, J, None, ee)
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), e)
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)    # safe for quaternions
        d.qpos[idx] = np.clip(d.qpos[idx], lo, hi)
    return d.qpos.copy()


def orientation_error(m, d, ee, q_target):
    """Slide 8: rotation still needed to reach q_target, as axis * angle."""
    q_cur, q_inv, q_err, w = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q_cur, d.site_xmat[ee])     # current orientation
    mujoco.mju_negQuat(q_inv, q_cur)
    mujoco.mju_mulQuat(q_err, q_target, q_inv)      # rotation still needed
    mujoco.mju_quat2Vel(w, q_err, 1.0)              # as axis x angle
    return w


def solve_ik_pose(m, d, target_pos, target_quat, ee, lam=0.05, iters=200,
                  tol=1e-4, rot_weight=0.5, max_step=0.2):
    """Slide 8: IK on position AND orientation (6 rows instead of 3).

    rot_weight scales the orientation rows: 0.5 means an error of 1 rad counts
    like 0.5 m. max_step caps the joint step (slide 7, "cap the size of each
    dq"). Returns (qpos copy, final position error [m], final angle error [rad]).
    """
    idx, lo, hi = _arm_limits(m)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    W = np.diag([1, 1, 1] + [rot_weight] * 3)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        e_pos = target_pos - d.site_xpos[ee]
        w = orientation_error(m, d, ee, target_quat)
        if np.linalg.norm(e_pos) < tol and np.linalg.norm(w) < 10 * tol:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, ee)
        e = W @ np.concatenate([e_pos, w])          # 6-vector, weighted rows
        J = W @ np.vstack([jacp, jacr])             # 6 x nv
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > max_step:
            dq *= max_step / n
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        d.qpos[idx] = np.clip(d.qpos[idx], lo, hi)
    mujoco.mj_forward(m, d)
    return (d.qpos.copy(), np.linalg.norm(target_pos - d.site_xpos[ee]),
            np.linalg.norm(orientation_error(m, d, ee, target_quat)))


def interpolate(q0, q1, steps):
    """Slide 12: `steps` joint vectors on the straight line from q0 to q1.

    Linear in joint space, as in the speaker notes. The first element is one
    step away from q0 and the last one is exactly q1.
    """
    q0, q1 = np.asarray(q0, float).copy(), np.asarray(q1, float)
    for s in np.linspace(0, 1, steps + 1)[1:]:
        yield (1 - s) * q0 + s * q1


def finger_forces(m, d, obj_body="box"):
    """Normal contact force [N] of the left and right finger on obj_body."""
    left, right = m.body("left_finger").id, m.body("right_finger").id
    obj = m.body(obj_body).id
    f6 = np.zeros(6)
    forces = {left: 0.0, right: 0.0}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for finger in (left, right):
            if {b1, b2} == {finger, obj}:
                mujoco.mj_contactForce(m, d, i, f6)
                forces[finger] += f6[0]   # first entry: normal force
    return forces[left], forces[right]


def make_camera(lookat=(0.4, -0.15, 0.15), distance=1.4, azimuth=140,
                elevation=-25):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def save_video(path, frames, fps=30):
    """Write an MP4 with mediapy, using imageio-ffmpeg if ffmpeg is missing."""
    import mediapy as media

    if shutil.which("ffmpeg") is None:
        import imageio_ffmpeg

        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    media.write_video(str(path), frames, fps=fps)
