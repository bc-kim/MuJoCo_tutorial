"""Lecture 3, slides 6, 7, 9-11, 15: the six stages of mj_step on the test arm.

mj_step = mj_forward (stages 1-5) + integration (stage 6). The Python bindings
expose each stage as its own function, so we can call them one at a time and
watch which mjData fields each stage fills in:

  1 Position      mj_fwdPosition      xpos, M, ncon, nefc        (+ mj_sensorPos)
  2 Velocity      mj_fwdVelocity      qfrc_bias, qfrc_passive    (+ mj_sensorVel)
  3 Actuation     mj_fwdActuation     qfrc_actuator
  4 Acceleration  mj_fwdAcceleration  qfrc_smooth, qacc_smooth
  5 Constraint    mj_fwdConstraint    qfrc_constraint, qacc      (+ mj_sensorAcc)
  6 Integration   mj_Euler            qpos, qvel, time

Then we check the equation of motion from slides 6 and 15 with the real numbers:
    M(q) qacc + qfrc_bias = qfrc_passive + qfrc_actuator + qfrc_applied
                            + J^T xfrc_applied + qfrc_constraint

After the terminal output, a viewer shows the same pipeline on the arm:
Right arrow runs ONE stage at a time and the panels show which fields that
stage filled in (contact points and forces appear after stage 1, the forces
after stages 2-5, the new pose after stage 6). Space runs the simulation,
and the plots show every force term of slide 15 for both joints.

Run:   python 01_pipeline_stages.py
       python 01_pipeline_stages.py --no-window   (terminal output only)
macOS: mjpython 01_pipeline_stages.py
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=0.5,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

np.set_printoptions(precision=4, suppress=True)
HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))


def set_state(d):
    """A state in which every force term of slide 15 is non-zero."""
    mujoco.mj_resetData(m, d)
    d.joint("j1").qpos = -0.5       # arm raised; the j1 spring pulls it back to 0
    d.joint("j2").qpos = 2.01       # just past the +2 rad limit: a limit row
    d.joint("j1").qvel = 1.0        # moving: damping and Coriolis forces
    d.joint("j2").qvel = 0.5       # moving further into the limit
    d.ctrl[:] = [1.0, -0.5]         # motor torques [N m]
    d.qfrc_applied[m.joint("j1").dofadr[0]] = 0.2    # joint-space push [N m]
    d.body("link2").xfrc_applied[:3] = [0, 0, 5.0]   # 5 N upward on link2


def full_M(d):
    """d.M is stored sparse. Expand it to nv x nv (mj_fullM takes m, d, dst)."""
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    return M


def show(label, **fields):
    print(f"\n--- after {label}")
    for name, value in fields.items():
        print(f"  {name:16} = {value}")


# --------------------------------------------------------------------------
# 1. Run the stages one at a time (slides 6, 9-11)
# --------------------------------------------------------------------------
d = mujoco.MjData(m)
set_state(d)
arm = slice(0, 2)     # dofs of the arm (j1, j2); dofs 2..7 belong to the box

print("=== Stages of mj_forward, called one by one ===")
show("nothing (fresh state)", site_xpos_ee=d.site("ee").xpos, ncon=d.ncon,
     qfrc_bias=d.qfrc_bias[arm], qacc=d.qacc[arm])

mujoco.mj_fwdPosition(m, d)   # stage 1: needs only qpos
mujoco.mj_sensorPos(m, d)     # position sensors become valid now
show("1 mj_fwdPosition", site_xpos_ee=d.site("ee").xpos,
     M_diag=np.diag(full_M(d)),
     ncon=d.ncon, nefc=d.nefc,
     # One row for the joint limit, 4 rows per contact (pyramidal, condim 3)
     efc_rows={n: int(np.sum(d.efc_type == t)) for n, t in
               [("limit", mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
                ("contact", mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)]},
     sensor_j1_pos=d.sensor("j1_pos").data, sensor_ee_pos=d.sensor("ee_pos").data)

mujoco.mj_fwdVelocity(m, d)   # stage 2: Coriolis/centrifugal/gravity, springs, dampers
mujoco.mj_sensorVel(m, d)
show("2 mj_fwdVelocity", qfrc_bias=d.qfrc_bias[arm],
     qfrc_passive=d.qfrc_passive[arm], sensor_j1_vel=d.sensor("j1_vel").data)

# Slide 10: the same pose at rest and at 3x the speed. The difference between
# the rows is the Coriolis and centrifugal part of qfrc_bias; it grows with qvel^2.
d_v = mujoco.MjData(m)
rows = []
for scale in (0.0, 1.0, 3.0):
    set_state(d_v)
    d_v.qvel[arm] *= scale
    mujoco.mj_fwdPosition(m, d_v)
    mujoco.mj_fwdVelocity(m, d_v)
    rows.append(d_v.qfrc_bias[arm].copy())
print(f"  stage 2 on the arm: qfrc_bias at rest {rows[0]}, q_dot (1, 0.5) {rows[1]},"
      f" q_dot (3, 1.5) {rows[2]}")
print(f"  motion terms (moving - at rest): {rows[1] - rows[0]} and {rows[2] - rows[0]}"
      " (3x faster, 9x larger)")

mujoco.mj_fwdActuation(m, d)  # stage 3: ctrl -> actuator forces (gain, gear)
show("3 mj_fwdActuation", actuator_force=d.actuator_force,
     qfrc_actuator=d.qfrc_actuator[arm])

mujoco.mj_fwdAcceleration(m, d)  # stage 4: unconstrained acceleration
show("4 mj_fwdAcceleration", qfrc_smooth=d.qfrc_smooth[arm],
     qacc_smooth=d.qacc_smooth[arm])

mujoco.mj_fwdConstraint(m, d)  # stage 5: the solver finds contact/limit forces
mujoco.mj_sensorAcc(m, d)      # force/acceleration sensors need stage 5
show("5 mj_fwdConstraint", efc_force_limit=d.efc_force[:1],
     qfrc_constraint=d.qfrc_constraint[arm], qacc=d.qacc[arm],
     sensor_ee_acc=d.sensor("ee_acc").data)
print("  The limit row on j2 pushes it back: qacc[j2] differs from qacc_smooth[j2].")

# The stages together are exactly mj_forward.
d_ref = mujoco.MjData(m)
set_state(d_ref)
mujoco.mj_forward(m, d_ref)
same = (np.array_equal(d.qacc, d_ref.qacc)
        and np.array_equal(d.sensordata, d_ref.sensordata))
print(f"\nStages 1-5 give the same qacc and sensordata as mj_forward: {same}")

# --------------------------------------------------------------------------
# 2. Stage 6: integration. mj_step = mj_forward + integrator
# --------------------------------------------------------------------------
print("\n=== Stage 6: integration ===")
mujoco.mj_Euler(m, d)         # default integrator (option integrator="Euler")
d_step = mujoco.MjData(m)
set_state(d_step)
mujoco.mj_step(m, d_step)
print(f"time after mj_Euler: {d.time}   after mj_step: {d_step.time}")
print("qpos identical:", np.array_equal(d.qpos, d_step.qpos),
      "| qvel identical:", np.array_equal(d.qvel, d_step.qvel))

# --------------------------------------------------------------------------
# 3. Every force has a name in mjData (slide 15)
# --------------------------------------------------------------------------
print("\n=== Slide 15: M qacc + c = tau + J^T f, with the field names ===")
d = mujoco.MjData(m)
set_state(d)
mujoco.mj_forward(m, d)

M = full_M(d)                 # joint-space inertia matrix M(q), nv x nv

# xfrc_applied is a Cartesian force on a body. MuJoCo maps it to joint space
# as J^T F. We do the same by hand with mj_applyFT, to show where it goes.
qfrc_xfrc = np.zeros(m.nv)
link2 = m.body("link2").id
mujoco.mj_applyFT(m, d, d.xfrc_applied[link2, :3], d.xfrc_applied[link2, 3:],
                  d.xipos[link2], link2, qfrc_xfrc)

lhs = M @ d.qacc + d.qfrc_bias
rhs = (d.qfrc_passive + d.qfrc_actuator + d.qfrc_applied + qfrc_xfrc
       + d.qfrc_constraint)
print(f"{'dof':>4} {'bias':>9} {'passive':>9} {'actuator':>9} {'applied':>9} "
      f"{'J^T xfrc':>9} {'constr.':>9} | {'M qacc+c':>9} {'sum rhs':>9}")
for i in range(m.nv):
    print(f"{i:4d} {d.qfrc_bias[i]:9.3f} {d.qfrc_passive[i]:9.3f} "
          f"{d.qfrc_actuator[i]:9.3f} {d.qfrc_applied[i]:9.3f} "
          f"{qfrc_xfrc[i]:9.3f} {d.qfrc_constraint[i]:9.3f} | "
          f"{lhs[i]:9.3f} {rhs[i]:9.3f}")
print(f"max |lhs - rhs| = {np.abs(lhs - rhs).max():.2e}  (all vectors have length nv = {m.nv})")
print("Note: xfrc_applied does not show up in qfrc_applied; it is added inside")
print("qfrc_smooth. Check: qfrc_smooth = passive - bias + actuator + applied + J^T xfrc:",
      np.allclose(d.qfrc_smooth, d.qfrc_passive - d.qfrc_bias + d.qfrc_actuator
                  + d.qfrc_applied + qfrc_xfrc))
print("Box dofs 2-7: gravity in qfrc_bias is balanced by the contact force"
      " in qfrc_constraint (the box rests on the floor).")


# Picture of the test arm in the state above (slide 7), contact points in yellow.
def save_picture(path):
    import matplotlib.pyplot as plt
    import viewer_tools as vt
    spec = mujoco.MjSpec.from_file(str(HERE / "arm.xml"))
    vt.studio(spec)
    mp = spec.compile()
    dp = mujoco.MjData(mp)
    dp.joint("j1").qpos, dp.joint("j2").qpos = -0.5, 2.01
    mujoco.mj_forward(mp, dp)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.5, 60, -15
    cam.lookat[:] = [0.25, 0.15, 0.3]
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
    with mujoco.Renderer(mp, 480, 640) as r:
        r.update_scene(dp, cam, opt)
        plt.imsave(path, r.render())
    print(f"saved {path}")


try:
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    save_picture(out / "arm_state.png")
except Exception as e:          # no OpenGL (e.g. a headless server without EGL)
    print("picture skipped:", e)


# ==========================================================================
# Viewer: the stages one key press at a time, then the force terms live
# ==========================================================================
STAGES = [  # name, function, sensor function, what it fills in
    ("1 Position", mujoco.mj_fwdPosition, mujoco.mj_sensorPos,
     "xpos, M, contacts"),
    ("2 Velocity", mujoco.mj_fwdVelocity, mujoco.mj_sensorVel,
     "bias, passive"),
    ("3 Actuation", mujoco.mj_fwdActuation, None, "actuator"),
    ("4 Acceleration", mujoco.mj_fwdAcceleration, None, "qacc_smooth"),
    ("5 Constraint", mujoco.mj_fwdConstraint, mujoco.mj_sensorAcc,
     "constraint, qacc"),
    ("6 Integration", mujoco.mj_Euler, None, "qpos, qvel, time"),
]
TERMS = [  # name, colour, function of (d, qfrc_xfrc) -> nv vector
    ("qfrc_bias (c)", (0.9, 0.6, 0.1), lambda d, x: d.qfrc_bias),
    ("qfrc_passive", (0.3, 0.8, 0.3), lambda d, x: d.qfrc_passive),
    ("qfrc_actuator", (0.3, 0.6, 1.0), lambda d, x: d.qfrc_actuator),
    ("J^T xfrc", (0.9, 0.3, 0.9), lambda d, x: x),
    ("qfrc_constraint", (1.0, 0.3, 0.3), lambda d, x: d.qfrc_constraint),
]
PLOT_T = 2.0


def show_viewer(speed):
    import viewer_tools as vt

    d = mujoco.MjData(m)            # the data the stages work on
    dv = mujoco.MjData(m)           # what the viewer draws (a copy of d)
    st = {"stage": 0}
    lines = [(n, rgb) for n, rgb, _ in TERMS] + [("M qacc", (1, 1, 1))]
    figs = [vt.make_figure(f"{j}: force terms [N m]", [0, PLOT_T], [-4, 4],
                           lines, yformat="%.0f") for j in ("j1", "j2")]
    link2 = m.body("link2").id

    def reset():
        set_state(d)
        st["stage"] = 0
        for f in figs:
            vt.clear_figure(f)

    def xfrc_term():
        q = np.zeros(m.nv)
        mujoco.mj_applyFT(m, d, d.xfrc_applied[link2, :3],
                          d.xfrc_applied[link2, 3:], d.xipos[link2], link2, q)
        return q

    def record():
        """One point per term for each joint (after a full mj_forward)."""
        if d.time > PLOT_T:
            return
        M = full_M(d)
        x = xfrc_term()
        for j, f in enumerate(figs):
            for i, (_, _, fn) in enumerate(TERMS):
                vt.add_point(f, i, d.time, fn(d, x)[j])
            vt.add_point(f, len(TERMS), d.time, (M @ d.qacc)[j])

    def full_step():
        if st["stage"] not in (0, 6):    # finish the stages started by hand
            while st["stage"] < 6:
                stage_step()
            return
        mujoco.mj_forward(m, d)          # stages 1-5 (also fills sensors)
        record()
        mujoco.mj_Euler(m, d)            # stage 6
        st["stage"] = 6

    def stage_step():
        """Right arrow: run only the next stage."""
        if st["stage"] == 6:
            st["stage"] = 0              # a new step starts at stage 1
        name, fn, sensor, _ = STAGES[st["stage"]]
        if st["stage"] == 5:
            record()                     # forces are complete before stage 6
        fn(m, d)
        if sensor is not None:
            sensor(m, d)
        st["stage"] += 1

    def advance(dt):
        for _ in range(max(1, int(round(dt / m.opt.timestep)))):
            full_step()

    def draw(scn, opt, pert):
        mujoco.mj_copyData(dv, m, d)
        if st["stage"] == 0 and d.time == 0:
            # Nothing is computed yet: d.xpos is all zero. Compute the poses
            # in the copy only, so the viewer has something to draw.
            mujoco.mj_kinematics(m, dv)
        # The 5 N push on link2 (xfrc_applied), as a magenta arrow.
        # (drawn 6 cm in front of the link, so the link does not hide it)
        p = dv.xipos[link2] + [0, -0.06, 0]
        vt.add_connector(scn, p, p + 0.04 * d.xfrc_applied[link2, :3],
                         (0.9, 0.3, 0.9, 1), 0.008, mujoco.mjtGeom.mjGEOM_ARROW)
        vt.add_label(scn, p + [0, 0, 0.22], "xfrc_applied")

    def stage_panel():
        s = st["stage"]
        left, right = ["stage of mj_step"], ["fills in"]
        for i, (name, _, _, fills) in enumerate(STAGES):
            mark = "[x]" if i < s else ("-->" if i == s else "[  ]")
            left.append(f"{mark} {name}")
            right.append(fills)
        return "\n".join(left), "\n".join(right)

    def field_panel():
        s = st["stage"] if d.time == 0 or st["stage"] < 6 else 6
        def vec(a):
            return f"{a[0]:+.2f}  {a[1]:+.2f}"

        def val(stage, text):
            return text() if s >= stage or d.time > 0 else f"(stage {stage})"
        rows = [
            ("d.time", lambda: f"{d.time:.3f} s", 0),
            ("ee x, z", lambda: "{:.2f}  {:.2f}".format(
                *d.site("ee").xpos[[0, 2]]), 1),
            ("ncon, nefc", lambda: f"{d.ncon}, {d.nefc}", 1),
            ("qfrc_bias", lambda: vec(d.qfrc_bias), 2),
            ("qfrc_passive", lambda: vec(d.qfrc_passive), 2),
            ("qfrc_actuator", lambda: vec(d.qfrc_actuator), 3),
            ("qacc_smooth", lambda: vec(d.qacc_smooth), 4),
            ("qfrc_constraint", lambda: vec(d.qfrc_constraint), 5),
            ("qacc", lambda: vec(d.qacc), 5),
        ]
        left = ["mjData"] + [r[0] for r in rows]
        right = ["j1        j2"] + [val(r[2], r[1]) for r in rows]
        if s >= 5:
            x = xfrc_term()
            res = full_M(d) @ d.qacc + d.qfrc_bias - (
                d.qfrc_passive + d.qfrc_actuator + d.qfrc_applied + x
                + d.qfrc_constraint)
            left.append("|M qacc + c - sum f|")
            right.append(f"{np.abs(res).max():.1e}" if s == 5 else
                         "(new qpos)")
        return "\n".join(left), "\n".join(right)

    def panels():
        return [(vt.GRID.mjGRID_TOPLEFT, *stage_panel()),
                (vt.GRID.mjGRID_TOPRIGHT, *field_panel())]

    vt.run_viewer(m, dv, advance=advance, reset=reset, single=stage_step,
                  draw=draw, panels=panels, figures=lambda: figs,
                  cam=dict(distance=2.0, elevation=-10, azimuth=90,
                           lookat=[0.2, 0.1, 0.35]),
                  contacts=True, speed=speed, start_paused=True,
                  single_help="next stage (when paused)",
                  status=lambda: "PAUSED (press Right)"
                  if st["stage"] < 6 and d.time == 0 else None)


if not args.no_window:
    print("\nOpening the viewer: Right arrow runs one stage, Space runs mj_step.")
    show_viewer(args.speed)
