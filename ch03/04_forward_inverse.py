"""Lecture 3, slides 18-19: four entry points into the pipeline.

  mj_step              stages 1-6, time moves by h
  mj_forward           stages 1-5, time does not move
  mj_inverse           given q, qdot, qacc: the forces that produce qacc
  mj_step1 / mj_step2  mj_step split before / after actuation

Part 1  slide 19 code: place the arm with mj_forward, then ask mj_inverse what
        torques a desired acceleration needs.
Part 2  slide 18 notes: the forward-inverse sanity check.
Part 3  using mj_inverse along a trajectory (open-loop computed torque), and
        checking the torques against the motor limits.
Part 4  mj_step1 / mj_step2: compute ctrl from the freshly updated state.

After the terminal output, a viewer runs part 3 live: the arm follows the
swing with feed-forward torques from mj_inverse, a transparent ghost shows the
desired pose, the plots show the torques against the motor limit and the
tracking error, and the panel shows the stale-sensor effect of part 4 at
every step (mj_step, then mj_step1).

Run:   python 04_forward_inverse.py
       python 04_forward_inverse.py --no-window   (terminal output only)
macOS: mjpython 04_forward_inverse.py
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
d = mujoco.MjData(m)
arm = [m.joint("j1").dofadr[0], m.joint("j2").dofadr[0]]   # dofs 0 and 1

# Let the box settle first, so its contacts are in a realistic state.
while d.time < 0.5:
    mujoco.mj_step(m, d)
q0 = d.qpos.copy()
q0[[m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]] = [-0.3, 0.8]

# --------------------------------------------------------------------------
# 1. Slide 19: setting a state, then asking questions
# --------------------------------------------------------------------------
print("=== Slide 19 ===")
qacc_des = np.zeros(m.nv)
qacc_des[arm] = [2.0, -1.0]          # desired joint accelerations [rad/s^2]

ee = m.site("ee").id
d.qpos[:] = q0; d.qvel[:] = 0
mujoco.mj_forward(m, d)            # poses, contacts, sensors; time unchanged
print(d.site_xpos[ee], d.ncon)

d.qacc[:] = qacc_des
mujoco.mj_inverse(m, d)
tau = d.qfrc_inverse.copy()        # forces that would produce qacc_des
print(f"time is still {d.time:.3f} s")
print(f"tau for the arm joints = {tau[arm]} N m")
print(f"tau for the box dofs   = {np.delete(tau, arm)}  (~0: the floor holds the box)")

# Check: apply tau as motor torques and run forward dynamics.
d.ctrl[:] = tau[arm]
mujoco.mj_forward(m, d)
print(f"forward with ctrl = tau gives qacc = {d.qacc[arm]}  (wanted {qacc_des[arm]})")

# --------------------------------------------------------------------------
# 2. Slide 18 notes: forward, copy qacc, inverse, compare with applied forces
# --------------------------------------------------------------------------
print("\n=== Slide 18 notes: forward-inverse check ===")
d.qpos[:] = q0
d.qvel[arm] = [0.5, -1.0]
d.ctrl[:] = [3.0, -1.0]
d.qfrc_applied[arm[0]] = 0.4
mujoco.mj_forward(m, d)
qacc = d.qacc.copy()                     # the acceleration forward dynamics found
d.qacc[:] = qacc
mujoco.mj_inverse(m, d)
applied = d.qfrc_actuator + d.qfrc_applied   # (+ J^T xfrc_applied, zero here)
print(f"qfrc_inverse (arm)           = {d.qfrc_inverse[arm]}")
print(f"qfrc_actuator + qfrc_applied = {applied[arm]}")
print(f"max difference over all dofs = {np.abs(d.qfrc_inverse - applied).max():.2e}")

# MuJoCo can run this check for you at every mj_forward:
m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_FWDINV
mujoco.mj_forward(m, d)
print(f"with the fwdinv flag: d.solver_fwdinv = {d.solver_fwdinv}"
      "  (constraint and applied-force mismatch; ~0 is good)")
m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_FWDINV)
d.qfrc_applied[:] = 0

# --------------------------------------------------------------------------
# 3. Torques for a whole trajectory: are the motors strong enough?
# --------------------------------------------------------------------------
print("\n=== Torques along a trajectory (open-loop computed torque) ===")
T, w = 2.0, 2 * np.pi            # 2 s, 1 Hz swing
amp = np.array([0.6, 0.8])


def desired(t):
    """q, qdot, qddot of a sinusoid around q0 for both arm joints."""
    base = q0[[m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]]
    return (base + amp * np.sin(w * t), amp * w * np.cos(w * t),
            -amp * w ** 2 * np.sin(w * t))


dinv = mujoco.MjData(m)          # a second mjData just for inverse dynamics
mujoco.mj_resetData(m, d)
d.qpos[:] = q0
d.qvel[arm] = desired(0.0)[1]
mujoco.mj_forward(m, d)
peak, err = np.zeros(2), 0.0
while d.time < T:
    qd, vd, ad = desired(d.time)
    mujoco.mj_copyData(dinv, m, d)          # same box state, desired arm state
    dinv.qpos[[0, 1]] = qd; dinv.qvel[arm] = vd; dinv.qacc[:] = 0; dinv.qacc[arm] = ad
    mujoco.mj_inverse(m, dinv)
    d.ctrl[:] = dinv.qfrc_inverse[arm]      # feed-forward only, no feedback
    peak = np.maximum(peak, np.abs(d.ctrl))
    mujoco.mj_step(m, d)
    err = max(err, np.abs(d.qpos[[0, 1]] - desired(d.time)[0]).max())
limit = m.actuator_ctrlrange[:, 1]
print(f"peak torque needed: j1 {peak[0]:.2f} N m, j2 {peak[1]:.2f} N m "
      f"(motor limits {limit[0]:.0f}, {limit[1]:.0f} N m) -> strong enough: "
      f"{bool(np.all(peak <= limit))}")
print(f"tracking error with feed-forward torques only: {np.degrees(err):.3f} deg "
      "(Lecture 4 adds feedback)")

# --------------------------------------------------------------------------
# 4. mj_step1 / mj_step2: the controller sees the current state
# --------------------------------------------------------------------------
print("\n=== mj_step1 / mj_step2 ===")
# After mj_step, d.qpos is the new state, but derived quantities such as
# d.site_xpos and d.sensordata are still from the start of that step.
# mj_step1 runs the position and velocity stages (and sensors) on the current
# qpos/qvel; then we compute ctrl; mj_step2 does actuation to integration.
mujoco.mj_resetData(m, d)
d.qpos[:] = q0
d.qvel[arm] = [2.0, -2.0]
mujoco.mj_forward(m, d)
mujoco.mj_step(m, d)
stale = d.sensor("ee_pos").data.copy()      # computed before the integration
mujoco.mj_step1(m, d)                       # stages 1-2 on the new state
fresh = d.sensor("ee_pos").data.copy()
print(f"ee sensor right after mj_step : {stale}  (one step old)")
print(f"ee sensor after mj_step1      : {fresh}  (current)")
print(f"difference: {np.linalg.norm(fresh - stale) * 1000:.3f} mm at "
      f"{np.linalg.norm(d.qvel[arm]):.1f} rad/s joint speed")
d.ctrl[:] = -5.0 * d.sensor("j1_vel").data[0], 0.0   # e.g. damp j1 with fresh data
mujoco.mj_step2(m, d)
print(f"time after mj_step2: {d.time:.3f} s  (one full step, same as mj_step)")
print("Note: the split works with Euler, implicit and implicitfast; with RK4,"
      " mj_step2 falls back to Euler integration.")


# ==========================================================================
# Viewer: computed torque live, with the desired pose as a ghost
# ==========================================================================
PLOT_T = 2 * T


def show_viewer(speed):
    import viewer_tools as vt

    dv = mujoco.MjData(m)           # the simulated arm (drawn by the viewer)
    # The ghost: a copy of the model in which only the two links are visible
    # (mjv_addGeoms skips geoms with alpha 0), in transparent yellow.
    mg = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))
    mg.geom_rgba[:, 3] = 0
    for name in ("link1", "link2"):
        mg.geom_rgba[mg.geom(name).id] = (1.0, 0.85, 0.2, 0.35)
    mg.site_rgba[:, 3] = 0
    dg = mujoco.MjData(mg)          # the desired pose (drawn as a ghost)
    dchk = mujoco.MjData(m)         # scratch data for the forward-inverse check
    jq = [m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]
    limit = m.actuator_ctrlrange[:, 1]
    fig_tau = vt.make_figure("mj_inverse torque [N m]", [0, PLOT_T], [-10, 10],
                             [("j1", (0.3, 0.6, 1.0)), ("j2", (0.3, 0.8, 0.8))],
                             yformat="%.0f")
    fig_err = vt.make_figure("tracking error [deg]", [0, PLOT_T], [-8, 8],
                             [("j1", (0.3, 0.6, 1.0)), ("j2", (0.3, 0.8, 0.8))],
                             yformat="%.0f")
    st = {}

    def reset():
        mujoco.mj_resetData(m, dv)
        dv.qpos[:] = q0
        dv.qvel[arm] = desired(0.0)[1]
        mujoco.mj_forward(m, dv)
        st.update(peak=np.zeros(2), stale=None, fresh=None, fwdinv=0.0,
                  err=np.zeros(2))
        vt.clear_figure(fig_tau)
        vt.clear_figure(fig_err)

    def one_step():
        qd, vd, ad = desired(dv.time)
        mujoco.mj_copyData(dinv, m, dv)
        dinv.qpos[jq] = qd
        dinv.qvel[arm] = vd
        dinv.qacc[:] = 0
        dinv.qacc[arm] = ad
        mujoco.mj_inverse(m, dinv)
        dv.ctrl[:] = dinv.qfrc_inverse[arm]
        st["peak"] = np.maximum(st["peak"], np.abs(dv.ctrl))
        t = dv.time
        mujoco.mj_step(m, dv)
        st["stale"] = dv.sensor("ee_pos").data.copy()   # from before the step
        mujoco.mj_step1(m, dv)                          # stages 1-2, new state
        st["fresh"] = dv.sensor("ee_pos").data.copy()
        st["err"] = np.degrees(dv.qpos[jq] - desired(dv.time)[0])
        # Forward-inverse check on a copy (part 2): should be ~1e-15.
        mujoco.mj_copyData(dchk, m, dv)
        mujoco.mj_forward(m, dchk)
        dchk.qacc[:] = dchk.qacc.copy()
        mujoco.mj_inverse(m, dchk)
        st["fwdinv"] = np.abs(dchk.qfrc_inverse - dchk.qfrc_actuator
                              - dchk.qfrc_applied).max()
        if t <= PLOT_T:
            for i in range(2):
                vt.add_point(fig_tau, i, t, dv.ctrl[i])
                vt.add_point(fig_err, i, dv.time, st["err"][i])

    def advance(dt):
        for _ in range(int(round(dt / m.opt.timestep)) or 1):
            one_step()

    def draw(scn, opt, pert):
        # The ghost: the arm at the desired pose, transparent.
        dg.qpos[:] = dv.qpos
        dg.qpos[jq] = desired(dv.time)[0]
        mujoco.mj_kinematics(mg, dg)
        mujoco.mjv_addGeoms(mg, dg, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC,
                            scn)
        vt.add_label(scn, dg.site_xpos[m.site("ee").id] + [0, 0, 0.05],
                     "desired (ghost)")

    def panel():
        tau = dv.ctrl
        left = [f"t = {dv.time:.2f} s", "torque j1, j2 (mj_inverse)",
                "peak so far", "motor limit", "tracking error j1, j2",
                "fwd-inv mismatch"]
        right = ["feed-forward only",
                 f"{tau[0]:+6.2f}  {tau[1]:+6.2f} N m",
                 f"{st['peak'][0]:6.2f}  {st['peak'][1]:6.2f} N m",
                 f"+-{limit[0]:.0f} N m: " + ("OK" if np.all(st["peak"] <= limit)
                                             else "TOO WEAK"),
                 f"{st['err'][0]:+.3f}  {st['err'][1]:+.3f} deg",
                 f"{st['fwdinv']:.1e} N m"]
        return "\n".join(left), "\n".join(right)

    def sensor_panel():
        if st["stale"] is None:
            return "mj_step / mj_step1", "(step first)"
        diff = np.linalg.norm(st["fresh"] - st["stale"]) * 1000
        left = ["ee sensor (part 4)", "after mj_step", "after mj_step1",
                "difference"]
        right = ["x, y, z [m]",
                 np.array2string(st["stale"], precision=3),
                 np.array2string(st["fresh"], precision=3),
                 f"{diff:.2f} mm (one step old)"]
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(m, dv, advance=advance, reset=reset, single=one_step,
                  draw=draw, panels=lambda: [
                      (vt.GRID.mjGRID_TOPLEFT, *panel()),
                      (vt.GRID.mjGRID_TOPRIGHT, *sensor_panel())],
                  figures=lambda: [fig_tau, fig_err],
                  cam=dict(distance=2.0, elevation=-5, azimuth=90,
                           lookat=[0.25, 0.1, 0.45]),
                  contacts=True, speed=speed)


if not args.no_window:
    print("\nOpening the viewer: the swing of part 3, live.")
    show_viewer(args.speed)
