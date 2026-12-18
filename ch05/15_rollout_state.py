"""Lecture 5, slide 27: one imagined future = one rollout.

Every MPC cycle (slide 25, "2 · Imagine") simulates candidate plans forward
from the robot's current state. In code that is one call:

    state, sens = rollout.rollout(m_plan, datas, x0, ctrl)

    x0     (N, nstate)          start state of each rollout
    ctrl   (N, nstep, nu)       the controls of each candidate plan
    state  (N, nstep, nstate)   the imagined states
    sens   (N, nstep, nsensor)  the imagined sensor readings

x0 must be the FULL physics state, read with mj_getState. Here we check
what that means on the Panda scene of slide 28 (09_predictive_sampling.py):
  1. What is in the state vector, and how big are the arrays?
  2. A rollout from the full state with the same model reproduces the
     real simulation exactly.
  3. The planner's coarser model (h = 10 ms instead of 2 ms) imagines a
     slightly different future: how different, after 0.5 s?
  4. Forget the velocities (qpos only) and the imagined future is wrong
     from the first step.
  5. The cost of one call: 33 rollouts of 0.5 s.

Printed: the numbers. Saved: outputs/rollout_state.png (hand error of the
imagined future against the real one, over the 0.5 s horizon).
Then a MuJoCo viewer: the real arm with the three imagined tcp paths:
white = full state, same model; yellow = h = 10 ms; red = qpos only.
  Space pause, Backspace restart.

Run:   python 15_rollout_state.py
       python 15_rollout_state.py --no-window   (terminal + PNG only)
macOS: mjpython 15_rollout_state.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np
from mujoco import rollout

import viz
from panda_scene import HOME, OPEN, OUT, load_model, reset_home

HORIZON = 0.5
N = 33                                     # 32 candidates + the nominal plan
TARGET_Q = HOME + np.array([0.6, 0.3, 0.0, 0.4, 0.0, -0.3, 0.0])  # a reach
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


def add_sensors(spec):
    spec.add_sensor(name="tcp_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tcp")


m_real = load_model(edit=add_sensors)                   # h = 2 ms
m_plan = load_model(edit=add_sensors, timestep=0.01)    # planner, h = 10 ms


def moving_start():
    """The arm 0.1 s into a reach: moving, so velocities matter."""
    d = mujoco.MjData(m_real)
    reset_home(m_real, d)
    d.ctrl[:7] = TARGET_Q
    d.ctrl[7] = OPEN
    mujoco.mj_step(m_real, d, 50)
    return d


def state_parts():
    parts = []
    for name in ("TIME", "QPOS", "QVEL", "ACT", "HISTORY", "PLUGIN"):
        bit = getattr(mujoco.mjtState, f"mjSTATE_{name}")
        parts.append((name.lower(), mujoco.mj_stateSize(m_real, bit)))
    return parts


def imagined(m, x0, nstep):
    ctrl = np.zeros((1, nstep, m.nu))
    ctrl[:, :, :7] = TARGET_Q
    ctrl[:, :, 7] = OPEN
    _, sens = rollout.rollout(m, [mujoco.MjData(m)], x0[None], ctrl)
    return sens[0, :, 0:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    print("=== 1. The state vector of the Panda + box scene ===")
    nstate = mujoco.mj_stateSize(m_real, FULL)
    print(f"mjSTATE_FULLPHYSICS: {nstate} numbers = "
          + " + ".join(f"{name} {n}" for name, n in state_parts() if n))
    print(f"  (qpos 16 = 7 arm + 2 fingers + 7 box free joint;"
          f" qvel 15 = 7 + 2 + 6)")
    nstep = int(round(HORIZON / m_plan.opt.timestep))
    print(f"one MPC cycle: x0 ({N}, {nstate}), ctrl ({N}, {nstep}, {m_plan.nu})"
          f" -> state ({N}, {nstep}, {nstate}), sensordata ({N}, {nstep},"
          f" {m_plan.nsensordata})")
    print(f"  = {N * nstep * nstate * 8 / 1e3:.0f} kB of imagined states per cycle")

    # The real future: 0.5 s of the real simulation from a moving start.
    d = moving_start()
    x0 = np.zeros(nstate)
    mujoco.mj_getState(m_real, d, x0, FULL)
    n_real = int(round(HORIZON / m_real.opt.timestep))
    v_tcp = np.zeros(6)
    mujoco.mj_objectVelocity(m_real, d, mujoco.mjtObj.mjOBJ_SITE,
                             m_real.site("tcp").id, v_tcp, 0)
    hand_speed = np.linalg.norm(v_tcp[3:])
    real = []
    for _ in range(n_real):
        mujoco.mj_step(m_real, d)
        real.append(d.sensordata[0:3].copy())
    real = np.array(real)
    t_real = (np.arange(n_real) + 1) * m_real.opt.timestep

    print("\n=== 2-4. Imagined futures against the real one (0.5 s) ===")
    same = imagined(m_real, x0, n_real)
    coarse = imagined(m_plan, x0, nstep)
    t_coarse = (np.arange(nstep) + 1) * m_plan.opt.timestep
    x_q = x0.copy()
    x_q[1 + m_real.nq:1 + m_real.nq + m_real.nv] = 0.0     # forget qvel
    qonly = imagined(m_real, x_q, n_real)
    err_same = np.linalg.norm(same - real, axis=1) * 1e3
    real_at_coarse = real[np.round(t_coarse / m_real.opt.timestep).astype(int) - 1]
    err_coarse = np.linalg.norm(coarse - real_at_coarse, axis=1) * 1e3
    err_q = np.linalg.norm(qonly - real, axis=1) * 1e3
    moved = np.linalg.norm(real[-1] - real[0]) * 1e3
    print(f"the hand moves {moved:.0f} mm in these 0.5 s; at the start it moves"
          f" at {hand_speed:.2f} m/s")
    print(f"  full state, same model (h = 2 ms):  max error {err_same.max():.1e} mm")
    k = int(np.argmax(err_coarse))
    print(f"  full state, planner model (10 ms):  max error {err_coarse[k]:.1f} mm"
          f" at {t_coarse[k] * 1e3:.0f} ms, {err_coarse[-1]:.2f} mm at 0.5 s")
    k = int(np.argmax(err_q))
    print(f"  qpos only (velocities set to 0):    max error {err_q[k]:.1f} mm"
          f" at {t_real[k] * 1e3:.0f} ms, {err_q[-1]:.2f} mm at 0.5 s")
    print("  (all three end near the same pose: the servos pull every future to"
          " the same target; the error is in the path, which is what the cost"
          " integrates)")

    print("\n=== 5. The cost of one MPC cycle on this machine ===")
    datas = [mujoco.MjData(m_plan) for _ in range(2)]
    ctrl = np.zeros((N, nstep, m_plan.nu))
    ctrl[:, :, :7] = TARGET_Q
    ctrl[:, :, 7] = OPEN
    x0s = np.tile(x0, (N, 1))
    for nthread in (1, 2):
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            rollout.rollout(m_plan, datas[:nthread], x0s, ctrl)
            ts.append(time.perf_counter() - t0)
        print(f"  {N} rollouts x {nstep} steps, {nthread} thread(s): "
              f"{np.median(ts) * 1e3:.1f} ms  ({N * nstep / np.median(ts):,.0f}"
              f" steps/s)")
    print("  the budget at 50 Hz is 20 ms per cycle (slide 26)")

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(t_real * 1e3, err_q, color="tab:red", label="qpos only (qvel = 0)")
    ax.plot(t_coarse * 1e3, err_coarse, "o-", ms=3, color="tab:orange",
            label="full state, planner model h = 10 ms")
    ax.plot(t_real * 1e3, err_same, color="tab:blue", lw=2.5,
            label="full state, same model: exactly 0")
    ax.set(xlabel="time into the imagined future [ms]",
           ylabel="hand error vs the real future [mm]",
           title="How far each imagined future drifts from the real one",
           ylim=(-2, None))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rollout_state.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'rollout_state.png'}")

    if not args.no_window:
        show_viewer(real, same, coarse, qonly)


def show_viewer(real, same, coarse, qonly):
    import mujoco.viewer

    keys = viz.Keys()
    d = moving_start()
    start = mujoco.MjData(m_real)
    mujoco.mj_copyData(start, m_real, d)
    with mujoco.viewer.launch_passive(m_real, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.4, 0.15, 0.4]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.4, 150, -20
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset() or d.time - start.time > HORIZON:
                mujoco.mj_copyData(d, m_real, start)
            with v.lock():
                if not keys.paused:
                    mujoco.mj_step(m_real, d, 5)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_polyline(scn, same[::10], 5, (1, 1, 1, 1))
                viz.add_polyline(scn, coarse[::2], 3, (1, 0.85, 0.1, 1))
                viz.add_polyline(scn, qonly[::10], 3, (1, 0.25, 0.2, 1))
            v.sync()
            viz.overlay(v, [("bottomleft", *viz.help_panel(
                "PAUSED" if keys.paused else "running (repeats every 0.5 s)",
                [("Space", "pause"), ("Backspace", "restart"),
                 ("white", "full state, same model"),
                 ("yellow", "planner model, h = 10 ms"),
                 ("red", "qpos only")]))])
            viz.pace(t0, 0.01 * 5)


if __name__ == "__main__":
    main()
