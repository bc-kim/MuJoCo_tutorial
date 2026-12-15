"""Lecture 7, slides 15-16: system identification, fit the model to the robot.

We have no real robot here, so a 'real' one is simulated: the same 2-joint
arm with hidden parameters (armature, damping, friction loss) and encoder
noise. Then we do what the slide says:

  1. Record the robot under known commands (sweeps and steps).
  2. replay(): reset, apply the logged commands at the logged rate,
     return joint angles at the logged times.
  3. least_squares on the difference, the slide's code as written.
  4. Per-joint parameters (speaker notes: 'identify per joint').
  5. Excitation matters: a slow sine alone cannot separate the parameters.
  6. Many candidate parameter sets in parallel (speaker notes), here with
     mujoco.rollout over a list of models on all CPU cores.

After the terminal output two windows open:
  1. MuJoCo viewer: four arms replay the same logged commands side by side,
     the 'real' robot (gray), the initial guess p0 (red), the slide's fit
     with one value for all joints (blue) and the per-joint fit (green).
     The green arm moves exactly with the gray one; the others drift.
     Space pauses, Right arrow steps 10 ms, Backspace replays the log.
  2. Matplotlib: commands, and fitted vs 'real' joint angles
     (also saved to outputs/sysid.png).

Run:   python 08_sysid.py               (viewer, then the plot)
       python 08_sysid.py --no-viewer   (the plot window only)
       python 08_sysid.py --no-window   (terminal + saved plot only)
"""

import argparse
import os
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from mujoco import rollout
from scipy.optimize import least_squares

import vis

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

ARM_XML = """
<mujoco model="two_joint_arm">
  <option timestep="0.002"/>
  <worldbody>
    <body name="upper" pos="0 0 1">   <!-- hangs down -->
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/>
      <body name="fore" pos="0 0 -0.3">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.025" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="shoulder" ctrlrange="-6 6"/>
    <motor joint="elbow" ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""

TRUE = dict(armature=[0.020, 0.010], damping=[0.15, 0.05],
            frictionloss=[0.08, 0.03])     # hidden 'real robot' values
CTRL_DT = 0.01                             # commands logged at 100 Hz
T_LOG = 6.0                                # seconds of data


def excitation(rich=True, seed=0):
    """Commands [n_log, 2]: chirp sweeps plus steps at several sizes."""
    t = np.arange(0, T_LOG, CTRL_DT)
    if not rich:                           # one slow sine: poor excitation
        u = np.stack([0.6 * np.sin(2 * np.pi * 0.3 * t),
                      0.15 * np.sin(2 * np.pi * 0.3 * t)], axis=1)
        return t, u
    rng = np.random.default_rng(seed)
    chirp = np.sin(2 * np.pi * (0.2 * t + 0.4 * t**2))   # 0.2 -> 5 Hz
    steps = np.repeat(rng.uniform(-1, 1, (int(T_LOG / 0.5), 2)),
                      int(0.5 / CTRL_DT), axis=0)
    u = np.stack([0.6 * chirp + 0.4 * steps[:, 0],
                  0.15 * chirp[::-1] + 0.1 * steps[:, 1]], axis=1)
    return t, u


def set_params(m, armature, damping, frictionloss):
    m.dof_armature[:] = armature
    m.dof_damping[:] = damping
    m.dof_frictionloss[:] = frictionloss


def replay(m, commands, data=None):
    """Reset, apply logged commands at the logged rate, return q at log times.

    Uses mujoco.rollout (a C loop) so one replay takes about a millisecond.
    """
    sub = int(round(CTRL_DT / m.opt.timestep))          # physics steps/log
    ctrl = np.repeat(commands, sub, axis=0)              # zero-order hold
    d = data or mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    x0 = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, x0, spec)
    state, _ = rollout.rollout(m, d, x0, ctrl)
    qpos = state[0, :, 1:1 + m.nq]                       # [time, qpos, ...]
    return qpos[sub - 1::sub]                            # at the log times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--no-viewer", action="store_true",
                        help="skip the MuJoCo viewer, show only the plot")
    parser.add_argument("--show", action="store_true",
                        help="(default now; kept for old command lines)")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(ARM_XML)
    rng = np.random.default_rng(1)

    # ----------------------------------------------------------------------
    # 1. 'Record the real robot' (a hidden model + encoder noise)
    # ----------------------------------------------------------------------
    real = mujoco.MjModel.from_xml_string(ARM_XML)
    set_params(real, **TRUE)
    t, commands = excitation(rich=True)
    q_real = replay(real, commands) + 1e-3 * rng.standard_normal(
        (len(t), m.nq))                                  # 1 mrad noise
    print(f"Logged {len(t)} samples at {1 / CTRL_DT:.0f} Hz; hidden values: "
          f"{TRUE}")

    # ----------------------------------------------------------------------
    # 2-3. The slide's code: one value for all joints
    # ----------------------------------------------------------------------
    def residual(p):
        m.dof_armature[:] = p[0]
        m.dof_damping[:] = p[1]
        m.dof_frictionloss[:] = p[2]
        q_sim = replay(m, commands)
        return (q_sim - q_real).ravel()

    p0 = np.array([0.005, 0.05, 0.02])                   # initial guess
    t0 = time.perf_counter()
    # Bounds keep the parameters physical (>= 0). The slide omits them;
    # without them the optimiser may try a negative damping.
    res = least_squares(residual, p0, bounds=(0, 1), diff_step=1e-3)
    p = res.x
    print(f"\n=== Slide 16: one value for all joints "
          f"({res.nfev} replays, {time.perf_counter() - t0:.1f} s) ===")
    print(f"  armature {p[0]:.4f}, damping {p[1]:.4f}, "
          f"frictionloss {p[2]:.4f}")
    print(f"  RMS error {np.sqrt(np.mean(res.fun**2)) * 1e3:.2f} mrad "
          "(true joints differ, so one value cannot fit both)")

    # ----------------------------------------------------------------------
    # 4. Per joint: 6 parameters
    # ----------------------------------------------------------------------
    def residual_per_joint(p):
        set_params(m, p[0:2], p[2:4], p[4:6])
        return (replay(m, commands) - q_real).ravel()

    t0 = time.perf_counter()
    res6 = least_squares(residual_per_joint, np.repeat(p0, 2),
                         bounds=(0, 1), diff_step=1e-3)
    p6 = res6.x
    print(f"\n=== Per joint ({res6.nfev} replays, "
          f"{time.perf_counter() - t0:.1f} s) ===")
    print(f"  {'':13s} {'shoulder':>18s} {'elbow':>18s}")
    for i, name in enumerate(["armature", "damping", "frictionloss"]):
        tv = TRUE[name]
        print(f"  {name:13s} {p6[2 * i]:8.4f} (true {tv[0]:.3f}) "
              f"{p6[2 * i + 1]:8.4f} (true {tv[1]:.3f})")
    print(f"  RMS error {np.sqrt(np.mean(res6.fun**2)) * 1e3:.2f} mrad "
          "(the noise level is 1 mrad)")

    # ----------------------------------------------------------------------
    # 5. Excitation matters: how well is each parameter determined?
    #    With noise sigma, the 1-sigma uncertainty of a least-squares fit is
    #    sqrt(diag(sigma^2 (J^T J)^-1)), J = Jacobian of the residual.
    # ----------------------------------------------------------------------
    sigma = 1e-3
    t_s, cmd_slow = excitation(rich=False)
    q_slow = replay(real, cmd_slow) + sigma * rng.standard_normal(
        (len(t_s), m.nq))

    def residual_slow(p):
        set_params(m, p[0:2], p[2:4], p[4:6])
        return (replay(m, cmd_slow) - q_slow).ravel()

    res_slow = least_squares(residual_slow, np.repeat(p0, 2), bounds=(0, 1),
                             diff_step=1e-3)

    def rel_std(res):
        J = res.jac
        cov = sigma**2 * np.linalg.pinv(J.T @ J)
        return np.sqrt(np.diag(cov)) / np.maximum(res.x, 1e-9) * 100

    s_rich, s_slow = rel_std(res6), rel_std(res_slow)
    print("\n=== Excitation: 1-sigma uncertainty [% of value], "
          "shoulder / elbow ===")
    for i, name in enumerate(["armature", "damping", "frictionloss"]):
        print(f"  {name:13s} sweeps+steps {s_rich[2 * i]:6.2f} / "
              f"{s_rich[2 * i + 1]:6.2f}    slow sine "
              f"{s_slow[2 * i]:7.2f} / {s_slow[2 * i + 1]:7.2f}")
    print(f"  cond(J^T J): sweeps+steps {np.linalg.cond(res6.jac.T @ res6.jac):.1e},"
          f" slow sine {np.linalg.cond(res_slow.jac.T @ res_slow.jac):.1e}")
    print(f"  A slow sine barely accelerates the arm: armature is "
          f"{s_slow[0] / s_rich[0]:.0f}x less certain."
          "\n  Here the 'robot' is the model itself, so both fits still land"
          "\n  close. On hardware, with unmodelled effects, poorly determined"
          "\n  parameters soak up those errors and take wrong values.")

    # ----------------------------------------------------------------------
    # 6. Many candidates in parallel: one model per candidate, all cores
    # ----------------------------------------------------------------------
    n_cand, nthread = 1024, os.cpu_count()
    cands = np.exp(rng.uniform(np.log(1e-3), np.log(0.5), (n_cand, 6)))
    models = []
    for c in cands:
        mc = mujoco.MjModel.from_xml_string(ARM_XML)
        set_params(mc, c[0:2], c[2:4], c[4:6])
        models.append(mc)
    sub = int(round(CTRL_DT / m.opt.timestep))
    ctrl = np.repeat(commands, sub, axis=0)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    x0 = np.zeros(mujoco.mj_stateSize(m, spec))
    datas = [mujoco.MjData(m) for _ in range(nthread)]
    t0 = time.perf_counter()
    state, _ = rollout.rollout(models, datas, x0[None], ctrl[None])
    t_par = time.perf_counter() - t0
    q_c = state[:, sub - 1::sub, 1:1 + m.nq]
    cost = np.sqrt(np.mean((q_c - q_real[None]) ** 2, axis=(1, 2)))
    best = cands[np.argmin(cost)]
    t0 = time.perf_counter()
    for c in cands[:64]:
        set_params(m, c[0:2], c[2:4], c[4:6])
        replay(m, commands)
    t_ser = (time.perf_counter() - t0) / 64 * n_cand
    print(f"\n=== {n_cand} random candidates in parallel ({nthread} threads)"
          f" ===")
    print(f"  {t_par:.2f} s (one by one: about {t_ser:.2f} s); best RMS "
          f"{cost.min() * 1e3:.1f} mrad")
    print(f"  best candidate: {np.round(best, 3)}")
    print("  Use the best few as starting points for least_squares. On a GPU,"
          "\n  MJX (vmap over model fields) or MuJoCo Warp (batched model"
          "\n  fields) evaluates thousands of candidates at once.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    set_params(m, p0[[0, 0]], p0[[1, 1]], p0[[2, 2]])
    q_guess = replay(m, commands)
    set_params(m, p6[0:2], p6[2:4], p6[4:6])
    q_fit = replay(m, commands)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t, commands[:, 0], label="shoulder")
    axes[0].plot(t, commands[:, 1], label="elbow")
    axes[0].set(ylabel="torque [N m]", title="Logged commands (excitation)")
    axes[0].legend(loc="upper right")
    for j, ax in zip(range(2), axes[1:]):
        ax.plot(t, q_real[:, j], "k", lw=2, label="'real' robot")
        ax.plot(t, q_guess[:, j], "--", label="initial guess p0")
        ax.plot(t, q_fit[:, j], ":", lw=2, label="identified (per joint)")
        ax.set(ylabel=f"{['shoulder', 'elbow'][j]} angle [rad]")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    png = OUT / "sysid.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if not args.no_window:
        if not args.no_viewer:
            print("\nOpening the viewer: close it to see the plot.")
            show_viewer(commands, q_real, {
                "initial guess p0": (p0[[0, 0]], p0[[1, 1]], p0[[2, 2]]),
                "slide: one value": (p[[0, 0]], p[[1, 1]], p[[2, 2]]),
                "per-joint fit": (p6[0:2], p6[2:4], p6[4:6])})
        plt.show()


# ==========================================================================
# Viewer: the 'real' arm and the fitted models, replaying the same log
# ==========================================================================
SPACING = 1.2                    # [m] between the arms (x direction)
SAMPLES_PER_FRAME = 2            # 2 x 10 ms of log per frame (real time)
# The same arm plus a floor, a light and a sky, for the viewer only (the
# arm never reaches the floor, so the physics is unchanged).
VIEW_XML = ARM_XML.replace("<worldbody>", """
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".45 .55 .65" rgb2="0 0 0"
             width="32" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .28 .32"
             rgb2=".18 .2 .24" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="4 4" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos="1.8 -3 4" dir="0 0.6 -1"/>
    <geom name="floor" type="plane" pos="1.8 0 0" size="3 1.5 0.05"
          material="grid"/>""")


def show_viewer(commands, q_real, fits):
    import mujoco.viewer

    names = ["'real' robot"] + list(fits)
    short = ["real", "guess p0", "1 value (slide)", "per joint"]
    colors = [(0.6, 0.6, 0.6), (0.85, 0.3, 0.2), (0.2, 0.5, 0.95),
              (0.25, 0.75, 0.3)]
    models = [mujoco.MjModel.from_xml_string(VIEW_XML) for _ in names]
    set_params(models[0], **TRUE)
    for mk, prm in zip(models[1:], fits.values()):
        set_params(mk, *prm)
    for mk, rgb in zip(models, colors):
        arm = mk.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
        mk.geom_rgba[arm, :3] = rgb
    datas = [mujoco.MjData(mk) for mk in models]
    offsets = [np.array([k * SPACING, 0, 0]) for k in range(len(models))]
    sub = int(round(CTRL_DT / models[0].opt.timestep))
    n_log = len(commands)

    fig_q = vis.make_figure("elbow angle [rad]", xrange=[0, T_LOG],
                            yrange=[-3.2, 3.2], lines=list(zip(names, colors)))
    fig_e = vis.make_figure("|angle - real| [rad]", xrange=[0, T_LOG],
                            yrange=[0, 1.0], lines=list(zip(names[1:],
                                                             colors[1:])))
    keys = vis.Keys()
    state = {"k": 0}

    def reset():
        for mk, dk in zip(models, datas):
            mujoco.mj_resetData(mk, dk)
            mujoco.mj_forward(mk, dk)
        state["k"] = 0
        state["sq"] = np.zeros(len(models))
        vis.clear(fig_q)
        vis.clear(fig_e)

    def one_sample():
        """Apply one logged command for 10 ms to every arm."""
        k = state["k"]
        if k >= n_log:
            return
        for mk, dk in zip(models, datas):
            dk.ctrl[:] = commands[k]
            for _ in range(sub):
                mujoco.mj_step(mk, dk)
        state["k"] = k + 1
        t = (k + 1) * CTRL_DT
        for i, dk in enumerate(datas):
            err = dk.qpos - datas[0].qpos
            state["sq"][i] += np.sum(err ** 2)
            vis.add_point(fig_q, i, t, dk.qpos[1])
            if i > 0:
                vis.add_point(fig_e, i - 1, t, np.abs(err).max())

    reset()
    # The viewer draws the 'real' arm; the fitted arms are added each frame.
    with mujoco.viewer.launch_passive(models[0], datas[0], key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.8, -3, 90
        v.cam.lookat[:] = [1.5 * SPACING, 0, 0.7]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.n_steps(SAMPLES_PER_FRAME)):
                one_sample()
            with v.lock():
                v.user_scn.ngeom = 0
                for i in range(1, len(models)):
                    vis.add_world(v.user_scn, models[i], datas[i], v.opt,
                                  v.perturb, offsets[i])
                for i, name in enumerate(names):
                    vis.add_marker(v.user_scn, mujoco.mjtGeom.mjGEOM_SPHERE,
                                   [0.04] * 3, offsets[i] + [0, 0, 1],
                                   (0.2, 0.2, 0.2, 1))
                    vis.add_label(v.user_scn, offsets[i] + [0, 0, 1.12],
                                  short[i])
            v.sync()

            k = state["k"]
            rms = np.sqrt(state["sq"] / max(k, 1) / 2) * 1e3
            labels, values = [f"replay t = {k * CTRL_DT:.2f} / {T_LOG:.0f} s"
                              + ("  (done: Backspace)" if k >= n_log else ""),
                              ""], ["", "armature   damping   frictionloss"
                                    "   RMS vs real"]
            for i, (name, mk) in enumerate(zip(names, models)):
                labels.append(name)
                values.append(
                    " ".join(f"{a:.3f}/{b:.3f}" for a, b in
                             (mk.dof_armature, mk.dof_damping,
                              mk.dof_frictionloss))
                    + ("" if i == 0 else f"   {rms[i]:6.1f} mrad"))
            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT, "\n".join(labels),
                 "\n".join(values)),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(
                    keys, [("values", "shoulder / elbow"),
                           ("one step", "10 ms of the log")])),
            ], [fig_q, fig_e])
            vis.pace(frame_start, SAMPLES_PER_FRAME * CTRL_DT)


if __name__ == "__main__":
    main()
