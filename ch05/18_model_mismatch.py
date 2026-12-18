"""Lecture 5, slide 34: when the planner's model is wrong.

Slide 35 says MPC corrects model error by replanning. How much? Here the
"real" Panda has servos 10 times softer than the model the planner uses
(kp and the matching bias term of the seven arm actuators scaled by 0.1:
for example a wrong gain in the MJCF, or a compliant drive). Under gravity
the soft servos sag, and the planner does not know.

Same task and planner as slide 28 (09_predictive_sampling.py), 3 seeds:
  open loop        plan with the (wrong) model as if it were right, then
                   replay those commands on the real arm: no feedback
  MPC, wrong model replan every 20 ms from the measured state, still with
                   the wrong model
  MPC, right model the planner's model has the soft servos too

Printed: the table. Saved: outputs/model_mismatch.png (hand-target
distance over time, seed 0). Then the plot window.

Run:   python 18_model_mismatch.py
       python 18_model_mismatch.py --no-window   (terminal + PNG only)
"""

import argparse
import importlib

import matplotlib
import mujoco
import numpy as np

from panda_scene import OPEN, OUT, load_model, reset_home

ps = importlib.import_module("09_predictive_sampling")
SCALE = 0.1                     # real servo stiffness / modelled stiffness


def soften(m, scale=SCALE):
    """Scale kp of the 7 arm position servos: force = kp (ctrl - q) - kv qdot."""
    m.actuator_gainprm[:7, 0] *= scale
    m.actuator_biasprm[:7, 1] *= scale
    return m


def open_loop(m_nominal, m_plan, m_real, seed):
    """Plan in closed loop on the NOMINAL arm (what the planner believes),
    record the commands, then replay them on the real arm."""
    d = mujoco.MjData(m_nominal)
    reset_home(m_nominal, d)
    mpc = ps.PredictiveSampling(m_plan, seed=seed)
    n_sub = int(round(ps.CTRL_DT / m_nominal.opt.timestep))
    us = []
    while d.time < ps.T_END:
        u = mpc.action(d, ps.TARGET)
        us.append(u.copy())
        d.ctrl[:7], d.ctrl[7] = u, OPEN
        mujoco.mj_step(m_nominal, d, n_sub)
    d = mujoco.MjData(m_real)
    reset_home(m_real, d)
    ee = m_real.site("tcp").id
    log = {"t": [], "err": [], "speed": [], "plan_ms": [0.0]}
    for u in us:
        d.ctrl[:7], d.ctrl[7] = u, OPEN
        mujoco.mj_step(m_real, d, n_sub)
        log["t"].append(d.time)
        log["err"].append(np.linalg.norm(d.site_xpos[ee] - ps.TARGET))
        log["speed"].append(np.linalg.norm(d.qvel[:7]))
    return {k: np.array(v) for k, v in log.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    m_nominal = load_model(edit=ps.add_sensors)
    m_real = soften(load_model(edit=ps.add_sensors))
    m_plan = load_model(edit=ps.add_sensors, timestep=0.01)
    m_plan_right = soften(load_model(edit=ps.add_sensors, timestep=0.01))
    print("=== The real servos are 10x softer than the planner's model ===")
    print(f"arm servo kp, model: {m_nominal.actuator_gainprm[:7, 0].round(0)}")
    print(f"arm servo kp, real:  {m_real.actuator_gainprm[:7, 0].round(0)}")
    sag = {}
    for name, mm in (("model", m_nominal), ("real", m_real)):
        d = mujoco.MjData(mm)
        reset_home(mm, d)
        ee = mm.site("tcp").id
        z0 = d.site_xpos[ee][2]
        mujoco.mj_step(mm, d, 1000)
        sag[name] = (z0 - d.site_xpos[ee][2]) * 1e3
    print(f"holding the home command for 2 s, the hand sags {sag['real']:.0f} mm"
          f" on the real arm, {sag['model']:.1f} mm in the planner's model")

    cases = [
        ("open loop (plan once, wrong model)",
         lambda s: open_loop(m_nominal, m_plan, m_real, s)),
        ("MPC, wrong model", lambda s: ps.run("", m_real, m_plan, seed=s)),
        ("MPC, right model", lambda s: ps.run("", m_real, m_plan_right, seed=s)),
    ]
    print(f"\n{'':36} {'reached 2 cm':>14} {'final error':>12}")
    print(f"{'':36} {'(runs, mean s)':>14} {'[mm]':>12}")
    logs = []
    for label, fn in cases:
        runs = [fn(s) for s in ps.SEEDS]
        logs.append((label, runs[0]))
        res = [ps.metrics(r) for r in runs]
        t_r = np.array([r["t_reach"] for r in res])
        ok = int(np.sum(~np.isnan(t_r)))
        reach = f"{ok}/{len(res)}, " + (f"{np.nanmean(t_r):.2f}" if ok else "  - ")
        print(f"{label:36} {reach:>14} "
              f"{np.mean([r['final'] for r in res]) * 1e3:12.1f}")
    print("\nReplanning from the measured state absorbs part of the model error;"
          " the rest goes only with a better model (system identification,"
          " Lecture 7).")

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for (label, log), c in zip(logs, ("tab:red", "tab:orange", "tab:green")):
        ax.plot(log["t"], log["err"] * 100, color=c, label=label)
    ax.axhline(2, color="0.5", ls=":", lw=1)
    ax.text(3.3, 2.3, "2 cm", fontsize=8, color="0.4")
    ax.set(xlabel="time [s]", ylabel="hand-target distance [cm]",
           title="Real servos 10x softer than the planner's model (seed 0)",
           ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "model_mismatch.png", dpi=150)
    print(f"Saved {OUT / 'model_mismatch.png'}")
    if not args.no_window:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
