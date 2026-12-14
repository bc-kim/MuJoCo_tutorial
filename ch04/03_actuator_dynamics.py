"""Lecture 4, slide 7: actuator dynamics, a motor that does not respond instantly.

A <general> actuator with dyntype="filter" carries its own state a in d.act:

    a_dot = (ctrl - a) / tau,      force = gain * a

Part 1 checks the step response against 1 - exp(-t/tau) and prints d.act.
Part 2 compares a 20 ms *lag* (the filter) with a 20 ms *delay* (a buffer of
past commands in Python) inside the same PD loop: they look alike on a step
plot but not in closed loop.

Run:   python 03_actuator_dynamics.py           (saves a plot to outputs/)
       python 03_actuator_dynamics.py --show
"""

import argparse
from collections import deque
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TAU = 0.02  # filter time constant [s]

# Slide 7's actuator on a horizontal link (no gravity load). The second
# actuator is the same filter with dyntype="filterexact", which integrates
# the filter exactly instead of with an Euler step. Only one of them is used
# at a time (the other gets ctrl = 0).
XML = f"""
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body>
      <joint name="j1" type="hinge" axis="0 0 1" armature="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="lag"   joint="j1" dyntype="filter"      dynprm="{TAU}" gainprm="100"/>
    <general name="exact" joint="j1" dyntype="filterexact" dynprm="{TAU}" gainprm="100"/>
    <motor   name="ideal" joint="j1" gear="100"/>
  </actuator>
</mujoco>
"""


def step_response(m, act_name, t_end=0.1):
    """Hold the joint (big damping is not needed: we only look at the force)."""
    d = mujoco.MjData(m)
    i = m.actuator(act_name).id
    ts, f, acts = [], [], []
    while d.time < t_end - 1e-9:
        d.ctrl[:] = 0
        d.ctrl[i] = 1.0                    # unit step at t = 0
        mujoco.mj_step(m, d)
        ts.append(d.time)
        f.append(d.actuator_force[i])
        acts.append(d.act.copy())
    return np.array(ts), np.array(f), np.array(acts)


def pd_loop(m, mode, kp, kd, t_end=1.5, q_target=0.5):
    """PD on joint j1 through: 'ideal' motor, 'lag' filter, or 'delay' buffer."""
    d = mujoco.MjData(m)
    h = m.opt.timestep
    n_delay = int(round(TAU / h))          # 10 steps = 20 ms
    buffer = deque([0.0] * n_delay)        # past commands, oldest first
    ts, qs = [], []
    for _ in range(int(round(t_end / h))):
        u = (kp * (q_target - d.qpos[0]) - kd * d.qvel[0]) / 100.0   # gain 100
        d.ctrl[:] = 0
        if mode == "delay":
            buffer.append(u)
            d.ctrl[m.actuator("ideal").id] = buffer.popleft()   # u from 20 ms ago
        else:
            d.ctrl[m.actuator(mode).id] = u
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            break
        ts.append(d.time)
        qs.append(d.qpos[0])
    return np.array(ts), np.array(qs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(XML)
    print(f"na = {m.na} actuator states (one per filter actuator); "
          f"act_adr = {m.actuator_actadr}")

    # ----------------------------------------------------------------------
    # 1. Step response of the filter
    # ----------------------------------------------------------------------
    print(f"\n=== 1. Step ctrl 0 -> 1, tau = {TAU * 1e3:.0f} ms, force = 100 * a ===")
    t, f_lag, acts = step_response(m, "lag")
    _, f_exact, _ = step_response(m, "exact")
    k = int(round(TAU / m.opt.timestep)) - 1      # sample at t = tau
    print(f"at t = tau: force {f_lag[k]:.1f} N*m (filter, Euler), "
          f"{f_exact[k]:.1f} N*m (filterexact), "
          f"formula 100 (1 - e^-1) = {100 * (1 - np.exp(-1)):.1f}")
    print(f"d.act at t = tau: {acts[k]}  <- [lag state, exact state (unused in this run)]")
    # The force at step k uses the state *before* the step's integration, so
    # it trails 1 - exp(-t/tau) by one time step (set actearly="true" on the
    # actuator to use the updated state).
    print(f"after 5 tau = {5 * TAU * 1e3:.0f} ms: {f_lag[5 * (k + 1) - 1]:.1f} N*m")

    # ----------------------------------------------------------------------
    # 2. Lag vs delay inside a PD loop
    # ----------------------------------------------------------------------
    kp, kd = 250.0, 12.0
    print(f"\n=== 2. PD loop, Kp = {kp:.0f}, Kd = {kd:.0f}: ideal, 20 ms lag, 20 ms delay ===")
    loops = {}
    for mode in ["ideal", "lag", "delay"]:
        tt, qq = pd_loop(m, mode, kp, kd)
        loops[mode] = (tt, qq)
        if tt[-1] < 1.49 or np.abs(qq).max() > 10:
            print(f"{mode:6}: UNSTABLE, the oscillation grows (|q| reached "
                  f"{np.abs(qq).max():.2g} rad by t = {tt[-1]:.2f} s)")
            continue
        over = 100 * (qq.max() - 0.5) / 0.5
        late = np.ptp(qq[tt > 1.0])
        print(f"{mode:6}: overshoot {over:6.1f} %, peak-to-peak in the last 0.5 s "
              f"{late * 1e3:8.3f} mrad")
    print("Same time constant, very different loops: a pure delay adds phase lag")
    print("that grows without bound with frequency, a first-order lag at most 90 deg.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    tf = np.linspace(0, 0.1, 300)
    ax1.plot(tf, 100 * (1 - np.exp(-tf / TAU)), "k--", lw=1, label="100 (1 - exp(-t/tau))")
    ax1.plot(t, f_lag, label="dyntype=filter")
    ax1.plot(t, f_exact, label="dyntype=filterexact")
    ax1.step([0, TAU, 0.1], [0, 100, 100], where="post", label="20 ms delay", alpha=0.6)
    ax1.set(xlabel="time [s]", ylabel="actuator force [N*m]",
            title="Step response: lag vs delay")
    ax1.legend(fontsize=8)
    for mode, (tt, qq) in loops.items():
        ax2.plot(tt, qq, label=mode)
    ax2.axhline(0.5, color="gray", lw=0.8)
    ax2.set(xlabel="time [s]", ylabel="q [rad]", ylim=(-0.5, 1.5),
            title=f"PD loop (Kp={kp:.0f}, Kd={kd:.0f}) through each actuator")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "actuator_dynamics.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
