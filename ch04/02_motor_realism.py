"""Lecture 4, slide 6: making a motor behave like the real one.

Four attributes turn an ideal torque source into something closer to a real
geared motor:

  forcerange    (actuator)  torque saturation
  armature      (joint)     rotor inertia seen through the gearbox: J_rotor * N^2
  damping       (joint)     viscous loss, torque = -damping * qdot
  frictionloss  (joint)     dry friction to overcome before the joint moves

One horizontal link (no gravity torque) on a hinge, driven by a motor, shows
each one. The most important experiment is the first: the same high-gain PD
loop, run with and without armature.

Run:   python 02_motor_realism.py           (saves a plot to outputs/)
       python 02_motor_realism.py --show
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# A 1 kg, 0.5 m forearm rotating about the vertical z axis (so gravity does
# not load the joint). Link inertia about the hinge: m L^2 / 3 = 0.083 kg m^2.
XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="link">
      <joint name="j" type="hinge" axis="0 0 1"
             armature="{armature}" damping="{damping}" frictionloss="{frictionloss}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.005" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m" joint="j" gear="1" {forcerange}/>
  </actuator>
</mujoco>
"""


def make(armature=0.0, damping=0.0, frictionloss=0.0, forcerange=None):
    fr = f'forcerange="{-forcerange} {forcerange}"' if forcerange else ""
    m = mujoco.MjModel.from_xml_string(XML.format(
        armature=armature, damping=damping, frictionloss=frictionloss,
        forcerange=fr))
    return m, mujoco.MjData(m)


def pd_step_response(m, d, kp, kd, q_target=1.0, t_end=1.0):
    """Joint PD loop written in Python (motor ctrl = torque). Returns t, q, tau."""
    ts, qs, taus = [], [], []
    # Count steps instead of testing d.time: if the loop goes unstable,
    # MuJoCo resets mjData (time back to 0) and a time-based loop never ends.
    for _ in range(int(round(t_end / m.opt.timestep))):
        d.ctrl[0] = kp * (q_target - d.qpos[0]) - kd * d.qvel[0]
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            break                       # diverged: keep the samples before it
        ts.append(d.time)
        qs.append(d.qpos[0])
        taus.append(d.actuator_force[0])
    return np.array(ts), np.array(qs), np.array(taus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 0. Armature from the datasheet (slide 6 notes)
    # ----------------------------------------------------------------------
    J_rotor, N = 1e-5, 100                       # kg m^2, gear ratio 100:1
    armature = J_rotor * N ** 2
    print("=== 0. armature = rotor inertia x gear ratio^2 ===")
    print(f"{J_rotor:g} kg m^2 x {N}^2 = {armature:g} kg m^2 "
          f"(the link itself: {1 * 0.5 ** 2 / 3:.3f} kg m^2)")

    m, d = make(armature=armature)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_forward(m, d)
    mujoco.mj_fullM(m, d, M)
    print(f"M with armature = {M[0, 0]:.4f} kg m^2 (armature adds to the diagonal)")

    # ----------------------------------------------------------------------
    # 1. Same high-gain PD, with and without armature
    # ----------------------------------------------------------------------
    print("\n=== 1. High-gain PD step (Kp = 2000, Kd = 90), h = 2 ms ===")
    kp, kd = 2000.0, 90.0
    results = {}
    for label, arm in [("with armature 0.1 (the real joint)", armature),
                       ("armature forgotten", 0.0)]:
        m, d = make(armature=arm)
        t, q, tau = pd_step_response(m, d, kp, kd)
        results[label] = (t, q, tau)
        if t[-1] < 0.999:
            print(f"{label:36} oscillation grows, simulation DIVERGES at "
                  f"t = {t[-1] * 1e3:.0f} ms (|q| reached {np.abs(q).max():.2g} rad)")
        else:
            print(f"{label:36} overshoot {100 * (q.max() - 1):5.1f} %, "
                  f"error at 1 s {abs(q[-1] - 1):.1e} rad, "
                  f"peak torque {np.abs(tau).max():5.0f} N*m")
    print("Kd*h/I: with armature 90*0.002/0.184 = 0.98, without 90*0.002/0.083 = 2.2.")
    print("Above about 2 the discrete-time loop (controller sampled every step,")
    print("explicit in the motor torque) rings and then blows up. The real joint")
    print("with its rotor inertia is fine with exactly the same gains.")

    # ----------------------------------------------------------------------
    # 2. forcerange: the same PD with a 20 N*m motor
    # ----------------------------------------------------------------------
    print("\n=== 2. forcerange = 20 N*m: the step is limited by the motor ===")
    m, d = make(armature=armature, forcerange=20)
    t_sat, q_sat, tau_sat = pd_step_response(m, d, kp, kd)
    i90 = np.argmax(q_sat >= 0.9)
    i90_free = np.argmax(results["with armature 0.1 (the real joint)"][1] >= 0.9)
    print(f"time to 90 %: {t_sat[i90] * 1e3:.0f} ms with a 20 N*m limit, "
          f"{results['with armature 0.1 (the real joint)'][0][i90_free] * 1e3:.0f} ms unlimited; "
          f"peak torque {np.abs(tau_sat).max():.1f} N*m")

    # ----------------------------------------------------------------------
    # 3. damping: free spin-down from 10 rad/s
    # ----------------------------------------------------------------------
    print("\n=== 3. damping = 0.5 N*m*s/rad: spin-down from 10 rad/s ===")
    m, d = make(armature=armature, damping=0.5)
    d.qvel[0] = 10.0
    I = 0.5 ** 2 / 3 + armature
    while d.time < 0.5:
        mujoco.mj_step(m, d)
    print(f"qdot after 0.5 s: {d.qvel[0]:.3f} rad/s, "
          f"exponential decay 10 exp(-b t / I) = {10 * np.exp(-0.5 * 0.5 / I):.3f}")

    # ----------------------------------------------------------------------
    # 4. frictionloss: the joint sticks until the torque beats it
    # ----------------------------------------------------------------------
    print("\n=== 4. frictionloss = 2 N*m: slow torque ramp 0 -> 4 N*m over 2 s ===")
    m, d = make(armature=armature, frictionloss=2.0)
    t_ramp, q_ramp, u_ramp = [], [], []
    breakaway = None
    while d.time < 2.0:
        d.ctrl[0] = 2.0 * d.time
        mujoco.mj_step(m, d)
        t_ramp.append(d.time)
        q_ramp.append(d.qpos[0])
        u_ramp.append(d.ctrl[0])
        if breakaway is None and abs(d.qvel[0]) > 0.01:
            breakaway = d.ctrl[0]
    print(f"joint starts moving (|qdot| > 0.01 rad/s) at a torque of {breakaway:.2f} N*m")
    print("MuJoCo's frictionloss is a soft constraint, so a tiny creep below 2 N*m")
    print("is possible; the clear break-away is at the frictionloss value.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for label, (t, q, _) in results.items():
        axs[0].plot(t, q, label=label)
    axs[0].plot(t_sat, q_sat, "--", label="with armature, forcerange 20 N*m")
    axs[0].set(xlabel="time [s]", ylabel="q [rad]",
               title="PD step, Kp = 2000, Kd = 90", ylim=(-0.5, 2.5))
    axs[0].legend(fontsize=8)
    t, _, tau = results["with armature 0.1 (the real joint)"]
    axs[1].plot(t, tau, label="with armature")
    t, _, tau = results["armature forgotten"]
    axs[1].plot(t, tau, label="armature forgotten")
    axs[1].set(xlabel="time [s]", ylabel="motor torque [N*m]",
               title="Commanded torque", xlim=(0, 0.3), ylim=(-3000, 3000))
    axs[1].legend(fontsize=8)
    axs[2].plot(u_ramp, q_ramp)
    axs[2].axvline(2.0, color="gray", lw=0.8, ls="--")
    axs[2].set(xlabel="motor torque [N*m]", ylabel="q [rad]",
               title="frictionloss = 2 N*m: stick, then slip")
    fig.tight_layout()
    png = OUT / "motor_realism.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
