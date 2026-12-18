"""Lecture 4, slide 29: integral action removes the sag, and winds up at the limit.

Slide 26: PD under gravity sags by g(q) / Kp. Slide 28 removed it with the
model (qfrc_bias). Without a model, an integral term does it: it keeps
adding up the error until the torque holds the load.

    tau = Kp e + Ki * integral(e) dt - Kd q'        (clamped to the motor limit)

The catch: while the motor is saturated the error stays large, the integral
keeps growing ("windup"), and the joint overshoots once it gets there.
The usual fix, anti-windup, stops integrating while the output is saturated.

Test: a 0.5 m, 1 kg link with a 1 kg load at its tip, hinge horizontal so
gravity acts (holding it level takes 7.4 N m), armature 0.1, a 12 N m motor
(forcerange). Kp 50, Kd 5, Ki 100; h = 1 ms.

  1. hold level (q* = 0) from rest at 0: PD vs PID
  2. lift from hanging (q = -1.4 rad) to level: PID with and without anti-windup

Printed: sag, overshoot and settling. Saved: outputs/19_pid_windup.png.
Then the plot window.

Run:   python 19_pid_windup.py
       python 19_pid_windup.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

H, TAU_MAX = 0.001, 12.0
KP, KI, KD = 50.0, 100.0, 5.0
XML = f"""
<mujoco>
  <option timestep="{H}"/>
  <worldbody>
    <body pos="0 0 1">
      <joint name="j" type="hinge" axis="0 -1 0" armature="0.1" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.012" mass="1"/>
      <geom type="sphere" pos="0.5 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="j" forcerange="-{TAU_MAX} {TAU_MAX}" ctrlrange="-100 100"/></actuator>
</mujoco>"""


def run(q0, ki, anti_windup=True, t_end=4.0):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    d.qpos[0] = q0
    integ = 0.0
    ts, qs, taus = [], [], []
    while d.time < t_end - 1e-12:
        e = 0.0 - d.qpos[0]
        raw = KP * e + ki * integ - KD * d.qvel[0]
        tau = np.clip(raw, -TAU_MAX, TAU_MAX)
        saturated = raw != tau
        if not (anti_windup and saturated and np.sign(e) == np.sign(raw)):
            integ += e * H                       # anti-windup: freeze while pushing the limit
        d.ctrl[0] = tau
        mujoco.mj_step(m, d)
        ts.append(d.time)
        qs.append(d.qpos[0])
        taus.append(tau)
    return np.array(ts), np.array(qs), np.array(taus)


def settle_time(ts, qs, tol=0.01):
    out = np.flatnonzero(np.abs(qs) > tol)
    return ts[out[-1] + 1] if len(out) and out[-1] + 1 < len(ts) else ts[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g_level = 9.81 * (1 * 0.25 + 1 * 0.5)
    print(f"Holding the link level takes {g_level:.2f} N m (motor limit {TAU_MAX:g} N m)")
    print("\n=== 1. Hold level from rest at 0 ===")
    ts, q_pd, _ = run(0.0, 0.0)
    ts, q_pid, _ = run(0.0, KI)
    print(f"  PD  (Kp {KP:g}, Kd {KD:g}):          sag after 4 s {q_pd[-1] * 1e3:7.1f} mrad"
          f"   (g / Kp = {g_level / KP * 1e3:.0f} mrad)")
    print(f"  PID (+ Ki {KI:g}):               sag after 4 s {q_pid[-1] * 1e3:7.3f} mrad,"
          f" largest {np.abs(q_pid).max() * 1e3:.0f} mrad on the way")

    print("\n=== 2. Lift from hanging (-1.4 rad) to level ===")
    lifts = {}
    for name, aw in (("PID, plain", False), ("PID, anti-windup", True)):
        ts, qs, taus = run(-1.4, KI, aw)
        sat = np.mean(np.abs(taus) >= TAU_MAX - 1e-9) * 100
        lifts[name] = (ts, qs)
        print(f"  {name:17s}: overshoot {max(qs.max(), 0) * 1e3:5.0f} mrad, within 10 mrad after"
              f" {settle_time(ts, qs) * 1e3:5.0f} ms, motor at its limit {sat:4.1f} % of the time")
    ts, qs, _ = run(-1.4, 0.0)
    print(f"  PD (for reference): no overshoot, but stops {qs[-1] * 1e3:.0f} mrad short")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(ts, q_pd * 1e3, color="#C0392B", label="PD: sags")
    ax[0].plot(ts, q_pid * 1e3, color="#2E4E3F", label="PID: integral removes the sag")
    ax[0].set(xlabel="time [s]", ylabel="angle [mrad]", title="Holding a load level")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    for (name, (t2, q2)), c in zip(lifts.items(), ("#C0392B", "#2E4E3F")):
        ax[1].plot(t2, q2, color=c, label=name)
    ax[1].axhline(0, color="k", ls=":", lw=1)
    ax[1].set(xlabel="time [s]", ylabel="angle [rad]", title="Lifting from hanging, 12 N m motor")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "19_pid_windup.png", dpi=150)
    print(f"\nSaved {OUT / '19_pid_windup.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
