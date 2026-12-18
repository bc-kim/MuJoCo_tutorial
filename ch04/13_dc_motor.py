"""Lecture 4, slide 12: a DC motor in MJCF: the torque-speed line.

forcerange (slide 10) caps the torque, but a real DC motor also slows down:
its back-EMF eats into the voltage, so the torque it can give falls linearly
with speed, from the stall torque at rest to zero at the no-load speed:

    motor torque = tau_s * u  -  (tau_s / w0) * w_m      (u = voltage / max, in [-1, 1])

That is exactly the general actuator of slide 7 with a gain and a velocity
bias b2 (the actuator velocity is gear x joint speed, the motor shaft speed):

    <general joint="j" gear="100" ctrlrange="-1 1" gainprm="0.5"
             biastype="affine" biasprm="0 0 -0.000833"/>        tau_s 0.5 N m, w0 600 rad/s

Test: the link of slides 10-11 (0.083 kg m^2, armature 0.1 = rotor 1e-5 kg m^2
behind 100:1), horizontal axis so gravity does not act, motor tau_s = 0.5 N m
and w0 = 600 rad/s at the motor shaft.

  1. full voltage from rest: the joint speed rises to w0 / gear with time
     constant I w0 / (gear^2 tau_s)
  2. the torque-speed line: constant load torques, steady speeds
  3. a 1 rad move with a saturated PD: the DC motor against an ideal motor
     with only forcerange (same peak torque)

Printed: all three. Saved: outputs/13_dc_motor.png. Then the plot window.

Run:   python 13_dc_motor.py
       python 13_dc_motor.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TAU_S, W0, GEAR = 0.5, 600.0, 100.0        # motor: stall torque, no-load speed, gearbox
I_LINK, ARMATURE = 1.0 * 0.5 ** 2 / 3, 1e-5 * GEAR ** 2
I_TOT = I_LINK + ARMATURE


def model(dc=True):
    if dc:
        act = (f'<general name="m" joint="j" gear="{GEAR}" ctrlrange="-1 1" '
               f'gainprm="{TAU_S}" biastype="affine" biasprm="0 0 {-TAU_S / W0:.6g}"/>')
    else:                                    # ideal motor, same peak torque
        act = (f'<general name="m" joint="j" gear="{GEAR}" ctrlrange="-1 1" '
               f'gainprm="{TAU_S}"/>')
    xml = f"""
<mujoco>
  <option timestep="0.001" integrator="implicitfast"/>
  <worldbody>
    <body>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-6 {I_LINK} {I_LINK}"/>
      <joint name="j" type="hinge" axis="0 0 1" armature="{ARMATURE}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01"/>
    </body>
  </worldbody>
  <actuator>{act}</actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)    # rod about its end: m L^2 / 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = model()
    d = mujoco.MjData(m)
    print(f"Joint inertia {I_LINK:.3f} + armature {ARMATURE:.3f} = {I_TOT:.3f} kg m^2;"
          f" bias b2 = -tau_s / w0 = {m.actuator_biasprm[0, 2]:.3g} N m s/rad")

    print("\n=== 1. Full voltage from rest ===")
    w_end, tc = W0 / GEAR, I_TOT * W0 / (GEAR ** 2 * TAU_S)
    ts, ws = [], []
    d.ctrl[0] = 1.0
    while d.time < 0.15:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        ws.append(d.qvel[0])
    ts, ws = np.array(ts), np.array(ws)
    t63 = ts[np.argmax(ws >= 0.632 * w_end)]
    print(f"  final joint speed {ws[-1]:.3f} rad/s (w0 / gear = {w_end:.3f});"
          f" reaches 63 % at {t63 * 1e3:.1f} ms (I w0 / (gear^2 tau_s) = {tc * 1e3:.1f} ms)")

    print("\n=== 2. The torque-speed line (steady speed under a load torque) ===")
    loads = np.array([0, 10, 20, 30, 40, 45])               # N m at the joint
    speeds = []
    for tl in loads:
        mujoco.mj_resetData(m, d)
        d.ctrl[0] = 1.0
        d.qfrc_applied[0] = -tl
        while d.time < 0.5:
            mujoco.mj_step(m, d)
        speeds.append(d.qvel[0])
        print(f"  load {tl:4.0f} N m: {d.qvel[0]:6.3f} rad/s   line: {w_end * (1 - tl / (GEAR * TAU_S)):6.3f}"
              f"   motor torque {d.actuator_force[0]:.3f} N m")
    print(f"  stall at {GEAR * TAU_S:.0f} N m at the joint, no-load speed {w_end:.0f} rad/s")

    print("\n=== 3. A 1 rad move, PD saturated at full voltage ===")
    moves = {}
    for name, dc in (("DC motor", True), ("ideal + forcerange", False)):
        mm = model(dc)
        dd = mujoco.MjData(mm)
        tr, qr, wr = [], [], []
        while dd.time < 0.6:
            u = np.clip(5.0 * (1.0 - dd.qpos[0]) - 0.4 * dd.qvel[0], -1, 1)
            dd.ctrl[0] = u
            mujoco.mj_step(mm, dd)
            tr.append(dd.time)
            qr.append(dd.qpos[0])
            wr.append(dd.qvel[0])
        tr, qr, wr = np.array(tr), np.array(qr), np.array(wr)
        t90 = tr[np.argmax(qr >= 0.9)]
        moves[name] = (tr, qr, wr)
        print(f"  {name:19s}: 90 % at {t90 * 1e3:5.0f} ms, top speed {wr.max():5.2f} rad/s,"
              f" overshoot {100 * (qr.max() - 1):4.1f} %")
    print("  forcerange alone lets the joint go as fast as the torque allows; the real motor")
    print("  cannot pass its no-load speed, so fast moves take longer than an ideal model says.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    tq = np.linspace(0, GEAR * TAU_S, 20)
    ax[0].plot(tq, w_end * (1 - tq / (GEAR * TAU_S)), "k--", lw=1, label="line: w = (w0/N)(1 - tau/N tau_s)")
    ax[0].plot(loads, speeds, "o", color="#C0392B", ms=7, label="MuJoCo, steady speed")
    ax[0].axvline(GEAR * TAU_S, color="0.6", lw=0.8)
    ax[0].set(xlabel="load torque at the joint [N m]", ylabel="joint speed [rad/s]",
              title="Torque-speed line of the DC motor model")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    for (name, (tr, qr, wr)), col in zip(moves.items(), ("#C0392B", "#5B8BD0")):
        ax[1].plot(tr, qr, color=col, label=name)
    ax[1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1].set(xlabel="time [s]", ylabel="joint angle [rad]", title="A 1 rad move, PD at full voltage")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "13_dc_motor.png", dpi=150)
    print(f"\nSaved {OUT / '13_dc_motor.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
