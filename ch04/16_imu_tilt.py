"""Lecture 4, slide 19: tilt from an IMU: accelerometer, gyro, and both together.

Slide 16: a resting accelerometer measures the support force, so it points
"up" and gives the tilt. A moving one also feels the motion's accelerations.
A gyro measures the turn rate, exact in the short run, but integrating it
also integrates its bias, so the angle drifts. A complementary filter uses
each where it is good:

    theta = alpha (theta + w_gyro h) + (1 - alpha) theta_acc,   alpha = tau / (tau + h)

Test: a pendulum (0.4 m, 1 kg) swinging from 0.6 rad; the IMU site sits 0.3 m
below the pivot, close to the centre of percussion (2/3 of the length), where
the swing's own acceleration almost cancels gravity's sideways pull. MuJoCo's accelerometer and gyro are exact (slide 17), so
noise and bias are added here: accelerometer 0.05 m/s^2, gyro 0.01 rad/s
noise with a 0.02 rad/s bias. 1 kHz, 20 s. True tilt: the hinge angle.

  accelerometer only   theta = atan2(-a_x, a_z)
  gyro only            theta = theta_0 + sum of w h
  complementary        tau = 1 s (and a sweep of tau)

Printed: RMS and final errors. Saved: outputs/16_imu_tilt.png. Then the plot window.

Run:   python 16_imu_tilt.py
       python 16_imu_tilt.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

H, T, TAU = 0.001, 20.0, 1.0
ACC_STD, GYR_STD, GYR_BIAS = 0.05, 0.01, 0.02
XML = f"""
<mujoco>
  <option timestep="{H}"/>
  <worldbody>
    <body pos="0 0 1">
      <joint name="swing" type="hinge" axis="0 1 0" damping="0.01"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.015" mass="1"/>
      <site name="imu" pos="0 0 -0.3" size="0.02"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyr" site="imu"/>
  </sensor>
</mujoco>"""


def run(tau, seed=0):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    d.qpos[0] = 0.6
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(seed)
    alpha = tau / (tau + H)
    th_gyro = th_comp = d.qpos[0]          # both start from the true angle
    rec = {k: [] for k in ("t", "true", "acc", "gyro", "comp")}
    while d.time < T - 1e-12:
        mujoco.mj_step(m, d)               # sensors now hold this step's values
        a = d.sensor("acc").data + rng.normal(0, ACC_STD, 3)
        w = d.sensor("gyr").data[1] + GYR_BIAS + rng.normal(0, GYR_STD)
        th_acc = np.arctan2(-a[0], a[2])
        th_gyro += w * H
        th_comp = alpha * (th_comp + w * H) + (1 - alpha) * th_acc
        for k, v in zip(rec, (d.time, d.qpos[0], th_acc, th_gyro, th_comp)):
            rec[k].append(v)
    return {k: np.array(v) for k, v in rec.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = run(TAU)

    print(f"Pendulum from 0.6 rad, IMU 0.3 m below the pivot, {T:.0f} s at 1 kHz")
    print(f"noise added: accelerometer {ACC_STD} m/s^2, gyro {GYR_STD} rad/s + bias {GYR_BIAS} rad/s\n")
    print("  estimate          RMS error     error at the end    largest error")
    stats = {}
    for name in ("acc", "gyro", "comp"):
        e = r[name] - r["true"]
        stats[name] = (np.sqrt(np.mean(e ** 2)), e[-1], np.abs(e).max())
        label = {"acc": "accelerometer", "gyro": "gyro only", "comp": "complementary"}[name]
        print(f"  {label:16s}  {np.degrees(stats[name][0]):6.2f} deg     {np.degrees(stats[name][1]):+7.2f} deg"
              f"         {np.degrees(stats[name][2]):6.2f} deg")
    print(f"\n  gyro drift = bias x time = {GYR_BIAS} x {T:.0f} s = {np.degrees(GYR_BIAS * T):.1f} deg")
    k = int(np.argmax(np.abs(r["true"][:2000])))          # first turning point
    print(f"  at a turning point the true tilt is {np.degrees(r['true'][k]):+.1f} deg, the accelerometer says"
          f" {np.degrees(r['acc'][k]):+.1f} deg: the swing's acceleration cancels gravity's sideways part")
    print("  The accelerometer is right only at rest; the gyro is right in the short run but")
    print("  drifts; the complementary filter keeps the good half of each.")
    print("\n  filter time constant tau:  " + "  ".join(f"{t:>5g} s" for t in (0.1, 0.3, 1, 3, 10)))
    rms = [np.degrees(np.sqrt(np.mean((run(t)["comp"] - r["true"]) ** 2))) for t in (0.1, 0.3, 1, 3, 10)]
    print("  complementary RMS error:   " + "  ".join(f"{x:5.2f}°" for x in rms))
    print("  short tau trusts the accelerometer (wrong while moving), long tau the gyro (drifts)")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    sl = r["t"] < 4
    ax[0].plot(r["t"][sl], np.degrees(r["true"][sl]), "k", lw=2, label="true (hinge angle)")
    for name, col, lab in (("acc", "#C0392B", "accelerometer"), ("gyro", "#5B8BD0", "gyro only"),
                           ("comp", "#2E4E3F", "complementary")):
        ax[0].plot(r["t"][sl], np.degrees(r[name][sl]), color=col, lw=0.9, label=lab)
    ax[0].set(xlabel="time [s]", ylabel="tilt [deg]", title="First 4 s")
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[0].grid(alpha=0.3)
    for name, col, lab in (("acc", "#C0392B", "accelerometer"), ("gyro", "#5B8BD0", "gyro only"),
                           ("comp", "#2E4E3F", "complementary")):
        ax[1].plot(r["t"], np.degrees(r[name] - r["true"]), color=col, lw=0.7, label=lab)
    ax[1].set(xlabel="time [s]", ylabel="error [deg]", title="Error over 20 s")
    ax[1].legend(fontsize=7.5, loc="upper left")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "16_imu_tilt.png", dpi=150)
    print(f"\nSaved {OUT / '16_imu_tilt.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
