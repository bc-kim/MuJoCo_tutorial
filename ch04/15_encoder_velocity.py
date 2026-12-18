"""Lecture 4, slide 18: velocity from an encoder: noise against lag.

MuJoCo's jointvel sensor is exact (slide 17). A real joint usually has only
an encoder: an angle in whole counts, read at the control rate. The speed
is then a difference of two counts, and one count of quantization becomes
a large velocity error:

    v_k = (q_k - q_{k-1}) / h         error std ~ count / (sqrt(6) h)

A low-pass filter removes most of it, but delays the estimate. The PD term
Kd * v passes whatever is left straight to the motor.

Test: the link of slides 10-11 (0.183 kg m^2 with armature), gravity off,
1 kHz control, encoders of 12 bits (4096 counts per turn, 1.53 mrad) and
17 bits (131072 counts, 0.048 mrad).

  1. Measuring: the link follows a 1 Hz, 0.5 rad sine (driven with the exact
     speed); the speed is estimated from the 12-bit encoder with no filter and
     with first-order low-pass filters of 200 ... 10 Hz, and from the 17-bit
     one: speed error and lag of each estimate.
  2. Controlling: a stiff PD (Kp 2000, Kd 40) steps 0.2 rad and holds, with
     each estimate in its D term: torque chatter at rest and overshoot.

Printed: both tables. Saved: outputs/15_encoder_velocity.png. Then the plot window.

Run:   python 15_encoder_velocity.py
       python 15_encoder_velocity.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

I_LINK, ARMATURE = 1.0 * 0.5 ** 2 / 3, 0.1
H, T = 0.001, 4.0
AMP, F = 0.5, 1.0
XML = f"""
<mujoco>
  <option timestep="{H}" gravity="0 0 0"/>
  <worldbody>
    <body>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-6 {I_LINK} {I_LINK}"/>
      <joint name="j" type="hinge" axis="0 0 1" armature="{ARMATURE}" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01"/>
    </body>
  </worldbody>
  <actuator><motor joint="j" ctrlrange="-80 80"/></actuator>
</mujoco>"""

VARIANTS = {"12-bit": (4096, None), "12-bit, LP 200 Hz": (4096, 200.0),
            "12-bit, LP 100 Hz": (4096, 100.0), "12-bit, LP 50 Hz": (4096, 50.0),
            "12-bit, LP 20 Hz": (4096, 20.0), "12-bit, LP 10 Hz": (4096, 10.0),
            "17-bit": (2 ** 17, None)}


class Estimator:
    """Encoder counts -> speed: difference, then optional first-order low-pass."""

    def __init__(self, counts, cutoff):
        self.step = 2 * np.pi / counts
        self.alpha = 1.0 if cutoff is None else 1 - np.exp(-2 * np.pi * cutoff * H)
        self.q_prev, self.v = None, 0.0

    def __call__(self, q_true):
        q = np.round(q_true / self.step) * self.step          # whole counts
        if self.q_prev is not None:
            self.v += self.alpha * ((q - self.q_prev) / H - self.v)
        self.q_prev = q
        return q, self.v


def measure(counts, cutoff):
    """The link follows the sine with exact feedback; estimate its speed."""
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    w = 2 * np.pi * F
    d.qvel[0] = AMP * w
    est = Estimator(counts, cutoff)
    v_true, v_hat = [], []
    while d.time < T - 1e-12:
        t = d.time
        _, v = est(d.qpos[0])
        v_true.append(d.qvel[0])
        v_hat.append(v)
        d.ctrl[0] = (200 * (AMP * np.sin(w * t) - d.qpos[0])
                     + 20 * (AMP * w * np.cos(w * t) - d.qvel[0]))
        mujoco.mj_step(m, d)
    v_true, v_hat = np.array(v_true)[1000:], np.array(v_hat)[1000:]
    shifts = np.arange(0, 40)
    err = [np.mean((v_hat[k:] - v_true[:len(v_true) - k]) ** 2) for k in shifts]
    k = int(np.argmin(err))
    return np.sqrt(np.mean((v_hat - v_true) ** 2)), k * H, np.sqrt(err[k])


def hold(counts, cutoff, kp=2000.0, kd=40.0, t_end=1.0):
    """Step 0.2 rad and hold with PD; the D term uses the estimate."""
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    est = Estimator(counts, cutoff) if counts else None
    qs, taus = [], []
    while d.time < t_end - 1e-12:
        q, v = (d.qpos[0], d.qvel[0]) if est is None else est(d.qpos[0])
        tau = kp * (0.2 - q) - kd * v
        d.ctrl[0] = tau
        taus.append(tau)
        mujoco.mj_step(m, d)
        qs.append(d.qpos[0])
    qs, taus = np.array(qs), np.array(taus)
    return 100 * (qs.max() - 0.2) / 0.2, np.std(taus[500:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"one 12-bit count: {2 * np.pi / 4096 * 1e3:.2f} mrad -> predicted speed noise "
          f"count / (sqrt(6) h) = {2 * np.pi / 4096 / (np.sqrt(6) * H):.2f} rad/s at 1 kHz")
    print("\n=== 1. Measuring the speed of a 1 Hz, 0.5 rad sine (peak 3.1 rad/s) ===")
    print("  estimate              error RMS     lag    error RMS after removing the lag")
    meas = {}
    for name, (c, fc) in VARIANTS.items():
        meas[name] = measure(c, fc)
        e, lag, e2 = meas[name]
        theory = "" if fc is None else f"   (1 / (2 pi fc) = {1e3 / (2 * np.pi * fc):.1f} ms)"
        print(f"  {name:20s}  {e:7.3f} rad/s  {lag * 1e3:3.0f} ms   {e2:7.3f} rad/s{theory}")

    print("\n=== 2. Stiff PD (Kp 2000, Kd 40) steps 0.2 rad and holds ===")
    print("  speed in the D term     torque chatter at rest   overshoot")
    held = {"exact (jointvel)": hold(None, None)}
    for name, (c, fc) in VARIANTS.items():
        held[name] = hold(c, fc)
    for name, (ov, ch) in held.items():
        print(f"  {name:22s}  {ch:8.2f} N m             {ov:5.1f} %")
    print(f"\n  12-bit, no filter: {held['12-bit'][1]:.0f} N m of chatter while holding still;"
          f" 10 Hz filter: {held['12-bit, LP 10 Hz'][1]:.1f} N m but {held['12-bit, LP 10 Hz'][0]:.0f} % overshoot")
    print("  The filter trades noise for lag; a finer encoder removes the noise at the source.")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    names12 = [n for n in VARIANTS if n.startswith("12-bit")]
    ax[0].plot([meas[n][1] * 1e3 for n in names12], [meas[n][0] for n in names12], "o-", color="#C0392B",
               label="12-bit, low-pass 200 ... 10 Hz")
    for n in names12:
        lab = "no filter" if n == "12-bit" else n.split("LP ")[1]
        ax[0].annotate(lab, (meas[n][1] * 1e3, meas[n][0]), (5, 4), textcoords="offset points", fontsize=7.5)
    ax[0].plot([meas["17-bit"][1] * 1e3], [meas["17-bit"][0]], "D", color="#2E4E3F", ms=7, label="17-bit, no filter")
    ax[0].set(xlabel="lag of the estimate [ms]", ylabel="speed error RMS [rad/s]", yscale="log",
              title="Noise against lag")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, which="both", alpha=0.3)
    names = [n for n in held if not n.startswith("exact")]
    x = np.arange(len(names))
    ax[1].bar(x, [held[n][1] for n in names], color="#C0392B")
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.5, 120)
    ax[1].set_xticks(x, [n.replace("12-bit, ", "") for n in names], rotation=30, fontsize=7.5)
    ax[1].set(ylabel="torque chatter at rest [N m]", title="Stiff PD holding still (exact speed: 0)")
    k10 = names.index("12-bit, LP 10 Hz")
    ax[1].annotate(f"overshoot {held[names[k10]][0]:.0f} %", (k10, held[names[k10]][1]), (k10 - 2.2, 30),
                   fontsize=8, arrowprops=dict(arrowstyle="-", color="0.3"))
    ax[1].grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "15_encoder_velocity.png", dpi=150)
    print(f"\nSaved {OUT / '15_encoder_velocity.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
