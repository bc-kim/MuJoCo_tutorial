"""Lecture 7, slide 32: identifying a delay from logged data.

Slide 31 fitted armature, damping and friction to logged motion. A real
robot also has a delay between the command and the motor: bus, driver,
filter, often 5-30 ms. If the model has none, the fit blames something
else. Here:

  "real" robot  one joint (0.3 m arm, 1 kg at the tip, position servo
                kp 60 N m/rad, damping 0.4 N m s/rad) that applies every
                command 20 ms late, logged at 500 Hz with 1 mrad noise.
                A simulated stand-in: we have no hardware.
  excitation    steps and a chirp (slide 31: excite at several speeds)
  1. Fit damping only, no delay in the model: what does it conclude?
  2. Sweep the model's delay from 0 to 40 ms (one 2 ms step at a time),
     fitting damping for each: the error has a sharp minimum.

Printed: both fits. Saved: outputs/delay_id.png. Then the plot window.

Run:   python 18_delay_id.py
       python 18_delay_id.py --no-window   (terminal + PNG only)
"""

import argparse
from collections import deque
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).parent
OUT = HERE / "outputs"
H = 0.002
TRUE_DELAY, TRUE_DAMPING = 0.020, 0.4

XML = """
<mujoco model="one joint">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="arm">
      <joint name="j" type="hinge" axis="0 0 1" damping="0.4"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.01" mass="0.05"/>
      <geom type="sphere" pos="0.3 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator><position joint="j" kp="60"/></actuator>
</mujoco>"""


def commands(T=6.0):
    t = np.arange(0, T, H)
    u = np.where(t < 1, 0.0, np.where(t < 2, 0.5, np.where(t < 3, -0.3, 0.0)))
    chirp = 0.3 * np.sin(2 * np.pi * (0.5 * (t - 3) + 0.6 * (t - 3) ** 2))
    return t, np.where(t >= 3, chirp, u)


def replay(u, delay, damping):
    m = mujoco.MjModel.from_xml_string(XML)
    m.dof_damping[0] = damping
    d = mujoco.MjData(m)
    buf = deque([0.0] * int(round(delay / H)))
    q = np.zeros(len(u))
    for k, uk in enumerate(u):
        buf.append(uk)
        d.ctrl[0] = buf.popleft()
        mujoco.mj_step(m, d)
        q[k] = d.qpos[0]
    return q


def fit_damping(u, q_real, delay):
    res = minimize_scalar(lambda c: np.sqrt(np.mean((replay(u, delay, c) - q_real) ** 2)),
                          bounds=(0.0, 3.0), method="bounded",
                          options={"xatol": 1e-4})
    return res.x, res.fun


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    t, u = commands()
    rng = np.random.default_rng(0)
    q_real = replay(u, TRUE_DELAY, TRUE_DAMPING) + 1e-3 * rng.standard_normal(len(u))
    print("=== One joint, commands applied 20 ms late, logged with 1 mrad noise ===")
    c0, e0 = fit_damping(u, q_real, 0.0)
    print(f"1. fit damping, no delay in the model: damping {c0:.3f} N m s/rad"
          f" (true {TRUE_DAMPING}), RMS {e0 * 1e3:.1f} mrad")
    delays = np.arange(0, 0.0401, 0.002)
    fits = [fit_damping(u, q_real, dl) for dl in delays]
    errs = np.array([f[1] for f in fits])
    k = int(np.argmin(errs))
    print(f"2. sweep the model's delay 0-40 ms: best {delays[k] * 1e3:.0f} ms,"
          f" damping {fits[k][0]:.3f}, RMS {errs[k] * 1e3:.2f} mrad (= the noise)")
    for dl in (0.0, 0.010, 0.016, 0.020, 0.024, 0.030):
        j = int(np.argmin(np.abs(delays - dl)))
        print(f"   delay {delays[j] * 1e3:4.0f} ms: damping {fits[j][0]:.3f},"
              f" RMS {errs[j] * 1e3:6.2f} mrad")
    print("Without the delay the fit invents damping to explain a late response;"
          " with it, both parameters come out right.")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    sel = (t > 0.9) & (t < 1.5)
    ax[0].plot(t[sel], u[sel], "k:", label="command")
    ax[0].plot(t[sel], q_real[sel], color="0.5", lw=3, label='"real" (20 ms late)')
    ax[0].plot(t[sel], replay(u, 0.0, c0)[sel], color="tab:red",
               label=f"fit without delay (damping {c0:.2f})")
    ax[0].plot(t[sel], replay(u, delays[k], fits[k][0])[sel], "--",
               color="tab:green", label=f"fit with {delays[k] * 1e3:.0f} ms delay")
    ax[0].set(xlabel="time [s]", ylabel="joint angle [rad]",
              title="The step at t = 1 s")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(delays * 1e3, errs * 1e3, "o-")
    ax[1].axhline(1.0, color="0.5", ls=":", lw=1)
    ax[1].text(1, 1.15, "noise level", fontsize=8, color="0.4")
    ax[1].set(xlabel="delay in the model [ms]", ylabel="RMS after fitting damping [mrad]",
              title="Error of the best fit for each delay")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "delay_id.png", dpi=150)
    print(f"Saved {OUT / 'delay_id.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
