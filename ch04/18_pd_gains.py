"""Lecture 4, slide 27: choosing Kp and Kd: natural frequency and damping ratio.

A PD loop on one joint of inertia I (link + armature) is a mass-spring-damper:

    I e'' + Kd e' + Kp e = 0      wn = sqrt(Kp / I),   zeta = Kd / (2 sqrt(Kp I))

so pick how fast (wn) and how damped (zeta), then

    Kp = I wn^2,    Kd = 2 zeta sqrt(Kp I)

For zeta < 1 a step overshoots by exp(-pi zeta / sqrt(1 - zeta^2)) and settles
to 2 % in about 4 / (zeta wn). MuJoCo's position actuator does the second
line for you: <position kp="..." dampratio="0.7"/> computes kv from the
joint's inertia (link and armature) once, when the model is compiled, and
stores it in biasprm like a hand-written kv.

Test: the link of slides 10-11 (I = 0.083 + armature 0.1 = 0.183 kg m^2),
gravity off, h = 1 ms, a 0.2 rad step; wn = 20 rad/s and zeta = 0.3, 0.7,
1.0, 1.5; then the same through <position dampratio>.

Printed: overshoot and settling against the formulas, and MuJoCo's kv.
Saved: outputs/18_pd_gains.png. Then the plot window.

Run:   python 18_pd_gains.py
       python 18_pd_gains.py --no-window   (terminal + PNG only)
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
I_TOT = I_LINK + ARMATURE
WN, STEP, H = 20.0, 0.2, 0.001
ZETAS = [0.3, 0.7, 1.0, 1.5]


def model(actuator):
    xml = f"""
<mujoco>
  <option timestep="{H}" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-6 {I_LINK} {I_LINK}"/>
      <joint name="j" type="hinge" axis="0 0 1" armature="{ARMATURE}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.01"/>
    </body>
  </worldbody>
  <actuator>{actuator}</actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def step_response(m, law, t_end=1.0):
    d = mujoco.MjData(m)
    ts, qs = [], []
    while d.time < t_end - 1e-12:
        law(d)
        mujoco.mj_step(m, d)
        ts.append(d.time)
        qs.append(d.qpos[0])
    ts, qs = np.array(ts), np.array(qs)
    over = 100 * max(qs.max() - STEP, 0) / STEP
    outside = np.flatnonzero(np.abs(qs - STEP) > 0.02 * STEP)
    settle = ts[outside[-1] + 1] if len(outside) else 0.0
    return ts, qs, over, settle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kp = I_TOT * WN ** 2
    print(f"I = {I_LINK:.3f} + {ARMATURE} = {I_TOT:.3f} kg m^2, wn = {WN:g} rad/s -> Kp = I wn^2 = {kp:.1f} N m/rad")
    print("\n  zeta   Kd [N m s/rad]   overshoot  (formula)    2 % settling  (4 / zeta wn)")
    m = model('<motor joint="j" ctrlrange="-100 100"/>')
    curves = {}
    for z in ZETAS:
        kd = 2 * z * np.sqrt(kp * I_TOT)
        law = lambda d, kd=kd: d.ctrl.__setitem__(0, kp * (STEP - d.qpos[0]) - kd * d.qvel[0])
        ts, qs, over, settle = step_response(m, law)
        curves[z] = (ts, qs)
        f_over = 100 * np.exp(-np.pi * z / np.sqrt(1 - z * z)) if z < 1 else 0.0
        f_set = f"{4 / (z * WN) * 1e3:5.0f} ms" if z < 1 else "    -   "
        print(f"  {z:4.1f}   {kd:8.2f}          {over:5.1f} %   ({f_over:5.1f} %)     {settle * 1e3:5.0f} ms     ({f_set})")

    kd7 = 2 * 0.7 * np.sqrt(kp * I_TOT)
    print(f"\n  the zeta = 0.7 gains on the link without armature (I = {I_LINK:.3f}):"
          f" zeta = {kd7 / (2 * np.sqrt(kp * I_LINK)):.2f}, wn = {np.sqrt(kp / I_LINK):.1f} rad/s")
    print("\n=== MuJoCo's dampratio ===")
    for z in (0.7, 1.0):
        mp = model(f'<position joint="j" kp="{kp:.4f}" dampratio="{z}"/>')
        kv = -mp.actuator_biasprm[0, 2]
        want = 2 * z * np.sqrt(kp * I_TOT)
        ts, qs, over, settle = step_response(mp, lambda d: d.ctrl.__setitem__(0, STEP))
        print(f"  dampratio {z}: kv = {kv:.3f} N m s/rad (2 zeta sqrt(kp I) = {want:.3f}),"
              f" overshoot {over:.1f} %, settling {settle * 1e3:.0f} ms")
    print("  dampratio is computed once at compile time (it sits in biasprm), from the joint's")
    print("  inertia including armature: for a joint whose inertia changes with the pose of")
    print("  the arm it is exact at one pose only.")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    cols = ["#C0392B", "#D98A26", "#2E4E3F", "#5B8BD0"]
    for (z, (ts, qs)), c in zip(curves.items(), cols):
        ax.plot(ts * 1e3, qs / STEP, color=c, label=f"zeta = {z}")
    ax.axhspan(0.98, 1.02, color="0.9")
    ax.set(xlabel="time [ms]", ylabel="q / step", xlim=(0, 800),
           title=f"PD step response, wn = {WN:g} rad/s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "18_pd_gains.png", dpi=150)
    print(f"\nSaved {OUT / '18_pd_gains.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
