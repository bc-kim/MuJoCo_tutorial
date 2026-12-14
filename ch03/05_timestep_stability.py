"""Lecture 3, slides 11 and 13: why the time step matters.

Slide 11 example: a 10 g part on a spring with k = 1e4 N/m.
    omega = sqrt(k / m) = 1000 rad/s, and semi-implicit Euler is stable only
    while h * omega < 2, so h must stay below 2 ms.

Part 1  sweep h around 2 ms with every integrator and watch the amplitude.
Part 2  the halving test (rule of thumb) on the falling box from Lecture 1.
Part 3  slide 13: set timestep and integrator in MJCF and from Python, and
        measure the real-time factor as h shrinks.

Run:   python 05_timestep_stability.py           (saves a plot to outputs/)
       python 05_timestep_stability.py --show    (also opens the plot window)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# Slide 13, left: the option element in the MJCF file. The spring is a slide
# joint with stiffness k; gravity is off so only the spring acts.
SPRING_XML = """
<mujoco>
  <option timestep="0.002" integrator="Euler" gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint name="x" type="slide" axis="1 0 0" stiffness="1e4"/>
      <geom type="sphere" size="0.01" mass="0.01"/>
    </body>
  </worldbody>
</mujoco>"""

INTEGRATORS = {
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
    "discrete": mujoco.mjtIntegrator.mjINT_DISCRETE,
}
X0 = 1e-3          # initial stretch of the spring [m]
T_END = 0.2        # 200 periods of 2*pi/1000 s ~ 32 oscillations


def run_spring(h, integrator):
    """Return t, x and the time of blow-up (or None)."""
    m = mujoco.MjModel.from_xml_string(SPRING_XML)
    m.opt.timestep = h                       # slide 13, right: from Python
    m.opt.integrator = integrator
    d = mujoco.MjData(m)
    d.qpos[0] = X0
    ts, xs = [0.0], [X0]
    while d.time < T_END - 1e-12:
        mujoco.mj_step(m, d)
        # MuJoCo resets the state when it detects a blow-up (NaN or |qacc|
        # above 1e10) and counts a warning. Stop there.
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return np.array(ts), np.array(xs), ts[-1] + h   # (reset clears d.time)
        ts.append(d.time)
        xs.append(d.qpos[0])
    return np.array(ts), np.array(xs), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(SPRING_XML)
    k, mass = m.jnt_stiffness[0], m.body_mass[1]
    omega = np.sqrt(k / mass)
    print(f"k = {k:g} N/m, m = {mass:g} kg -> omega = {omega:.0f} rad/s, "
          f"stability bound h < 2/omega = {2 / omega * 1e3:.2f} ms")

    # ----------------------------------------------------------------------
    # 1. Sweep h with every integrator
    # ----------------------------------------------------------------------
    print("\n=== 1. |x| / x0 at the end of 0.2 s (or the time it diverged) ===")
    print("(MuJoCo prints a 'Nan, Inf or huge value in QACC' warning for each divergence.)")
    steps = [0.001, 0.0019, 0.002, 0.0021, 0.0028, 0.003, 0.01]
    print(f"{'h [ms]':>7} {'h*omega':>8} | " + " | ".join(f"{n:>15}" for n in INTEGRATORS))
    traces = {}
    for h in steps:
        cells = []
        for name, integ in INTEGRATORS.items():
            t, x, blow = run_spring(h, integ)
            traces[(name, h)] = (t, x)
            if blow is not None:
                cells.append(f"{'diverged ' + f'{blow * 1e3:.0f} ms':>15}")
            else:
                # the amplitude at the end tells growth / decay apart
                cells.append(f"{np.abs(x[-20:]).max() / X0:15.3g}")
        print(f"{h * 1e3:7.1f} {h * omega:8.2f} | " + " | ".join(cells))
    print("Euler: bounded below h*omega = 2, grows linearly at exactly 2 (the"
          " default 2 ms!), blows up above.")
    print("implicitfast: same bound. It treats damping implicitly, not stiffness.")
    print("RK4: stable up to h*omega ~ 2.8, but loses energy (amplitude decays).")
    print("discrete (MuJoCo 4): implicit in position, stable at any h, but"
          " strongly damped when h*omega is not small.")

    # ----------------------------------------------------------------------
    # 2. The halving test, on the Lecture 1 falling box
    # ----------------------------------------------------------------------
    print("\n=== 2. Halving test: falling box (8 kg, dropped from 1 m) ===")
    print(f"{'h [ms]':>7} {'max sink [mm]':>14} {'rest sink [mm]':>15} {'steps':>7}")
    prev = None
    for h in [0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025]:
        mb = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mb.opt.timestep = h
        db = mujoco.MjData(mb)
        zmin, n = 1.0, 0
        while db.time < 1.5:
            mujoco.mj_step(mb, db)
            zmin = min(zmin, db.qpos[2])
            n += 1
        sink = (0.1 - zmin) * 1e3
        change = "" if prev is None else f"   change {sink - prev:+.2f} mm"
        print(f"{h * 1e3:7.2f} {sink:14.2f} {(0.1 - db.qpos[2]) * 1e3:15.3f} {n:7d}{change}")
        prev = sink
    print("The peak sink keeps changing while the step is too coarse for the")
    print("impact; once halving no longer changes it, h is small enough.")

    # ----------------------------------------------------------------------
    # 3. Real-time factor against h (slide 13, bottom line)
    # ----------------------------------------------------------------------
    print("\n=== 3. Real-time factor of the falling box (noisy: shared CPU) ===")
    for h in [0.004, 0.002, 0.001, 0.0005]:
        mb = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mb.opt.timestep = h
        mb.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        db = mujoco.MjData(mb)
        start = time.perf_counter()
        while db.time < 5.0:
            mujoco.mj_step(mb, db)
        print(f"h = {h * 1e3:5.2f} ms: {db.time / (time.perf_counter() - start):8.0f} x real time")
    print("Half the step, twice the steps per simulated second, half the speed.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for h, style in [(0.0019, "-"), (0.002, "-"), (0.0021, "-")]:
        t, x = traces[("Euler", h)]
        axes[0].plot(t * 1e3, x / X0, style, lw=0.8, label=f"h = {h * 1e3:.1f} ms")
    axes[0].set(xlabel="time [ms]", ylabel="x / x0", ylim=(-60, 60),
                title="Euler, 10 g on k = 1e4 N/m (h*omega near 2)")
    axes[0].legend()
    for name in INTEGRATORS:
        t, x = traces[(name, 0.0019)]
        axes[1].plot(t * 1e3, x / X0, lw=0.8, label=name)
    axes[1].set(xlabel="time [ms]", ylabel="x / x0", xlim=(0, 60),
                title="h = 1.9 ms: all four integrators")
    axes[1].legend()
    fig.tight_layout()
    png = OUT / "timestep_stability.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
