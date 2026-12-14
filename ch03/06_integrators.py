"""Lecture 3, slides 12-13: the integrators.

Three small experiments, one per row group of the slide-12 table:

  A  Velocity-dependent forces. A light slider driven by a velocity actuator
     (kv large). Euler treats only *joint damping* implicitly, so the same
     damping written as joint damping is fine, but as an actuator velocity gain
     it blows up. implicitfast treats both implicitly.
  B  Smooth motion without contact. A frictionless double pendulum: how well
     does each integrator keep the energy constant? (RK4 costs 4 evaluations
     per step, so we also run Euler with h/4 for the same cost.)
  C  With contact. The Lecture 1 falling box: does RK4 or a smaller step get
     closer to the converged impact depth, for the same cost?

Run:   python 06_integrators.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
I = mujoco.mjtIntegrator
INTEGRATORS = {"Euler": I.mjINT_EULER, "implicitfast": I.mjINT_IMPLICITFAST,
               "implicit": I.mjINT_IMPLICIT, "RK4": I.mjINT_RK4,
               "discrete": I.mjINT_DISCRETE}

# --------------------------------------------------------------------------
# A. Damping: joint damping vs actuator velocity gain
# --------------------------------------------------------------------------
SLIDER = """
<mujoco>
  <option gravity="0 0 0" timestep="0.002"/>
  <worldbody>
    <body>
      <joint name="x" type="slide" axis="1 0 0" damping="{damping}"/>
      <geom type="sphere" size="0.02" mass="0.01"/>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="x" kv="{kv}"/>   <!-- force = kv * (ctrl - xdot) -->
  </actuator>
</mujoco>"""


def run_slider(damping, kv, integrator):
    m = mujoco.MjModel.from_xml_string(SLIDER.format(damping=damping, kv=kv))
    m.opt.integrator = integrator
    d = mujoco.MjData(m)
    d.qvel[0] = 1.0                   # start moving at 1 m/s; damping stops it
    while d.time < 0.5:
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return "diverged"
    return f"v = {d.qvel[0]:.1e} m/s"


B_DAMP = 50.0    # N s/m on a 10 g slider: b / m = 5000 1/s, h * b / m = 10
print(f"=== A. b = {B_DAMP:g} N s/m on a 10 g slider, h = 2 ms (h * b / m = 10;"
      " explicit methods need < 2) ===")
for name in ["Euler", "implicitfast", "RK4"]:
    integ = INTEGRATORS[name]
    print(f"{name:12} joint damping: {run_slider(B_DAMP, 0, integ):18}"
          f"  actuator kv: {run_slider(0, B_DAMP, integ)}")
print("Euler handles joint damping implicitly but not actuator velocity gains;"
      " implicitfast handles both. RK4 is explicit and fails on both.")

# --------------------------------------------------------------------------
# B. Energy conservation of a double pendulum (no contact, no damping)
# --------------------------------------------------------------------------
PENDULUM = """
<mujoco>
  <option timestep="0.002">
    <flag energy="enable"/>   <!-- fills d.energy = [potential, kinetic] -->
  </option>
  <worldbody>
    <body pos="0 0 2">
      <joint type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="1"/>
      <body pos="0.5 0 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

print("\n=== B. Double pendulum, 10 s, energy drift (start: horizontal, at rest) ===")
print(f"{'integrator':14} {'h [ms]':>6} {'evals/s':>8} {'max |E - E0| [J]':>17} {'E(10 s) - E0 [J]':>17}")
for name, h in [("Euler", 0.002), ("implicitfast", 0.002), ("implicit", 0.002),
                ("discrete", 0.002), ("RK4", 0.002), ("Euler", 0.0005)]:
    m = mujoco.MjModel.from_xml_string(PENDULUM)
    m.opt.integrator, m.opt.timestep = INTEGRATORS[name], h
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    e0 = d.energy.sum()
    drift = 0.0
    while d.time < 10.0:
        mujoco.mj_step(m, d)
        drift = max(drift, abs(d.energy.sum() - e0))
    evals = (4 if name == "RK4" else 1) / h
    print(f"{name:14} {h * 1e3:6.1f} {evals:8.0f} {drift:17.4f} {d.energy.sum() - e0:17.4f}")
print("RK4 keeps the energy far better than a single-step method with 4x"
      " smaller h (same number of force evaluations).\nNo single-step method is"
      " energy-conserving: here 'implicit' even gains energy.")

# --------------------------------------------------------------------------
# C. With contact: higher order or smaller step?
# --------------------------------------------------------------------------
# Two contact measurements on the Lecture 1 box (8 kg, half-size 0.1 m):
#   impact: peak sink into the floor after a 1 m drop
#   sliding: distance slid on friction 0.5 after a 2 m/s push
#            (analytic: v^2 / (2 mu g) = 0.408 m)
print("\n=== C. With contact: same cost, higher order or smaller step? ===")


def box_runs(integrator, h):
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.integrator, m.opt.timestep = integrator, h
    d = mujoco.MjData(m)
    zmin = 1.0
    while d.time < 1.0:
        mujoco.mj_step(m, d)
        zmin = min(zmin, d.qpos[2])
    impact = (0.1 - zmin) * 1e3

    m.geom_friction[:, 0] = 0.5
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.0999               # resting on the floor
    d.qvel[0] = 2.0                  # pushed at 2 m/s
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    return impact, d.qpos[0] * 1e3


ref_imp, ref_slide = box_runs(I.mjINT_EULER, 0.0000625)
print(f"reference (Euler, h = 0.0625 ms): impact {ref_imp:.2f} mm, "
      f"slide {ref_slide:.1f} mm (analytic {4 / (2 * 0.5 * 9.81) * 1e3:.1f} mm)")
for name, h in [("Euler", 0.002), ("implicitfast", 0.002), ("RK4", 0.002),
                ("Euler", 0.0005)]:
    imp, sl = box_runs(INTEGRATORS[name], h)
    evals = (4 if name == "RK4" else 1) / h
    print(f"{name:12} h = {h * 1e3:3.1f} ms ({evals:4.0f} evals/s): "
          f"impact error {imp - ref_imp:+6.2f} mm, slide error {sl - ref_slide:+5.1f} mm")
print("For these soft contacts RK4 at 2 ms is as accurate as Euler at 0.5 ms"
      " (same cost), here even slightly better.\nThe smaller step is still the"
      " safer default: it also cures instability, where RK4 (explicit damping)"
      " gains little (part A).")
