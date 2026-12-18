"""Lecture 3, slides 21 and 29: the integrators.

Three small experiments, one per row group of the slide-21 table:

  A  Velocity-dependent forces. A light slider driven by a velocity actuator
     (kv large). Euler treats only *joint damping* implicitly, so the same
     damping written as joint damping is fine, but as an actuator velocity gain
     it blows up. implicitfast treats both implicitly.
  B  Smooth motion without contact. A frictionless double pendulum: how well
     does each integrator keep the energy constant? (RK4 costs 4 evaluations
     per step, so we also run Euler with h/4 for the same cost.)
  C  With contact. The Lecture 1 falling box: does RK4 or a smaller step get
     closer to the converged impact depth, for the same cost?

After the terminal output, a viewer swings four double pendulums side by
side (Euler, implicit, RK4 at 2 ms, and Euler at 0.5 ms), with the path of
each tip and a live plot of the energy error: watch them drift apart. Close
it to see a plot window with experiments A and C (saved to outputs/).

Run:   python 06_integrators.py
       python 06_integrators.py --no-window   (terminal output only)
macOS: mjpython 06_integrators.py
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no windows")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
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


# ==========================================================================
# Viewer: four double pendulums side by side
# ==========================================================================
PENDULUMS = [  # integrator, h, colour
    ("Euler", 0.002, (0.9, 0.3, 0.3)),
    ("implicit", 0.002, (0.9, 0.7, 0.2)),
    ("RK4", 0.002, (0.3, 0.8, 0.3)),
    ("Euler", 0.0005, (0.3, 0.6, 1.0)),
]
TRAIL = 150          # tip positions kept for the trail
E_T = 10.0


def show_viewer(speed):
    import viewer_tools as vt

    worlds = []
    for i, (name, h, rgb) in enumerate(PENDULUMS):
        mw = mujoco.MjModel.from_xml_string(PENDULUM)
        mw.opt.integrator, mw.opt.timestep = INTEGRATORS[name], h
        w = vt.World(mw, f"{name} {h * 1e3:g} ms", offset=(1.15 * i, 0, 0),
                     rgb=rgb, label_pos=(0, 0, 2.25))
        worlds.append(w)
    stage = vt.stage_model(size=(3, 1), center=(1.7, 0), z=0.9)
    ds = mujoco.MjData(stage)
    clock = {"t": 0.0}
    lines = [(w.name, w.rgb) for w in worlds]
    fig_e = vt.make_figure("energy error [J]", [0, E_T], [-1.5, 1.5],
                           lines)
    fig_d = vt.make_figure("tip distance to RK4 [m]", [0, E_T], [0, 2],
                           lines)

    def tip(w):
        b = w.m.nbody - 1          # the second link; its tip is 0.5 m out
        return w.d.xpos[b] + w.d.xmat[b].reshape(3, 3) @ [0.5, 0, 0]

    def reset():
        for w in worlds:
            w.reset()
            w.e0 = w.d.energy.sum()
            w.trail = []
            w.drift = 0.0
        clock["t"] = 0.0
        vt.clear_figure(fig_e)
        vt.clear_figure(fig_d)

    def advance(dt):
        clock["t"] += dt
        for w in worlds:
            w.advance_to(clock["t"])
            e = w.d.energy.sum() - w.e0
            w.drift = max(w.drift, abs(e))
            w.trail.append(tip(w))
            del w.trail[:-TRAIL]
        t = clock["t"]
        if t <= E_T:
            ref = tip(worlds[2]) - worlds[2].offset
            for i, w in enumerate(worlds):
                vt.add_point(fig_e, i, t, w.d.energy.sum() - w.e0)
                vt.add_point(fig_d, i, t,
                             np.linalg.norm(tip(w) - w.offset - ref))

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert, tint=(*w.rgb, 1))
            for k, p in enumerate(w.trail[::3]):
                a = 0.2 + 0.8 * k / max(1, len(w.trail[::3]))
                vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0],
                            p, (*w.rgb, a))

    def panel():
        left = [f"t = {clock['t']:.2f} s"]
        right = ["E - E0 now     max |E - E0|    evals/s"]
        for w in worlds:
            evals = (4 if w.name.startswith("RK4") else 1) / w.h
            left.append(w.name)
            right.append(f"{w.d.energy.sum() - w.e0:+8.4f} J   {w.drift:8.4f} J"
                         f"   {evals:5.0f}")
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.002), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel())],
                  figures=lambda: [fig_e, fig_d],
                  cam=dict(distance=6.0, elevation=-5, azimuth=90,
                           lookat=[1.7, 0, 1.3]),
                  speed=speed, single_help="+2 ms (when paused)",
                  setup=lambda v: v.opt.__setattr__("frame", 0))


# ==========================================================================
# Plot window: experiments A and C over time
# ==========================================================================
def show_plot(show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    # A: the slider's speed, joint damping vs actuator kv
    for name, color in [("Euler", "tab:blue"), ("implicitfast", "tab:green"),
                        ("RK4", "tab:red")]:
        for damping, kv, label, style, lw in [
                (B_DAMP, 0, "joint damping", "-", 3),
                (0, B_DAMP, "actuator kv", "--", 1.5)]:
            mA = mujoco.MjModel.from_xml_string(SLIDER.format(damping=damping,
                                                               kv=kv))
            mA.opt.integrator = INTEGRATORS[name]
            dA = mujoco.MjData(mA)
            dA.qvel[0] = 1.0
            ts, vs = [0.0], [1.0]
            while dA.time < 0.1:
                mujoco.mj_step(mA, dA)
                if dA.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                    break
                ts.append(dA.time)
                vs.append(abs(dA.qvel[0]) + 1e-12)
            ax1.semilogy(np.array(ts) * 1e3, vs, style, color=color, lw=lw,
                         alpha=0.8, label=f"{name}, {label}")
    ax1.set(xlabel="time [ms]", ylabel="|v| [m/s]", ylim=(1e-10, 1e6),
            xlim=(0, 25),
            title=f"A: b = {B_DAMP:g} N s/m on 10 g, h = 2 ms (h b / m = 10)")
    ax1.text(1, 1e-9, "Euler + joint damping decays exactly like implicitfast"
             " (the lines overlap)", fontsize=7)
    ax1.legend(fontsize=7)
    # C: the impact of the falling box
    for name, h in [("Euler", 0.0000625), ("Euler", 0.002), ("RK4", 0.002),
                    ("Euler", 0.0005)]:
        mC = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mC.opt.integrator, mC.opt.timestep = INTEGRATORS[name], h
        dC = mujoco.MjData(mC)
        ts, zs = [], []
        while dC.time < 0.6:
            mujoco.mj_step(mC, dC)
            ts.append(dC.time)
            zs.append((dC.qpos[2] - 0.1) * 1e3)
        ax2.plot(ts, zs, "k-" if h < 1e-4 else "-", lw=2 if h < 1e-4 else 1,
                 label=f"{name}, h = {h * 1e3:g} ms"
                 + (" (reference)" if h < 1e-4 else ""))
    ax2.set(xlim=(0.4, 0.6), ylim=(-35, 20), xlabel="time [s]",
            ylabel="box bottom height [mm]",
            title="C: impact of the Lecture 1 box (RK4 vs smaller h)")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "integrators.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if show:
        plt.show()


if not args.no_window:
    print("\nOpening the viewer: close it to see the plot.")
    show_viewer(args.speed)
show_plot(show=not args.no_window)
