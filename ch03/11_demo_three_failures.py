"""Lecture 3, slides 20-21: demo, one scene, three failures.

The scene (demo_scene.xml): a stack of three 1 kg boxes on a table, and a
two-finger gripper squeezing a 0.3 kg cylinder. Each experiment changes ONE
setting and measures the effect:

  Experiment 1  time step h = 1, 5, 20 ms with stiff contacts
                (solref="-30000 -30": stiff and lightly damped)
                -> the stack settles, jitters, then explodes
  Experiment 2  timeconst 5, 10, 20, 50 ms (h = 2 ms)
                -> how far the bottom box sinks into the table
  Experiment 3  pyramidal cone vs elliptic cone with impratio 10
                -> how fast the cylinder creeps out of the grasp

The viewer shows contact points and contact forces, and an overlay with the
setting, the live measurement and the real-time factor. Each setting runs for
a few seconds, then the next one starts. Ask the audience to predict first!

After the experiments, the first fixes from the slide-20 table are tried on the
jittering case (headless, a few seconds).

Run:   python 11_demo_three_failures.py                 (viewer, all experiments)
       python 11_demo_three_failures.py --exp 1         (only experiment 1)
       python 11_demo_three_failures.py --headless      (no window, for testing)
macOS: mjpython 11_demo_three_failures.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).parent
XML = str(HERE / "demo_scene.xml")
TABLE_TOP = 0.4
BOX_HALF = 0.05

STIFF = (-30000.0, -30.0)       # direct format: stiffness 3e4, damping 30

# (experiment, label, settings) -- settings are applied on top of the file
VARIANTS = [
    (1, "h = 1 ms, stiff contacts", dict(timestep=0.001, solref=STIFF)),
    (1, "h = 5 ms, stiff contacts", dict(timestep=0.005, solref=STIFF)),
    (1, "h = 20 ms, stiff contacts", dict(timestep=0.020, solref=STIFF)),
    (2, "timeconst 5 ms", dict(solref=(0.005, 1.0))),
    (2, "timeconst 10 ms", dict(solref=(0.01, 1.0))),
    (2, "timeconst 20 ms (default)", dict(solref=(0.02, 1.0))),
    (2, "timeconst 50 ms", dict(solref=(0.05, 1.0))),
    (3, "pyramidal cone (default)", dict()),
    (3, "elliptic cone, impratio 10", dict(cone="elliptic", impratio=10.0)),
]

# Slide 20, row "jitters at rest": the first fixes, tried at h = 5 ms.
FIXES = [
    ("no fix (h = 5 ms, solref -30000 -30)", dict(timestep=0.005, solref=STIFF)),
    ("dampratio 1 in direct form (-30000 -346)",
     dict(timestep=0.005, solref=(-30000.0, -2 * np.sqrt(30000.0)))),
    ("implicitfast", dict(timestep=0.005, solref=STIFF, integrator="implicitfast")),
    ("smaller h = 2.5 ms", dict(timestep=0.0025, solref=STIFF)),
    ("smaller h = 1 ms", dict(timestep=0.001, solref=STIFF)),
    ("discrete integrator (MuJoCo 4)", dict(timestep=0.005, solref=STIFF,
                                            integrator="discrete")),
    ("timeconst form, solref 0.01 1 (= 2h)", dict(timestep=0.005, solref=(0.01, 1.0))),
    # In the timeconst form, k ~ 1/dampratio^2: a low dampratio is also stiff.
    ("timeconst form, solref 0.01 0.1", dict(timestep=0.005, solref=(0.01, 0.1))),
    ("  same, implicitfast", dict(timestep=0.005, solref=(0.01, 0.1),
                                  integrator="implicitfast")),
    ("  same, dampratio 1 (solref 0.01 1)", dict(timestep=0.005, solref=(0.01, 1.0))),
]


def apply(m, ref, settings):
    """Restore the file's values, then apply one experiment's settings."""
    m.opt.timestep = settings.get("timestep", ref.opt.timestep)
    m.opt.integrator = getattr(mujoco.mjtIntegrator,
                               "mjINT_" + settings.get("integrator", "Euler").upper())
    m.opt.cone = getattr(mujoco.mjtCone,
                         "mjCONE_" + settings.get("cone", "pyramidal").upper())
    m.opt.impratio = settings.get("impratio", ref.opt.impratio)
    m.geom_solref[:] = ref.geom_solref
    if "solref" in settings:
        m.geom_solref[:] = settings["solref"]


def measure(exp, m, d, ids, state):
    """Update the running measurement and return a one-line summary."""
    if exp == 1:      # jitter: fastest box motion, and the highest box
        speed = np.abs(d.qvel[:18]).max()
        state["speed"] = max(state.get("speed", 0), speed) if state["t"] > 1.0 else 0.0
        state["ztop"] = max(state.get("ztop", 0), d.xpos[ids["box3"]][2])
        return (f"max box speed after 1 s {state['speed']:.3g} m/s, "
                f"top box max height {state['ztop']:.3f} m (start 0.65)")
    if exp == 2:      # sinking of the bottom box into the table
        sink = TABLE_TOP + BOX_HALF - d.xpos[ids["box1"]][2]
        return f"bottom box sinks {sink * 1000:.3f} mm into the table"
    slip = 0.7 - d.xpos[ids["cylinder"]][2]     # exp 3: creep of the cylinder
    return f"cylinder slipped {slip * 1000:.2f} mm"


def run_variant(m, d, ref, exp, label, settings, seconds, viewer=None):
    apply(m, ref, settings)
    mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
    ids = {n: m.body(n).id for n in ["box1", "box3", "cylinder"]}
    state = {"t": 0.0}
    nsteps = int(round(seconds / m.opt.timestep))
    exploded = False
    wall_start = time.perf_counter()
    summary = measure(exp, m, d, ids, state)
    for i in range(nsteps):
        step_start = time.perf_counter()
        mujoco.mj_step(m, d)
        state["t"] = (i + 1) * m.opt.timestep     # d.time resets on blow-up
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number and not exploded:
            exploded = True
            summary_at_blowup = f"EXPLODED at t = {state['t']:.2f} s"
        summary = measure(exp, m, d, ids, state)
        if viewer is not None:
            if not viewer.is_running():
                return None
            rtf = state["t"] / (time.perf_counter() - wall_start)
            viewer.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 f"Experiment {exp}\n{label}",
                 None),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 f"t = {state['t']:.2f} s   real-time factor {rtf:.2f}\n{summary}"
                 + (f"\n{summary_at_blowup}" if exploded else ""), None)])
            viewer.sync()
            # Keep the motion at real-time speed.
            remaining = m.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)
    if exploded:
        summary += f"  [{summary_at_blowup}]"
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="run without a window (for testing)")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3],
                        help="run only this experiment")
    parser.add_argument("--seconds", type=float, default=None,
                        help="simulated seconds per setting "
                             "(default: 5 with the viewer, 3 headless)")
    args = parser.parse_args()
    seconds = args.seconds or (3.0 if args.headless else 5.0)

    ref = mujoco.MjModel.from_xml_path(XML)     # untouched copy of the file
    m = mujoco.MjModel.from_xml_path(XML)       # the one we modify
    d = mujoco.MjData(m)
    variants = [v for v in VARIANTS if args.exp in (None, v[0])]

    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(m, d)
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            viewer.cam.lookat[:] = [0.35, 0, 0.5]
            viewer.cam.distance = 2.0
            viewer.cam.elevation = -15
            viewer.cam.azimuth = 120

    try:
        for exp, label, settings in variants:
            summary = run_variant(m, d, ref, exp, label, settings, seconds, viewer)
            if summary is None:
                print("Viewer closed.")
                return
            print(f"Experiment {exp} | {label:27} | after {seconds:g} s: {summary}")
    finally:
        if viewer is not None:
            viewer.close()

    if args.exp in (None, 1):
        print("\n=== Slide 20, 'jitters at rest': first fixes at h = 5 ms "
              "(headless, 3 s each) ===")
        for label, settings in FIXES:
            summary = run_variant(m, d, ref, 1, label, settings, 3.0)
            print(f"{label:42}: {summary}")


if __name__ == "__main__":
    main()
