"""Lecture 3, slide 13: stage 5, how constraint forces are found.

MuJoCo solves for all contact, friction and limit forces together, as one
convex optimization. Three algorithms are available (m.opt.solver):

  Newton (default)  few, expensive iterations
  CG                cheaper iterations, more of them
  PGS               projected Gauss-Seidel, on the dual problem

Because the problem is convex, it has one answer: all three solvers should
find the same constraint forces for the same state. This script checks that on
the slide-44 scene (a stack of boxes and a gripper holding a cylinder), and
compares iteration counts and time per step.

After the terminal output, a viewer runs the scene three times side by side,
once per solver, with contact points and forces drawn. The panel and plots
show iterations per step, time per step, and how far each cylinder slipped:
the motion is the same, the work per step is not.

Run:   python 03_constraint_solvers.py
       python 03_constraint_solvers.py --no-window   (terminal output only)
macOS: mjpython 03_constraint_solvers.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
d = mujoco.MjData(m)
SOLVERS = {"Newton": mujoco.mjtSolver.mjSOL_NEWTON,
           "CG": mujoco.mjtSolver.mjSOL_CG,
           "PGS": mujoco.mjtSolver.mjSOL_PGS}

# --------------------------------------------------------------------------
# 1. A state with many active contacts: let the scene settle for 0.5 s
# --------------------------------------------------------------------------
mujoco.mj_resetDataKeyframe(m, d, 0)        # keyframe "grasp": fingers squeeze
while d.time < 0.5:
    mujoco.mj_step(m, d)
state = mujoco.MjData(m)
mujoco.mj_copyData(state, m, d)
print(f"Settled state: {d.ncon} contacts, {d.nefc} constraint rows")

# --------------------------------------------------------------------------
# 2. Same state, three solvers: do they find the same forces?
# --------------------------------------------------------------------------
print("\n=== One forward pass from the same state ===")
# Ask every solver for a tight answer, and turn off warm-starting so each one
# starts from scratch (otherwise CG/Newton may stop after 0 iterations).
m.opt.tolerance = 1e-12
m.opt.iterations = 2000
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
results = {}
for name, solver in SOLVERS.items():
    m.opt.solver = solver
    mujoco.mj_copyData(d, m, state)
    mujoco.mj_forward(m, d)
    niter = int(d.solver_niter[:max(1, d.nisland)].max())   # per island
    results[name] = d.qfrc_constraint.copy()
    print(f"{name:6}: {niter:5d} iterations (largest island), "
          f"|qfrc_constraint| = {np.linalg.norm(d.qfrc_constraint):.6f}")
same_state_diff = {}
for name in ["CG", "PGS"]:
    diff = np.abs(results[name] - results["Newton"]).max()
    same_state_diff[name] = diff
    print(f"max |{name} - Newton| in qfrc_constraint = {diff:.2e} "
          f"(of {np.abs(results['Newton']).max():.1f})")
print("Convex problem, one answer: all solvers agree up to their tolerance.")

# --------------------------------------------------------------------------
# 3. Normal settings (defaults): iterations and time per step over 2 s
# --------------------------------------------------------------------------
print("\n=== Default settings, 2 s of simulation (timings are noisy) ===")
m = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
d = mujoco.MjData(m)
print(f"defaults: iterations = {m.opt.iterations}, tolerance = {m.opt.tolerance}")
finals = {}
for name, solver in SOLVERS.items():
    m.opt.solver = solver
    mujoco.mj_resetDataKeyframe(m, d, 0)
    iters, nsteps = 0, 0
    start = time.perf_counter()
    while d.time < 2.0:
        mujoco.mj_step(m, d)
        iters += int(d.solver_niter[:max(1, d.nisland)].sum())
        nsteps += 1
    wall = time.perf_counter() - start
    finals[name] = d.qpos.copy()
    cyl_drop = (0.7 - d.body("cylinder").xpos[2]) * 1000
    print(f"{name:6}: {iters / nsteps:6.1f} iterations/step, "
          f"{wall / nsteps * 1e6:6.1f} us/step, cylinder slipped {cyl_drop:5.2f} mm")
for name in ["CG", "PGS"]:
    diff = np.abs(finals[name] - finals["Newton"]).max()
    print(f"max |qpos({name}) - qpos(Newton)| after 2 s = {diff * 1000:.3f} mm/mrad")

# --------------------------------------------------------------------------
# 4. Repeatability: the same model and state always give the same result
# --------------------------------------------------------------------------
m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
runs = []
for _ in range(2):
    mujoco.mj_resetDataKeyframe(m, d, 0)
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    runs.append(d.qpos.copy())
print(f"\nTwo identical runs, bit-for-bit equal: {np.array_equal(runs[0], runs[1])}")


# ==========================================================================
# Viewer: the three solvers side by side
# ==========================================================================
COLORS = {"Newton": (0.9, 0.5, 0.2), "CG": (0.3, 0.6, 1.0), "PGS": (0.3, 0.8, 0.3)}
PLOT_T = 4.0


def show_viewer(speed):
    import viewer_tools as vt

    worlds = []
    for i, (name, solver) in enumerate(SOLVERS.items()):
        mw = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
        mw.opt.solver = solver
        w = vt.World(mw, name, offset=(0, 0.9 * (i - 1), 0), key=0,
                     hide_planes=True, label_pos=(0.35, 0, 0.85))
        w.stats = {}
        worlds.append(w)
    lines = [(w.name, COLORS[w.name]) for w in worlds]
    fig_it = vt.make_figure("solver iterations per step", [0, PLOT_T], [0, 50],
                            lines, yformat="%.0f")
    fig_slip = vt.make_figure("cylinder slip [mm]", [0, PLOT_T], [0, 30],
                              lines, yformat="%.0f")
    stage = vt.stage_model(size=(1.2, 1.8), center=(0.2, 0))
    ds = mujoco.MjData(stage)
    clock = {"t": 0.0}

    def reset():
        for w in worlds:
            w.reset()
            w.stats = dict(iters=0, steps=0, wall=0.0, last=0)
        clock["t"] = 0.0
        vt.clear_figure(fig_it)
        vt.clear_figure(fig_slip)

    def step_all():
        clock["t"] += m.opt.timestep
        for i, w in enumerate(worlds):
            start = time.perf_counter()
            w.step()
            st = w.stats
            st["wall"] += time.perf_counter() - start
            st["last"] = int(w.d.solver_niter[:max(1, w.d.nisland)].sum())
            st["iters"] += st["last"]
            st["steps"] += 1
            if w.t <= PLOT_T and st["steps"] % 5 == 0:
                vt.add_point(fig_it, i, w.t, st["last"])
                vt.add_point(fig_slip, i, w.t, slip(w))

    def slip(w):
        return (0.7 - w.d.body("cylinder").xpos[2]) * 1000

    def advance(dt):
        for _ in range(int(round(dt / m.opt.timestep)) or 1):
            step_all()

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert)

    def panel():
        left = [f"t = {clock['t']:.2f} s"]
        right = ["iter (avg)   us/step   slip"]
        for w in worlds:
            st = w.stats
            n = max(1, st["steps"])
            left.append(w.name)
            right.append(f"{st['last']:2d} ({st['iters'] / n:4.1f})   "
                         f"{st['wall'] / n * 1e6:5.1f}   {slip(w):5.2f} mm")
        left.append("contacts / rows")
        right.append(f"{worlds[0].d.ncon} / {worlds[0].d.nefc}")
        return "\n".join(left), "\n".join(right)

    def compare_panel():
        """Part 2 (same state, tight tolerance) and the live difference."""
        left, right = ["same state:"], ["max force diff"]
        for name, diff in same_state_diff.items():
            left.append(f"{name} vs Newton")
            right.append(f"{diff:.1e} N")
        left.append("now:")
        right.append("max position diff")
        ref = worlds[0].d.xpos - worlds[0].offset
        for w in worlds[1:]:
            left.append(f"{w.name} vs Newton")
            right.append(f"{np.abs(w.d.xpos - w.offset - ref)[1:].max() * 1000:.3f} mm")
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(stage, ds, advance=advance, reset=reset, single=step_all,
                  draw=draw, panels=lambda: [
                      (vt.GRID.mjGRID_TOPLEFT, *panel()),
                      (vt.GRID.mjGRID_TOPRIGHT, *compare_panel())],
                  figures=lambda: [fig_it, fig_slip],
                  cam=dict(distance=3.2, elevation=-18, azimuth=160,
                           lookat=[0.3, 0.0, 0.55]),
                  contacts=True, speed=speed)


if not args.no_window:
    print("\nOpening the viewer: Newton, CG and PGS side by side.")
    show_viewer(args.speed)
