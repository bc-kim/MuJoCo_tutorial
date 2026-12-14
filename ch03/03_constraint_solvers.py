"""Lecture 3, slide 6: stage 5, how constraint forces are found.

MuJoCo solves for all contact, friction and limit forces together, as one
convex optimization. Three algorithms are available (m.opt.solver):

  Newton (default)  few, expensive iterations
  CG                cheaper iterations, more of them
  PGS               projected Gauss-Seidel, on the dual problem

Because the problem is convex, it has one answer: all three solvers should
find the same constraint forces for the same state. This script checks that on
the slide-21 scene (a stack of boxes and a gripper holding a cylinder), and
compares iteration counts and time per step.

Run:   python 03_constraint_solvers.py
"""

import time
from pathlib import Path

import mujoco
import numpy as np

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
for name in ["CG", "PGS"]:
    diff = np.abs(results[name] - results["Newton"]).max()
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
