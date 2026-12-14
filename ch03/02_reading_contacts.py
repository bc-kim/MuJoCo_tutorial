"""Lecture 3, slides 7-8: the mjData fields you will read most, and contacts.

Part 1 (slide 7)  sizes of the common fields, named access, and why you copy.
Part 2 (slide 8)  the contact loop from the slide: who touches whom, the signed
                  distance, and the contact force in the contact frame.
Part 3 (slide 8 notes) the same loop on a model that starts in collision:
                  a large negative dist at time zero means "it will fly off".

Run:   python 02_reading_contacts.py
"""

from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)
HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. Slide 7: field sizes
# --------------------------------------------------------------------------
mujoco.mj_forward(m, d)
print("=== Slide 7: the fields you will read most ===")
rows = [
    ("qpos", d.qpos, "nq", m.nq), ("qvel", d.qvel, "nv", m.nv),
    ("ctrl", d.ctrl, "nu", m.nu), ("qacc", d.qacc, "nv", m.nv),
    ("xpos", d.xpos, "nbody x 3", m.nbody), ("xquat", d.xquat, "nbody x 4", m.nbody),
    ("site_xpos", d.site_xpos, "nsite x 3", m.nsite),
    ("sensordata", d.sensordata, "nsensordata", m.nsensordata),
]
for name, arr, size_name, size in rows:
    print(f"  d.{name:11} shape {str(arr.shape):8}  ({size_name} with {size_name.split()[0]} = {size})")
print(f"  d.ncon = {d.ncon}, d.time = {d.time}")
# qpos is 2 hinge angles + 7 numbers for the free box (xyz + quaternion);
# qvel has 6 numbers for the box (linear + angular), so nq != nv here.

print("\nNamed access, no index bookkeeping:")
print(f'  d.body("link2").xpos = {d.body("link2").xpos}')
print(f'  d.joint("j1").qpos   = {d.joint("j1").qpos}')
print(f'  d.site("ee").xpos    = {d.site("ee").xpos}')
print(f'  d.sensor("ee_pos").data = {d.sensor("ee_pos").data}')

print("\nThe arrays share memory with the simulator (copy before storing):")
log_wrong, log_right = [], []
d.ctrl[:] = [2.0, 0.0]          # lift the arm with the shoulder motor
for _ in range(3):
    mujoco.mj_step(m, d)
    log_wrong.append(d.qpos)          # a view: always shows the latest state
    log_right.append(d.qpos.copy())   # a snapshot
print("  without .copy(): j1 =", [f"{q[0]:.6f}" for q in log_wrong])
print("  with    .copy(): j1 =", [f"{q[0]:.6f}" for q in log_right])

# --------------------------------------------------------------------------
# 2. Slide 8: reading contacts and contact forces (the slide code)
# --------------------------------------------------------------------------
print("\n=== Slide 8: contacts right after loading (box rests on the floor) ===")
mujoco.mj_resetData(m, d)

mujoco.mj_forward(m, d)
f = np.zeros(6)
for i in range(d.ncon):
    c = d.contact[i]
    g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[0])
    g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[1])
    mujoco.mj_contactForce(m, d, i, f)    # force in the contact frame
    print(g1, g2, f"dist={c.dist:.4f}", f"normal={f[0]:.2f} N")

# The contact frame: c.frame is a 3x3 matrix stored row by row.
# Its first row is the contact normal (pointing from geom[0] to geom[1]).
c = d.contact[0]
print(f"\ncontact 0: pos {c.pos}, normal (frame[:3]) {c.frame[:3]}, dim {c.dim}")
print(f"           friction {c.friction}  (5 numbers: 2 sliding, 1 torsional, 2 rolling)")

# Let the box settle, then the normal forces add up to its weight.
for _ in range(500):
    mujoco.mj_step(m, d)
box_geom = m.geom("box").id
total, nbox = np.zeros(3), 0
for i in range(d.ncon):
    if box_geom not in d.contact[i].geom:
        continue        # the arm has swung down and touches the floor too
    nbox += 1
    mujoco.mj_contactForce(m, d, i, f)
    # Rotate from the contact frame to the world frame: world = frame^T @ local
    total += d.contact[i].frame.reshape(3, 3).T @ f[:3]
print(f"\nAfter 1 s: {nbox} box contacts, total contact force on the box (world) = {total}")
print(f"Box weight m*g = {m.body('box').mass[0] * 9.81:.3f} N.  Friction parts f[1:3] are ~0 at rest.")

# --------------------------------------------------------------------------
# 3. Slide 8 notes: a model that starts in collision
# --------------------------------------------------------------------------
print("\n=== Slide 8 notes: the same loop on a bad initial pose ===")
mujoco.mj_resetData(m, d)
d.joint("box_free").qpos[2] = 0.02     # box centre 2 cm high: 3 cm into the floor
mujoco.mj_forward(m, d)
for i in range(d.ncon):
    c = d.contact[i]
    mujoco.mj_contactForce(m, d, i, f)
    g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[0])
    g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[1])
    flag = "   <-- starts in collision" if c.dist < -1e-3 else ""
    print(g1, g2, f"dist={c.dist:.4f}", f"normal={f[0]:.1f} N{flag}")


# What happens next depends on how stiff the contact is. With the default
# solref the floor pushes the box out gently; with a stiffer contact (still
# allowed at h = 2 ms, since timeconst = 2h) the stored "spring energy" of the
# 3 cm overlap throws the box into the air.
for solref in [(0.02, 1.0), (0.004, 1.0)]:
    m.geom_solref[:] = solref
    mujoco.mj_resetData(m, d)
    d.joint("box_free").qpos[2] = 0.02
    vmax, zmax = 0.0, 0.0
    while d.time < 1.0:
        mujoco.mj_step(m, d)
        vmax = max(vmax, d.joint("box_free").qvel[2])
        zmax = max(zmax, d.joint("box_free").qpos[2])
    print(f"solref {solref}: pushed out at up to {vmax:.2f} m/s, "
          f"box centre reaches z = {zmax * 1000:.0f} mm (rest: ~50 mm)")
print("Fix the initial pose instead of tuning: list contacts with negative dist first.")
