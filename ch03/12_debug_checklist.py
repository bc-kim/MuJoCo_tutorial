"""Lecture 3, slide 23 (with the slide-20 table): a debugging checklist, as code.

  1. Call mj_forward on the initial state and list every contact with
     negative dist.                         -> a stack built with an overlap
  2. Check the warning counters in d.warning. -> a blow-up, and a full
                                                 constraint buffer
  3. Look at contacts in the viewer.        -> see 11_demo_three_failures.py
  4. Halve the time step. If the behaviour changes, the step was too large.
  5. Change one parameter at a time, and write the final values back into
     the MJCF.                              -> mj_saveLastXML

Run:   python 12_debug_checklist.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = HERE / "demo_scene.xml"


def deep_contacts(m, d, tol=1e-3):
    """Checklist item 1: contacts that overlap by more than tol at the start."""
    mujoco.mj_forward(m, d)
    bad = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < -tol:
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[0])
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[1])
            bad.append((g1, g2, c.dist))
    return bad


def print_warnings(d):
    """Checklist item 2: every non-zero warning counter."""
    found = False
    for i, w in enumerate(d.warning):
        if w.number:
            found = True
            print(f"    {mujoco.mjtWarning(i).name:20} count {w.number:5d}, "
                  f"last info {w.lastinfo}")
    if not found:
        print("    (no warnings)")


# --------------------------------------------------------------------------
# 1. Initial overlaps
# --------------------------------------------------------------------------
print("=== 1. Contacts with negative dist at time zero ===")
m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
for title, z2, z3 in [("as built, box2 placed 4 cm too low", 0.51, 0.61),
                      ("fixed pose", 0.55, 0.65)]:
    mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
    d.joint(m.body("box2").jntadr[0]).qpos[2] = z2
    d.joint(m.body("box3").jntadr[0]).qpos[2] = z3
    bad = deep_contacts(m, d)
    print(f"{title}: {len(bad)} deep contacts")
    for g1, g2, dist in bad:
        print(f"    {g1} - {g2}: dist = {dist * 1000:.1f} mm")
    vmax = 0.0
    while d.time < 1.0:
        mujoco.mj_step(m, d)
        vmax = max(vmax, np.abs(d.qvel[:18]).max())
    print(f"    fastest box motion in the first second: {vmax:.3f} m/s")
print("Small negative dist (a fraction of a mm) is normal: soft contacts rest"
      " slightly inside each other.")

# --------------------------------------------------------------------------
# 2. Warning counters
# --------------------------------------------------------------------------
print("\n=== 2. d.warning ===")
print("a) The slide-11 spring (10 g, k = 1e4 N/m) at h = 2.1 ms > 2/omega:")
SPRING = """<mujoco><option timestep="0.0021" gravity="0 0 0"/><worldbody><body>
  <joint type="slide" axis="1 0 0" stiffness="1e4"/>
  <geom type="sphere" size="0.01" mass="0.01"/></body></worldbody></mujoco>"""
ms = mujoco.MjModel.from_xml_string(SPRING)
ds = mujoco.MjData(ms)
ds.qpos[0] = 1e-3
for _ in range(100):
    mujoco.mj_step(ms, ds)
print_warnings(ds)
print("    BADQACC: MuJoCo found a huge acceleration and reset the state"
      " (it also printed a WARNING line).")

print("b) The demo scene with too little memory (<size memory=\"30K\"/>):")
xml = XML.read_text().replace('<mujoco model="lecture3_demo">',
                              '<mujoco model="lecture3_demo">\n  <size memory="30K"/>')
mm = mujoco.MjModel.from_xml_string(xml)
dm = mujoco.MjData(mm)
mujoco.mj_resetDataKeyframe(mm, dm, mm.key("grasp").id)
while dm.time < 0.5:
    mujoco.mj_step(mm, dm)
print_warnings(dm)
print(f"    {dm.ncon} contacts found, but only {dm.nefc} constraint rows fit:"
      f" the bottom box is at z = {dm.body('box1').xpos[2]:.3f} m"
      f" (rest: 0.450), falling through the table.")
print("    Fix: a larger <size memory=\"...\"/> (the default sizes it for you).")
print("c) Not every failure sets a warning: a box thrown off by an overlap just"
      " flies.\n   Also watch speeds, heights or d.energy.")

# --------------------------------------------------------------------------
# 4. Halving test
# --------------------------------------------------------------------------
print("\n=== 4. Halve the time step (stack with stiff contacts, -30000 -30) ===")


def stack_metrics(h):
    m = mujoco.MjModel.from_xml_path(str(XML))
    m.opt.timestep = h
    m.geom_solref[:] = [-30000, -30]
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
    speed, n = 0.0, 0
    while n * h < 3.0:
        mujoco.mj_step(m, d)
        n += 1
        if n * h > 1.0:
            speed = max(speed, np.abs(d.qvel[:18]).max())
    sink = 0.45 - d.body("box1").xpos[2]
    return speed, sink


for h in [0.005, 0.0025, 0.00125, 0.000625]:
    speed, sink = stack_metrics(h)
    print(f"h = {h * 1000:6.3f} ms: max box speed at rest {speed:9.2e} m/s, "
          f"bottom box sink {sink * 1000:7.3f} mm")
print("The result changes until ~1.25 ms and then stops changing: below that,"
      " h is no longer the problem.")

# --------------------------------------------------------------------------
# 5. One change at a time, then write it back into the MJCF
# --------------------------------------------------------------------------
print("\n=== 5. Write the tuned values back into an MJCF file ===")
m = mujoco.MjModel.from_xml_path(str(XML))
m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # the change that fixed the grasp
m.opt.impratio = 10
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
out = OUT / "demo_scene_tuned.xml"
mujoco.mj_saveLastXML(str(out), m)               # saves m, including the edits
m2 = mujoco.MjModel.from_xml_path(str(out))
print(f"Saved {out}")
print(f"Reloaded: cone {mujoco.mjtCone(m2.opt.cone).name}, impratio {m2.opt.impratio},"
      f" integrator {mujoco.mjtIntegrator(m2.opt.integrator).name}")
print("(mj_saveLastXML writes the whole model, with defaults expanded; copy the"
      " few changed\n values into your hand-written file to keep it readable.)")
