"""Lecture 3, slide 23 (with the slide-20 table): a debugging checklist, as code.

  1. Call mj_forward on the initial state and list every contact with
     negative dist.                         -> a stack built with an overlap
  2. Check the warning counters in d.warning. -> a blow-up, and a full
                                                 constraint buffer
  3. Look at contacts in the viewer.        -> see 11_demo_three_failures.py
  4. Halve the time step. If the behaviour changes, the step was too large.
  5. Change one parameter at a time, and write the final values back into
     the MJCF.                              -> mj_saveLastXML

After the terminal output, a viewer shows the checklist items on the demo
scene, one page at a time (keys 1, 2, 3; N = next page):
  1  the stack as built (box2 4 cm too low) next to the fixed pose; deep
     contacts at time zero are marked in red, contact forces are drawn
  2  the scene with <size memory="30K"/> next to the default: the warning
     counters live, and the boxes falling through the table
  3  the halving test: the stiff stack at h = 5, 2.5, 1.25 and 0.625 ms

Run:   python 12_debug_checklist.py
       python 12_debug_checklist.py --no-window   (terminal output only)
macOS: mjpython 12_debug_checklist.py
"""

import argparse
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


# ==========================================================================
# Viewer: the checklist items, one page at a time
# ==========================================================================
KEY_1, KEY_N = 49, 78
T_PAGE = 3.0
COLORS = [(0.9, 0.3, 0.3), (0.9, 0.7, 0.2), (0.3, 0.8, 0.3), (0.3, 0.6, 1.0)]
SMALL_XML = XML.read_text().replace(
    '<mujoco model="lecture3_demo">',
    '<mujoco model="lecture3_demo">\n  <size memory="30K"/>')


def low_box2(w):
    """Page 1: box2 (and box3 on it) placed 4 cm too low."""
    for name, z in [("box2", 0.51), ("box3", 0.61)]:
        w.d.joint(w.m.body(name).jntadr[0]).qpos[2] = z


def stiff(h):
    def setup(mw):
        mw.opt.timestep = h
        mw.geom_solref[:] = [-30000, -30]
    return setup


PAGES = {  # page: title, [(label, xml, setup(m), init(world))]
    1: ("1. contacts with negative dist at time zero",
        [("box2 placed 4 cm too low", None, None, low_box2),
         ("fixed pose", None, None, None)]),
    2: ("2. d.warning: <size memory=\"30K\"/>",
        [("memory 30K", SMALL_XML, None, None),
         ("default memory", None, None, None)]),
    3: ("4. halving test: stiff stack (-30000 -30)",
        [(f"h = {h * 1e3:g} ms", None, stiff(h), None)
         for h in [0.005, 0.0025, 0.00125, 0.000625]]),
}


def show_viewer(speed):
    import viewer_tools as vt

    stage = vt.stage_model(size=(1.5, 2.6), center=(0.3, 0))
    ds = mujoco.MjData(stage)
    st = {"page": 1, "worlds": [], "t": 0.0, "fig": None}

    def build(page):
        title, rows = PAGES[page]
        worlds = []
        for i, (label, xml, setup, init) in enumerate(rows):
            mw = (mujoco.MjModel.from_xml_string(xml) if xml else
                  mujoco.MjModel.from_xml_path(str(XML)))
            if setup:
                setup(mw)
            y = 1.0 * (i - (len(rows) - 1) / 2)
            w = vt.World(mw, label, offset=(0, y, 0), key=mw.key("grasp").id,
                         init=init, hide_planes=True, rgb=COLORS[i], blowup=1e3)
            worlds.append(w)
        st.update(page=page, worlds=worlds)
        if page == 3:
            st["fig"] = vt.make_figure("fastest box speed [m/s]", [0, T_PAGE],
                                       [0, 2], [(w.name, w.rgb) for w in worlds])
        else:
            st["fig"] = vt.make_figure("bottom box height z [m]", [0, T_PAGE],
                                       [0, 0.5], [(w.name, w.rgb) for w in worlds])
        reset()

    def reset():
        for w in st["worlds"]:
            w.reset()
            # Checklist item 1 on the starting pose: the deep contacts.
            w.deep = [(c.pos.copy(), c.dist) for c in
                      (w.d.contact[i] for i in range(w.d.ncon)) if c.dist < -1e-3]
            w.vmax = 0.0
        st["t"] = 0.0
        vt.clear_figure(st["fig"])

    def value(w):
        if st["page"] == 3:
            return float(np.abs(w.d.qvel[:18]).max())
        return w.d.body("box1").xpos[2]

    def advance(dt):
        if st["t"] >= T_PAGE:
            return
        st["t"] = min(st["t"] + dt, T_PAGE)
        for i, w in enumerate(st["worlds"]):
            while not w.failed and w.t + 0.5 * w.h <= st["t"]:
                w.step()
                if st["page"] != 3 or w.t > 1.0:     # page 3: at rest only
                    w.vmax = max(w.vmax, float(np.abs(w.d.qvel[:18]).max()))
                if w.nsteps % max(1, int(0.01 / w.h)) == 0:
                    vt.add_point(st["fig"], i, w.t, min(value(w), 2.0))

    def draw(scn, opt, pert):
        for w in st["worlds"]:
            w.draw(scn, opt, pert)
            vt.add_label(scn, [0.0, w.offset[1] - 0.3, 0.95], w.name,
                         (*w.rgb, 1))
            if st["page"] == 1 and st["t"] < 0.5:   # deep contacts at t = 0
                for pos, dist in w.deep:
                    vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE,
                                [0.02, 0, 0], pos, (1, 0, 0, 0.8))

    def warnings(w):
        out = [f"{mujoco.mjtWarning(i).name[7:]} x{x.number}"
               for i, x in enumerate(w.d.warning) if x.number]
        return ", ".join(out) if out else "no warnings"

    def panel():
        title, _ = PAGES[st["page"]]
        left = [f"Page {st['page']}", f"t = {st['t']:.2f} s of {T_PAGE:g}"]
        right = [title, ""]
        for w in st["worlds"]:
            left.append(w.name)
            if st["page"] == 1:
                right.append(f"{len(w.deep)} deep contacts at t = 0"
                             + (f" ({w.deep[0][1] * 1000:.0f} mm)" if w.deep else "")
                             + f", fastest box {w.vmax:.2f} m/s")
            elif st["page"] == 2:
                right.append(f"ncon {w.d.ncon}, nefc {w.d.nefc}, "
                             f"box1 z {w.d.body('box1').xpos[2]:.3f} m, "
                             + warnings(w))
            else:
                sink = 0.45 - w.d.body("box1").xpos[2]
                right.append(f"max speed after 1 s {w.vmax:.2e} m/s, "
                             f"sink {sink * 1000:.3f} mm")
        if st["page"] == 1:
            left.append("red dots")
            right.append("contacts with dist < -1 mm at t = 0")
        return "\n".join(left), "\n".join(right)

    build(1)
    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.001), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel())],
                  figures=lambda: [st["fig"]],
                  cam=dict(distance=4.0, elevation=-15, azimuth=150,
                           lookat=[0.35, 0, 0.55]),
                  contacts=True, speed=speed, single_help="+1 ms (when paused)",
                  extra_keys={KEY_1: ("1 / 2 / 3", "pick the page",
                                      lambda: build(1)),
                              KEY_1 + 1: ("", "", lambda: build(2)),
                              KEY_1 + 2: ("", "", lambda: build(3)),
                              KEY_N: ("N", "next page",
                                      lambda: build(st["page"] % 3 + 1))},
                  status=lambda: "finished: Backspace / N"
                  if st["t"] >= T_PAGE else None)


if not args.no_window:
    print("\nOpening the viewer: keys 1, 2, 3 pick the page, N the next.")
    show_viewer(args.speed)
