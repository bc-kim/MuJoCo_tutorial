"""Lecture 3, slides 16-17: the mjData fields you will read most, and contacts.

Part 1 (slide 16)  sizes of the common fields, named access, and why you copy.
Part 2 (slide 17)  the contact loop from the slide: who touches whom, the signed
                  distance, and the contact force in the contact frame.
Part 3 (slide 17 notes) the same loop on a model that starts in collision:
                  a large negative dist at time zero means "it will fly off".

After the terminal output, a viewer shows the same contacts: contact points
and force arrows are drawn, a panel runs the slide-17 loop live, and two more
boxes start 3 cm inside the floor (default solref, and solref 0.004), so you
see one pushed out gently and one thrown into the air.

Run:   python 02_reading_contacts.py
       python 02_reading_contacts.py --no-window   (terminal output only)
macOS: mjpython 02_reading_contacts.py
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=0.25,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

np.set_printoptions(precision=4, suppress=True)
HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "arm.xml"))
d = mujoco.MjData(m)

# --------------------------------------------------------------------------
# 1. Slide 16: field sizes
# --------------------------------------------------------------------------
mujoco.mj_forward(m, d)
print("=== Slide 16: the fields you will read most ===")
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
# 2. Slide 17: reading contacts and contact forces (the slide code)
# --------------------------------------------------------------------------
print("\n=== Slide 17: contacts right after loading (box rests on the floor) ===")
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
# 3. Slide 17 notes: a model that starts in collision
# --------------------------------------------------------------------------
print("\n=== Slide 17 notes: the same loop on a bad initial pose ===")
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


# ==========================================================================
# Viewer: the contact loop live, and the two boxes that start in collision
# ==========================================================================
# The extra boxes use the same box and floor as arm.xml, without the arm.
OVERLAP_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" solref="{solref}"/>
    <body name="box" pos="0 0 0.02">
      <freejoint/>
      <geom name="box" type="box" size="0.05 0.05 0.05" mass="1"
            rgba="{rgb} 1" solref="{solref}"/>
    </body>
  </worldbody>
</mujoco>"""
PLOT_T = 2.0


def box_contacts(mm, dd, box_geom):
    """Number of box contacts, deepest dist, total normal force on the box."""
    f = np.zeros(6)
    n, dmin, total = 0, 0.0, 0.0
    for i in range(dd.ncon):
        c = dd.contact[i]
        if box_geom not in c.geom:
            continue
        mujoco.mj_contactForce(mm, dd, i, f)
        n += 1
        dmin = min(dmin, c.dist)
        total += f[0]
    return n, dmin, total


def show_viewer(speed):
    import viewer_tools as vt

    mujoco.mj_resetData(m, d)
    m.geom_solref[:] = [0.02, 1.0]           # back to the file's values
    worlds = []
    for name, solref, x, rgb in [("solref 0.02", "0.02 1", -0.35,
                                  (0.3, 0.5, 0.9)),
                                 ("solref 0.004", "0.004 1", -0.75,
                                  (0.9, 0.3, 0.3))]:
        mw = mujoco.MjModel.from_xml_string(
            OVERLAP_XML.format(solref=solref, rgb=" ".join(map(str, rgb))))
        worlds.append(vt.World(mw, name, offset=(x, 0.3, 0), rgb=rgb,
                               hide_planes=True, label_pos=(0, 0, 0.2)))
    sims = [("resting box", m, d, m.geom("box").id, (0.8, 0.4, 0.2))]
    sims += [(w.name, w.m, w.d, w.m.geom("box").id, w.rgb) for w in worlds]
    fig_z = vt.make_figure("box centre height z [m]", [0, PLOT_T], [0, 1.0],
                           [(s[0], s[4]) for s in sims])
    fig_n = vt.make_figure("normal force on box [N]", [0, PLOT_T],
                           [0, 50], [(s[0], s[4]) for s in sims],
                           yformat="%.0f")

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        for w in worlds:
            w.reset()
        vt.clear_figure(fig_z)
        vt.clear_figure(fig_n)

    def one_step():
        mujoco.mj_step(m, d)
        for w in worlds:
            w.step()
        if d.time <= PLOT_T:
            for i, (_, mm, dd, bg, _) in enumerate(sims):
                vt.add_point(fig_z, i, dd.time, dd.xpos[mm.body("box").id][2])
                vt.add_point(fig_n, i, dd.time,
                             min(box_contacts(mm, dd, bg)[2], 50.0))

    def advance(dt):
        for _ in range(int(round(dt / m.opt.timestep)) or 1):
            one_step()

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert)
        vt.add_label(scn, d.body("box").xpos + [0, 0, 0.1], "resting box")

    def loop_panel():
        """Slide 17: for i in range(d.ncon): ... (the primary world)."""
        f = np.zeros(6)
        left, right = [f"d.ncon = {d.ncon}"], ["dist      normal f[0]"]
        for i in range(min(d.ncon, 8)):
            c = d.contact[i]
            mujoco.mj_contactForce(m, d, i, f)
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[0])
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[1])
            left.append(f"{g1} - {g2}")
            right.append(f"{c.dist * 1000:+.2f} mm  {f[0]:.2f} N")
        if d.ncon > 8:
            left.append("...")
            right.append("")
        return "\n".join(left), "\n".join(right)

    def box_panel():
        left, right = [f"t = {d.time:.3f} s"], ["deepest dist   sum N"]
        for name, mm, dd, bg, _ in sims:
            n, dmin, total = box_contacts(mm, dd, bg)
            left.append(name)
            right.append(f"{dmin * 1000:+5.1f} mm  {total:5.1f} N")
        left.append("weight m g")
        right.append(f"{m.body('box').mass[0] * 9.81:.2f} N")
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(m, d, advance=advance, reset=reset, single=one_step,
                  draw=draw, panels=lambda: [
                      (vt.GRID.mjGRID_TOPLEFT, *loop_panel()),
                      (vt.GRID.mjGRID_TOPRIGHT, *box_panel())],
                  figures=lambda: [fig_z, fig_n],
                  cam=dict(distance=2.6, elevation=-12, azimuth=90,
                           lookat=[-0.05, 0.1, 0.35]),
                  contacts=True, speed=speed)


if not args.no_window:
    print("\nOpening the viewer (contact points and forces are drawn).")
    show_viewer(args.speed)
