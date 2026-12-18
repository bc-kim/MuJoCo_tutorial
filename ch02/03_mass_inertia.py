"""Lecture 2, slide 13: mass and inertia.

Without an <inertial> element MuJoCo computes mass and inertia from the
geoms, with density rho = 1000 kg/m^3 (water) unless the geom sets another.

    m = rho V                          box volume V = (2a)(2b)(2c) = 8abc
    I_xx = 1/3 m (b^2 + c^2)           MJCF size = half-sizes (a, b, c)

(1/3 with half-sizes is the familiar 1/12 m (B^2 + C^2) with full lengths.)

The script prints everything to the terminal first, then opens a MuJoCo
viewer with four boxes of the same size (no gravity), one per case below:
    water (default density), aluminium (density 2700), 1 mm aluminium shell
    (shellinertia), and explicit <inertial> values from CAD.
Every box gets the same torque about z for 1 s and then spins freely, so
the one with the smallest I_zz spins fastest (omega = tau t / I_zz).
The inertia boxes (the uniform box with the same mass and inertia) are
drawn; a panel compares mass and I_zz with the formula, and a plot shows
the spin rates. Space pauses, Right arrow steps, Backspace restarts.

It also writes outputs/inertia_spin.mp4, the video on slide 13 (no window needed).

Run:   python 03_mass_inertia.py
       python 03_mass_inertia.py --no-window   (terminal output only)
macOS: mjpython 03_mass_inertia.py             (the viewer needs mjpython)
"""

import argparse
import time

import mujoco
import numpy as np

import viz

a, b, c = 0.10, 0.05, 0.02           # half-sizes [m]

# --------------------------------------------------------------------------
# 1. Inferred from the geom, default density
# --------------------------------------------------------------------------
xml = f"""<mujoco><worldbody>
  <body name="box"><freejoint/>
    <geom type="box" size="{a} {b} {c}"/>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)

rho = 1000.0
mass = rho * 8 * a * b * c
I = mass / 3 * np.array([b**2 + c**2, a**2 + c**2, a**2 + b**2])
print("=== 1. Box with half-sizes (0.10, 0.05, 0.02), no <inertial> ===")
print(f"formula : mass = {mass:.4f} kg, I = {I}")
print(f"MuJoCo  : mass = {m.body('box').mass[0]:.4f} kg, "
      f"I = {m.body('box').inertia}")
assert np.isclose(m.body("box").mass[0], mass)
assert np.allclose(m.body("box").inertia, I)
print("Match. (If you used full lengths with 1/3 you would be 4x too large.)")

# --------------------------------------------------------------------------
# 2. Density per geom: an aluminium link instead of water
# --------------------------------------------------------------------------
xml_al = xml.replace('<geom type="box"', '<geom type="box" density="2700"')
m = mujoco.MjModel.from_xml_string(xml_al)
print(f"\n=== 2. density=\"2700\" (aluminium): mass = "
      f"{m.body('box').mass[0]:.4f} kg ({2700 / rho:.1f}x) ===")

# --------------------------------------------------------------------------
# 3. Solid vs hollow: shellinertia (a thin-walled box from CAD is not solid)
# --------------------------------------------------------------------------
# With shellinertia the density is per unit AREA [kg/m^2]: a 1 mm aluminium
# sheet is 2700 kg/m^3 * 0.001 m = 2.7 kg/m^2. Keeping the default 1000
# would mean a 1 m thick water wall.
xml_shell = xml.replace('<geom type="box"',
                        '<geom type="box" shellinertia="true" density="2.7"')
m = mujoco.MjModel.from_xml_string(xml_shell)
area = 8 * (a * b + b * c + a * c)
print(f"=== 3. shellinertia=\"true\", 1 mm aluminium sheet: mass = "
      f"{m.body('box').mass[0]:.4f} kg (2.7 kg/m^2 x area {area:.4f} m^2) ===")

# --------------------------------------------------------------------------
# 4. Explicit inertial values from CAD override the geoms
# --------------------------------------------------------------------------
xml_cad = f"""<mujoco><worldbody>
  <body name="box"><freejoint/>
    <inertial pos="0.01 0 0" mass="0.35" diaginertia="2.1e-4 8.0e-4 9.5e-4"/>
    <geom type="box" size="{a} {b} {c}"/>
  </body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml_cad)
print("\n=== 4. <inertial mass=... diaginertia=...> (values from CAD) ===")
print(f"m.body_mass[1]    = {m.body_mass[1]}")
print(f"m.body_inertia[1] = {m.body_inertia[1]}")
print(f"m.body_ipos[1]    = {m.body_ipos[1]}  (centre of mass in body frame)")

# --------------------------------------------------------------------------
# 5. Other shapes the compiler handles for you
# --------------------------------------------------------------------------
print("\n=== 5. Inferred mass of other primitives (rho = 1000) ===")
r, h = 0.03, 0.1                     # radius, half-length
shapes = {
    "sphere":   (f'type="sphere" size="{r}"', 4 / 3 * np.pi * r**3),
    "cylinder": (f'type="cylinder" size="{r} {h}"', np.pi * r**2 * 2 * h),
    "capsule":  (f'type="capsule" size="{r} {h}"',
                 np.pi * r**2 * 2 * h + 4 / 3 * np.pi * r**3),
}
for name, (attrs, volume) in shapes.items():
    m = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody><body><freejoint/><geom {attrs}/></body>"
        f"</worldbody></mujoco>")
    print(f"{name:8s} MuJoCo {m.body_mass[1]:.4f} kg, rho*V = "
          f"{rho * volume:.4f} kg")


# ==========================================================================
# Window: same box, four mass models, same torque
# ==========================================================================
TAU = 0.003            # N m about z, applied for PULSE seconds
PULSE = 1.0
T_END = 8.0
CASES = [  # name, geom attributes, explicit inertial, colour
    ("water 1000", "", "", (0.3, 0.6, 0.95)),
    ("aluminium 2700", 'density="2700"', "", (0.7, 0.7, 0.75)),
    ("Al shell 1 mm", 'shellinertia="true" density="2.7"', "",
     (0.95, 0.6, 0.15)),
    ("CAD <inertial>", "",
     '<inertial pos="0.01 0 0" mass="0.35" diaginertia="2.1e-4 8.0e-4 9.5e-4"/>',
     (0.3, 0.75, 0.35)),
]
XS = [-0.75, -0.25, 0.25, 0.75]


def cases_model_xml():
    """The four boxes side by side, as MJCF text (the video adds a sky to it)."""
    bodies = "".join(
        f'<body name="b{i}" pos="{x} 0 0.3"><freejoint/>{inertial}'
        f'<geom type="box" size="{a} {b} {c}" {attrs} '
        f'rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1"/></body>'
        for i, ((_, attrs, inertial, rgb), x) in enumerate(zip(CASES, XS)))
    return f"""
<mujoco>
  <option gravity="0 0 0"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <visual><rgba inertia=".85 .1 .1 .35"/></visual>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="1.2 0.5 0.1" rgba=".9 .9 .9 1"/>
    {bodies}
  </worldbody>
</mujoco>"""


def cases_model():
    """The four boxes, compiled."""
    return mujoco.MjModel.from_xml_string(cases_model_xml())


def show_viewer():
    import mujoco.viewer

    mc = cases_model()
    dc = mujoco.MjData(mc)
    keys = viz.Keys()
    Izz = mc.body_inertia[1:, 2]
    fig = viz.make_figure("spin rate omega_z [rad/s]", [0, T_END], [0, 4],
                          [(c[0], c[3]) for c in CASES],
                          xformat="%.0f", yformat="%.0f", grid=(5, 5))

    def reset():
        mujoco.mj_resetData(mc, dc)
        mujoco.mj_forward(mc, dc)
        viz.clear(fig)

    def tick():
        if dc.time >= T_END:
            return
        dc.xfrc_applied[1:, 5] = TAU if dc.time < PULSE else 0.0
        mujoco.mj_step(mc, dc)
        if round(dc.time / mc.opt.timestep) % 20 == 0:
            for i in range(len(CASES)):
                viz.add_point(fig, i, dc.time, dc.qvel[6 * i + 5])

    def panel():
        labels = ["same box 0.2 x 0.1 x 0.04 m", ""]
        values = ["mass,  I_zz (MuJoCo) vs 1/3 m (a^2 + b^2),  "
                  "omega = tau t / I_zz vs simulated", ""]
        for i, (name, attrs, inertial, _) in enumerate(CASES):
            mass = mc.body_mass[i + 1]
            if inertial:
                formula = "from CAD"
            elif "shell" in attrs:
                formula = "(hollow)"
            else:
                formula = f"{mass / 3 * (a**2 + b**2):.3e}"
            labels.append(name)
            values.append(f"{mass:.4f} kg,  I_zz {Izz[i]:.3e} vs {formula},  "
                          f"omega {TAU * PULSE / Izz[i]:.3f} vs "
                          f"{dc.qvel[6 * i + 5]:.3f} rad/s")
        labels += ["", "torque"]
        values += ["", f"{TAU} N m about z for {PULSE:g} s"
                   f" ({'on' if dc.time < PULSE else 'off'})"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for (name, *_), x in zip(CASES, XS):
            viz.add_label(scn, [x - 0.08, -0.25, 0.3], name)

    per_frame = 8
    frame_dt = per_frame * mc.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(mc, dc, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.2, -40, 90
        v.cam.lookat[:] = [0, 0, 0.45]
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = True
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.ticks(per_frame)):
                tick()
            with v.lock():
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, reset_text="start again",
                                 extra=[("time", f"{dc.time:.2f} s"),
                                        ("red boxes", "inertia boxes "
                                         "(Rendering > Inertia)")])),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def inertia_video(seconds: float = 6.0):
    """The video on slide 13: the four boxes of the viewer get the same torque
    for 1 s; the one with the smallest I_zz spins fastest. Saved to
    outputs/inertia_spin.mp4."""
    from pathlib import Path
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    spec = mujoco.MjSpec.from_string(cases_model_xml())
    viz.studio(spec)
    for g in spec.geoms:                      # a larger floor for the wide video frame
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.size = [4, 4, 0.1]
    mc = spec.compile()
    dc = mujoco.MjData(mc)
    mujoco.mj_forward(mc, dc)
    Izz = mc.body_inertia[1:, 2]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.27]
    cam.distance, cam.azimuth, cam.elevation = 1.55, 90, -30
    big, mid, small = viz.font(26, bold=True), viz.font(22), viz.font(21)

    def advance(t):
        while dc.time < t - 1e-9:
            dc.xfrc_applied[1:, 5] = TAU if dc.time < PULSE else 0.0
            mujoco.mj_step(mc, dc)

    def overlay(draw, scn):
        for i, ((name, *_), x) in enumerate(zip(CASES, XS)):
            u, v = viz.project(scn, [x, 0.1, 0.42], 1280, 720)
            viz.text(draw, (u, v), name, big, anchor="ms", box=False)
            u, v = viz.project(scn, [x, -0.14, 0.3], 1280, 720)
            viz.text(draw, (u, v), f"{mc.body_mass[i + 1]:.3f} kg", mid, anchor="mt")
            viz.text(draw, (u, v + 34), f"I_zz {Izz[i]:.5f} kg·m²", mid, anchor="mt")
            viz.text(draw, (u, v + 68), f"ω = {dc.qvel[6 * i + 5]:.2f} rad/s", big, fill=(46, 78, 63), anchor="mt")
        on = "on" if dc.time < PULSE else "off"
        viz.text(draw, (24, 24), f"t = {dc.time:.2f} s   same box, same torque: {TAU} N m about z for {PULSE:g} s "
                 f"({on})   no gravity", small, fill=(70, 70, 70), box=False)

    viz.record(mc, dc, advance, seconds, cam, out / "inertia_spin.mp4", overlay=overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no window")
    args = parser.parse_args()
    inertia_video()
    if not args.no_window:
        print("\nOpening the viewer: same torque, four mass models.")
        show_viewer()
