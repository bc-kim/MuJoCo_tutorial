"""Lecture 3, slide 39: friction, condim and the friction triple.

  condim 1  normal force only          a box slides down a gentle slope
  condim 3  + sliding friction         the box stays put; but a spinning ball
                                       never stops spinning
  condim 4  + torsional friction       the spinning ball stops
  condim 6  + rolling friction         a rolling ball stops

Also checked:
  - the combination rule: larger friction and larger condim win (default
    option fricmix="max"; MuJoCo 4 adds "geometric" and "min"), unless one
    geom has a higher priority,
  - constraint rows per contact for each condim and cone (solver work).

After the terminal output, a viewer runs the three condim experiments side
by side: boxes on the slope (condim 1 slides, condim 3 holds), balls spinning
in place (condim 4 stops them), and balls rolling (condim 6 with a larger
rolling coefficient stops them). Plots show spin and rolling speed live.

It also writes outputs/condim.mp4, the video on slide 39 (no window needed).

Run:   python 09_friction_condim.py
       python 09_friction_condim.py --no-window   (terminal output only)
macOS: mjpython 09_friction_condim.py
"""

import argparse

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

SCENE = """
<mujoco>
  <option cone="{cone}" fricmix="{fricmix}"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" euler="0 {tilt} 0"
          condim="{condim}" friction="{friction}"/>
    <body name="obj" pos="0 0 {z0}">
      <freejoint/>
      <geom name="obj" type="{otype}" size="{size}" mass="1" condim="1"
            friction="0.3 0.005 0.0001" priority="{prio}"/>
    </body>
  </worldbody>
</mujoco>"""


def make(condim, otype="box", size="0.05 0.05 0.05", z0=0.05, tilt=0,
         friction="1 0.005 0.0001", cone="pyramidal", fricmix="max", prio=0):
    xml = SCENE.format(condim=condim, otype=otype, size=size, z0=z0, tilt=tilt,
                       friction=friction, cone=cone, fricmix=fricmix, prio=prio)
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


# The object's own geom has condim 1 and friction 0.3, the ground sets the
# rest. Because the larger condim and the larger friction win, the ground
# decides in all experiments below.

# --------------------------------------------------------------------------
# 1. condim 1 vs 3: a box on a 20 degree slope (tan 20 deg = 0.36 < mu = 1)
# --------------------------------------------------------------------------
print("=== condim 1 vs 3: box on a 20 deg slope, 1 s ===")
for condim, cone in [(1, "pyramidal"), (3, "pyramidal"), (3, "elliptic")]:
    # Tilt the plane and place the box resting on it.
    tilt = 20
    m, d = make(condim, tilt=tilt, cone=cone)
    a = np.radians(tilt)
    d.qpos[:3] = [0.05 * np.sin(a), 0, 0.05 * np.cos(a)]
    d.qpos[3:7] = [np.cos(a / 2), 0, np.sin(a / 2), 0]
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim} ({cone:9}): slid {np.linalg.norm(d.qpos[:2]) * 1000:7.1f} mm"
          f", speed at 1 s {np.linalg.norm(d.qvel[:3]) * 1000:6.2f} mm/s")
print("With friction the box holds, but soft friction still lets it creep"
      " slowly: see slide 40 and 10_friction_cones.py.")

# --------------------------------------------------------------------------
# 2. condim 3 vs 4: a ball spinning about the vertical axis
# --------------------------------------------------------------------------
print("\n=== condim 3 vs 4: ball (r = 5 cm) spinning at 20 rad/s about z ===")
for condim in [3, 4]:
    m, d = make(condim, otype="sphere", size="0.05", z0=0.05)
    d.qvel[5] = 20.0
    while d.time < 2.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim}: spin after 2 s = {d.qvel[5]:5.2f} rad/s")
# Torsional friction torque = mu_torsion * N, with mu_torsion in metres.
# Expected stop time: w0 * I / (mu_t * m * g) with I = 2/5 m r^2
print(f"         expected stop time with condim 4: "
      f"{20 * 0.4 * 0.05 ** 2 / (0.005 * 9.81):.2f} s")

# --------------------------------------------------------------------------
# 3. condim 3 vs 6: a ball rolling at 1 m/s
# --------------------------------------------------------------------------
print("\n=== condim 3 vs 6: ball rolling at 1 m/s, 3 s ===")
for condim, rolling in [(3, 0.0001), (6, 0.0001), (6, 0.002)]:
    m, d = make(condim, otype="sphere", size="0.05", z0=0.05,
                friction=f"1 0.005 {rolling}")
    d.qvel[0] = 1.0                 # forward speed
    d.qvel[4] = 1.0 / 0.05          # matching spin about y: pure rolling
    while d.time < 3.0:
        mujoco.mj_step(m, d)
    print(f"condim {condim}, rolling {rolling}: speed after 3 s = {d.qvel[0]:.3f} m/s")
print("The default rolling coefficient (1e-4 m) is tiny: it barely slows the ball.")

# --------------------------------------------------------------------------
# 4. Combination rule
# --------------------------------------------------------------------------
print("\n=== Combining two geoms: ground friction 1.0 / condim 3, object 0.3 / condim 1 ===")
for fricmix, prio in [("max", 0), ("geometric", 0), ("min", 0), ("max", 1)]:
    m, d = make(3, fricmix=fricmix, prio=prio, z0=0.0499)
    mujoco.mj_forward(m, d)
    c = d.contact[0]
    print(f"fricmix={fricmix:9} object priority={prio}: contact friction "
          f"{c.friction[0]:.3f}, condim {c.dim}")
print("Default (max): the larger friction and the larger condim win."
      " priority=1 on the object makes its values win outright.")

# --------------------------------------------------------------------------
# 5. Rows per contact: higher condim means more solver work
# --------------------------------------------------------------------------
print("\n=== Constraint rows for one sphere contact ===")
nrows = {}
for cone in ["pyramidal", "elliptic"]:
    rows = []
    for condim in [1, 3, 4, 6]:
        m, d = make(condim, otype="sphere", size="0.05", z0=0.0499, cone=cone)
        mujoco.mj_forward(m, d)
        nrows[(cone, condim)] = d.nefc
        rows.append(f"condim {condim}: {d.nefc:2d}")
    print(f"{cone:9}: " + ", ".join(rows))
print("Pyramidal: 2*(condim-1) rows (1 for condim 1); elliptic: condim rows.")


# ==========================================================================
# Viewer: the three condim experiments side by side
# ==========================================================================
TILT = 20
T_END = 3.0


def show_viewer(speed):
    import viewer_tools as vt

    a = np.radians(TILT)

    def on_slope(w):
        w.d.qpos[:3] = w.offset + [0.05 * np.sin(a), 0, 0.05 * np.cos(a)]
        w.d.qpos[3:7] = [np.cos(a / 2), 0, np.sin(a / 2), 0]

    def spinning(w):
        w.d.qvel[5] = 20.0

    def rolling(w):
        w.d.qvel[0] = 1.0
        w.d.qvel[4] = 1.0 / 0.05

    # (label, make() arguments, init, offset, t_end, what to measure)
    setups = [
        ("slope, condim 1", dict(condim=1, tilt=TILT), on_slope,
         (-0.2, 2.4, 0.6), 1.0, "slide"),
        ("slope, condim 3", dict(condim=3, tilt=TILT), on_slope,
         (-0.2, 3.0, 0.6), 1.0, "slide"),
        ("spin, condim 3", dict(condim=3, otype="sphere", size="0.05", z0=0.05),
         spinning, (-1.8, 0.6, 0), T_END, "spin"),
        ("spin, condim 4", dict(condim=4, otype="sphere", size="0.05", z0=0.05),
         spinning, (-0.4, 0.6, 0), T_END, "spin"),
        ("roll, condim 3", dict(condim=3, otype="sphere", size="0.05", z0=0.05),
         rolling, (-2.0, 1.1, 0), T_END, "roll"),
        ("roll, condim 6", dict(condim=6, otype="sphere", size="0.05", z0=0.05),
         rolling, (-2.0, 1.45, 0), T_END, "roll"),
        ("roll, condim 6, rolling 0.002",
         dict(condim=6, otype="sphere", size="0.05", z0=0.05,
              friction="1 0.005 0.002"), rolling, (-2.0, 1.8, 0), T_END, "roll"),
    ]
    colors = [(0.9, 0.3, 0.3), (0.3, 0.8, 0.3), (0.9, 0.6, 0.2), (0.3, 0.6, 1.0),
              (0.9, 0.6, 0.2), (0.3, 0.6, 1.0), (0.8, 0.4, 0.9)]
    worlds = []
    for (label, kw, init, off, t_end, kind), rgb in zip(setups, colors):
        mw, _ = make(**kw)
        slope = kind == "slide"
        # Planes are hidden (and the tilted one drawn as a thin board below).
        w = vt.World(mw, label, offset=off, rgb=rgb, init=init,
                     hide_planes=True)
        w.t_end, w.kind = t_end, kind
        worlds.append(w)
    stage = vt.stage_model(size=(2.6, 2.0), center=(0, 1.4))
    ds = mujoco.MjData(stage)
    clock = {"t": 0.0}
    spin_w = [w for w in worlds if w.kind == "spin"]
    roll_w = [w for w in worlds if w.kind == "roll"]
    fig_spin = vt.make_figure("spin about z [rad/s]", [0, T_END], [0, 21],
                              [(w.name, w.rgb) for w in spin_w], yformat="%.0f")
    fig_roll = vt.make_figure("rolling speed [m/s]", [0, T_END], [0, 1.05],
                              [(w.name, w.rgb) for w in roll_w])

    def reset():
        for w in worlds:
            w.reset()
            w.start = w.d.qpos[:3].copy()
        clock["t"] = 0.0
        vt.clear_figure(fig_spin)
        vt.clear_figure(fig_roll)

    def advance(dt):
        clock["t"] = min(clock["t"] + dt, T_END)
        for w in worlds:
            w.advance_to(min(clock["t"], w.t_end))
        t = clock["t"]
        for i, w in enumerate(spin_w):
            vt.add_point(fig_spin, i, t, w.d.qvel[5])
        for i, w in enumerate(roll_w):
            vt.add_point(fig_roll, i, t, w.d.qvel[0])

    def measure(w):
        if w.kind == "slide":
            dist = np.linalg.norm(w.d.qpos[:3] - w.start) * 1000
            return f"slid {dist:.1f} mm"
        if w.kind == "spin":
            return f"{w.d.qvel[5]:.2f} rad/s"
        return f"{w.d.qvel[0]:.3f} m/s"

    def draw(scn, opt, pert):
        for w in worlds:
            w.draw(scn, opt, pert, tint=(*w.rgb, 1))
            if w.kind == "slide":         # a 3 m board under the box
                R = w.d.geom_xmat[0].reshape(3, 3)   # R[:, 0] points downhill
                vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [1.5, 0.2, 0.01],
                            w.d.geom_xpos[0] + 0.9 * R[:, 0] - 0.01 * R[:, 2],
                            (0.6, 0.55, 0.45, 1), mat=R.flatten())
            else:         # three dots on the ball: see it turn
                p, R = w.d.xpos[1], w.d.xmat[1].reshape(3, 3)
                for axis in ([0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]):
                    vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE,
                                [0.012, 0, 0], p + R @ axis, (1, 1, 1, 1))
            vt.add_label(scn, w.d.xpos[1] + [-0.1, 0, 0.1],
                         f"{w.name}: {measure(w)}")

    def panel():
        left = ["t", "slope", "spin", "roll"]
        right = [f"{clock['t']:.2f} s",
                 f"{TILT} deg, mu = 1, stops after 1 s",
                 "20 rad/s, predicted stop 0.41 s (condim 4)",
                 "1 m/s, rolling coefficient 1e-4 or 0.002"]
        return "\n".join(left), "\n".join(right)

    def rows_panel():
        left = ["rows per contact", "pyramidal", "elliptic"]
        right = ["condim 1  3  4  6"] + [
            "         " + "  ".join(f"{nrows[(c, k)]}" for k in [1, 3, 4, 6])
            for c in ["pyramidal", "elliptic"]]
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.002), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel()),
                                  (vt.GRID.mjGRID_TOPRIGHT, *rows_panel())],
                  figures=lambda: [fig_spin, fig_roll],
                  cam=dict(distance=5.2, elevation=-38, azimuth=90,
                           lookat=[0.1, 1.75, 0.2]),
                  contacts=True, speed=speed, single_help="+2 ms (when paused)",
                  status=lambda: "finished: Backspace to replay"
                  if clock["t"] >= T_END else None)


def condim_video(seconds: float = 3.0):
    """The video on slide 39: the slope (condim 1 slides, condim 3 holds) and
    the spinning ball (condim 3 keeps spinning, condim 4 stops it), as in the
    viewer, each in its own tile. Saved to outputs/condim.mp4."""
    from pathlib import Path
    import viewer_tools as vt

    a = np.radians(TILT)
    setups = [("slope 20°, condim 1", dict(condim=1, tilt=TILT), "slide"),
              ("slope 20°, condim 3", dict(condim=3, tilt=TILT), "slide"),
              ("spin 20 rad/s, condim 3", dict(condim=3, otype="sphere", size="0.05", z0=0.05), "spin"),
              ("spin 20 rad/s, condim 4", dict(condim=4, otype="sphere", size="0.05", z0=0.05), "spin")]
    lanes = []
    for title, kw, kind in setups:
        args_ = dict(otype="box", size="0.05 0.05 0.05", z0=0.05, tilt=0, friction="1 0.005 0.0001",
                     cone="pyramidal", fricmix="max", prio=0)
        args_.update(kw)
        spec = mujoco.MjSpec.from_string(SCENE.format(**args_))
        vt.studio(spec)
        spec.geom("ground").rgba = [0.85, 0.85, 0.85, 1]
        spec.geom("obj").rgba = [0.85, 0.35, 0.25, 1]
        m = spec.compile()
        d = mujoco.MjData(m)
        if kind == "slide":
            d.qpos[:3] = [0.05 * np.sin(a), 0, 0.05 * np.cos(a)]
            d.qpos[3:7] = [np.cos(a / 2), 0, np.sin(a / 2), 0]
        else:
            d.qvel[5] = 20.0
        mujoco.mj_forward(m, d)
        start = d.qpos[:3].copy()
        t_end = 1.0 if kind == "slide" else seconds    # the slope runs 1 s, as above

        def advance(t, m=m, d=d, t_end=t_end):
            while d.time < min(t, t_end) - 1e-9:
                mujoco.mj_step(m, d)

        cam = mujoco.MjvCamera()
        if kind == "slide":
            cam.lookat[:] = [0.5, 0, -0.15]
            cam.distance, cam.azimuth, cam.elevation = 1.6, 90, -16
            value = (lambda d=d, s0=start: f"slid {np.linalg.norm(d.qpos[:3] - s0) * 1e3:7.1f} mm")
        else:
            cam.lookat[:] = [0, 0, 0.05]
            cam.distance, cam.azimuth, cam.elevation = 0.45, 90, -40
            value = (lambda d=d: f"spin {d.qvel[5]:5.2f} rad/s")

        def decorate(scn, d=d, kind=kind):              # three dots: see the ball turn
            if kind == "spin":
                p, R = d.xpos[1], d.xmat[1].reshape(3, 3)
                for axis in ([0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]):
                    vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], p + R @ axis, (1, 1, 1, 1))

        lanes.append(dict(title=title, m=m, d=d, advance=advance, cam=cam, value=value, decorate=decorate))
    vt.lanes_video(Path(__file__).parent / "outputs" / "condim.mp4", lanes, seconds,
                   footer="real time", grid=True)


condim_video()


if not args.no_window:
    print("\nOpening the viewer: the condim experiments side by side.")
    show_viewer(args.speed)
