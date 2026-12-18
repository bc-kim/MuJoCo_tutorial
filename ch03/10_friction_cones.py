"""Lecture 3, slides 40-41 and slide 44 experiment 3: friction cones and grasping.

A two-finger gripper squeezes a 0.3 kg cylinder with 5 N per finger
(demo_scene.xml). Friction 1 can hold up to 10 N, far more than the 2.9 N
weight, yet soft contact lets the cylinder creep slowly down. We measure the
slip over 5 s for:

  pyramidal (default)   elliptic   elliptic + impratio 10   + noslip_iterations
  and the full slide-41 settings.

Part 1 also loads the slide-41 MJCF snippet and prints what MuJoCo parsed.

After the terminal output, a viewer runs the six grasps side by side (the
table and the stack are hidden), with contact points and forces, a live slip
plot and the slip of each cylinder in the panel. Close it to see the plot
window (also saved to outputs/).

It also writes outputs/grasp_creep.mp4, the video on slide 40 (no window needed).

Run:   python 10_friction_cones.py
       python 10_friction_cones.py --no-window   (terminal output only)
macOS: mjpython 10_friction_cones.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# Slide 41, as a complete model file (one box on a plane, to have something
# to compile). solimp with 3 numbers is allowed: midpoint and power keep
# their defaults (0.5, 2).
SLIDE19 = """
<mujoco>
  <option timestep="0.002" integrator="implicitfast"
          solver="Newton" iterations="100" tolerance="1e-8"
          cone="elliptic" impratio="10"/>

  <default>
    <geom solref="0.01 1" solimp="0.95 0.99 0.001"
          friction="1 0.01 0.001" condim="4"/>
  </default>

  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
  </worldbody>
</mujoco>"""


def run_grasp(setup, t_end=5.0):
    """Simulate the grasp with the settings applied by `setup(m)`."""
    m = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
    setup(m)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
    cyl = m.body("cylinder").id
    mujoco.mj_forward(m, d)
    z0 = d.xpos[cyl][2]                             # 0.7 m at the start
    ts, slip = [], []
    while d.time < t_end:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        slip.append((z0 - d.xpos[cyl][2]) * 1000)
    return np.array(ts), np.array(slip)


def pyramidal(m):
    pass                                            # demo_scene defaults


def elliptic(m):
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC


def elliptic_impratio(m):
    elliptic(m)
    m.opt.impratio = 10


def elliptic_impratio_noslip(m):
    elliptic_impratio(m)
    m.opt.noslip_iterations = 3


def pyramidal_impratio(m):
    m.opt.impratio = 10                             # not recommended (docs)


def slide19(m):
    """All slide-41 settings, applied to every geom of the scene."""
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    elliptic_impratio(m)
    m.geom_solref[:] = [0.01, 1]
    m.geom_solimp[:, :3] = [0.95, 0.99, 0.001]
    m.geom_friction[:] = [1, 0.01, 0.001]
    m.geom_condim[:] = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are default
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Slide 41 snippet
    # ----------------------------------------------------------------------
    print("=== Slide 41: what MuJoCo parsed ===")
    m = mujoco.MjModel.from_xml_string(SLIDE19)
    o = m.opt
    print(f"timestep {o.timestep}, integrator {mujoco.mjtIntegrator(o.integrator).name},"
          f" solver {mujoco.mjtSolver(o.solver).name}, iterations {o.iterations},"
          f" tolerance {o.tolerance}")
    print(f"cone {mujoco.mjtCone(o.cone).name}, impratio {o.impratio}")
    print(f"box geom: solref {m.geom_solref[1]}, solimp {m.geom_solimp[1]},"
          f" friction {m.geom_friction[1]}, condim {m.geom_condim[1]}")
    default = mujoco.MjModel.from_xml_string("<mujoco/>").opt
    print(f"MuJoCo defaults: solver {mujoco.mjtSolver(default.solver).name},"
          f" iterations {default.iterations}, tolerance {default.tolerance}"
          " (as the slide notes say)")

    # ----------------------------------------------------------------------
    # 2. Experiment 3: creep out of the grasp
    # ----------------------------------------------------------------------
    print("\n=== Experiment 3: cylinder held by 2 x 5 N, slip after 5 s ===")
    cases = [("pyramidal (default)", pyramidal),
             ("pyramidal + impratio 10", pyramidal_impratio),
             ("elliptic", elliptic),
             ("elliptic + impratio 10", elliptic_impratio),
             ("elliptic + impratio 10 + noslip 3", elliptic_impratio_noslip),
             ("all slide-41 settings", slide19)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, setup in cases:
        t, slip = run_grasp(setup)
        rate = (slip[-1] - slip[len(slip) // 2]) / (t[-1] - t[len(t) // 2])
        print(f"{label:34}: slipped {slip[-1]:6.2f} mm, creep rate {rate:6.3f} mm/s")
        ax.plot(t, slip, label=label)
    print("Elliptic cones with impratio 10 cut the creep ~20x; noslip removes it"
          " almost completely.")
    ax.set(xlabel="time [s]", ylabel="cylinder slip [mm]",
           title="Creep out of a two-finger grasp (5 N per finger)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "grasp_creep.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    grasp_video()
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(cases, args.speed)
        plt.show()


# ==========================================================================
# Viewer: the six grasps side by side
# ==========================================================================
COLORS = [(0.9, 0.3, 0.3), (0.9, 0.6, 0.2), (0.9, 0.9, 0.3), (0.3, 0.8, 0.3),
          (0.3, 0.6, 1.0), (0.8, 0.4, 0.9)]
T_END = 5.0


def show_viewer(cases, speed):
    import viewer_tools as vt

    worlds = []
    for i, ((label, setup), rgb) in enumerate(zip(cases, COLORS)):
        mw = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
        setup(mw)
        # Only the gripper and the cylinder matter here: hide the table and
        # the stack (geom group 5 is not drawn). They still simulate.
        for name in ["table", "box1", "box2", "box3"]:
            mw.geom_group[mw.geom(name).id] = 5
        mw.geom_rgba[mw.geom("cylinder").id, :3] = rgb
        w = vt.World(mw, label, offset=(0, 0.32 * (i - 2.5), 0),
                     key=mw.key("grasp").id, hide_planes=True)
        worlds.append(w)
    stage = vt.stage_model(size=(1.0, 1.5), center=(0.7, 0))
    ds = mujoco.MjData(stage)
    clock = {"t": 0.0}
    fig = vt.make_figure("cylinder slip [mm]", [0, T_END], [0, 60],
                         [(w.name, COLORS[i]) for i, w in enumerate(worlds)],
                         yformat="%.0f")

    def slip(w):
        return (0.7 - w.d.body("cylinder").xpos[2]) * 1000

    def reset():
        for w in worlds:
            w.reset()
        clock["t"] = 0.0
        vt.clear_figure(fig)

    def advance(dt):
        if clock["t"] >= T_END:
            return
        clock["t"] = min(clock["t"] + dt, T_END)
        for i, w in enumerate(worlds):
            w.advance_to(clock["t"])
            vt.add_point(fig, i, w.t, slip(w))

    def draw(scn, opt, pert):
        for i, w in enumerate(worlds):
            start = scn.ngeom
            w.draw(scn, opt, pert)
            for g in range(start, scn.ngeom):   # hide the hidden stack's contacts
                geom = scn.geoms[g]
                if geom.category == mujoco.mjtCatBit.mjCAT_DECOR and geom.pos[0] < 0.4:
                    geom.rgba[3] = 0
            p = w.d.body("cylinder").xpos
            vt.add_label(scn, [p[0], p[1] - 0.05, 0.53 - 0.05 * (i % 2)],
                         f"{i + 1}: {slip(w):.2f} mm")

    def panel():
        left = [f"t = {clock['t']:.2f} s of {T_END:g}"]
        right = ["slip"]
        for i, w in enumerate(worlds):
            left.append(f"{i + 1}: {w.name}")
            right.append(f"{slip(w):6.2f} mm")
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.002), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel())],
                  figures=lambda: [fig],
                  cam=dict(distance=1.9, elevation=-8, azimuth=180,
                           lookat=[0.7, 0, 0.62]),
                  contacts=True, speed=speed, single_help="+2 ms (when paused)",
                  status=lambda: "finished: Backspace to replay"
                  if clock["t"] >= T_END else None)


def grasp_video(seconds: float = 5.0):
    """The video on slide 40: the cylinder held by 2 x 5 N with four cone
    settings, close up, in real time. Gold bar: where the cylinder's bottom
    started. Saved to outputs/grasp_creep.mp4."""
    import viewer_tools as vt

    lanes = []
    for title, setup in [("pyramidal", pyramidal), ("elliptic", elliptic),
                         ("+ impratio 10", elliptic_impratio), ("+ noslip 3", elliptic_impratio_noslip)]:
        spec = mujoco.MjSpec.from_file(str(HERE / "demo_scene.xml"))
        vt.studio(spec)
        m = spec.compile()
        setup(m)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
        mujoco.mj_forward(m, d)
        cyl = m.body("cylinder").id
        z0 = d.xpos[cyl][2]

        def advance(t, m=m, d=d):
            while d.time < t - 1e-9:
                mujoco.mj_step(m, d)

        def decorate(scn, z0=z0):
            vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.001, 0.05, 0.0008], [0.66, 0, z0 - 0.05],
                        (0.95, 0.7, 0.1, 1))

        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.7, 0, 0.665]
        cam.distance, cam.azimuth, cam.elevation = 0.32, 0, -6
        lanes.append(dict(title=title, m=m, d=d, advance=advance, cam=cam, decorate=decorate,
                          value=lambda d=d, cyl=cyl, z0=z0: f"slip {(z0 - d.xpos[cyl][2]) * 1e3:6.2f} mm"))
    vt.lanes_video(OUT / "grasp_creep.mp4", lanes, seconds,
                   footer="5 N per finger;  + = elliptic with these settings;  gold: start;  real time")


if __name__ == "__main__":
    main()
