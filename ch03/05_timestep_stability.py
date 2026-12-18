"""Lecture 3, slides 27 and 29: how large the time step can be.

Slide 27 example: a 10 g part on a spring with k = 1e4 N/m.
    omega = sqrt(k / m) = 1000 rad/s, and semi-implicit Euler is stable only
    while h * omega < 2, so h must stay below 2 ms.

Part 1  sweep h around 2 ms with every integrator and watch the amplitude.
Part 2  the halving test (rule of thumb) on the falling box from Lecture 1.
Part 3  slide 29: set timestep and integrator in MJCF and from Python, and
        measure the real-time factor as h shrinks.

After the terminal output, a viewer shows six copies of the spring side by
side in slow motion (1/100 of real time; the motion is drawn 100x larger):
Euler at h = 1.9, 2.0 and 2.1 ms, and implicitfast, RK4 and discrete at
2.1 ms. You see one stay bounded, one grow slowly and the others blow up (they
are frozen and marked when MuJoCo detects the divergence). Close it to see the
plot window (also saved to outputs/).

Run:   python 05_timestep_stability.py
       python 05_timestep_stability.py --no-window   (terminal output only)
       python 05_timestep_stability.py --speed 0.03  (faster slow motion)
macOS: mjpython 05_timestep_stability.py
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# Slide 29, left: the option element in the MJCF file. The spring is a slide
# joint with stiffness k; gravity is off so only the spring acts.
SPRING_XML = """
<mujoco>
  <option timestep="0.002" integrator="Euler" gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint name="x" type="slide" axis="1 0 0" stiffness="1e4"/>
      <geom type="sphere" size="0.01" mass="0.01"/>
    </body>
  </worldbody>
</mujoco>"""

INTEGRATORS = {
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
    "discrete": mujoco.mjtIntegrator.mjINT_DISCRETE,
}
X0 = 1e-3          # initial stretch of the spring [m]
T_END = 0.2        # 200 periods of 2*pi/1000 s ~ 32 oscillations


def run_spring(h, integrator):
    """Return t, x and the time of blow-up (or None)."""
    m = mujoco.MjModel.from_xml_string(SPRING_XML)
    m.opt.timestep = h                       # slide 29, right: from Python
    m.opt.integrator = integrator
    d = mujoco.MjData(m)
    d.qpos[0] = X0
    ts, xs = [0.0], [X0]
    while d.time < T_END - 1e-12:
        mujoco.mj_step(m, d)
        # MuJoCo resets the state when it detects a blow-up (NaN or |qacc|
        # above 1e10) and counts a warning. Stop there.
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return np.array(ts), np.array(xs), ts[-1] + h   # (reset clears d.time)
        ts.append(d.time)
        xs.append(d.qpos[0])
    return np.array(ts), np.array(xs), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output only, no windows")
    parser.add_argument("--speed", type=float, default=0.01,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are default
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_string(SPRING_XML)
    k, mass = m.jnt_stiffness[0], m.body_mass[1]
    omega = np.sqrt(k / mass)
    print(f"k = {k:g} N/m, m = {mass:g} kg -> omega = {omega:.0f} rad/s, "
          f"stability bound h < 2/omega = {2 / omega * 1e3:.2f} ms")

    # ----------------------------------------------------------------------
    # 1. Sweep h with every integrator
    # ----------------------------------------------------------------------
    print("\n=== 1. |x| / x0 at the end of 0.2 s (or the time it diverged) ===")
    print("(MuJoCo prints a 'Nan, Inf or huge value in QACC' warning for each divergence.)")
    steps = [0.001, 0.0019, 0.002, 0.0021, 0.0028, 0.003, 0.01]
    print(f"{'h [ms]':>7} {'h*omega':>8} | " + " | ".join(f"{n:>15}" for n in INTEGRATORS))
    traces = {}
    for h in steps:
        cells = []
        for name, integ in INTEGRATORS.items():
            t, x, blow = run_spring(h, integ)
            traces[(name, h)] = (t, x)
            if blow is not None:
                cells.append(f"{'diverged ' + f'{blow * 1e3:.0f} ms':>15}")
            else:
                # the amplitude at the end tells growth / decay apart
                cells.append(f"{np.abs(x[-20:]).max() / X0:15.3g}")
        print(f"{h * 1e3:7.1f} {h * omega:8.2f} | " + " | ".join(cells))
    print("Euler: bounded below h*omega = 2, grows linearly at exactly 2 (the"
          " default 2 ms!), blows up above.")
    print("implicitfast: same bound. It treats damping implicitly, not stiffness.")
    print("RK4: stable up to h*omega ~ 2.8, but loses energy (amplitude decays).")
    print("discrete (MuJoCo 4): implicit in position, stable at any h, but"
          " strongly damped when h*omega is not small.")

    # ----------------------------------------------------------------------
    # 2. The halving test, on the Lecture 1 falling box
    # ----------------------------------------------------------------------
    print("\n=== 2. Halving test: falling box (8 kg, dropped from 1 m) ===")
    print(f"{'h [ms]':>7} {'max sink [mm]':>14} {'rest sink [mm]':>15} {'steps':>7}")
    prev = None
    halving = []
    for h in [0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025]:
        mb = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mb.opt.timestep = h
        db = mujoco.MjData(mb)
        zmin, n = 1.0, 0
        while db.time < 1.5:
            mujoco.mj_step(mb, db)
            zmin = min(zmin, db.qpos[2])
            n += 1
        sink = (0.1 - zmin) * 1e3
        halving.append((h, sink))
        change = "" if prev is None else f"   change {sink - prev:+.2f} mm"
        print(f"{h * 1e3:7.2f} {sink:14.2f} {(0.1 - db.qpos[2]) * 1e3:15.3f} {n:7d}{change}")
        prev = sink
    print("The peak sink keeps changing while the step is too coarse for the")
    print("impact; once halving no longer changes it, h is small enough.")

    # ----------------------------------------------------------------------
    # 3. Real-time factor against h (slide 29, bottom line)
    # ----------------------------------------------------------------------
    print("\n=== 3. Real-time factor of the falling box (noisy: shared CPU) ===")
    for h in [0.004, 0.002, 0.001, 0.0005]:
        mb = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mb.opt.timestep = h
        mb.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        db = mujoco.MjData(mb)
        start = time.perf_counter()
        while db.time < 5.0:
            mujoco.mj_step(mb, db)
        print(f"h = {h * 1e3:5.2f} ms: {db.time / (time.perf_counter() - start):8.0f} x real time")
    print("Half the step, twice the steps per simulated second, half the speed.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for h, style in [(0.0019, "-"), (0.002, "-"), (0.0021, "-")]:
        t, x = traces[("Euler", h)]
        axes[0].plot(t * 1e3, x / X0, style, lw=0.8, label=f"h = {h * 1e3:.1f} ms")
    axes[0].set(xlabel="time [ms]", ylabel="x / x0", ylim=(-60, 60),
                title="Euler, 10 g on k = 1e4 N/m (h*omega near 2)")
    axes[0].legend()
    for name in INTEGRATORS:
        t, x = traces[(name, 0.0019)]
        axes[1].plot(t * 1e3, x / X0, lw=0.8, label=name)
    axes[1].set(xlabel="time [ms]", ylabel="x / x0", xlim=(0, 60),
                title="h = 1.9 ms: all four integrators")
    axes[1].legend()
    hs, sinks = zip(*halving)
    axes[2].semilogx(np.array(hs) * 1e3, sinks, "o-")
    axes[2].invert_xaxis()
    axes[2].set_xticks([8, 4, 2, 1, 0.5, 0.25], labels=["8", "4", "2", "1", "0.5", "0.25"])
    axes[2].minorticks_off()
    axes[2].set(xlabel="h [ms] (halved each time)", ylabel="peak sink [mm]",
                title="Halving test: falling box impact")
    fig.tight_layout()
    png = OUT / "timestep_stability.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: six springs side by side, in slow motion
# ==========================================================================
ROWS = [  # integrator, h, colour
    ("Euler", 0.0019, (0.3, 0.8, 0.3)),
    ("Euler", 0.0020, (0.9, 0.8, 0.2)),
    ("Euler", 0.0021, (0.9, 0.3, 0.3)),
    ("implicitfast", 0.0021, (0.9, 0.5, 0.9)),
    ("RK4", 0.0021, (0.3, 0.6, 1.0)),
    ("discrete", 0.0021, (0.6, 0.9, 0.9)),
]
SCALE = 100.0        # 1 mm of spring stretch is drawn as 10 cm
X_MAX = 0.45         # drawn displacement is clipped here [m]
DY = 0.18            # distance between rows [m]


def show_viewer(speed):
    import viewer_tools as vt

    worlds = []
    for i, (name, h, rgb) in enumerate(ROWS):
        mw = mujoco.MjModel.from_xml_string(SPRING_XML)
        mw.opt.timestep = h
        mw.opt.integrator = INTEGRATORS[name]

        def init(w):
            w.d.qpos[0] = X0
        w = vt.World(mw, f"{name}, h = {h * 1e3:.1f} ms", rgb=rgb, init=init,
                     blowup=1e3)
        w.y = (len(ROWS) - 1 - i) * DY
        w.amp = X0
        worlds.append(w)
    omega = 1000.0
    stage = vt.stage_model(size=(1.5, 1.0), center=(0, 0.5), z=-0.05)
    ds = mujoco.MjData(stage)
    clock = {"t": 0.0}
    # x / x0 for four of the rows, and the size of the swing (log scale)
    # for all six: flat = bounded, rising = growing, steep = blowing up.
    X_ROWS = [0, 1, 4, 5]
    fig_x = vt.make_figure("x / x0", [0, T_END], [-4, 4],
                           [(worlds[i].name, worlds[i].rgb) for i in X_ROWS],
                           xformat="%.2f", yformat="%.0f", legend=False)
    fig_a = vt.make_figure("log10 of swing |x| / x0", [0, T_END], [-1, 3],
                           [(w.name, w.rgb) for w in worlds],
                           xformat="%.2f", yformat="%.0f", legend=False)

    def reset():
        for w in worlds:
            w.reset()
            w.amp = X0
        clock["t"] = 0.0
        vt.clear_figure(fig_x)
        vt.clear_figure(fig_a)

    def advance(dt):
        if clock["t"] >= T_END:
            return
        clock["t"] = min(clock["t"] + dt, T_END)
        for i, w in enumerate(worlds):
            n = w.nsteps
            w.advance_to(clock["t"])
            if w.nsteps > n and not w.failed:
                x = w.d.qpos[0]
                w.amp = max(abs(x), 0.98 * w.amp)    # slowly fading peak
                if i in X_ROWS:
                    vt.add_point(fig_x, X_ROWS.index(i), w.t,
                                 float(np.clip(x / X0, -4, 4)))
                vt.add_point(fig_a, i, w.t, np.log10(w.amp / X0))

    def draw(scn, opt, pert):
        for w in worlds:
            y, z = w.y, 0.05
            x = w.d.qpos[0] * SCALE
            clipped = abs(x) > X_MAX
            x = float(np.clip(x, -X_MAX, X_MAX))
            # wall, rest position mark, spring, mass
            vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.02, 0.06, 0.06],
                        [-0.6, y, z], (0.4, 0.4, 0.4, 1))
            vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.002, 0.07, 0.002],
                        [0, y, z - 0.04], (1, 1, 1, 0.6))
            vt.add_connector(scn, [-0.58, y, z], [x, y, z], (0.7, 0.7, 0.7, 1),
                             0.006)
            rgba = (1, 0.1, 0.1, 1) if (w.failed or clipped) else (*w.rgb, 1)
            vt.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.04, 0, 0],
                        [x, y, z], rgba)
            if w.failed:
                state = w.failed
            else:
                state = f"swing {w.amp / X0:.2f} x0" + ("  (off scale)" if clipped else "")
            vt.add_label(scn, [-0.62, y + 0.075, z],
                         f"{w.name}  (h omega = {w.h * omega:.1f}):  {state}",
                         (1, 0.4, 0.4, 1) if w.failed else (1, 1, 1, 1))

    def panel():
        left = ["t", "omega", "Euler stable if", "drawn"]
        right = [f"{clock['t'] * 1e3:.1f} of {T_END * 1e3:.0f} ms",
                 "1000 rad/s (10 g, 1e4 N/m)",
                 "h omega < 2",
                 f"x {SCALE:g} larger, {1 / speed:g}x slower"]
        return "\n".join(left), "\n".join(right)

    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.0005), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel())],
                  figures=lambda: [fig_x, fig_a],
                  cam=dict(distance=2.9, elevation=-89, azimuth=90,
                           lookat=[0.05, 0.5, 0.0]),
                  speed=speed, single_help="+0.5 ms (when paused)",
                  status=lambda: "finished: Backspace to replay"
                  if clock["t"] >= T_END else None)


if __name__ == "__main__":
    main()
