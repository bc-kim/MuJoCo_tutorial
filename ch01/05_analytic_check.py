"""Lecture 1, slide 37: demo, the falling box against the analytic answer.

    z(t) = z0 - 1/2 g t^2       (valid until the box touches the floor)

Three experiments from the slide:
  1. Change gravity       Earth (9.81) and Moon (1.62): fall time vs formula
  2. Change the time step h = 0.002 s and h = 0.02 s: height error and impact
  3. Real-time factor     simulated time / wall-clock time, as h changes

The script prints the three experiments to the terminal, then opens:
  1. MuJoCo viewer: the experiments side by side, at 0.25x speed.
       red    Earth, h = 0.002 s      blue   Earth, h = 0.02 s
       green  Moon,  h = 0.002 s      gold ghosts: the formula
     Live panels show simulated z, formula z and the error; plots show the
     fall and the impact. Space pauses, Right arrow advances 2 ms while
     paused, Backspace drops the boxes again.
  2. Matplotlib: simulation vs formula, and a zoom on the impact.

Run:   python 05_analytic_check.py
       python 05_analytic_check.py --speed 1     (real time in the viewer)
       python 05_analytic_check.py --no-window   (terminal + saved plot only)
macOS: mjpython 05_analytic_check.py             (the viewer needs mjpython)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import viz  # noqa: F401  (closing the viewer window waits until it is gone)

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

Z0 = 1.0          # initial height of the box centre [m]
HALF = 0.1        # box half-size: the box touches the floor at z = HALF
T_END = 1.5       # simulated time per run [s]


def simulate(g: float, h: float, t_end: float = T_END):
    """Drop the box under gravity g with time step h. Returns t, z arrays."""
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.gravity[:] = [0, 0, -g]
    m.opt.timestep = h
    d = mujoco.MjData(m)

    ts, zs = [d.time], [d.qpos[2]]
    while d.time < t_end - 1e-12:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        zs.append(d.qpos[2])
    return np.array(ts), np.array(zs)


def first_contact_time(t, z):
    """First time the box centre reaches z = HALF (bottom face meets floor)."""
    idx = np.argmax(z <= HALF)
    return t[idx] if z[idx] <= HALF else np.nan


def realtime_factor(h: float, t_end: float = 5.0) -> float:
    """Simulated seconds per wall-clock second, without any rendering."""
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.timestep = h
    d = mujoco.MjData(m)
    start = time.perf_counter()
    while d.time < t_end:
        mujoco.mj_step(m, d)
    return d.time / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Change gravity: compare the fall time with the formula
    # ----------------------------------------------------------------------
    print("=== 1. Change gravity (h = 0.002 s) ===")
    print(f"{'':6} {'g [m/s^2]':>9} {'formula [s]':>11} {'simulated [s]':>13}")
    for name, g in [("Earth", 9.81), ("Moon", 1.62)]:
        t, z = simulate(g, 0.002, t_end=2.0)
        t_formula = np.sqrt(2 * (Z0 - HALF) / g)   # solve z(t) = HALF
        print(f"{name:6} {g:9.2f} {t_formula:11.4f} "
              f"{first_contact_time(t, z):13.4f}")

    # ----------------------------------------------------------------------
    # 2. Change the time step: height error before impact, and the impact
    # ----------------------------------------------------------------------
    print("\n=== 2. Change the time step (Earth gravity) ===")
    g = 9.81
    t_check = 0.4                                   # still in free fall
    runs = {}
    for h in [0.002, 0.02]:
        t, z = simulate(g, h)
        runs[h] = (t, z)
        i = np.argmin(np.abs(t - t_check))
        err = z[i] - (Z0 - 0.5 * g * t[i] ** 2)
        # Semi-implicit Euler under constant gravity gives exactly
        #   z_n = z0 - 1/2 g t^2 - 1/2 g h t
        # so the error grows linearly with h. The run confirms it.
        predicted = -0.5 * g * h * t[i]
        penetration = HALF - z.min()                # how far into the floor
        print(f"h = {h:5.3f} s | error at t = {t[i]:.2f} s: {err * 1e3:7.2f} mm"
              f" (theory {predicted * 1e3:7.2f} mm)"
              f" | max penetration {penetration * 1e3:6.2f} mm"
              f" | rest height {z[-1]:.4f} m")
    print("Free fall: the error is 10x larger with the 10x larger step.")
    print("Impact: with the small step the soft contact sinks in and springs")
    print("back; with the large step the box stops within a single step.")
    print("The contact behaviour depends on h. Lecture 3 tunes it (solref).")

    # ----------------------------------------------------------------------
    # 3. Real-time factor
    # ----------------------------------------------------------------------
    print("\n=== 3. Real-time factor (no rendering) ===")
    for h in [0.002, 0.02]:
        print(f"h = {h:5.3f} s: {realtime_factor(h):10.0f} x real time")
    print("A 10x larger step needs 10x fewer steps per simulated second.")

    # ----------------------------------------------------------------------
    # Plot: simulated height against the formula
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    t_fine = np.linspace(0, T_END, 500)
    z_formula = Z0 - 0.5 * g * t_fine ** 2
    ax1.plot(t_fine, z_formula, "k--", lw=1, label="formula $z_0 - gt^2/2$")
    for h, style in [(0.002, "-"), (0.02, "o-")]:
        t, z = runs[h]
        ax1.plot(t, z, style, ms=3, label=f"MuJoCo, h = {h} s")
    ax1.axhline(HALF, color="gray", lw=0.8)
    ax1.text(T_END, HALF + 0.02, "floor contact (z = 0.1 m)", color="gray",
             ha="right")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set(xlabel="time [s]", ylabel="box centre height z [m]",
            title="Falling box: simulation vs formula")
    ax1.legend()

    # Zoom on the impact: soft contact and the effect of the time step
    for h, style in [(0.002, "-"), (0.02, "o-")]:
        t, z = runs[h]
        ax2.plot(t, (z - HALF) * 1e3, style, ms=3, label=f"h = {h} s")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_xlim(0.35, 0.8)
    ax2.set_ylim(-60, 60)
    ax2.set(xlabel="time [s]", ylabel="height above contact [mm]",
            title="Impact (zoom)")
    ax2.legend()

    fig.tight_layout()
    png = OUT / "analytic_check.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: the three experiments side by side, with the formula as ghosts
# ==========================================================================
H_FINE = 0.002                   # the common clock advances in 2 ms ticks
KEY_SPACE, KEY_RIGHT, KEY_BACKSPACE = 32, 262, 259

# One world per experiment. Gravity and time step are model options, so each
# world has its own mjModel (same MJCF) and its own mjData.
WORLDS = [  # name, g, h, x position, colour
    ("Earth, h = 2 ms", 9.81, 0.002, 0.0, (0.85, 0.25, 0.2)),
    ("Earth, h = 20 ms", 9.81, 0.020, 0.4, (0.2, 0.5, 0.95)),
    ("Moon,  h = 2 ms", 1.62, 0.002, 0.8, (0.25, 0.75, 0.3)),
]
GHOSTS = [  # formula boxes: g, x, y (left of red, right of green)
    (9.81, -0.35, 0.0), (1.62, 1.15, 0.0),
]


def formula_z(g, t):
    """z0 - 1/2 g t^2, held at the floor once the box would touch it."""
    return max(Z0 - 0.5 * g * t * t, HALF)


def make_figure(title, xr, yr, flg_extend=1, grid=(4, 4)):
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = "time [s]"
    fig.gridsize[:] = grid             # limits are rounded out to whole ticks
    fig.range[0] = xr
    fig.range[1] = yr
    fig.flg_extend = flg_extend
    fig.flg_legend = 1
    fig.figurergba[3] = 0.6
    fig.xformat = "%.1f"
    fig.yformat = "%.1f"
    return fig


def add_point(fig, line, t, y):
    n = fig.linepnt[line]
    if n < fig.linedata.shape[1] // 2:
        fig.linedata[line, 2 * n] = t
        fig.linedata[line, 2 * n + 1] = y
        fig.linepnt[line] = n + 1


def show_viewer(speed: float):
    import mujoco.viewer

    worlds = []
    for name, g, h, x, rgb in WORLDS:
        mw = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
        mw.opt.gravity[:] = [0, 0, -g]
        mw.opt.timestep = h
        mw.geom_rgba[mw.geom("box_geom").id, :3] = rgb
        floor = mw.geom("floor").id                   # a floor for all 5 boxes
        mw.geom_size[floor, :2] = [1.0, 0.5]          # x from -0.6 to 1.4 m
        mw.geom_pos[floor, 0] = 0.4
        worlds.append(dict(name=name, g=g, h=h, x=x, rgb=rgb, m=mw,
                           d=mujoco.MjData(mw), impact=None, sink=0.0))

    # Live plots: height of every box and the two formulas; impact zoom.
    fig_z = make_figure("height z [m]", [0, T_END], [0, 1], grid=(4, 3))
    fig_i = make_figure("impact: z - 0.1 [mm]", [0.3, 0.8], [-40, 40], 0, grid=(6, 5))
    for i, w in enumerate(worlds):
        fig_z.linergb[i] = w["rgb"]
        fig_z.linename[i] = w["name"]
    for j, label in [(3, "formula, Earth"), (4, "formula, Moon")]:
        fig_z.linergb[j] = (0.7, 0.7, 0.7)
        fig_z.linename[j] = label
    for i in range(2):
        fig_i.linergb[i] = worlds[i]["rgb"]
        fig_i.linename[i] = worlds[i]["name"]

    state = {"paused": False, "single": 0, "reset": True, "t": 0.0}

    def on_key(keycode):
        if keycode == KEY_SPACE:
            state["paused"] = not state["paused"]
        elif keycode == KEY_RIGHT and state["paused"]:
            state["single"] += 1
        elif keycode == KEY_BACKSPACE:
            state["reset"] = True

    def reset():
        for w in worlds:
            mujoco.mj_resetData(w["m"], w["d"])
            w["d"].qpos[0] = w["x"]
            mujoco.mj_forward(w["m"], w["d"])
            w["impact"], w["sink"] = None, 0.0
        for f in (fig_z, fig_i):
            f.linepnt[:] = 0
        state["t"] = 0.0

    def tick():
        """Advance the common clock by 2 ms. Each world takes its own steps:
        the h = 20 ms box steps once every 10 ticks."""
        if state["t"] >= T_END:
            return
        state["t"] += H_FINE
        t = state["t"]
        for w in worlds:
            d = w["d"]
            while d.time + 0.5 * w["h"] <= t:
                mujoco.mj_step(w["m"], d)
                z = d.qpos[2]
                if w["impact"] is None and z <= HALF:
                    w["impact"] = d.time
                w["sink"] = max(w["sink"], HALF - z)
        k = int(round(t / H_FINE))
        if k % 5 == 0:                       # plot every 10 ms
            for i, w in enumerate(worlds):
                add_point(fig_z, i, t, w["d"].qpos[2])
            add_point(fig_z, 3, t, formula_z(9.81, t))
            add_point(fig_z, 4, t, formula_z(1.62, t))
        for i in range(2):                   # impact zoom: every tick
            add_point(fig_i, i, t, (worlds[i]["d"].qpos[2] - HALF) * 1e3)

    def add_ghosts(scn):
        """Translucent boxes at the heights the formula predicts."""
        for g, x, y in GHOSTS:
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                np.array([HALF, HALF, HALF]),
                np.array([x, y, formula_z(g, state["t"])]),
                np.eye(3).flatten(), np.array([1.0, 0.8, 0.2, 0.4],
                                              dtype=np.float32))
            scn.ngeom += 1

    def live_panel():
        t = state["t"]
        labels, values = [f"t = {t:.3f} s"], ["sim z    formula z    error"]
        for w in worlds:
            z = w["d"].qpos[2]
            zf = Z0 - 0.5 * w["g"] * t * t
            if zf > HALF and w["impact"] is None:
                err = f"{(z - zf) * 1e3:+6.1f} mm"
                values.append(f"{z:.4f}    {zf:.4f}    {err}")
            else:
                hit = w["impact"] if w["impact"] is not None else t
                values.append(f"{z:.4f}    on floor: hit {hit:.3f} s,"
                              f" sank {w['sink'] * 1e3:.1f} mm")
            labels.append(w["name"])
        t_e = np.sqrt(2 * (Z0 - HALF) / 9.81)
        t_m = np.sqrt(2 * (Z0 - HALF) / 1.62)
        labels.append("formula hits floor")
        values.append(f"Earth {t_e:.3f} s,  Moon {t_m:.3f} s")
        return "\n".join(labels), "\n".join(values)

    m0, d0 = worlds[0]["m"], worlds[0]["d"]
    frame_ticks = 8                                  # 16 ms of sim per frame
    frame_dt = frame_ticks * H_FINE / speed
    # Side UI panels hidden to leave room for the overlays (Tab shows them).
    with mujoco.viewer.launch_passive(m0, d0, key_callback=on_key,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.4, -10, 90
        v.cam.lookat[:] = [0.4, 0.0, 0.5]
        while v.is_running():
            frame_start = time.perf_counter()
            if state["reset"]:
                state["reset"] = False
                with v.lock():
                    reset()
            if not state["paused"]:
                for _ in range(frame_ticks):
                    tick()
            while state["single"] > 0:
                state["single"] -= 1
                tick()

            with v.lock():
                v.user_scn.ngeom = 0
                for w in worlds[1:]:
                    start = v.user_scn.ngeom
                    mujoco.mjv_addGeoms(w["m"], w["d"], v.opt, v.perturb,
                                        mujoco.mjtCatBit.mjCAT_DYNAMIC,
                                        v.user_scn)
                    for g in range(start, v.user_scn.ngeom):
                        v.user_scn.geoms[g].rgba[:3] = w["rgb"]
                add_ghosts(v.user_scn)
            v.sync()

            # Overlays OUTSIDE v.lock(): they wait for the render thread,
            # which needs the same lock (calling them inside freezes).
            font = mujoco.mjtFontScale.mjFONTSCALE_150
            grid = mujoco.mjtGridPos
            if state["t"] >= T_END:
                status = "finished: Backspace to replay"
            elif state["paused"]:
                status = "PAUSED"
            else:
                status = f"running {speed:g}x"
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (font, grid.mjGRID_TOPLEFT, *live_panel()),
                (font, grid.mjGRID_BOTTOMLEFT,
                 "red / blue / green\ngold ghosts\n\nSpace\nRight arrow\n"
                 "Backspace\nClose window",
                 "MuJoCo boxes\nformula z0 - g t^2 / 2\n\n" + status +
                 "\n+2 ms (when paused)\ndrop again\nshow the plot"),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                w_, h_ = vp.width // 4, vp.height // 4
                x_ = vp.left + vp.width - w_
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures([
                    (mujoco.MjrRect(x_, vp.bottom + h_, w_, h_), fig_z),
                    (mujoco.MjrRect(x_, vp.bottom, w_, h_), fig_i),
                ])

            remaining = frame_dt - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
