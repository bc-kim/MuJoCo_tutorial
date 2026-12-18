"""Lecture 1, slide 28: the falling box with four integrators.

The box from 01_falling_box_viewer.py (falling_box.xml) is dropped from 1 m
with h = 10 ms. Until it touches the floor, z(t) = z0 - 1/2 g t^2, so every
integrator can be checked against the formula:

  explicit Euler        z+ = z + h v           v+ = v + h a         (moves with the OLD velocity)
  semi-implicit Euler   v+ = v + h a           z+ = z + h v+        (MuJoCo's default "Euler", slide 27)
  implicit Euler        v+ = v + h a(z+, v+)   z+ = z + h v+        (force at the NEW state)
  (Explicit and semi-implicit Euler use a(z, v) at the current state. With gravity only,
   a = -g everywhere, so semi-implicit and implicit Euler give the same result.)
  RK4                   four slope evaluations per step, averaged

MuJoCo runs "Euler", "implicit" and "RK4". MuJoCo has no explicit Euler, so we
step it ourselves with MuJoCo's own forces (mj_forward), moving the position
with the old velocity. The same loop with the new velocity reproduces MuJoCo's
"Euler" exactly, which checks the loop. A run with h = 0.1 ms is the reference
(gold boxes in the video).

Lecture 3 takes the integrators apart (slides 17-22, ch03/13_four_integrators.py):
the first steps with h = 0.1 s, a spring, and strong damping.

After the terminal output, a MuJoCo viewer drops the box live with all four
integrators side by side, plus the h = 0.1 ms reference (grey) and gold ghost
boxes at the height of the formula. Panels give z, the error against the
formula and how deep each box sinks into the floor; the plots show the error
during the fall and the impact. Enter switches h between 10 ms and 0.1 s,
Right arrow (paused) takes one step of h. Close it to see the plot.

Run:   python 12_integrators.py
       python 12_integrators.py --no-window   (terminal + saved files only)
       (prints a table and writes outputs/integrators_box_drop.mp4 and
        outputs/integrators_box_drop.png)
       Linux server without a display: MUJOCO_GL=egl python 12_integrators.py --no-window
macOS: mjpython 12_integrators.py             (the viewer needs mjpython)
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib
import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib.pyplot as plt  # noqa: E402  (backend: Agg with --no-window)
import viz

# mediapy writes videos with ffmpeg. If ffmpeg is not on PATH (common on
# Windows), use the copy bundled with the imageio-ffmpeg package.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

G = 9.81
Z0 = 1.0               # box centre starts 1 m up
HALF = 0.1             # box half-size: it touches the floor at z = 0.1
COLOURS = {"explicit Euler": "#c0392b", "semi-implicit Euler": "#2e4e3f",
           "implicit Euler": "#5b8bd0", "RK4": "#d08a10"}
NAMES = list(COLOURS)


H_DEMO = 0.1   # the viewer's other step (Enter): the large step of Lecture 3, slide 22


# ---------------------------------------------------------------- slide 28: the whole drop in MuJoCo
H_RUN, H_REF, T_RUN = 0.01, 0.0001, 1.0
INTEG = {"semi-implicit Euler": mujoco.mjtIntegrator.mjINT_EULER,
         "implicit Euler": mujoco.mjtIntegrator.mjINT_IMPLICIT,
         "RK4": mujoco.mjtIntegrator.mjINT_RK4}


def box_model(h, integrator=mujoco.mjtIntegrator.mjINT_EULER):
    m = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
    m.opt.timestep = h
    m.opt.integrator = integrator
    return m


def own_euler_step(m, d, old_velocity):
    """One Euler step with MuJoCo's forces. old_velocity=True is explicit Euler."""
    h = m.opt.timestep
    mujoco.mj_forward(m, d)                      # forces and acceleration at the current state
    d.qacc_warmstart[:] = d.qacc
    v_old = d.qvel.copy()
    v_new = v_old + h * d.qacc
    mujoco.mj_integratePos(m, d.qpos, v_old if old_velocity else v_new, h)
    d.qvel[:] = v_new
    d.time += h


def drop(name, h=H_RUN, own=None):
    """Returns time and qpos at every step. own: None (mj_step), 'explicit' or 'semi'."""
    m = box_model(h, INTEG.get(name, mujoco.mjtIntegrator.mjINT_EULER))
    d = mujoco.MjData(m)
    ts, qs = [0.0], [d.qpos.copy()]
    for _ in range(int(round(T_RUN / h))):
        if own is None:
            mujoco.mj_step(m, d)
        else:
            own_euler_step(m, d, old_velocity=(own == "explicit"))
        ts.append(d.time)
        qs.append(d.qpos.copy())
    return np.array(ts), np.array(qs)


def summary(t, z):
    i04 = int(np.argmin(np.abs(t - 0.4)))
    err = z[i04] - (Z0 - 0.5 * G * t[i04] ** 2)
    k = int(np.argmin(z))
    return dict(err=err, sink=HALF - z[k], rebound=max(z[k:].max() - z[-1], 0.0))


def render_video(runs, ref, fname):
    """Four lanes side by side; in each, the integrator's box and a gold reference box."""
    lanes = np.array([-0.75, -0.25, 0.25, 0.75])
    rgba = {"explicit Euler": ".80 .25 .20 1", "semi-implicit Euler": ".22 .40 .32 1",
            "implicit Euler": ".40 .60 .88 1", "RK4": ".90 .60 .10 1"}
    bodies = ""
    for x, name in zip(lanes, NAMES):
        bodies += f"""
        <body name="{name}" pos="{x - 0.1} 0 {Z0}" mocap="true">
          <geom type="box" size="{HALF} {HALF} {HALF}" rgba="{rgba[name]}" contype="0" conaffinity="0"/>
        </body>
        <body name="ref {name}" pos="{x + 0.12} 0 {Z0}" mocap="true">
          <geom type="box" size="{HALF} {HALF} {HALF}" rgba=".95 .78 .25 .5" contype="0" conaffinity="0"/>
        </body>"""
    xml = f"""
    <mujoco>
      <visual><global offwidth="1280" offheight="720"/><headlight ambient=".5 .5 .5" diffuse=".5 .5 .5"/></visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".86 .89 .92" width="512" height="512"/>
        <texture name="grid" type="2d" builtin="checker" rgb1=".93 .93 .93" rgb2=".84 .84 .84" width="300" height="300"/>
        <material name="grid" texture="grid" texrepeat="20 20"/>
      </asset>
      <worldbody>
        <light pos="0 -2 3" dir="0 .5 -1"/>
        <geom type="plane" size="6 6 .1" material="grid"/>{bodies}
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.01, 0, 0.56]
    cam.distance, cam.azimuth, cam.elevation = 1.85, 90, -4
    half_width = cam.distance * np.tan(np.radians(m.vis.global_.fovy / 2)) * 1280 / 720   # metres at the boxes
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    labels = ["explicit", "semi-implicit", "implicit", "RK4"]
    frames = []
    with mujoco.Renderer(m, 720, 1280) as r:
        for k in range(len(ref[0])):
            for x, name in zip(lanes, NAMES):
                d.mocap_pos[m.body(name).mocapid[0]] = [x - 0.1, 0, runs[name][1][k, 2]]
                d.mocap_pos[m.body("ref " + name).mocapid[0]] = [x + 0.12, 0, ref[1][k, 2]]
            mujoco.mj_forward(m, d)
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            for i, lab in enumerate(labels):
                xc = 640 + (lanes[i] + 0.01 - cam.lookat[0]) / half_width * 640
                draw.text((xc, 22), lab, font=font, fill=COLOURS[NAMES[i]], anchor="mt")
            draw.text((24, 700), f"t = {ref[0][k]:.2f} s    h = {H_RUN * 1000:.0f} ms    0.25x speed", font=small,
                      fill=(60, 60, 60), anchor="lb")
            draw.text((1256, 700), "gold: reference, h = 0.1 ms", font=small, fill=(150, 110, 20), anchor="rb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * 12                  # short pause before the loop restarts
    media.write_video(OUT / fname, frames, fps=25)  # 100 steps per simulated second -> 0.25x


def main(keep_figures=False):
    # slide 28
    runs = {"explicit Euler": drop("explicit Euler", own="explicit")}
    for name in INTEG:
        runs[name] = drop(name)
    ref_t, ref_q = drop("RK4", h=H_REF)
    step = int(round(H_RUN / H_REF))
    ref = (ref_t[::step], ref_q[::step])
    t_own, q_own = drop("semi-implicit Euler", own="semi")
    print(f"\nThe whole drop with h = {H_RUN * 1000:.0f} ms (MuJoCo forces; the box touches the floor at "
          f"z = {HALF} m). Our own loop with the new velocity vs MuJoCo Euler: "
          f"{np.max(np.abs(q_own - runs['semi-implicit Euler'][1])):.1e} m apart")
    print(f"{'':24}{'z at 0.4 s vs formula':>22}{'max sink into floor':>21}{'rebound':>10}")
    rows = list(runs.items()) + [("reference, h = 0.1 ms", (ref_t, ref_q))]
    for name, (t, q) in rows:
        s = summary(t, q[:, 2])
        print(f"  {name:22}{s['err'] * 1000:+17.1f} mm{s['sink'] * 1000:17.1f} mm{s['rebound'] * 1000:8.1f} mm")
    render_video(runs, ref, "integrators_box_drop.mp4")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(ref[0], (ref[1][:, 2] - HALF) * 1000, color="0.5", lw=3, alpha=0.6, label="reference, h = 0.1 ms")
    for name, (t, q) in runs.items():
        ax.plot(t, (q[:, 2] - HALF) * 1000, marker="o", color=COLOURS[name], ms=3, lw=1.5,
                ls=":" if name == "implicit Euler" else "-", label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlim=(0.38, 1.0), ylim=(-90, 130), xlabel="time [s]", ylabel="height above the floor contact [mm]",
           title=f"impact, h = {H_RUN * 1000:.0f} ms")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "integrators_box_drop.png", dpi=220)
    if not keep_figures:                         # kept open for plt.show()
        plt.close(fig)
    print(f"\nSaved figures and video to {OUT}")


# ==========================================================================
# Viewer: the drop live, the four integrators and the reference side by side
# ==========================================================================
KEY_ENTER = 257
H_CHOICES = [H_RUN, H_DEMO]                 # Enter switches h: 10 ms <-> 0.1 s
T_FALL = np.sqrt(2 * (Z0 - HALF) / G)       # the formula box reaches the floor
LANES = [  # name, integrator, own Euler loop, x of the lane, short label
    ("explicit Euler", mujoco.mjtIntegrator.mjINT_EULER, "explicit", -1.0, "explicit"),
    ("semi-implicit Euler", mujoco.mjtIntegrator.mjINT_EULER, None, -0.5, "semi-implicit"),
    ("implicit Euler", mujoco.mjtIntegrator.mjINT_IMPLICIT, None, 0.0, "implicit"),
    ("RK4", mujoco.mjtIntegrator.mjINT_RK4, None, 0.5, "RK4"),
    ("reference", mujoco.mjtIntegrator.mjINT_RK4, None, 1.0, "reference 0.1 ms"),
]
REF_RGB = (0.55, 0.55, 0.55)
GOLD = (0.95, 0.78, 0.25, 0.45)
# Plot ranges per h. MjvFigure rounds its limits out to whole ticks, so the
# ranges and grid sizes are chosen to land on round tick values.
PLOTS = {H_RUN: dict(err=([-30, 30], 7), imp=([-100, 300], 5)),
         H_DEMO: dict(err=([-300, 300], 7), imp=([-600, 300], 4))}


def formula_z(t):
    """z0 - 1/2 g t^2, held at the floor once the box would touch it."""
    return max(Z0 - 0.5 * G * t * t, HALF)


def show_viewer(speed):
    import mujoco.viewer
    from matplotlib.colors import to_rgb

    worlds = []
    for name, integ, own, x, label in LANES:
        mw = box_model(H_REF if name == "reference" else H_RUN, integ)
        rgb = REF_RGB if name == "reference" else to_rgb(COLOURS[name])
        mw.geom_rgba[mw.geom("box_geom").id, :3] = rgb
        worlds.append(dict(name=name, own=own, x=x, label=label, rgb=rgb, m=mw, d=mujoco.MjData(mw)))
    m0, d0 = worlds[0]["m"], worlds[0]["d"]   # the viewer's model; its floor serves all lanes
    floor = m0.geom("floor").id
    m0.geom_size[floor, :2] = [1.5, 0.6]
    keys = viz.Keys()
    st = dict(h=H_RUN, t=0.0, figs=None, new_h=False)

    def on_key(keycode):
        if keycode == KEY_ENTER:
            st["new_h"] = True
        else:
            keys(keycode)

    def make_figs():
        p = PLOTS[st["h"]]
        lines = [(w["name"], w["rgb"]) for w in worlds]
        st["figs"] = [
            viz.make_figure("z - formula, free fall [mm]", [0, 0.6], p["err"][0], lines,
                            xformat="%.1f", yformat="%.0f", grid=(4, p["err"][1])),
            viz.make_figure("impact: z - 0.1 m [mm]", [0.4, 1.0], p["imp"][0], lines,
                            xformat="%.1f", yformat="%.0f", grid=(4, p["imp"][1])),
        ]

    def reset():
        for w in worlds:
            if w["name"] != "reference":
                w["m"].opt.timestep = st["h"]
            mujoco.mj_resetData(w["m"], w["d"])
            w["d"].qpos[0] = w["x"] - 0.1
            mujoco.mj_forward(w["m"], w["d"])
            w.update(sink=0.0, err=0.0, n=0)
        st["t"] = 0.0
        make_figs()

    def record(i, w):
        """After a step: sink depth, error against the formula, plot points."""
        d = w["d"]
        z = d.qpos[2]
        w["sink"] = max(w["sink"], HALF - z)
        w["n"] += 1
        if w["name"] == "reference" and w["n"] % 10:   # plot the reference every 1 ms
            return
        fig_err, fig_imp = st["figs"]
        if d.time <= T_FALL:
            err = z - (Z0 - 0.5 * G * d.time**2)
            if d.time <= 0.4 + 1e-9:               # the panel keeps the value at 0.4 s
                w["err"] = err
            viz.add_point(fig_err, i, d.time, err * 1000)
        if d.time >= 0.4 - 1e-9:
            viz.add_point(fig_imp, i, d.time, (z - HALF) * 1000)

    def tick():
        """Advance the common clock by 0.1 ms. Each box takes its own steps
        (with h = 10 ms the integrator boxes step once every 100 ticks)."""
        if st["t"] >= T_RUN - 1e-9:
            return
        st["t"] += H_REF
        for i, w in enumerate(worlds):
            m, d = w["m"], w["d"]
            while d.time + m.opt.timestep <= st["t"] + 1e-9:
                if w["own"]:
                    own_euler_step(m, d, old_velocity=True)
                else:
                    mujoco.mj_step(m, d)
                record(i, w)

    def panel():
        t = st["t"]
        labels = [f"t = {t:.3f} s,  h = {st['h'] * 1000:g} ms"]
        values = ["z [m]     vs formula   max sink"]
        for w in worlds:
            labels.append(w["name"] + (", h = 0.1 ms" if w["name"] == "reference" else ""))
            values.append(f"{w['d'].qpos[2]:.4f}   {w['err'] * 1000:+7.1f} mm   {w['sink'] * 1000:6.1f} mm")
        labels += ["formula (gold ghosts)", "vs formula"]
        values += [f"{formula_z(t):.4f}   reaches the floor at {T_FALL:.3f} s",
                   "z - formula, kept at t = 0.4 s"]
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for w in worlds:
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [HALF] * 3,
                         [w["x"] + 0.12, 0, formula_z(st["t"])], GOLD)
            box = w["d"].qpos[:3]                 # the label rides on its box
            viz.add_label(scn, box + [0.02, 0, HALF + 0.06], w["label"], (*w["rgb"], 1))

    per_frame = 40                           # 40 ticks of 0.1 ms = 4 ms per frame
    frame_dt = per_frame * H_REF / speed
    reset()
    with mujoco.viewer.launch_passive(m0, d0, key_callback=on_key,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.1, 0, 0.55]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.3, -6, 90
        while v.is_running():
            frame_start = time.perf_counter()
            if st["new_h"]:
                st["new_h"] = False
                st["h"] = H_CHOICES[(H_CHOICES.index(st["h"]) + 1) % len(H_CHOICES)]
                keys.reset = True
            singles, keys.single = keys.single, 0
            n = (0 if keys.paused else per_frame) + singles * int(round(st["h"] / H_REF))
            with v.lock():
                if keys.take_reset():
                    reset()
                for _ in range(n):
                    tick()
                for w in worlds:                 # draw the boxes at their new qpos
                    mujoco.mj_kinematics(w["m"], w["d"])
                v.user_scn.ngeom = 0
                for w in worlds[1:]:
                    viz.add_world(v.user_scn, w["m"], w["d"], v.opt, v.perturb)
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            other = H_CHOICES[(H_CHOICES.index(st["h"]) + 1) % len(H_CHOICES)]
            extra = [("Enter", f"switch to h = {other * 1000:g} ms and drop again")]
            if st["t"] >= T_RUN - 1e-9:
                extra.append(("t = 1 s", "finished: Backspace to drop again"))
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, step_text=f"one step of h = {st['h'] * 1000:g} ms",
                                 reset_text="drop again", extra=extra)),
            ], st["figs"])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--speed", type=float, default=0.25,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    main(keep_figures=not args.no_window)
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plots.")
        show_viewer(args.speed)
        plt.show()
