"""Lecture 1, slide 11: controller development without risking the robot.

A one-joint arm (motor limited to +-12 N m) must lift from hanging down to
45 degrees. The same PD controller runs with three sets of gains. The control
loop runs at 200 Hz with one sample of delay, as on a real robot.

  too soft     sags under gravity and arrives late
  tuned        fast, small overshoot, small steady-state error
  too aggressive  high gain, little damping: swings back and forth against
               the torque limit:
               on hardware this is the run that breaks a gearbox

After the table a MuJoCo viewer replays the three runs side by side (arm
colour = gain set, red ghost = target) with live plots of the joint angle
and of the motor torque against the +-12 N m limit, and a panel with the
numbers. Space pauses, Right arrow steps, Backspace starts again. Close the
viewer to see the matplotlib plot of the three angle curves.

Run:   python 07_controller_tuning.py
       python 07_controller_tuning.py --no-window   (files and table only)
       (writes outputs/controller_tuning.mp4 and .png, prints a table)
macOS: mjpython 07_controller_tuning.py           (the viewer needs mjpython)
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt  # backend: Agg is set in main() for --no-window
import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import viz

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

Q0, Q_TARGET = -90.0, 45.0            # start and target angle [deg]
T_END, FPS = 3.0, 30
CONTROL_HZ = 200                      # control loop rate
GAINS = {                             # name: (Kp [N m/rad], Kd [N m s/rad])
    "too soft": (8.0, 0.8),
    "tuned": (150.0, 10.0),
    "too aggressive": (200.0, 2.0),
}

XML = f"""
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".85 .9 .87" width="64" height="64"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1"/>
    <geom type="plane" size="2 2 .1" rgba=".92 .92 .92 1"/>
    <geom type="cylinder" pos="0 .12 .4" size=".05 .4" rgba=".45 .45 .45 1"/>
    <!-- ghost arm at the target angle: visual only -->
    <geom type="capsule" fromto="0 0 .8 {0.45 * np.cos(np.radians(Q_TARGET)):.4f} 0 {0.8 + 0.45 * np.sin(np.radians(Q_TARGET)):.4f}"
          size=".03" contype="0" conaffinity="0" rgba=".9 .2 .2 .25"/>
    <body name="arm" pos="0 0 .8">
      <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 .45 0 0" size=".03" mass="1.0" rgba=".18 .31 .25 1"/>
      <geom type="box" pos=".45 0 0" size=".04 .04 .04" mass=".5" rgba=".85 .55 .15 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="shoulder" ctrlrange="-12 12"/>
  </actuator>
</mujoco>"""


def run(kp, kd, render=False):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    d.qpos[0] = np.radians(Q0)
    every = int(round(1 / (CONTROL_HZ * m.opt.timestep)))   # physics steps per control step
    target = np.radians(Q_TARGET)
    pending = 0.0                                          # command computed last period
    t_log, q_log, u_log, frames = [], [], [], []

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0, 0.7]
    cam.distance, cam.elevation, cam.azimuth = 1.8, -8, 90
    renderer = mujoco.Renderer(m, 480, 640) if render else None

    step = 0
    while d.time < T_END:
        if step % every == 0:
            d.ctrl[0] = pending                            # one sample of delay
            pending = kp * (target - d.qpos[0]) - kd * d.qvel[0]
        mujoco.mj_step(m, d)
        step += 1
        t_log.append(d.time)
        q_log.append(np.degrees(d.qpos[0]))
        u_log.append(d.ctrl[0])
        if render and len(frames) < d.time * FPS:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
    if renderer:
        renderer.close()
    return np.array(t_log), np.array(q_log), np.array(u_log), frames


def metrics(t, q, u):
    err = Q_TARGET - q
    overshoot = max(0.0, q.max() - Q_TARGET)
    outside = np.where(np.abs(err) > 2.0)[0]                 # settled = within 2 deg
    settle = t[outside[-1]] if len(outside) and outside[-1] < len(t) - 1 else (np.nan if len(outside) else 0.0)
    final_err = np.mean(np.abs(err[t > T_END - 0.5]))
    saturated = np.mean(np.abs(u) >= 11.99) * 100
    return overshoot, settle, final_err, saturated


def label(frames, top, bottom, ok):
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    except Exception:  # pragma: no cover
        font = ImageFont.load_default()
    out = []
    for i, f in enumerate(frames):
        im = Image.fromarray(f)
        dr = ImageDraw.Draw(im)
        dr.text((16, 12), top, fill=(30, 30, 30), font=font)
        if i > 0.6 * len(frames):
            dr.text((16, im.height - 40), bottom, fill=(20, 120, 60) if ok else (200, 30, 30), font=font)
        out.append(np.asarray(im))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="files and terminal output only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")

    print(f"Lift from {Q0:.0f} to {Q_TARGET:.0f} deg, motor limit 12 N m, control at {CONTROL_HZ} Hz\n")
    print(f"{"gains":14} {"Kp":>6} {'Kd':>5} {'overshoot':>10} {'settled at':>11} {'final error':>12} {'at torque limit':>16}")
    panels, curves, runs = [], {}, {}
    for name, (kp, kd) in GAINS.items():
        t, q, u, frames = run(kp, kd, render=True)
        ov, st, fe, sat = metrics(t, q, u)
        curves[name] = (t, q)
        st_txt = "never" if np.isnan(st) else f"{st:.2f} s"
        print(f"{name:14} {kp:6.0f} {kd:5.1f} {ov:8.1f} deg {st_txt:>11} {fe:9.1f} deg {sat:14.0f} %")
        if name == "too soft":
            verdict, ok = f"sags {fe:.0f}° below the target", False
        elif name == "tuned":
            verdict, ok = f"settles in {st:.1f} s, {fe:.1f}° error", True
        else:
            late = q[t > T_END - 1.0]
            verdict, ok = f"swings {late.min():.0f}° to {late.max():.0f}°, torque maxed {sat:.0f}%", False
        panels.append(label(frames, f"{name}: Kp = {kp:.0f}, Kd = {kd:g}", verdict, ok))
        runs[name] = (t, q, u, verdict.replace("°", " deg"))

    video = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    media.write_video(str(OUT / "controller_tuning.mp4"), video, fps=FPS)
    media.write_image(str(OUT / "controller_tuning_frame.png"), video[int(0.8 * len(video))])

    fig, ax = plt.subplots(figsize=(12, 2.9))
    for (name, (t, q)), c in zip(curves.items(), ["#9aa5a0", "#2e4e3f", "#c0392b"]):
        ax.plot(t, q, color=c, lw=2, label=name)
    ax.axhline(Q_TARGET, color="k", ls="--", lw=1, label="target")
    ax.set(xlabel="time [s]", ylabel="joint angle [deg]", xlim=(0, T_END))
    ax.legend(loc="lower right", frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "controller_tuning.png", dpi=200)
    print(f"\nSaved {OUT / 'controller_tuning.mp4'} and controller_tuning.png")
    if not args.no_window:
        print("\nOpening the viewer: the three runs side by side. "
              "Close it to see the plot.")
        show_viewer(runs)
        plt.show()


# ==========================================================================
# Viewer: the three runs side by side, replayed from the logs above
# ==========================================================================
COLOURS = [(0.35, 0.55, 0.9), (0.2, 0.65, 0.35), (0.85, 0.25, 0.2)]  # soft, tuned, aggressive
DX = 1.1                              # distance between the arms [m]
LIMIT_RGB = (0.9, 0.2, 0.2)


def side_by_side(xmls, dx):
    """One model with the world of every xml in `xmls`, the i-th shifted by
    i * dx along x (viewer only; names of copy i > 0 get the prefix v<i>_)."""
    spec = mujoco.MjSpec.from_string(xmls[0])
    for i, xml in enumerate(xmls[1:], start=1):
        child = mujoco.MjSpec.from_string(xml)
        for item in [g for g in child.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE] + list(child.textures):
            child.delete(item)
        spec.attach(child, frame=spec.worldbody.add_frame(pos=[i * dx, 0, 0]), prefix=f"v{i}_")
    floor = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
    floor.pos = [(len(xmls) - 1) * dx / 2, 0, 0]
    floor.size = [(len(xmls) - 1) * dx / 2 + 2.0, 2.0, 0.1]
    return spec.compile()


def show_viewer(runs):
    import mujoco.viewer

    names = list(runs)
    m = side_by_side([XML] * len(names), DX)
    d = mujoco.MjData(m)
    prefix = [""] + [f"v{i}_" for i in range(1, len(names))]
    qadr = [m.joint(p + "shoulder").qposadr[0] for p in prefix]
    for p, c in zip(prefix, COLOURS):           # arm colour = line colour in the plots
        arm = m.body(p + "arm").id
        g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == arm
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
        m.geom_rgba[g, :3] = c

    t_log = runs[names[0]][0]
    n = len(t_log)
    keys = viz.Keys()
    # The motor clips the command to its ctrlrange: plot what it delivers.
    torque = {nm: np.clip(runs[nm][2], -12, 12) for nm in names}
    lines = [(nm, c) for nm, c in zip(names, COLOURS)]
    # MjvFigure rounds the axis limits outward to whole multiples of
    # 10^floor(log10(span)): pick limits that already are.
    fig_q = viz.make_figure("joint angle [deg]", [0, T_END], [-100, 200],
                            lines + [("target", (0.9, 0.9, 0.9))],
                            xformat="%.0f", yformat="%.0f", grid=(4, 7))
    fig_u = viz.make_figure("motor torque [N m], limit +-12", [0, T_END], [-20, 20],
                            lines + [("limit", LIMIT_RGB), ("", LIMIT_RGB)],
                            xformat="%.0f", yformat="%.0f", grid=(4, 5))
    k = 0                                        # index into the logs (1 ms each)

    def reset():
        nonlocal k
        k = 0
        viz.clear(fig_q, fig_u)
        for fig, ys in ((fig_q, [Q_TARGET]), (fig_u, [12, -12])):
            for j, y in enumerate(ys):           # constant lines: target and limits
                viz.add_point(fig, 3 + j, 0, y)
                viz.add_point(fig, 3 + j, T_END, y)
        show_state()

    def show_state():
        for a, nm in zip(qadr, names):
            d.qpos[a] = np.radians(runs[nm][1][k])
        d.time = t_log[k]
        mujoco.mj_forward(m, d)

    def tick():
        nonlocal k
        if k >= n - 1:
            return
        k += 1
        if k % 10 == 0:
            for i, nm in enumerate(names):
                viz.add_point(fig_q, i, t_log[k], runs[nm][1][k])
                viz.add_point(fig_u, i, t_log[k], torque[nm][k])

    def panel():
        done = k >= n - 1
        labels = ["time", "target"]
        values = [f"{t_log[k]:.2f} s of {T_END:g} s", f"{Q_TARGET:.0f} deg (red ghost arm)"]
        for nm in names:
            kp, kd = GAINS[nm]
            u = torque[nm][k]
            labels.append(f"{nm}  Kp {kp:g} Kd {kd:g}")
            values.append(runs[nm][3] if done else
                          f"{runs[nm][1][k]:6.1f} deg {u:6.1f} N m"
                          + ("  AT LIMIT" if abs(u) >= 11.99 else ""))
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for i, nm in enumerate(names):
            viz.add_label(scn, [i * DX - 0.1, 0, 1.3], nm)

    per_frame = 16                               # 16 ms per frame: real time at 60 Hz
    frame_dt = per_frame * 0.001
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [DX + 0.15, 0, 0.8]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.3, -8, 90
        while v.is_running():
            frame_start = time.perf_counter()
            with v.lock():
                if keys.take_reset():
                    reset()
                for _ in range(keys.ticks(per_frame)):
                    tick()
                show_state()
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, step_text="1 ms", reset_text="start again")),
            ], [fig_u, fig_q])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
