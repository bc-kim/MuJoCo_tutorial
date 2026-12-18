"""Lecture 1, slide 17: why simulated results differ from the real robot.

A controller (PD + gravity compensation) is tuned on a perfect simulated arm.
Then it runs on "real" arms that each differ in one way, the four sources on
the slide:

  model error   the payload is 0.8 kg, the model says 0.5 kg
  contact       joint friction the model does not have (0.6 N m)
  sensor noise  the encoder reading has 0.5 deg of noise
  latency       the command arrives 20 ms late

and finally on an arm with all four at once. The "real" arms are simulations
too, so we can switch each effect on and off, which hardware never allows.

After the table a MuJoCo viewer replays all six runs side by side (perfect
arm on the left, each effect, then all four; red ghost = target) with live
plots of the tracking error and of the RMS error, and a panel with the
numbers. Space pauses, Right arrow steps, Backspace starts again. Close the
viewer to see the matplotlib figure.

Run:   python 09_sim_to_real_gap.py
       python 09_sim_to_real_gap.py --no-window   (files and table only)
       (writes outputs/sim_to_real_gap.mp4 and .png, prints a table)
macOS: mjpython 09_sim_to_real_gap.py           (the viewer needs mjpython)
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

KP, KD = 150.0, 10.0             # the tuned gains from 07_controller_tuning.py
CONTROL_HZ = 200
T_END, FPS = 4.0, 30
AMP, FREQ = np.radians(40), 0.5  # target: 40 deg sine at 0.5 Hz around horizontal

EFFECTS = {
    "simulation": {},
    "model error": dict(payload=0.8),
    "contact": dict(friction=0.6),
    "sensor noise": dict(noise_deg=0.5),
    "latency": dict(delay_s=0.020),
    "all four": dict(payload=0.8, friction=0.6, noise_deg=0.5, delay_s=0.020),
}


def arm_xml(payload=0.5, friction=0.0):
    return f"""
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
    <body name="ghost" mocap="true" pos="0 0 .8">
      <geom type="capsule" fromto="0 0 0 .45 0 0" size=".03" contype="0" conaffinity="0" rgba=".9 .2 .2 .25"/>
    </body>
    <body name="arm" pos="0 0 .8">
      <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0.05" frictionloss="{friction}"/>
      <geom type="capsule" fromto="0 0 0 .45 0 0" size=".03" mass="1.0" rgba=".18 .31 .25 1"/>
      <geom type="box" pos=".45 0 0" size=".04 .04 .04" mass="{payload}" rgba=".85 .55 .15 1"/>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder" ctrlrange="-12 12"/></actuator>
</mujoco>"""


def target(t):
    return AMP * np.sin(2 * np.pi * FREQ * t)


def run(payload=0.5, friction=0.0, noise_deg=0.0, delay_s=0.0, render=False, seed=0):
    m = mujoco.MjModel.from_xml_string(arm_xml(payload, friction))
    d = mujoco.MjData(m)
    nominal = mujoco.MjModel.from_xml_string(arm_xml())   # what the controller believes
    dn = mujoco.MjData(nominal)
    rng = np.random.default_rng(seed)
    dt_c = 1.0 / CONTROL_HZ
    every = int(round(dt_c / m.opt.timestep))
    queue = [0.0] * (1 + int(round(delay_s / dt_c)))    # commands in flight
    q_prev = None
    t_log, err_log, frames = [], [], []
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.2, 0, 0.75]
    cam.distance, cam.elevation, cam.azimuth = 1.7, -8, 90
    renderer = mujoco.Renderer(m, 480, 640) if render else None

    step = 0
    while d.time < T_END:
        if step % every == 0:
            q_meas = d.qpos[0] + np.radians(noise_deg) * rng.standard_normal()
            qd_meas = 0.0 if q_prev is None else (q_meas - q_prev) / dt_c   # velocity from the encoder
            q_prev = q_meas
            # gravity compensation from the NOMINAL model at the measured angle
            dn.qpos[0], dn.qvel[0] = q_meas, 0.0
            mujoco.mj_forward(nominal, dn)
            qd_ref = AMP * 2 * np.pi * FREQ * np.cos(2 * np.pi * FREQ * d.time)
            u = KP * (target(d.time) - q_meas) + KD * (qd_ref - qd_meas) + dn.qfrc_bias[0]
            queue.append(u)
            d.ctrl[0] = queue.pop(0)                    # the command from `delay` ago
        d.mocap_quat[0] = [np.cos(-target(d.time) / 2), 0, np.sin(-target(d.time) / 2), 0]
        mujoco.mj_step(m, d)
        step += 1
        t_log.append(d.time)
        err_log.append(np.degrees(target(d.time) - d.qpos[0]))
        if render and len(frames) < d.time * FPS:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
    if renderer:
        renderer.close()
    t, e = np.array(t_log), np.array(err_log)
    rms = np.sqrt(np.mean(e[t > 1.0] ** 2))            # skip the first second
    return t, e, rms, frames


def label(frames, top, bottom, ok):
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    except Exception:  # pragma: no cover
        font = ImageFont.load_default()
    out = []
    for f in frames:
        im = Image.fromarray(f)
        dr = ImageDraw.Draw(im)
        dr.text((16, 12), top, fill=(30, 30, 30), font=font)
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

    print(f"Track a {np.degrees(AMP):.0f} deg sine at {FREQ} Hz with PD ({KP:.0f}, {KD:.0f}) + gravity "
          f"compensation from the nominal model\n")
    print(f"{'arm':14} {'RMS tracking error':>19}")
    results = {}
    for name, eff in EFFECTS.items():
        t, e, rms, frames = run(**eff, render=name in ("simulation", "all four"))
        results[name] = (t, e, rms, frames)
        print(f"{name:14} {rms:15.2f} deg   x{rms / results['simulation'][2]:.1f}")

    sim, real = results["simulation"], results["all four"]
    panels = [label(sim[3], "simulation (the model)", f"RMS error {sim[2]:.1f}°", True),
              label(real[3], "\"real\" arm: all four effects", f"RMS error {real[2]:.1f}°", False)]
    video = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    media.write_video(str(OUT / "sim_to_real_gap.mp4"), video, fps=FPS)
    media.write_image(str(OUT / "sim_to_real_gap_frame.png"), video[int(0.6 * len(video))])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    a1.plot(sim[0], sim[1], color="#2e4e3f", lw=1.5, label="simulation")
    a1.plot(real[0], real[1], color="#c0392b", lw=1.0, label="all four effects")
    a1.set(xlabel="time [s]", ylabel="tracking error [deg]", xlim=(0, T_END))
    a1.legend(frameon=False, loc="upper right")
    names = list(results)
    rms = [results[n][2] for n in names]
    a2.barh(names[::-1], rms[::-1], color=["#c0392b"] + ["#9aa5a0"] * 4 + ["#2e4e3f"])
    a2.set(xlabel="RMS tracking error [deg]")
    fig.tight_layout()
    fig.savefig(OUT / "sim_to_real_gap.png", dpi=150)
    print(f"\nSaved {OUT / 'sim_to_real_gap.mp4'} and sim_to_real_gap.png")
    if not args.no_window:
        print("\nOpening the viewer: the six arms side by side. "
              "Close it to see the plot.")
        show_viewer(results)
        plt.show()


# ==========================================================================
# Viewer: the six runs side by side, replayed from the logs above
# ==========================================================================
COLOURS = {"simulation": (0.2, 0.65, 0.35), "model error": (0.95, 0.6, 0.2),
           "contact": (0.6, 0.45, 0.85), "sensor noise": (0.35, 0.55, 0.9),
           "latency": (0.85, 0.8, 0.25), "all four": (0.85, 0.2, 0.2)}
WHAT = {"simulation": "the model the controller was tuned on",
        "model error": "payload 0.8 kg, the model says 0.5 kg",
        "contact": "joint friction 0.6 N m, not in the model",
        "sensor noise": "encoder noise 0.5 deg",
        "latency": "command arrives 20 ms late",
        "all four": "all of the above"}
DX = 0.75                             # distance between the arms [m]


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


def show_viewer(results):
    import mujoco.viewer

    names = list(results)
    m = side_by_side([arm_xml(**{k: v for k, v in EFFECTS[nm].items()
                                 if k in ("payload", "friction")}) for nm in names], DX)
    d = mujoco.MjData(m)
    prefix = [""] + [f"v{i}_" for i in range(1, len(names))]
    qadr = [m.joint(p + "shoulder").qposadr[0] for p in prefix]
    mocap = [m.body_mocapid[m.body(p + "ghost").id] for p in prefix]
    for p, nm in zip(prefix, names):             # arm colour = line colour in the plots
        arm = m.body(p + "arm").id
        g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == arm
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
        m.geom_rgba[g, :3] = COLOURS[nm]

    t_log = results[names[0]][0]
    n = len(t_log)
    # arm angle from the logged error, and the running RMS error (after 1 s)
    q = {nm: target(t_log) - np.radians(results[nm][1]) for nm in names}
    after = t_log > 1.0
    rms_now = {}
    for nm in names:
        e2 = np.where(after, results[nm][1] ** 2, 0.0)
        rms_now[nm] = np.sqrt(np.cumsum(e2) / np.maximum(np.cumsum(after), 1))

    keys = viz.Keys()
    # MjvFigure rounds the axis limits outward to whole multiples of
    # 10^floor(log10(span)): pick limits that already are.
    fig_e = viz.make_figure("tracking error [deg]", [0, T_END], [-10, 20],
                            [("simulation", COLOURS["simulation"]),
                             ("all four", COLOURS["all four"])],
                            xformat="%.0f", yformat="%.0f", grid=(5, 4))
    fig_r = viz.make_figure("RMS error since t = 1 s [deg]", [0, T_END], [0, 6],
                            [(nm, COLOURS[nm]) for nm in names],
                            xformat="%.0f", yformat="%.0f", grid=(5, 4))
    k = 0                                        # index into the logs (1 ms each)

    def reset():
        nonlocal k
        k = 0
        viz.clear(fig_e, fig_r)
        show_state()

    def show_state():
        for a, mc, nm in zip(qadr, mocap, names):
            d.qpos[a] = q[nm][k]
            ang = target(t_log[k])
            d.mocap_quat[mc] = [np.cos(-ang / 2), 0, np.sin(-ang / 2), 0]
        d.time = t_log[k]
        mujoco.mj_forward(m, d)

    def tick():
        nonlocal k
        if k >= n - 1:
            return
        k += 1
        if k % 10 == 0:
            for i, nm in enumerate(("simulation", "all four")):
                viz.add_point(fig_e, i, t_log[k], results[nm][1][k])
            if after[k]:
                for i, nm in enumerate(names):
                    viz.add_point(fig_r, i, t_log[k], rms_now[nm][k])

    def panel():
        labels = ["time", ""]
        values = [f"{t_log[k]:.2f} s of {T_END:g} s"
                  + ("" if after[k] else "  (RMS counts from 1 s)"), "RMS error so far"]
        base = rms_now["simulation"][k]
        for nm in names:
            r = rms_now[nm][k]
            labels.append(nm)
            values.append(f"{r:5.2f} deg" + (f"  x{r / base:4.1f}" if after[k] else "  ")
                          + f"   {WHAT[nm]}")
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for i, nm in enumerate(names):
            viz.add_label(scn, [i * DX - 0.05, 0, 1.3], nm)

    per_frame = 16                               # 16 ms per frame: real time at 60 Hz
    frame_dt = per_frame * 0.001
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [2.5 * DX + 1.0, 0, 0.9]   # room for the plots on the right
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.6, -8, 90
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
            ], [fig_r, fig_e])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
