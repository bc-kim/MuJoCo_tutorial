"""Lecture 4, slides 25, 35 and 39: demo 1, three controllers on one trajectory.

The torque-controlled Panda (motor actuators, ctrl = joint torque in N*m,
clamped to the real limits 87/12 N*m; see panda_torque.py) follows the same
joint-space sine wave, slow and then fast, with

  PD                tau = Kp e + Kd de
  PD + gravity      tau = Kp e + Kd de + c(q, qdot)
  computed torque   tau = M(q) (qdd* + Kp' e + Kd' de) + c(q, qdot)
  ... + passive     the same, also cancelling the joint damping (qfrc_passive)

Then the model-based controllers get a model with 10 % heavier links than
the simulated robot (slide 35, bottom band; slide 39, last card). The
controller always evaluates M and c on its OWN copy of the model, so the
perturbed run only needs a different controller model.

Prints RMS error and peak torque, and saves a plot of |e(t)|.

After the table a MuJoCo viewer runs the four controllers side by side on
the same reference (white ghosts):
  red PD, blue PD + gravity, green computed torque, purple computed torque
  + passive
F switches slow / fast, M gives the model-based controllers the +10 % mass
model (both restart). Panel: live error, RMS so far and peak torque; plot:
log10 |q* - q|. Then the matplotlib plot opens. Space pauses, Right arrow
steps 2 ms, Backspace restarts.

Run:   python 10_compare_controllers.py               (viewer, then the plot)
       python 10_compare_controllers.py --no-window   (terminal + saved plot only)
macOS: mjpython 10_compare_controllers.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, TORQUE_LIMIT, panda_torque_spec

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

AMP = np.array([0.4, 0.3, 0.4, 0.4, 0.4, 0.4, 0.4])  # rad, per joint
SPEEDS = {"slow": 0.2, "fast": 1.0}                    # Hz
T = 5.0                                                # s per run
T_SKIP = 1.0                                           # ignore the start in RMS

# Joint-space PD gains [N*m/rad, N*m*s/rad], the same for PD and PD + gravity.
KP = np.array([400, 400, 400, 400, 100, 100, 40], dtype=float)
KD = np.array([40, 40, 40, 40, 10, 10, 4], dtype=float)
# Computed-torque gains act on accelerations: wn = 20 rad/s, critically damped.
KP_CT, KD_CT = 400.0, 40.0


def reference(t, f):
    w = 2 * np.pi * f
    s, c = np.sin(w * t), np.cos(w * t)
    return Q_HOME + AMP * s, AMP * w * c, -AMP * w ** 2 * s


def make_models(mass_scale):
    """The plant (true robot) and the controller's model (links scaled)."""
    plant = panda_torque_spec().compile()
    ctrl_model = panda_torque_spec().compile()
    links = [ctrl_model.body(f"link{i}").id for i in range(1, 8)] + \
            [ctrl_model.body("hand").id]
    ctrl_model.body_mass[links] *= mass_scale       # heavier links ...
    ctrl_model.body_inertia[links] *= mass_scale    # ... with scaled inertia
    return plant, ctrl_model


def torque(name, mc, dc, d, f, M):
    """The controller: joint torques for the plant state d at time d.time.
    mc, dc: the controller's own model and data; M: scratch for mj_fullM."""
    q_des, qd_des, qdd_des = reference(d.time, f)
    e, de = q_des - d.qpos, qd_des - d.qvel
    # The controller's view of the robot: its own model at the measured state.
    dc.qpos[:], dc.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(mc, dc)
    if name == "PD":
        tau = KP * e + KD * de
    elif name == "PD + gravity":
        tau = KP * e + KD * de + dc.qfrc_bias
    elif name.startswith("computed torque"):
        mujoco.mj_fullM(mc, dc, M)
        v = qdd_des + KP_CT * e + KD_CT * de
        tau = M @ v + dc.qfrc_bias                  # slide 30, verbatim
        if "passive" in name:
            # qfrc_bias holds gravity + Coriolis only. The Panda joints
            # also have damping = 1 N*m*s/rad (a passive force), which the
            # slide formula leaves uncompensated; on the light wrist joints
            # (M ~ 0.1 kg m^2) that alone causes ~0.01 rad of error.
            tau -= dc.qfrc_passive
    return tau, e


def simulate(name, f, mass_scale=1.0):
    m, mc = make_models(mass_scale)
    d, dc = mujoco.MjData(m), mujoco.MjData(mc)
    q0, qd0, _ = reference(0.0, f)
    d.qpos[:], d.qvel[:] = q0, qd0
    M = np.zeros((m.nv, m.nv))
    ts, errs, taus = [], [], []
    while d.time < T:
        tau, e = torque(name, mc, dc, d, f, M)
        d.ctrl[:] = tau                         # clamped to ctrlrange by MuJoCo
        mujoco.mj_step(m, d)
        ts.append(d.time)
        errs.append(np.linalg.norm(e))
        taus.append(np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT))
    ts, errs, taus = np.array(ts), np.array(errs), np.array(taus)
    keep = ts > T_SKIP
    rms = np.sqrt(np.mean(errs[keep] ** 2))
    sat = np.mean(np.abs(taus[keep]) >= TORQUE_LIMIT - 1e-9) * 100
    return ts, errs, rms, np.abs(taus).max(axis=0), sat


def demo_video(fps=30, speed="fast"):
    """The video on the slide: PD, PD + gravity and computed torque + passive
    side by side on the fast sine, each with a white ghost of the reference
    pose q*(t). Saved to outputs/compare_controllers.mp4."""
    import mediapy
    from PIL import Image, ImageDraw, ImageFont

    f = SPEEDS[speed]
    names = ["PD", "PD + gravity", "computed torque + passive"]
    colours = [(192, 57, 43), (91, 139, 208), (46, 78, 63)]
    lanes = []
    for name in names:
        m, mc = make_models(1.0)
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        d, dc = mujoco.MjData(m), mujoco.MjData(mc)
        q0, qd0, _ = reference(0.0, f)
        d.qpos[:], d.qvel[:] = q0, qd0
        lanes.append(dict(name=name, m=m, d=d, mc=mc, dc=dc, ref=mujoco.MjData(m),
                          M=np.zeros((m.nv, m.nv)), r=mujoco.Renderer(m, 576, 426), e2=[], e=0.0))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.25, 0.0, 0.45]
    cam.distance, cam.azimuth, cam.elevation = 1.75, 120, -18
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 24)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 21)
    frames = []
    for k in range(int(T * fps) + 1):
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for i, L in enumerate(lanes):
            m, d = L["m"], L["d"]
            while d.time < k / fps - 1e-9:
                tau, e = torque(L["name"], L["mc"], L["dc"], d, f, L["M"])
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
                L["e"] = np.linalg.norm(e)
                if d.time > T_SKIP:
                    L["e2"].append(L["e"] ** 2)
            L["ref"].qpos[:] = reference(d.time, f)[0]
            mujoco.mj_kinematics(m, L["ref"])
            r = L["r"]
            r.update_scene(d, cam)
            lv.add_world(r.scene, m, L["ref"], opt, pert, rgba=[1.0, 1.0, 1.0, 0.35])
            canvas.paste(Image.fromarray(r.render()), (i * 427, 56))
            x0 = i * 427 + 213
            draw.text((x0, 16), L["name"], font=font, fill=colours[i], anchor="mt")
            rms = np.sqrt(np.mean(L["e2"])) if L["e2"] else float("nan")
            draw.text((x0, 640), f"|e| = {L['e']:.3f} rad", font=small, fill=(40, 40, 40), anchor="mt")
            draw.text((x0, 664), f"RMS after 1 s = {rms:.4f} rad", font=small, fill=(40, 40, 40), anchor="mt")
        draw.text((640, 694), f"t = {k / fps:.2f} s   ·   sine at {f:g} Hz   ·   white ghost: the reference q*(t)",
                  font=small, fill=(90, 90, 90), anchor="mt")
        frames.append(np.asarray(canvas))
    for L in lanes:
        L["r"].close()
    frames += [frames[-1]] * fps
    mp4 = OUT / "compare_controllers.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} ({', '.join(names)}, {speed})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ct = "computed torque + passive"
    runs = [(c, 1.0) for c in ["PD", "PD + gravity", "computed torque", ct]] + \
           [(c, 1.1) for c in ["PD + gravity", ct]]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    print(f"{'controller':44} {'speed':5} {'RMS |e| [rad]':>13} "
          f"{'peak |tau| j1-j7 [N*m]':>40} {'saturated':>9}")
    for k, (speed, f) in enumerate(SPEEDS.items()):
        for name, scale in runs:
            ts, errs, rms, peak, sat = simulate(name, f, scale)
            label = name + (", model +10 % mass" if scale != 1.0 else "")
            print(f"{label:44} {speed:5} {rms:13.4f} "
                  f"{np.array2string(peak, precision=1, max_line_width=200):>40} "
                  f"{sat:8.1f}%")
            axs[k].semilogy(ts, errs, ls="--" if scale != 1.0 else "-", label=label)
        axs[k].set(title=f"{speed}: sine at {f} Hz", xlabel="time [s]")
        print()
    axs[0].set_ylabel("|q* - q| [rad]")
    axs[0].set_ylim(1e-5, 1)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "compare_controllers.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    demo_video()
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: the four controllers side by side
# ==========================================================================
NAMES = ["PD", "PD + gravity", "computed torque", "computed torque + passive"]
KEY_F, KEY_M = 70, 77


def show_viewer(speed):
    m = make_models(1.0)[0]                  # the plant: one model, 4 mjData
    h = m.opt.timestep
    M = np.zeros((m.nv, m.nv))
    st = {"speed": "slow", "scale": 1.0}
    worlds = []
    for k, name in enumerate(NAMES):
        worlds.append(dict(name=name, d=mujoco.MjData(m), off=np.array([0, 0.9 * k, 0]),
                           rgb=lv.COLORS[[0, 1, 2, 4][k]]))
    ghost = mujoco.MjData(m)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    paint = [i for i in range(m.ngeom) if m.geom_group[i] < 3 and m.geom_bodyid[i] > 0]
    m.geom_matid[paint] = -1
    m.geom_rgba[paint] = (*lv.COLORS[0], 1)          # the viewer's own arm: red

    f_e = lv.make_figure("log10 |q* - q| [rad]", [0, T], [-5, 0],
                         [(w["name"], w["rgb"]) for w in worlds], yformat="%.0f")

    def reset():
        f = SPEEDS[st["speed"]]
        q0, qd0, _ = reference(0.0, f)
        for w in worlds:
            # model-based controllers get the (maybe heavier) controller model
            scale = st["scale"] if w["name"] != "PD" else 1.0
            w["mc"] = make_models(scale)[1]
            w["dc"] = mujoco.MjData(w["mc"])
            mujoco.mj_resetData(m, w["d"])
            w["d"].qpos[:], w["d"].qvel[:] = q0, qd0
            mujoco.mj_forward(m, w["d"])
            w["e"], w["e2"], w["peak"] = 0.0, [0.0, 0], np.zeros(7)
        lv.clear(f_e)

    def tick():
        f = SPEEDS[st["speed"]]
        for w in worlds:
            d = w["d"]
            if d.time >= T:
                continue
            tau, e = torque(w["name"], w["mc"], w["dc"], d, f, M)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            w["e"] = np.linalg.norm(e)
            w["peak"] = np.maximum(w["peak"], np.abs(d.actuator_force))
            if d.time > T_SKIP:
                w["e2"][0] += w["e"] ** 2
                w["e2"][1] += 1
        t = worlds[0]["d"].time
        if round(t / h) % 5 == 0:
            for i, w in enumerate(worlds):
                lv.add_point(f_e, i, t, np.log10(max(w["e"], 1e-5)))

    def draw(scn):
        ghost.qpos[:] = reference(worlds[0]["d"].time, SPEEDS[st["speed"]])[0]
        mujoco.mj_forward(m, ghost)
        for k, w in enumerate(worlds):
            if k > 0:
                lv.add_world(scn, m, w["d"], opt, pert, offset=w["off"], rgba=w["rgb"])
            lv.add_world(scn, m, ghost, opt, pert, offset=w["off"],
                         rgba=(1.0, 1.0, 1.0, 0.3))
            lv.add_label(scn, w["off"] + [0.45, 0.2, 0.0], w["name"])

    def panel():
        labels = [f"{st['speed']}: sine at {SPEEDS[st['speed']]} Hz",
                  "controller model"]
        values = [f"t = {worlds[0]['d'].time:.2f} s",
                  "true masses" if st["scale"] == 1.0 else "+10 % mass (not for PD)",
                  ]
        labels.append("")
        values.append("|e| now     RMS (t > 1 s)    peak |tau| j2 / j4 [N*m]")
        for w in worlds:
            rms = np.sqrt(w["e2"][0] / w["e2"][1]) if w["e2"][1] else float("nan")
            labels.append(w["name"])
            values.append(f"{w['e']:.4f}     {rms:.4f}          "
                          f"{w['peak'][1]:5.1f} / {w['peak'][3]:4.1f}")
        labels.append("torque limits")
        values.append("87 N*m (joints 1-4), 12 N*m (joints 5-7)")
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def toggle_speed():
        st["speed"] = "fast" if st["speed"] == "slow" else "slow"
        keys.reset = True

    def toggle_mass():
        st["scale"] = 1.1 if st["scale"] == 1.0 else 1.0
        keys.reset = True

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 3.8, -12, 180
        cam.lookat[:] = [0.3, 2.0, 0.5]           # arms left of the plot

    keys = lv.Keys({KEY_F: ("F: slow / fast, restart", toggle_speed),
                    KEY_M: ("M: +10 % mass model, restart", toggle_mass)})
    lv.run(m, worlds[0]["d"], tick=tick, reset=reset, sim_dt=h, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_e], camera=camera, keys=keys,
           finished=lambda: worlds[0]["d"].time >= T - 1e-9)


if __name__ == "__main__":
    main()
