"""Lecture 4, slide 15: tendons, coupling joints and routing cables.

1. Fixed tendon: one motor on the tendon "finger" = pip + dip bends both
   joints. The tendon force is applied to every joint, times its coef.
2. Spatial tendon as a cable: a weight hangs from a cable over a pulley.
   Lifted and dropped, the cable is slack while the weight falls and then
   catches it at its maximum length (range = 0 .. 0.9 m).
3. The Menagerie Panda gripper: one actuator on a fixed tendon "split"
   drives both fingers.

After the terminal output a MuJoCo viewer shows all three at once, on a
12 s script: the finger tendon gets ctrl 0.2, then 0.4 (panel: pip, dip and
ctrl/k); the weight is lifted 0.3 m at 1 s and 6 s (Enter lifts it again), the
cable turns red while its length limit is active; the Panda gripper opens
and closes, both fingers moved by one actuator on the tendon "split".
Plots: cable length with the 0.9 m limit, finger angles, Panda fingers.
Then the matplotlib plot opens. Space pauses, Right arrow steps 2 ms,
Backspace restarts.

It also writes outputs/tendons.mp4, the video on slide 15: the same script seen by
three cameras (cable, finger, Panda gripper), no window needed.

Run:   python 04_tendons.py                 (viewer, then the plot)
       python 04_tendons.py --no-window     (terminal + saved plot only)
       python -m mujoco.viewer --mjcf=tendons.xml
macOS: mjpython 04_tendons.py
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import live_view as lv

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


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

    m = mujoco.MjModel.from_xml_path(str(HERE / "tendons.xml"))
    d = mujoco.MjData(m)

    # ----------------------------------------------------------------------
    # 1. One motor, two joints
    # ----------------------------------------------------------------------
    print("=== 1. Fixed tendon: finger = 1*pip + 1*dip, one motor ===")
    pip, dip = m.joint("pip").dofadr[0], m.joint("dip").dofadr[0]
    for u in [0.0, 0.2, 0.4]:
        mujoco.mj_resetData(m, d)
        d.actuator("finger").ctrl = u            # tendon force [N*m per rad of tendon]
        while d.time < 3.0:                      # let the springs settle
            mujoco.mj_step(m, d)
        print(f"ctrl {u:.1f}: pip = {d.qpos[m.joint('pip').qposadr[0]]:.3f} rad, "
              f"dip = {d.qpos[m.joint('dip').qposadr[0]]:.3f} rad, "
              f"tendon length = {d.ten_length[m.tendon('finger').id]:.3f}, "
              f"qfrc_actuator on pip/dip = {d.qfrc_actuator[pip]:.2f} / "
              f"{d.qfrc_actuator[dip]:.2f}")
    print("The same torque reaches both joints (coef = 1), so with equal springs")
    print("(k = 0.5) both bend by about ctrl / k; small differences come from gravity.")

    # ----------------------------------------------------------------------
    # 2. Spatial tendon: a cable that goes slack but cannot stretch
    # ----------------------------------------------------------------------
    print("\n=== 2. Spatial tendon: weight on a 0.9 m cable over a pulley ===")
    mujoco.mj_resetData(m, d)
    cable = m.tendon("cable").id
    drop = m.joint("drop").qposadr[0]
    mujoco.mj_forward(m, d)
    L0 = d.ten_length[cable]
    print(f"cable length at the start: {L0:.3f} m (range {m.tendon_range[cable]})")
    d.qpos[drop] = 0.3          # lift the weight 0.3 m: the cable goes slack
    mujoco.mj_forward(m, d)
    print(f"weight lifted 0.3 m: cable path length {d.ten_length[cable]:.3f} m (slack)")

    ts, lengths, z = [], [], []
    while d.time < 2.0:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        lengths.append(d.ten_length[cable])
        z.append(d.qpos[drop])
    ts, lengths = np.array(ts), np.array(lengths)
    taut = ts[np.argmax(lengths >= 0.9 - 1e-3)]
    print(f"cable becomes taut at t = {taut:.3f} s "
          f"(free fall of 0.3 m takes {np.sqrt(2 * 0.3 / 9.81):.3f} s)")
    print(f"longest cable length during the catch: {lengths.max():.4f} m "
          "(the soft limit lets it stretch by a few mm)")
    print(f"final cable length: {lengths[-1]:.4f} m, "
          f"the limit is a constraint: efc rows of type "
          f"{[mujoco.mjtConstraint(t).name for t in set(d.efc_type)]}")

    # ----------------------------------------------------------------------
    # 3. A fixed tendon in the Menagerie Panda gripper
    # ----------------------------------------------------------------------
    print("\n=== 3. Menagerie Panda: one actuator, two fingers ===")
    from robot_descriptions import panda_mj_description
    pm = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
    t = pm.tendon("split")
    print(f"tendon 'split' couples {pm.tendon_num[t.id]} joints: "
          f"{[pm.joint(pm.wrap_objid[pm.tendon_adr[t.id] + k]).name for k in range(pm.tendon_num[t.id])]}, "
          f"coef {[pm.wrap_prm[pm.tendon_adr[t.id] + k] for k in range(pm.tendon_num[t.id])]}")
    a = pm.actuator("actuator8")
    print(f"actuator8 drives tendon {pm.tendon(a.trnid[0]).name!r}; "
          f"it is a position-like <general>: gain {a.gainprm[0]:.4f}, "
          f"bias {a.biasprm[:3]}, ctrl 0..255 (0 = closed, 255 = open)")

    # ----------------------------------------------------------------------
    # Plot the cable
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ts, lengths, label="cable length")
    ax.axhline(0.9, color="gray", ls="--", lw=0.8, label="range limit 0.9 m")
    ax.set(xlabel="time [s]", ylabel="tendon length [m]",
           title="Spatial tendon: slack, then caught at its length")
    ax.legend()
    fig.tight_layout()
    png = OUT / "tendon_cable.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    tendon_video()
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(args.speed)
        plt.show()


# ==========================================================================
# Viewer: finger, cable and the Panda gripper in one scene
# ==========================================================================
T_VIEW = 12.0
LIFTS = (1.0, 6.0)               # times at which the weight is lifted 0.3 m
KEY_LIFT = lv.KEY_ENTER


def finger_ctrl(t):
    return 0.0 if t < 1 or t >= 9 else (0.2 if t < 5 else 0.4)


def make_scene(sky: bool = False):
    """tendons.xml plus the Menagerie Panda, on the 12 s script, for the viewer
    and the video (sky=True: a light background for the video)."""
    from robot_descriptions import panda_mj_description

    # One model: tendons.xml plus the Menagerie Panda (with its gripper)
    # attached 1 m to the side. The Panda needs its implicitfast
    # integrator (stiff position servos), so the whole scene uses it here.
    spec = mujoco.MjSpec.from_file(str(HERE / "tendons.xml"))
    panda = mujoco.MjSpec.from_file(panda_mj_description.MJCF_PATH)
    spec.option.integrator = panda.option.integrator
    home = panda.key("home")
    q_home, ctrl_home = np.array(home.qpos), np.array(home.ctrl)
    for key in list(panda.keys):
        panda.delete(key)
    spec.attach(panda, prefix="panda/", frame=spec.worldbody.add_frame(
                    pos=[1.0, 0.3, 0], quat=[0.7071, 0, 0, -0.7071]))  # faces the camera
    if sky:
        lv.studio(spec)
    m = spec.compile()
    d = mujoco.MjData(m)

    cable, finger = m.tendon("cable").id, m.tendon("finger").id
    split = m.tendon("panda/split").id
    drop = m.joint("drop").qposadr[0]
    pip, dip = m.joint("pip").qposadr[0], m.joint("dip").qposadr[0]
    arm_q = m.joint("panda/joint1").qposadr[0]
    f1 = m.joint("panda/finger_joint1").qposadr[0]
    f2 = m.joint("panda/finger_joint2").qposadr[0]
    a_finger = m.actuator("finger").id
    a_arm = m.actuator("panda/actuator1").id
    k_spring = m.jnt_stiffness[m.joint("pip").id]
    st = {"lifts": list(LIFTS), "lift_now": False}

    f_cab = lv.make_figure("cable length [m]", [0, T_VIEW], [0.5, 1.0],
                           [("length", lv.COLORS[0]), ("limit 0.9", (0.7, 0.7, 0.7))],
                           yformat="%.2f")
    f_fin = lv.make_figure("finger [rad]; gold: ctrl / k", [0, T_VIEW], [0, 1],
                           [("pip", lv.COLORS[1]), ("dip", lv.COLORS[2]),
                            ("ctrl / k", lv.COLORS[3])])
    f_pan = lv.make_figure("Panda fingers [mm]", [0, T_VIEW], [0, 45],
                           [("finger 1", lv.COLORS[4]), ("finger 2", lv.COLORS[5])],
                           yformat="%.0f")

    def lift():
        d.qpos[drop] = 0.3               # weight up 0.3 m: the cable goes slack
        d.qvel[drop] = 0.0

    def reset():
        mujoco.mj_resetData(m, d)
        d.qpos[arm_q:arm_q + 9] = q_home
        mujoco.mj_forward(m, d)
        st["lifts"] = list(LIFTS)
        lv.clear(f_cab, f_fin, f_pan)
        lv.set_line(f_cab, 1, [0, T_VIEW], [0.9, 0.9])

    def taut():
        """Is the cable's length limit an active constraint right now?"""
        rows = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON) & \
               (d.efc_id == cable)
        return bool(rows[:d.nefc].any())

    def tick():
        t = d.time
        if (st["lifts"] and t >= st["lifts"][0]) or st["lift_now"]:
            if st["lifts"] and t >= st["lifts"][0]:
                st["lifts"].pop(0)
            st["lift_now"] = False
            lift()
        d.ctrl[a_finger] = finger_ctrl(t)
        d.ctrl[a_arm:a_arm + 8] = ctrl_home
        d.ctrl[a_arm + 7] = 255 if (t % 4) < 2 else 0     # gripper open / closed
        mujoco.mj_step(m, d)
        m.tendon_rgba[cable] = (0.9, 0.1, 0.1, 1) if taut() else (0.1, 0.1, 0.1, 1)
        if round(d.time / m.opt.timestep) % 5 == 0 and d.time <= T_VIEW:
            t = d.time
            lv.add_point(f_cab, 0, t, d.ten_length[cable])
            lv.add_point(f_fin, 0, t, d.qpos[pip])
            lv.add_point(f_fin, 1, t, d.qpos[dip])
            lv.add_point(f_fin, 2, t, d.ctrl[a_finger] / k_spring)
            lv.add_point(f_pan, 0, t, 1e3 * d.qpos[f1])
            lv.add_point(f_pan, 1, t, 1e3 * d.qpos[f2])

    def draw(scn):
        lv.add_label(scn, [-0.55, 0, 0.5], "fixed tendon")
        lv.add_label(scn, [0.25, 0, 0.5], "cable (spatial)")
        lv.add_label(scn, [0.75, 0.3, 1.25], "Panda: tendon split")

    def panel():
        u = d.ctrl[a_finger]
        tau_pip = d.qfrc_actuator[m.joint("pip").dofadr[0]]
        tau_dip = d.qfrc_actuator[m.joint("dip").dofadr[0]]
        labels = ["finger: ctrl, ctrl / k", "  pip, dip [rad]",
                  "  tendon = pip + dip", "  torque on pip, dip",
                  "cable length", "Panda ctrl, fingers", "time"]
        values = [f"{u:.2f}, {u / k_spring:.3f} rad",
                  f"{d.qpos[pip]:.3f}, {d.qpos[dip]:.3f}",
                  f"{d.ten_length[finger]:.3f}",
                  f"{tau_pip:.2f}, {tau_dip:.2f} N*m (coef 1: the same)",
                  f"{d.ten_length[cable]:.4f} m  "
                  + ("TAUT: limit active" if taut() else "slack"),
                  f"{d.ctrl[a_arm + 7]:3.0f}, {1e3 * d.qpos[f1]:.1f} / "
                  f"{1e3 * d.qpos[f2]:.1f} mm (split {d.ten_length[split]:.4f})",
                  f"{d.time:.2f} s"]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def lift_key():
        st["lift_now"] = True

    reset()
    return dict(m=m, d=d, tick=tick, reset=reset, draw=draw, panel=panel, lift_key=lift_key, taut=taut,
                plots=[f_pan, f_fin, f_cab], ids=dict(a_finger=a_finger, a_arm=a_arm, k=k_spring, pip=pip,
                dip=dip, f1=f1, f2=f2, cable=cable))


def show_viewer(speed):
    sc = make_scene()
    m, d = sc["m"], sc["d"]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 2.5, -8, 90
        cam.lookat[:] = [0.6, 0, 0.95]

    lv.run(m, d, tick=sc["tick"], reset=sc["reset"], sim_dt=m.opt.timestep, speed=speed,
           draw=sc["draw"], panels=sc["panel"], plots=lambda: sc["plots"],
           camera=camera, keys=lv.Keys({KEY_LIFT: ("Enter: lift the weight", sc["lift_key"])}),
           finished=lambda: d.time >= T_VIEW - 1e-9)


def tendon_video(seconds: float = 10.0, fps: int = 30):
    """The video on slide 15: the viewer's script seen by three cameras, the
    cable (left), the finger and the Panda gripper (right). Saved to
    outputs/tendons.mp4."""
    import mediapy
    from PIL import Image, ImageDraw

    sc = make_scene(sky=True)
    m, d, ids = sc["m"], sc["d"], sc["ids"]
    grip = (d.body("panda/left_finger").xpos + d.body("panda/right_finger").xpos) / 2
    big, mid = lv.font(26, bold=True), lv.font(23)
    views = [  # title, lookat, distance, azimuth, elevation, tile (x, y, w, h)
        ("Cable (spatial tendon)", [0.42, 0, 0.98], 1.05, 90, -4, (0, 0, 640, 720)),
        ("Finger (fixed tendon)", [-0.38, 0, 0.71], 0.36, 90, -4, (640, 0, 640, 360)),
        ("Panda gripper: tendon 'split'", grip + [0, 0, 0.02], 0.32, 0, -8, (640, 360, 640, 360))]
    renderers = {}
    for *_, (_, _, w, h) in views:
        if (w, h) not in renderers:
            renderers[(w, h)] = mujoco.Renderer(m, h - 4, w - 4)
    frames = []
    for k in range(int(seconds * fps) + 1):
        while d.time < k / fps - 1e-9:
            sc["tick"]()
        u = d.ctrl[ids["a_finger"]]
        notes = [f"length {d.ten_length[ids['cable']]:.3f} m   " + ("taut: limit active" if sc["taut"]() else "slack"),
                 f"ctrl {u:.1f}:  pip {d.qpos[ids['pip']]:.2f}, dip {d.qpos[ids['dip']]:.2f} rad",
                 f"ctrl {d.ctrl[ids['a_arm'] + 7]:3.0f}:  fingers {1e3 * d.qpos[ids['f1']]:4.1f} / "
                 f"{1e3 * d.qpos[ids['f2']]:4.1f} mm"]
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        for (title, look, dist, az, el, (x, y, w, h)), note in zip(views, notes):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
            r = renderers[(w, h)]
            r.update_scene(d, cam)
            tile = Image.fromarray(r.render())
            draw = ImageDraw.Draw(tile)
            lv.text(draw, (14, 12), title, big)
            lv.text(draw, (14, h - 18), note, mid, fill=(46, 78, 63), anchor="ls")
            canvas.paste(tile, (x + 2, y + 2))
        lv.text(ImageDraw.Draw(canvas), (1266, 14), f"t = {d.time:.2f} s", mid, fill=(90, 90, 90), anchor="ra")
        frames.append(np.asarray(canvas))
    for r in renderers.values():
        r.close()
    frames += [frames[-1]] * fps
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(OUT / "tendons.mp4", frames, fps=fps)
    print(f"Saved {OUT / 'tendons.mp4'} ({len(frames)} frames at {fps} Hz)")


if __name__ == "__main__":
    main()
