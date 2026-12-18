"""Lecture 1, slide 18: a small angle error becomes a yes/no contact failure.

Same arm, same controller and same four "real-world" effects as
09_sim_to_real_gap.py. This time the arm has a job: at the top of every swing
(+40 deg) its tip must press a button.

  pressed   the button travels 2-9 mm          -> success
  missed    the tip stops short of 2 mm         -> fail
  slammed   the tip drives it into the 10 mm stop -> fail

5.6 deg of RMS error sounds small, but at the end of a 0.45 m arm it is about
4 cm, and the button only accepts 7 mm. Contact does not care about RMS: each
press either works or it does not.

After the table, a MuJoCo viewer runs all six arms side by side (seed 0, the
same runs as the depth column). Each button turns green when a press counts
and red when it is missed or slammed; a panel counts the presses and the plot
shows the button travel against the 2-9 mm band. Close it to see the plot.

Run:   python 10_contact_is_binary.py
       python 10_contact_is_binary.py --no-window   (terminal + saved files only)
       (writes outputs/contact_is_binary.mp4 and .png, prints a table)
macOS: mjpython 10_contact_is_binary.py             (the viewer needs mjpython)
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

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

KP, KD = 150.0, 10.0             # the tuned gains from 07_controller_tuning.py
CONTROL_HZ = 200
AMP, FREQ = np.radians(40), 0.5  # 40 deg sine at 0.5 Hz: peaks at t = 0.5, 2.5, 4.5, ...
N_PRESS = 5                      # presses per run
T_END = (N_PRESS - 1) / FREQ + 0.5 / FREQ + 0.4
SEEDS = range(4)                 # sensor noise is random: repeat with 4 seeds
L_ARM, HALF_TIP = 0.45, 0.04
PRESS_AT_PEAK = 0.006            # the button sits so the perfect arm presses 6 mm
OK_MIN, OK_MAX, STOP = 0.002, 0.009, 0.010
FPS = 30

EFFECTS = {
    "simulation": {},
    "model error": dict(payload=0.8),
    "contact": dict(friction=0.6),
    "sensor noise": dict(noise_deg=0.5),
    "latency": dict(delay_s=0.020),
    "all four": dict(payload=0.8, friction=0.6, noise_deg=0.5, delay_s=0.020),
}


def button_pose():
    """Place the button face where the tip face is just before the top of the swing."""
    th = AMP - PRESS_AT_PEAK / L_ARM                  # angle at first touch
    n = np.array([-np.sin(th), np.cos(th)])          # direction the tip face moves (x, z)
    face = np.array([L_ARM * np.cos(th), 0.8 + L_ARM * np.sin(th)]) + HALF_TIP * n
    return face, n, th


def arm_xml(payload=0.5, friction=0.0):
    face, n, th = button_pose()
    back = face + 0.05 * n                           # behind the housing: a rod holds it from above
    # button frame: local z points against the incoming tip
    ang = np.degrees(np.arctan2(-n[0], -n[1]))       # rotation about +y that maps z to -n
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
    <!-- the arm comes first, so qpos[0] is the shoulder angle -->
    <body name="arm" pos="0 0 .8">
      <joint name="shoulder" type="hinge" axis="0 -1 0" damping="0.05" frictionloss="{friction}"/>
      <geom type="capsule" fromto="0 0 0 {L_ARM} 0 0" size=".03" mass="1.0" rgba=".18 .31 .25 1"/>
      <geom name="tip" type="box" pos="{L_ARM} 0 0" size="{HALF_TIP} {HALF_TIP} {HALF_TIP}" mass="{payload}"
            rgba=".85 .55 .15 1"/>
    </body>
    <geom type="capsule" fromto="{back[0]} 0 {back[1]} {back[0]} 0 1.6" size=".012" contype="0" conaffinity="0"
          rgba=".45 .45 .45 1"/>
    <body name="housing" pos="{face[0]} 0 {face[1]}" euler="0 {ang} 0">
      <geom type="box" pos="0 0 {-STOP - 0.03}" size=".05 .05 .02" rgba=".35 .35 .38 1"/>
      <body name="button">
        <joint name="press" type="slide" axis="0 0 -1" range="0 {STOP}" limited="true"
               stiffness="100" damping="2" springref="0" solreflimit=".002 1"/>
        <geom name="button" type="box" pos="0 0 -.006" size=".018 .018 .006" mass=".02" rgba=".85 .15 .15 1"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder" ctrlrange="-12 12"/></actuator>
</mujoco>"""


def target(t):
    return AMP * np.sin(2 * np.pi * FREQ * t)


class Arm:
    """One arm, its controller and its "real-world" effects. step() = 1 ms."""

    def __init__(self, payload=0.5, friction=0.0, noise_deg=0.0, delay_s=0.0, seed=0):
        self.m = mujoco.MjModel.from_xml_string(arm_xml(payload, friction))
        self.d = mujoco.MjData(self.m)
        self.nominal = mujoco.MjModel.from_xml_string(arm_xml())     # what the controller believes
        self.dn = mujoco.MjData(self.nominal)
        self.noise_deg, self.delay_s, self.seed = noise_deg, delay_s, seed
        self.dt_c = 1.0 / CONTROL_HZ
        self.every = int(round(self.dt_c / self.m.opt.timestep))
        self.press_id = self.m.joint("press").qposadr[0]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.rng = np.random.default_rng(self.seed)
        self.queue = [0.0] * (1 + int(round(self.delay_s / self.dt_c)))
        self.q_prev = None
        self.n_step = 0

    def step(self):
        d, dn = self.d, self.dn
        if self.n_step % self.every == 0:
            q_meas = d.qpos[0] + np.radians(self.noise_deg) * self.rng.standard_normal()
            qd_meas = 0.0 if self.q_prev is None else (q_meas - self.q_prev) / self.dt_c
            self.q_prev = q_meas
            dn.qpos[0], dn.qvel[0] = q_meas, 0.0
            mujoco.mj_forward(self.nominal, dn)
            qd_ref = AMP * 2 * np.pi * FREQ * np.cos(2 * np.pi * FREQ * d.time)
            u = KP * (target(d.time) - q_meas) + KD * (qd_ref - qd_meas) + dn.qfrc_bias[0]
            self.queue.append(u)
            d.ctrl[0] = self.queue.pop(0)
        mujoco.mj_step(self.m, d)
        self.n_step += 1


def run(payload=0.5, friction=0.0, noise_deg=0.0, delay_s=0.0, seed=0, render=False):
    arm = Arm(payload, friction, noise_deg, delay_s, seed)
    m, d, press_id = arm.m, arm.d, arm.press_id
    t_log, travel_log, angle_log, frames = [], [], [], []
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.28, 0, 0.98]
    cam.distance, cam.elevation, cam.azimuth = 1.0, -5, 90
    renderer = mujoco.Renderer(m, 480, 640) if render else None

    while d.time < T_END:
        arm.step()
        t_log.append(d.time)
        travel_log.append(d.qpos[press_id])
        angle_log.append(d.qpos[0])
        if render and len(frames) < d.time * FPS:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
    if renderer:
        renderer.close()
    t, travel = np.array(t_log), np.array(travel_log)

    outcomes, depths = [], []
    for k in range(N_PRESS):
        t_peak = (0.25 + k) / FREQ
        win = np.abs(t - t_peak) < 0.25 / FREQ
        depth = travel[win].max()
        depths.append(depth)
        outcomes.append("missed" if depth < OK_MIN else "slammed" if depth > OK_MAX else "pressed")
    return t, travel, np.array(angle_log), outcomes, depths, frames


def label(frames, top, events, t_peaks):
    """Title on every frame; after each press, show its outcome."""
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    except Exception:  # pragma: no cover
        font = ImageFont.load_default()
    colours = {"pressed": (20, 120, 60), "missed": (200, 30, 30), "slammed": (200, 30, 30)}
    out = []
    for i, f in enumerate(frames):
        t = i / FPS
        im = Image.fromarray(f)
        dr = ImageDraw.Draw(im)
        dr.text((16, 12), top, fill=(30, 30, 30), font=font)
        done = [(e, tp) for e, tp in zip(events, t_peaks) if t > tp + 0.15]
        x = 16
        for e, _ in done:
            word = "✓" if e == "pressed" else "✗"
            dr.text((x, im.height - 40), word, fill=colours[e], font=font)
            x += 30
        if done:
            dr.text((x + 6, im.height - 40), done[-1][0], fill=colours[done[-1][0]], font=font)
        out.append(np.asarray(im))
    return out


def main():
    face, n, th = button_pose()
    print(f"Button: the perfect arm presses it {PRESS_AT_PEAK * 1000:.0f} mm at the top of the swing; "
          f"{OK_MIN * 1000:.0f}-{OK_MAX * 1000:.0f} mm counts as pressed.")
    print(f"1 deg at the shoulder = {L_ARM * np.radians(1) * 1000:.1f} mm at the tip "
          f"(5.6 deg = {L_ARM * np.radians(5.6) * 1000:.0f} mm)\n")
    print(f"{'arm':14} {'pressed':>8} {'missed':>7} {'slammed':>8}   depth at each press [mm] (seed 0)")
    table, demo = {}, {}
    for name, eff in EFFECTS.items():
        outs, depth0 = [], None
        for seed in SEEDS:
            r = run(**eff, seed=seed, render=(seed == 0 and name in ("simulation", "all four")))
            outs += r[3]
            if seed == 0:
                depth0 = r[4]
                demo[name] = r
        table[name] = {k: outs.count(k) for k in ("pressed", "missed", "slammed")}
        c = table[name]
        print(f"{name:14} {c['pressed']:5d}/{len(outs)} {c['missed']:7d} {c['slammed']:8d}   "
              + " ".join(f"{1000 * x:4.1f}" for x in depth0))

    t_peaks = [(0.25 + k) / FREQ for k in range(N_PRESS)]
    sim, real = demo["simulation"], demo["all four"]
    panels = [label(sim[5], "simulation (the model)", sim[3], t_peaks),
              label(real[5], "\"real\" arm: all four effects", real[3], t_peaks)]
    video = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    media.write_video(str(OUT / "contact_is_binary.mp4"), video, fps=FPS)
    media.write_image(str(OUT / "contact_is_binary_frame.png"), video[int(FPS * t_peaks[1])])

    names = list(table)
    total = len(SEEDS) * N_PRESS
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    for nm, colour, lw in (("simulation", "#2e4e3f", 1.6), ("all four", "#c0392b", 1.0)):
        r = demo[nm]
        a1.plot(r[0], 1000 * r[1], color=colour, lw=lw, label=nm)
    a1.axhspan(1000 * OK_MIN, 1000 * OK_MAX, color="#2e4e3f", alpha=0.10, lw=0)
    a1.axhline(1000 * STOP, color="#555", lw=0.8, ls="--")
    a1.text(0.05, 1000 * (OK_MIN + OK_MAX) / 2, "counts as pressed", va="center", fontsize=9, color="#2e4e3f")
    a1.text(0.05, 1000 * STOP + 0.3, "end stop", fontsize=9, color="#555")
    a1.set(xlabel="time [s]", ylabel="button travel [mm]", xlim=(0, T_END), ylim=(-0.5, 11.5))
    a1.legend(frameon=False, loc="upper right", fontsize=9)
    ok = [table[k]["pressed"] for k in names]
    a2.barh(names[::-1], [100 * v / total for v in ok[::-1]],
            color=["#c0392b"] + ["#9aa5a0"] * 4 + ["#2e4e3f"])
    for i, v in enumerate(ok[::-1]):
        a2.text(100 * v / total + 2, i, f"{v}/{total}", va="center", fontsize=9)
    a2.set(xlabel="presses that worked [%]", xlim=(0, 118))
    fig.tight_layout()
    fig.savefig(OUT / "contact_is_binary.png", dpi=150)
    print(f"\nSaved {OUT / 'contact_is_binary.mp4'} and contact_is_binary.png")
    return table


# ==========================================================================
# Viewer: the six arms side by side, pressing their buttons live
# ==========================================================================
SPACING = 0.6                        # metres between the arms (along x)
ARM_RGB = {"simulation": (0.2, 0.7, 0.4), "model error": (0.35, 0.55, 0.95),
           "contact": (0.65, 0.45, 0.9), "sensor noise": (0.95, 0.75, 0.2),
           "latency": (0.3, 0.8, 0.85), "all four": (0.95, 0.45, 0.7)}
BUTTON_RGB = {None: (0.6, 0.6, 0.6), "pressed": (0.15, 0.8, 0.25),
              "missed": (0.9, 0.12, 0.1), "slammed": (0.9, 0.12, 0.1)}
MARK = {"pressed": "ok", "missed": "MISS", "slammed": "SLAM"}
SHORT = {"simulation": "sim", "model error": "model", "contact": "contact",
         "sensor noise": "noise", "latency": "latency", "all four": "all four"}


def outcome(depth):
    return "missed" if depth < OK_MIN else "slammed" if depth > OK_MAX else "pressed"


def show_viewer(table, speed):
    import mujoco.viewer

    worlds = []
    for i, (name, eff) in enumerate(EFFECTS.items()):
        arm = Arm(**eff, seed=0)             # seed 0: the runs of the depth column
        m = arm.m
        link = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("arm").id
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
        m.geom_rgba[link, :3] = ARM_RGB[name]
        floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
        if i == 0:                           # the viewer's model: one floor and light for all
            m.geom_pos[floor, 0] = SPACING * 2.5 + 0.25
            m.geom_size[floor, :2] = [SPACING * 3 + 0.6, 1.0]
            m.light_type[0] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        else:                                # group 5 is hidden: no second floor
            m.geom_group[floor] = 5
        worlds.append(dict(name=name, arm=arm, x=i * SPACING, button=m.geom("button").id))
    m0, d0 = worlds[0]["arm"].m, worlds[0]["arm"].d
    keys = viz.Keys()
    fig = viz.make_figure("button travel [mm]", [0, 10], [0, 10],
                          [(w["name"], ARM_RGB[w["name"]]) for w in worlds]
                          + [("2 mm", (0.5, 0.5, 0.5)), ("9 mm", (0.5, 0.5, 0.5))],
                          xformat="%.0f", yformat="%.0f", grid=(6, 6))
    t_peaks = [(0.25 + k) / FREQ for k in range(N_PRESS)]

    def reset():
        for w in worlds:
            w["arm"].reset()
            mujoco.mj_forward(w["arm"].m, w["arm"].d)
            w.update(depth=[None] * N_PRESS, result=[None] * N_PRESS)
        viz.clear(fig)
        for line, y in ((len(worlds), OK_MIN), (len(worlds) + 1, OK_MAX)):
            viz.add_point(fig, line, 0, 1000 * y)
            viz.add_point(fig, line, 10, 1000 * y)

    def tick():
        """One 1 ms step of every arm; track the depth of each press as in run()."""
        for i, w in enumerate(worlds):
            arm = w["arm"]
            d = arm.d
            if d.time >= T_END:
                continue
            arm.step()
            travel = d.qpos[arm.press_id]
            for k, tp in enumerate(t_peaks):
                if abs(d.time - tp) < 0.25 / FREQ:
                    w["depth"][k] = travel if w["depth"][k] is None else max(w["depth"][k], travel)
                elif d.time > tp and w["result"][k] is None and w["depth"][k] is not None:
                    w["result"][k] = outcome(w["depth"][k])
            if arm.n_step % 10 == 0:
                viz.add_point(fig, i, d.time, 1000 * travel)

    def button_state(w, t):
        """Live colour: during a press its depth so far, after it the result."""
        for k, tp in enumerate(t_peaks):
            if abs(t - tp) < 0.25 / FREQ:
                dep = w["depth"][k]
                return None if dep is None or dep < OK_MIN else outcome(dep)
        done = [r for r in w["result"] if r is not None]
        return done[-1] if done else None

    def panel():
        t = worlds[0]["arm"].d.time
        labels = [f"t = {t:.2f} s"]
        values = ["4 seeds    this run (seed 0), press by press"]
        for w in worlds:
            marks = [MARK[r] for r in w["result"] if r is not None]
            labels.append(w["name"])
            values.append(f"{table[w['name']]['pressed']:2d}/{len(SEEDS) * N_PRESS}      "
                          f"{marks.count('ok')}/{len(marks)}   " + " ".join(marks))
        return "\n".join(labels), "\n".join(values)

    face, n, _ = button_pose()
    lamp = face + 0.05 * n + [0, 0.09]       # on the rod, just above the button housing

    def decorate(scn):
        """Name and score above each arm, and a lamp in the button's colour."""
        for w in worlds:
            done = [r for r in w["result"] if r is not None]
            text = f"{SHORT[w['name']]} {done.count('pressed')}/{len(done)}"
            viz.add_label(scn, [w["x"] + 0.05, 0, 1.32], text, (*ARM_RGB[w["name"]], 1))
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03] * 3,
                         [w["x"] + lamp[0], 0, lamp[1]], (*BUTTON_RGB[button_state(w, w["arm"].d.time)], 1))

    per_frame = 8                            # 8 steps of 1 ms per frame
    frame_dt = per_frame * m0.opt.timestep / speed
    reset()
    with mujoco.viewer.launch_passive(m0, d0, key_callback=keys,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [SPACING * 2.5 + 0.2, 0, 0.92]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.2, -3, 90
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            singles, keys.single = keys.single, 0
            n = (0 if keys.paused else per_frame) + 10 * singles
            with v.lock():
                for _ in range(n):
                    tick()
                v.user_scn.ngeom = 0
                for w in worlds:
                    m, d = w["arm"].m, w["arm"].d
                    m.geom_rgba[w["button"], :3] = BUTTON_RGB[button_state(w, d.time)]
                    mujoco.mj_kinematics(m, d)   # draw the pose after the last step
                    if w is not worlds[0]:
                        viz.add_world(v.user_scn, m, d, v.opt, v.perturb, offset=[w["x"], 0, 0],
                                      cat=mujoco.mjtCatBit.mjCAT_ALL)
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            extra = [("button + lamp", "green: 2-9 mm, counts   red: missed or slammed"),
                     ("plot", "grey lines: the 2-9 mm band")]
            if d0.time >= T_END:
                extra.append((f"t = {T_END:.1f} s", "finished: Backspace to run again"))
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPLEFT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, speed, step_text="10 ms", reset_text="run again",
                                 extra=extra)),
            ], [fig], fig_w=3)
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    results = main()
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(results, args.speed)
        plt.show()
