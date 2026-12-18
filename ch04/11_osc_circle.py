"""Lecture 4, slides 25, 31, 32 and 36: operational space control, drawing a circle.

The end-effector site "ee" of the torque-controlled Panda (ctrl = joint
torque, see panda_torque.py) follows

    x*(t) = c + r (cos wt, sin wt, 0),   r = 0.1 m, one turn every 4 s

with two controllers (slide 36, steps 1 and 2):

  jt   Jacobian transpose   tau = J^T (Kp e_x + Kd de_x) + c(q, qdot)
  osc  full OSC (slide 32)  F = Lam (xdd* + Kp e_x + Kd de_x), tau = J^T F + c

Both add a null-space posture term (slide 31: the Panda has 7 joints for 3
position coordinates). Step 3, "push the arm", applies a 10 N force to the
hand while it holds a point, and measures how far it yields.

The script prints the numbers for both controllers and both gain sets and
saves a plot, then opens a MuJoCo viewer with both arms side by side:
  red  Jacobian transpose      blue  full OSC
with their hand trails, the target circle (gold) and the moving target.
Enter switches Kp = 400 / Kp = 50 (at 50 the JT circle turns into a tilted
ellipse), P runs the push test (10 N at the hand along x, then y, then z;
the panel compares the yield with F/Kp and Lam^-1 F/Kp). Plots: the hand
path around the centre, and the tracking error. Then the matplotlib plot
opens. Space pauses, Right arrow steps 2 ms, Backspace restarts.

Run:   python 11_osc_circle.py                     (numbers, viewer, plot)
       python 11_osc_circle.py --mode osc          (viewer with one arm: jt or osc)
       python 11_osc_circle.py --no-window         (numbers + saved plot only;
                                                    --headless does the same)
macOS: mjpython 11_osc_circle.py
In the viewer you can also double-click the red hand and Ctrl + right-drag.
"""

import argparse
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

import live_view as lv
from panda_torque import Q_HOME, load_panda_torque

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

R, PERIOD = 0.1, 4.0                 # circle radius [m], seconds per turn
W = 2 * np.pi / PERIOD
KP, KD = 400.0, 40.0                 # task-space gains (same numbers for both)
SOFT = (50.0, 14.0)                  # low gains: makes the JT ellipse visible
KP_NULL, KD_NULL = 10.0, 2.0         # posture gains in the null space


class Controller:
    def __init__(self, m, d, mode, kp=KP, kd=KD):
        self.mode, self.kp, self.kd = mode, kp, kd
        self.ee = m.site("ee").id
        # Circle centre: start the circle at the current hand position.
        self.c = d.site_xpos[self.ee] - np.array([R, 0, 0])
        self.hold = None             # if set, hold this point instead
        self.J = np.zeros((3, m.nv))
        self.M = np.zeros((m.nv, m.nv))

    def target(self, t):
        if self.hold is not None:
            return self.hold, np.zeros(3), np.zeros(3)
        s, c = np.sin(W * t), np.cos(W * t)
        x = self.c + R * np.array([c, s, 0])
        dx = R * W * np.array([-s, c, 0])
        ddx = -R * W ** 2 * np.array([c, s, 0])
        return x, dx, ddx

    def __call__(self, m, d):
        x_des, dx_des, xdd_des = self.target(d.time)
        ee, J, M = self.ee, self.J, self.M
        # ---- slide 32, line by line ------------------------------------
        mujoco.mj_jacSite(m, d, J, None, ee)         # position Jacobian of the site
        mujoco.mj_fullM(m, d, M)
        Minv = np.linalg.inv(M)
        Lam = np.linalg.inv(J @ Minv @ J.T)
        x, dx = d.site_xpos[ee], J @ d.qvel
        if self.mode == "osc":
            F = Lam @ (xdd_des + self.kp * (x_des - x) + self.kd * (dx_des - dx))
        else:                                        # Jacobian transpose
            F = self.kp * (x_des - x) + self.kd * (dx_des - dx)
        tau = J.T @ F + d.qfrc_bias
        # ---- null space: hold a comfortable posture without moving the hand
        # Dynamically consistent projector N = I - J^T Jbar^T, Jbar = M^-1 J^T Lam
        N = np.eye(m.nv) - J.T @ Lam @ J @ Minv
        tau += N @ (KP_NULL * (Q_HOME - d.qpos) - KD_NULL * d.qvel)
        d.ctrl[:] = tau
        return x.copy(), x_des


def run_headless(mode, kp=KP, kd=KD, T=8.0):
    """Two turns of the circle, then the push test. Returns numbers + path."""
    m, d = load_panda_torque()
    ctl = Controller(m, d, mode, kp, kd)
    path, errs = [], []
    while d.time < T:
        x, x_des = ctl(m, d)
        mujoco.mj_step(m, d)
        path.append(x)
        errs.append(np.linalg.norm(x_des - x))
    path, errs = np.array(path), np.array(errs)
    # Second turn only (the first includes the start-up transient).
    turn2 = path[int(PERIOD / m.opt.timestep):]
    rel = turn2 - ctl.c
    radius_x, radius_y = np.ptp(rel[:, 0]) / 2, np.ptp(rel[:, 1]) / 2

    # ---- step 3: push the hand while it holds a point -------------------
    # The 10 N force acts AT the ee site: its joint-space equivalent is
    # J^T F, written to qfrc_applied every step. (d.xfrc_applied would push
    # at the hand's centre of mass, a few cm away, adding a moment.)
    ctl.hold = d.site_xpos[ctl.ee].copy()
    Jp = np.zeros((3, m.nv))
    pushes = {}
    for axis, name in [(0, "x"), (1, "y"), (2, "z")]:
        t_end = d.time + 1.5
        while d.time < t_end:                       # settle
            ctl(m, d)
            mujoco.mj_step(m, d)
        x0 = d.site_xpos[ctl.ee].copy()
        force = np.zeros(3)
        force[axis] = 10.0                          # 10 N at the ee site
        t_end = d.time + 2.0
        while d.time < t_end:                       # let it settle under load
            mujoco.mj_jacSite(m, d, Jp, None, ctl.ee)
            d.qfrc_applied[:] = Jp.T @ force
            ctl(m, d)
            mujoco.mj_step(m, d)
        disp = d.site_xpos[ctl.ee] - x0
        # Lambda at this pose, for the prediction
        J = np.zeros((3, m.nv)); M = np.zeros((m.nv, m.nv))
        mujoco.mj_jacSite(m, d, J, None, ctl.ee)
        mujoco.mj_fullM(m, d, M)
        Lam = np.linalg.inv(J @ np.linalg.inv(M) @ J.T)
        pushes[name] = (disp[axis], Lam)
        d.qfrc_applied[:] = 0
    return dict(path=path, c=ctl.c, rms=np.sqrt(np.mean(errs[len(errs) // 2:] ** 2)),
                rx=radius_x, ry=radius_y, pushes=pushes)


# ==========================================================================
# Viewer: both controllers side by side
# ==========================================================================
KEY_GAINS, KEY_P = lv.KEY_ENTER, 80
PUSH_N = 10.0
PUSH_PHASES = [("settle", 1.5), ("push", 2.0), ("release", 1.0)]


def run_viewer(modes, speed):
    m, d0 = load_panda_torque()
    h = m.opt.timestep
    names = {"jt": "Jacobian transpose", "osc": "full OSC"}
    colors = {"jt": lv.COLORS[0], "osc": lv.COLORS[1]}
    worlds = [dict(mode=mode, d=d0 if k == 0 else mujoco.MjData(m),
                   off=np.array([0, 1.0 * k, 0]), rgb=colors[mode])
              for k, mode in enumerate(modes)]
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    paint = [i for i in range(m.ngeom) if m.geom_group[i] < 3 and m.geom_bodyid[i] > 0]
    m.geom_matid[paint] = -1
    m.geom_rgba[paint] = (*colors[modes[0]], 1)      # the viewer's own arm
    st = {"gains": (KP, KD), "push": None, "axis": 0, "result": {}}
    Jp = np.zeros((3, m.nv))

    # x range wider than y: the plot area is about 1.4x wider than tall,
    # so a circle looks round
    f_xy = lv.make_figure("hand path: y - c_y vs x - c_x [m]", [-0.2, 0.2],
                          [-0.15, 0.15],
                          [(names[w["mode"]], w["rgb"]) for w in worlds] +
                          [("target", (1.0, 0.8, 0.2))],
                          xlabel="", xformat="%.2f", yformat="%.2f")
    f_err = lv.make_figure("tracking error [mm]", [0, 8], [0, 30],
                           [(names[w["mode"]], w["rgb"]) for w in worlds],
                           yformat="%.0f")
    th = np.linspace(0, 2 * np.pi, 100)
    xy_line = len(worlds)                            # the target circle's line

    def reset():
        for w in worlds:
            d = w["d"]
            mujoco.mj_resetData(m, d)
            d.qpos[:] = Q_HOME
            mujoco.mj_forward(m, d)
            w["ctl"] = Controller(m, d, w["mode"], *st["gains"])
            w["trail"] = deque(maxlen=int(PERIOD / 0.02))
            w["err"] = 0.0
        st["push"], st["result"] = None, {}
        lv.clear(f_xy, f_err)
        f_err.range[0] = [0, 8]
        lv.set_line(f_xy, xy_line, R * np.cos(th), R * np.sin(th))

    def tick():
        p = st["push"]
        if p is not None:                            # push test state machine
            p["t"] += h
            phase, dur = PUSH_PHASES[p["phase"]]
            if p["t"] >= dur:
                if phase == "push":                  # measure, then release
                    for w in worlds:
                        x = w["d"].site_xpos[w["ctl"].ee]
                        w["disp"] = (x - w["x0"])[st["axis"]]
                    record_push()
                p["phase"] += 1
                p["t"] = 0.0
                if p["phase"] == len(PUSH_PHASES):   # back to the circle
                    for w in worlds:
                        w["ctl"].hold = None
                    st["axis"] = (st["axis"] + 1) % 3
                    st["push"] = None
                elif PUSH_PHASES[p["phase"]][0] == "push":
                    for w in worlds:
                        w["x0"] = w["d"].site_xpos[w["ctl"].ee].copy()
        for w in worlds:
            d, ctl = w["d"], w["ctl"]
            d.qfrc_applied[:] = 0
            if st["push"] is not None and PUSH_PHASES[st["push"]["phase"]][0] == "push":
                force = np.zeros(3)
                force[st["axis"]] = PUSH_N           # 10 N AT the ee site: J^T F
                mujoco.mj_jacSite(m, d, Jp, None, ctl.ee)
                d.qfrc_applied[:] = Jp.T @ force
            x, x_des = ctl(m, d)
            mujoco.mj_step(m, d)
            w["err"] = np.linalg.norm(x_des - x)
        k = round(worlds[0]["d"].time / h)
        if k % 10 == 0:                              # every 20 ms
            t = worlds[0]["d"].time
            lv.page(f_err, t)
            for i, w in enumerate(worlds):
                x = w["d"].site_xpos[w["ctl"].ee].copy()
                w["trail"].append(x)
                rel = x - w["ctl"].c
                lv.add_point(f_xy, i, rel[0], rel[1])
                lv.add_point(f_err, i, t, min(1e3 * w["err"], 30))

    def record_push():
        res = {}
        for w in worlds:
            d, ee = w["d"], w["ctl"].ee
            J, M = np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
            mujoco.mj_jacSite(m, d, J, None, ee)
            mujoco.mj_fullM(m, d, M)
            Lam = np.linalg.inv(J @ np.linalg.inv(M) @ J.T)
            f_ext = np.zeros(3)
            f_ext[st["axis"]] = PUSH_N
            kp = w["ctl"].kp
            res[w["mode"]] = (w["disp"], PUSH_N / kp,
                              (np.linalg.inv(Lam) @ f_ext)[st["axis"]] / kp)
        st["result"] = dict(axis="xyz"[st["axis"]], res=res)

    def start_push():
        if st["push"] is None:
            for w in worlds:
                w["ctl"].hold = w["d"].site_xpos[w["ctl"].ee].copy()
            st["push"] = dict(phase=0, t=0.0)

    def toggle_gains():
        st["gains"] = SOFT if st["gains"] == (KP, KD) else (KP, KD)
        keys.reset = True

    def draw(scn):
        gold = (1.0, 0.8, 0.2, 1.0)
        for k, w in enumerate(worlds):
            off, ctl = w["off"], w["ctl"]
            if k > 0:
                lv.add_world(scn, m, w["d"], opt, pert, offset=off, rgba=w["rgb"])
            circle = [ctl.c + R * np.array([np.cos(a), np.sin(a), 0]) + off
                      for a in np.linspace(0, 2 * np.pi, 65)]
            lv.add_polyline(scn, circle, (1.0, 0.8, 0.2, 0.6), 0.0015)
            lv.add_polyline(scn, [p + off for p in w["trail"]], (*w["rgb"], 1), 0.003)
            lv.add_sphere(scn, ctl.target(w["d"].time)[0] + off, 0.012, gold)
            if st["push"] is not None and PUSH_PHASES[st["push"]["phase"]][0] == "push":
                x = w["d"].site_xpos[ctl.ee] + off
                f = np.zeros(3)
                f[st["axis"]] = 0.015 * PUSH_N       # 1.5 cm per N
                lv.add_arrow(scn, x - f, x, (1, 1, 1, 1), 0.008)
            lv.add_label(scn, ctl.c + off + [0, 0, 0.18], names[w["mode"]])

    def panel():
        kp, kd = st["gains"]
        labels = ["gains", "time"]
        values = [f"Kp = {kp:.0f}, Kd = {kd:.0f} (task space)",
                  f"{worlds[0]['d'].time:.2f} s"]
        for w in worlds:
            labels.append(names[w["mode"]])
            values.append(f"error {1e3 * w['err']:5.1f} mm")
        if st["push"] is not None:
            phase = PUSH_PHASES[st["push"]["phase"]][0]
            labels.append("push test")
            values.append(f"{phase}: 10 N along {'xyz'[st['axis']]}")
        r = st["result"]
        if r:
            labels.append(f"last push ({r['axis']})")
            values.append("yield | F/Kp | Lam^-1 F/Kp  [mm]")
            for mode, (disp, jt_pred, osc_pred) in r["res"].items():
                labels.append("  " + names[mode])
                values.append(f"{1e3 * disp:6.2f} | {1e3 * jt_pred:5.1f} | {1e3 * osc_pred:6.2f}")
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 2.0, -35, 180
        cam.lookat[:] = [0.45, 0.7, 0.5]

    keys = lv.Keys({KEY_GAINS: ("Enter: Kp 400 / 50, restart", toggle_gains),
                    KEY_P: ("P: push test (x, y, z)", start_push)})
    lv.run(m, d0, tick=tick, reset=reset, sim_dt=h, speed=speed, draw=draw,
           panels=panel, plots=lambda: [f_err, f_xy], camera=camera, keys=keys)


def circle_video(kp=SOFT[0], kd=SOFT[1], T=8.0, fps=30):
    """The video on the slide: Jacobian transpose (left) and full OSC (right)
    with soft gains, the target circle in gold and the hand path in colour."""
    import matplotlib
    import mediapy
    from PIL import Image, ImageDraw, ImageFont

    lanes = []
    for mode in ("jt", "osc"):
        m, d = load_panda_torque()
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        lanes.append([mode, m, d, Controller(m, d, mode, kp, kd), [], mujoco.Renderer(m, 600, 640)])
    cam = mujoco.MjvCamera()
    c = lanes[0][3].c
    cam.lookat[:] = c + np.array([0.0, 0.0, 0.04])          # in front of the arm, looking back at it
    cam.distance, cam.azimuth, cam.elevation = 0.85, 180, -35
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 28)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    names = {"jt": "Step 1: Jacobian transpose", "osc": "Step 2: full OSC"}
    th = np.linspace(0, 2 * np.pi, 60)
    frames = []
    for k in range(int(T * fps) + 1):
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for i, lane in enumerate(lanes):
            mode, m, d, ctl, path, r = lane
            while d.time < k / fps - 1e-9:
                x, _ = ctl(m, d)
                mujoco.mj_step(m, d)
                path.append(d.site_xpos[ctl.ee].copy())
            r.update_scene(d, cam)
            scn = r.scene
            for a in th:                                   # the target circle, gold
                if scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.005, 0, 0],
                                        ctl.c + R * np.array([np.cos(a), np.sin(a), 0]), np.eye(3).ravel(),
                                        np.array([0.9, 0.7, 0.1, 1.0], dtype=np.float32))
                    scn.ngeom += 1
            for p in path[::25][-120:]:                    # the hand path, coloured
                if scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.005, 0, 0], p,
                                        np.eye(3).ravel(),
                                        np.array([0.85, 0.25, 0.2, 1.0] if mode == "jt" else [0.2, 0.45, 0.8, 1.0],
                                                 dtype=np.float32))
                    scn.ngeom += 1
            canvas.paste(Image.fromarray(r.render()), (i * 640, 60))
            draw.text((i * 640 + 320, 18), names[mode], font=font, fill=(40, 40, 40), anchor="mt")
        draw.text((24, 690), f"t = {k / fps:.2f} s   Kp = {kp:g}, Kd = {kd:g}   gold: target circle (r = 0.1 m)",
                  font=small, fill=(60, 60, 60), anchor="lm")
        frames.append(np.asarray(canvas))
    for lane in lanes:
        lane[5].close()
    frames += [frames[-1]] * fps
    mp4 = OUT / "osc_circle.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} (left: Jacobian transpose, right: full OSC, Kp = {kp:g})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["both", "jt", "osc"], default="both",
                        help="which controller(s) the viewer shows")
    parser.add_argument("--no-window", "--headless", dest="no_window",
                        action="store_true",
                        help="no windows: print the numbers and save the plot")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: windows are the default now
    args = parser.parse_args()
    args.show = not args.no_window

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    for row, (kp, kd) in enumerate([(KP, KD), SOFT]):
        for ax, (mode, title) in zip(axs[row], [("jt", "Step 1: Jacobian transpose"),
                                                ("osc", "Step 2: full OSC")]):
            r = run_headless(mode, kp, kd)
            print(f"=== {title} (Kp = {kp:.0f}, Kd = {kd:.0f}) ===")
            print(f"RMS tracking error (last 4 s): {r['rms'] * 1e3:6.1f} mm")
            print(f"second turn: half-width in x {r['rx'] * 1e3:6.1f} mm, "
                  f"in y {r['ry'] * 1e3:6.1f} mm (target 100 mm)")
            if row == 0:
                print("push 10 N at the hand, measured displacement vs predictions:")
                for name, (disp, Lam) in r["pushes"].items():
                    i = "xyz".index(name)
                    f_ext = np.zeros(3)
                    f_ext[i] = 10.0
                    pred_osc = (np.linalg.inv(Lam) @ f_ext)[i] / kp
                    print(f"  {name}: {disp * 1e3:6.2f} mm | F/Kp = {10 / kp * 1e3:5.1f} mm"
                          f" | Lam^-1 F / Kp = {pred_osc * 1e3:6.2f} mm"
                          f" (Lam_{name}{name} = {Lam[i, i]:.2f} kg)")
            p, c = r["path"], r["c"]
            ax.plot(p[:, 0] - c[0], p[:, 1] - c[1], lw=1, label="hand path")
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(R * np.cos(th), R * np.sin(th), "k--", lw=1, label="target circle")
            ax.set(title=f"{title}, Kp = {kp:.0f}", xlabel="x - c_x [m]",
                   ylabel="y - c_y [m]")
            ax.set_aspect("equal")
            ax.locator_params(nbins=5)
            ax.legend(fontsize=8)
            print()
    print("Jacobian transpose: the hand yields by F/Kp in every direction (a spring")
    print("of stiffness Kp). Full OSC as on slide 31 yields by Lam^-1 F / Kp: its")
    print("stiffness is Lam*Kp, which differs per direction and per pose.")
    fig.tight_layout()
    png = OUT / "osc_circle.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    circle_video()
    if args.show:
        print("\nOpening the viewer: close it to see the plot.")
        modes = ["jt", "osc"] if args.mode == "both" else [args.mode]
        run_viewer(modes, args.speed)
        plt.show()


if __name__ == "__main__":
    main()
