"""Lecture 5, slides 10 and 19 (demo 1, run 2): contact settings for a stable grasp.

The pick-and-place of 06 is repeated with different contact settings:

  baseline              elliptic cone, impratio 10, condim 4 on the pads
  condim 3              no torsional friction at the pads
  pyramidal             pyramidal cone (impratio 10 kept)
  pyramidal, impratio 1 pyramidal cone and the default impratio
  run 2 of slide 19     pyramidal cone and condim 3
  run 2 + impratio 1    pyramidal cone, condim 3 and the default impratio

each with two grasps:
  centred       the fingers close on the middle of the box
  off-centre    the fingers close 15 mm from the middle, so gravity twists
                the box about the finger axis (what torsional friction resists)

The box is held 3 s in the air before it is moved, to show slow creep.

Last part: the gripper row of slide 10, "squeeze is set by the limit, not
the target", checked on the Menagerie gripper actuator.

The script prints the tables, saves a plot and an MP4 to outputs/ and then
opens two windows:
  1. MuJoCo viewer: a replay of the recorded runs, two worlds side by side.
     Left: the baseline settings. Right (shifted 1 m): the settings you
     pick with keys 1-6. Enter switches both between the centred and the
     off-centre grasp. Contact points and forces are shown for the left
     world. Panels give each run's numbers from the table; plots show box
     rotation and box height for both.
     Space pause / resume, Right arrow one point (10 ms) while paused,
     Backspace replay from the start.
  2. Matplotlib: the saved plot.

Run:   python 07_grasp_settings.py
       python 07_grasp_settings.py --speed 2      (faster replay)
       python 07_grasp_settings.py --no-window    (terminal, PNG, MP4 only)
macOS: mjpython 07_grasp_settings.py
"""

import argparse
import importlib
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import OUT, load_model, make_camera, save_video

# Module names that start with a digit cannot be imported with "import",
# but importlib can load them.
pp = importlib.import_module("06_pick_and_place")

VARIANTS = {
    "baseline (slide 10)": dict(),
    "condim 3": dict(pad_condim=3),
    "pyramidal": dict(cone="pyramidal"),
    "pyramidal, impratio 1": dict(cone="pyramidal", impratio=1),
    "run 2: pyramidal + condim 3": dict(cone="pyramidal", pad_condim=3),
    "run 2 + impratio 1": dict(cone="pyramidal", pad_condim=3, impratio=1),
}
GRASPS = {"centred": (0.0, 0.0, 0.0), "off-centre": (0.0, 0.015, 0.0)}
HOLD = 300        # 300 x 10 ms = 3 s holding the box in the air


def set_gripper(m, kp, kv, force_limit):
    """Change the Menagerie gripper servo (actuator 8, index 7).

    Its ctrl 0..255 maps to a tendon length 0..0.04 m, so the gain is
    kp * 0.04 / 255; the bias terms are -kp * length - kv * velocity.
    """
    a = 7
    m.actuator_gainprm[a, 0] = kp * 0.04 / 255
    m.actuator_biasprm[a, 1:3] = [-kp, -kv]
    m.actuator_forcerange[a] = [-force_limit, force_limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output, PNG and MP4 only, no windows")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="replay speed in the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: now the default
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)

    # ----------------------------------------------------------------------
    # 1. Contact settings x grasp position
    # ----------------------------------------------------------------------
    print("=== 1. Pick-and-place with different contact settings ===")
    head = (f"{'settings':28} {'grasp':10} {'raised':>7} {'slip':>6} "
            f"{'turn in':>8} {'turn':>7} {'placed':>7}  result")
    unit = (f"{'':28} {'':10} {'[mm]':>7} {'[mm]':>6} {'lift[deg]':>8} "
            f"{'carry':>7} {'off[mm]':>7}")
    print(head)
    print(unit)
    logs, results, trajs, models = {}, {}, {}, {}
    for gname, offset in GRASPS.items():
        for vname, kw in VARIANTS.items():
            m = load_model(**kw)
            traj = []                         # qpos per point, for the replay
            log = pp.pick_and_place(m, grasp_offset=offset, hold_steps=HOLD,
                                    verbose=False,
                                    on_step=lambda d: traj.append(
                                        d.qpos.copy()))
            r = pp.check(log, verbose=False)
            logs[(vname, gname)] = log
            results[(vname, gname)] = r
            trajs[(vname, gname)] = np.array(traj)
            models[vname] = m
            print(f"{vname:28} {gname:10} {r['lifted'] * 1e3:7.1f} "
                  f"{r['slip'] * 1e3:6.1f} {r['turn_lift']:8.1f} "
                  f"{r['turn_carry']:7.1f} {r['place_err'] * 1e3:7.1f}  "
                  f"{'ok' if r['ok'] else 'FAILED'}")
        print()
    print("raised: box height gained by the lift (the hand rises 100 mm).")
    print("slip: box position in the hand, end of lift vs end of move.")
    print("turn in lift / carry: box rotation in the hand [deg].")
    print("Without torsional friction (condim 3) the off-centre box swings")
    print("about the finger axis; with a pyramidal cone and impratio 1 it")
    print("also creeps (centred) or slides out (off-centre).")

    # ----------------------------------------------------------------------
    # 2. Gripper force: limit or gain?
    # ----------------------------------------------------------------------
    print("\n=== 2. What sets the squeeze? (slide 10, gripper row) ===")
    print(f"{'gripper servo':38} {'finger force [N]':>17}")
    for label, kp, kv, lim in [
            ("Menagerie: kp 100 N/m, limit 100 N", 100, 10, 100),
            ("stiff: kp 2000 N/m, limit 20 N", 2000, 100, 20),
            ("stiff: kp 2000 N/m, limit 6 N", 2000, 100, 6)]:
        m = load_model()
        set_gripper(m, kp, kv, lim)
        log = pp.pick_and_place(m, hold_steps=HOLD, verbose=False)
        r = pp.check(log, verbose=False)
        print(f"{label:38} {r['force'] / 2:17.2f}   "
              f"{'ok' if r['ok'] else 'FAILED'}")
    print("Tendon force = kp x (25 mm box half-width) unless the limit is")
    print("lower; each finger gets half of it. With Menagerie's soft servo")
    print("(2.5 N << 100 N) the gain sets the squeeze, not the limit. With a")
    print("stiff servo, the force limit sets it, as the slide describes.")

    # ----------------------------------------------------------------------
    # Plot: off-centre grasp, height and rotation of the box
    # ----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for vname in VARIANTS:
        log = logs[(vname, "off-centre")]
        ax1.plot(log["t"], log["box_z"] * 100, label=vname)
        ax2.plot(log["t"], log["box_angle"], label=vname)
    ax1.set(ylabel="box height [cm]",
            title="Off-centre grasp (15 mm): contact settings decide the hold")
    ax2.set(xlabel="time [s]", ylabel="box rotation [deg]")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "grasp_settings.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")

    # ----------------------------------------------------------------------
    # Video: slide 19 run 2 with the off-centre grasp
    # ----------------------------------------------------------------------
    m = load_model(**VARIANTS["run 2: pyramidal + condim 3"])
    frames, fps = [], 30
    cam = make_camera(lookat=(0.45, -0.1, 0.1), distance=0.9, azimuth=180,
                      elevation=-15)
    with mujoco.Renderer(m, height=480, width=640) as renderer:
        def on_step(d):
            if len(frames) < d.time * fps:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
        pp.pick_and_place(m, grasp_offset=GRASPS["off-centre"],
                          hold_steps=HOLD, on_step=on_step, verbose=False)
    video = OUT / "grasp_run2_offcentre.mp4"
    save_video(video, frames, fps)
    print(f"Saved {video}")
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(models, logs, results, trajs, args.speed)
        plt.show()


# ==========================================================================
# Viewer: replay two runs side by side
# ==========================================================================
OFFSET = np.array([0.0, 1.0, 0.0])      # the right world, shifted along +y
BASE = "baseline (slide 10)"


def show_viewer(models, logs, results, trajs, speed):
    import mujoco.viewer

    names = list(VARIANTS)
    m0 = models[BASE]
    d0 = mujoco.MjData(m0)                # left world: shown by the viewer
    st = {"var": 4, "grasp": "off-centre", "i": 0, "clock": 0.0}
    d1 = {"d": None, "m": None}
    fig_a = viz.make_figure("box rotation [deg]", "", [0, 1], [0, 120], [
        ("baseline", (0.4, 0.8, 1.0)), ("right", (1.0, 0.55, 0.2))],
        xformat="%.0f", yformat="%.0f")
    fig_z = viz.make_figure("box height [cm]", "", [0, 1], [0, 15], [
        ("baseline", (0.4, 0.8, 1.0)), ("right", (1.0, 0.55, 0.2))],
        xformat="%.0f", yformat="%.0f")

    def select(i):
        st["var"] = i
        keys.reset = True

    def toggle_grasp():
        st["grasp"] = ("centred" if st["grasp"] == "off-centre"
                       else "off-centre")
        keys.reset = True

    extra = {viz.key(str(i + 1)): (lambda i=i: select(i))
             for i in range(len(names))}
    extra[viz.KEY_ENTER] = toggle_grasp
    keys = viz.Keys(extra)

    def restart():
        mr = models[names[st["var"]]]
        d1.update(m=mr, d=mujoco.MjData(mr))
        st.update(i=0, clock=0.0)
        viz.clear(fig_a, fig_z)
        t_end = logs[(BASE, st["grasp"])]["t"][-1]
        for f in (fig_a, fig_z):
            f.range[0] = [0, np.ceil(t_end)]
        show_point()

    def show_point():
        i = st["i"]
        for key_, m, d in ((BASE, m0, d0),
                           (names[st["var"]], d1["m"], d1["d"])):
            traj = trajs[(key_, st["grasp"])]
            d.qpos[:] = traj[min(i, len(traj) - 1)]
            mujoco.mj_forward(m, d)
        for line, key_ in enumerate((BASE, names[st["var"]])):
            log = logs[(key_, st["grasp"])]
            j = min(i, len(log["t"]) - 1)
            if i % 4 == 0:                 # every 40 ms: 1000 points max
                viz.add_point(fig_a, line, log["t"][j], log["box_angle"][j])
                viz.add_point(fig_z, line, log["t"][j],
                              log["box_z"][j] * 100)

    def n_points():
        return min(len(trajs[(BASE, st["grasp"])]),
                   len(trajs[(names[st["var"]], st["grasp"])]))

    def advance():
        if st["i"] < n_points() - 1:
            st["i"] += 1
            show_point()

    def run_panel(side, name):
        r = results[(name, st["grasp"])]
        log = logs[(name, st["grasp"])]
        j = min(st["i"], len(log["t"]) - 1)
        left = [side, "now", "raised, slip", "turn lift/carry", "result"]
        right = [name,
                 f"{log['state'][j]}, z {log['box_z'][j] * 1e3:.0f} mm, "
                 f"{log['box_angle'][j]:.0f} deg",
                 f"{r['lifted'] * 1e3:.1f} mm, {r['slip'] * 1e3:.1f} mm",
                 f"{r['turn_lift']:.0f} / {r['turn_carry']:.0f} deg",
                 ("ok" if r["ok"] else "FAILED")
                 + f", {r['place_err'] * 1e3:.1f} mm off goal"]
        return "\n".join(left), "\n".join(right)

    frame_dt = 0.02                       # 2 points of 10 ms per frame at 1x
    with mujoco.viewer.launch_passive(m0, d0, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        v.cam.lookat[:] = [0.3, 0.5, 0.3]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.3, 165, -12
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                if not keys.paused:
                    st["clock"] += frame_dt * speed
                    while st["clock"] >= 0.01:     # one point = 10 ms
                        st["clock"] -= 0.01
                        advance()
                for _ in range(keys.take_single()):
                    advance()
                if keys.paused:
                    show_point()               # e.g. after a viewer reset
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                # The right world: all its geoms (robot base, box, goal),
                # shifted by OFFSET, in their own colours; its floor hidden.
                start = scn.ngeom
                viz.add_ghost(scn, d1["m"], d1["d"], v.opt, v.perturb, None,
                              offset=OFFSET,
                              cat=mujoco.mjtCatBit.mjCAT_ALL, skip_bodies=())
                for g in range(start, scn.ngeom):
                    if scn.geoms[g].type == mujoco.mjtGeom.mjGEOM_PLANE:
                        scn.geoms[g].rgba[3] = 0.0
            v.sync()

            finished = st["i"] >= n_points() - 1
            status = ("finished: Backspace replays" if finished else
                      "PAUSED" if keys.paused else f"replay {speed:g}x")
            viz.overlay(v, [
                ("topleft", *run_panel("LEFT", BASE)),
                ("topright", *run_panel("RIGHT", names[st["var"]])),
                ("bottomleft", *viz.help_panel(status, [
                    ("grasp (Enter)", st["grasp"]),
                    ("1-6", "settings of the right world"),
                    ("Space, Right", "pause, one point = 10 ms"),
                    ("Backspace", "replay"),
                ])),
            ], [fig_z, fig_a])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
