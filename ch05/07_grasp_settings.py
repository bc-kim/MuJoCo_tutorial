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

Run:   python 07_grasp_settings.py           (table, plot, MP4 of run 2)
       python 07_grasp_settings.py --show    (also opens the plot window)
"""

import argparse
import importlib

import matplotlib
import mujoco
import numpy as np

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
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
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
    logs = {}
    for gname, offset in GRASPS.items():
        for vname, kw in VARIANTS.items():
            m = load_model(**kw)
            log = pp.pick_and_place(m, grasp_offset=offset, hold_steps=HOLD,
                                    verbose=False)
            r = pp.check(log, verbose=False)
            logs[(vname, gname)] = log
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
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
