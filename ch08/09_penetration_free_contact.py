"""Lecture 8, slides 36-38 (advanced topic): why thin objects pass through soft
contact, and what penetration-free contact (IPC, OGC) does about it.

Part 1 (slide 36)  A 1 cm ball meets a 2 mm sheet in MuJoCo, default contact,
                   h = 2 ms, at 0.5 to 10 m/s. Three outcomes: it stops (but
                   sinks deeper than the sheet is thick), it is pushed through
                   (the overlap passes the sheet's middle), or it skips the
                   sheet between two steps. Repeated with the stiffest contact
                   allowed (timeconst 4 ms = 2h) and with a 20 mm plate.
Part 2 (slide 37)  The IPC barrier push near contact (formula only, no solver).
Part 3 (slide 38)  A sketch of OGC's offset shell and per-vertex move limit.

Saved to outputs/: 09_ball_through_sheet.mp4 (+ poster), 09_ipc_barrier.png,
09_ogc_sketch.png.

Then the MuJoCo viewer shows the three balls of the video in slow motion,
with a grey dot at every step. Space pauses, Right arrow steps one frame
while paused, Backspace throws again.

Run:   python 09_penetration_free_contact.py               (terminal, files, viewer)
       python 09_penetration_free_contact.py --speed 0.1   (viewer at 0.1x)
       python 09_penetration_free_contact.py --no-window   (terminal and files only)
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

import viewer_helpers as vh

HERE = Path(__file__).parent
OUT = HERE / "outputs"
H = 0.002  # time step, s (MuJoCo default)

GREEN, RED, GOLD, BLUE, GREY = "#2E4E3F", "#C0392B", "#C08A10", "#5B8BD0", "#6B7177"

# ---------------------------------------------------------------------------
# Part 1: a ball against a thin sheet
# ---------------------------------------------------------------------------
ONE_BALL = """
<mujoco>
  <option timestep="{h}" gravity="0 0 0"/>
  <worldbody>
    <geom name="sheet" type="box" size="0.05 0.05 {half}" solref="{tc} 1"/>
    <body name="ball" pos="0 0 {z0}">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.005" mass="0.004" solref="{tc} 1"/>
    </body>
  </worldbody>
</mujoco>"""


def throw(speed, sheet_mm=2.0, timeconst=0.02, t_end=0.3):
    """Throw a 1 cm ball at the sheet; return (outcome, deepest overlap in mm)."""
    half = sheet_mm / 2000
    # Start so that, five steps later, the ball is 6 mm above the sheet. A fast
    # ball's next step then decides alone whether it lands in the sheet or past it.
    z0 = half + 0.005 + 0.006 + 5 * speed * H
    m = mujoco.MjModel.from_xml_string(
        ONE_BALL.format(h=H, half=half, tc=timeconst, z0=z0))
    d = mujoco.MjData(m)
    d.qvel[2] = -speed
    deepest, seen = 0.0, False
    while d.time < t_end:
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            seen = True
            deepest = min(deepest, d.contact[i].dist)
    # seen: at least one step found the ball inside the sheet
    if d.qpos[2] > 0:
        outcome = "stops"
    elif seen:
        outcome = "pushed through"
    else:
        outcome = "skipped (no contact seen)"
    return outcome, max(-deepest * 1000, 0.0) + 0.0  # + 0.0 turns -0.0 into 0.0


def part1():
    print("=== Part 1: a 1 cm ball meets a 2 mm sheet (h = 2 ms) ===")
    print("ball + sheet = 12 mm; the ball moves speed x 2 ms per step")
    results = {}
    for tc, label in [(0.02, "default solref (timeconst 20 ms)"),
                      (0.004, "stiffest allowed (timeconst 4 ms = 2h)")]:
        print(f"\n{label}")
        for v in [0.5, 1, 2, 5, 10]:
            outcome, depth = throw(v, timeconst=tc)
            results[(tc, v)] = (outcome, depth)
            print(f"  {v:4.1f} m/s  ({v * 2:4.0f} mm/step): {outcome:27s} deepest overlap {depth:5.2f} mm")
    outcome, depth = throw(1, sheet_mm=20)
    print(f"\nsame 1 m/s ball, 20 mm plate, default: {outcome}, deepest overlap {depth:.2f} mm")
    return results


# ---------------------------------------------------------------------------
# Part 1b: the three outcomes side by side, for the video and the viewer
# ---------------------------------------------------------------------------
SPEEDS = [0.5, 1.0, 10.0]
LABELS = ["0.5 m/s: stops", "1 m/s: pushed through", "10 m/s: skipped"]
XS = [-0.06, 0.0, 0.06]
VIEW_H = 0.1  # side camera is orthographic: height of the view, m
T_VIDEO = 0.12  # simulated seconds in the video
T_HIT = 0.02  # every ball reaches its sheet at about 20 ms


def three_ball_xml():
    bodies = []
    for i, (x, v) in enumerate(zip(XS, SPEEDS)):
        z0 = 0.001 + 0.005 + 0.006 + v * (T_HIT - 0.006 / max(v, 1e-9))  # same phase as throw()
        bodies.append(f"""
    <geom name="sheet{i}" type="box" size="0.018 0.018 0.001" pos="{x} 0 0" rgba=".30 .42 .36 1"/>
    <body name="ball{i}" pos="{x} 0 {z0}">
      <freejoint/>
      <geom type="sphere" size="0.005" mass="0.004" rgba=".85 .55 .15 1"/>
    </body>""")
    return f"""
<mujoco>
  <option timestep="{H}" gravity="0 0 0"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="0"/><headlight ambient=".25 .25 .25" diffuse=".35 .35 .35" specular="0 0 0"/></visual>
  <asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="16" height="16"/></asset>
  <worldbody>
    <light pos="0 -0.3 0.3" dir="0 1 -1" directional="true" specular="0 0 0"/>
    <light pos="0 -0.3 0" dir="0 1 0" directional="true" diffuse=".5 .5 .5" specular="0 0 0"/>
    <camera name="side" pos="0 -0.2 0" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="{VIEW_H}"/>{''.join(bodies)}
  </worldbody>
</mujoco>"""


def make_three_ball():
    m = mujoco.MjModel.from_xml_string(three_ball_xml())
    d = mujoco.MjData(m)
    for i, v in enumerate(SPEEDS):
        d.joint(i).qvel[2] = -v
    return m, d


def add_trail(scene, points):
    """Small grey spheres at the ball's earlier positions (one per step)."""
    for p in points:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.0012, 0, 0]), np.array(p), np.eye(3).ravel(),
                            np.array([0.2, 0.2, 0.2, 0.55], dtype=np.float32))
        scene.ngeom += 1


def save_video():
    import cv2
    import imageio.v2 as imageio

    m, d = make_three_ball()
    r = mujoco.Renderer(m, 720, 1280)
    trail = [[] for _ in SPEEDS]
    frames = []
    font = cv2.FONT_HERSHEY_DUPLEX
    steps = int(round(T_VIDEO / H))
    half_w = VIEW_H / 2 * 1280 / 720  # half the view width, m
    for k in range(steps + 1):
        for i in range(len(SPEEDS)):
            trail[i].append(d.body(f"ball{i}").xpos.copy())
        r.update_scene(d, camera="side")
        add_trail(r.scene, [p for t in trail for p in t[:-1]])
        img = np.ascontiguousarray(r.render()[:, :, ::-1])  # RGB -> BGR for OpenCV
        cv2.putText(img, f"t = {d.time * 1000:3.0f} ms    one frame per 2 ms step (50x slow motion)",
                    (30, 50), font, 0.9, (43, 43, 43), 2, cv2.LINE_AA)
        for i, lab in enumerate(LABELS):
            x_px = int(640 + XS[i] / half_w * 640)
            show = lab if d.time > 0.07 else lab.split(":")[0]
            size = cv2.getTextSize(show, font, 0.9, 2)[0]
            cv2.putText(img, show, (x_px - size[0] // 2, 650), font, 0.9, (63, 78, 46), 2, cv2.LINE_AA)
        frames.append(img[:, :, ::-1])
        if k < steps:
            mujoco.mj_step(m, d)
    frames += [frames[-1]] * 10  # hold the last frame for 1 s
    path = OUT / "09_ball_through_sheet.mp4"
    imageio.mimwrite(path, frames, fps=10, codec="libx264", quality=8,
                     pixelformat="yuv420p", ffmpeg_params=["-preset", "veryfast"])
    imageio.imwrite(OUT / "09_ball_through_sheet_poster.png", frames[-1])
    print(f"saved {path.name} ({len(frames)} frames at 10 fps)")


# ---------------------------------------------------------------------------
# Part 2: the IPC barrier
# ---------------------------------------------------------------------------
def barrier(dist, dhat):
    """IPC barrier b(d) = -(d - dhat)^2 ln(d / dhat) for 0 < d < dhat, else 0."""
    return np.where(dist < dhat, -(dist - dhat) ** 2 * np.log(dist / dhat), 0.0)


def barrier_force(dist, dhat):
    """Push = -db/dd: zero at d = dhat, grows without bound as d -> 0."""
    f = 2 * (dist - dhat) * np.log(dist / dhat) + (dist - dhat) ** 2 / dist
    return np.where(dist < dhat, f, 0.0)


def part2():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dhat = 1.0  # mm
    print("\n=== Part 2: IPC barrier push, d_hat = 1 mm (relative to the push at 0.5 mm) ===")
    ref = barrier_force(np.array(0.5), dhat)
    for gap in [1.0, 0.5, 0.1, 0.01, 0.001]:
        f = barrier_force(np.array(gap), dhat)
        print(f"  gap {gap:6.3f} mm: push x {f / ref:8.1f}")

    gaps = np.linspace(0.002, 1.25, 600)
    f = barrier_force(gaps, dhat) / ref
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    ax.axvspan(-0.25, 0, color="#F2D7D5")
    ax.text(-0.125, 60, "overlap:\nnever\nreached", ha="center", va="center", color=RED, fontsize=11)
    ax.plot(gaps, np.maximum(f, 1e-3), color=GREEN, lw=2.4, label="IPC barrier push")
    ax.axvline(dhat, color=GOLD, ls="--", lw=1.2)
    ax.text(dhat + 0.02, 200, "d̂ = 1 mm:\nbarrier starts", color=GOLD, fontsize=11, va="top")
    for gap in [0.5, 0.1, 0.01]:
        y = barrier_force(np.array(gap), dhat) / ref
        ax.plot(gap, y, "o", color=GREEN)
        ax.annotate(f"{gap} mm: x{y:.0f}", (gap, y), textcoords="offset points",
                    xytext=(10, 4), fontsize=11, color="#2B2B2B")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 500)
    ax.set_xlim(-0.25, 1.25)
    ax.set_xlabel("gap between surfaces d (mm)")
    ax.set_ylabel("push (x the push at 0.5 mm)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "09_ipc_barrier.png")
    plt.close(fig)
    print("saved 09_ipc_barrier.png")


# ---------------------------------------------------------------------------
# Part 3: a sketch of OGC (no simulation)
# ---------------------------------------------------------------------------
def part3():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch

    r = 0.22  # offset radius, drawing units
    xs = np.linspace(0, 4, 9)
    lower = 0.15 * np.sin(xs * 1.3)
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    ax.fill_between(xs, lower - r, lower + r, color="#E3EFE9", lw=0)
    ax.plot(xs, lower, "-o", color=GREEN, lw=2, ms=4)
    ax.text(4.08, lower[-1], "cloth A", color=GREEN, va="center", fontsize=12)
    ax.text(0.05, lower.min() - r - 0.2, "offset shell: every face of cloth A pushed out by r",
            color=GREY, fontsize=11, va="top")
    upper = lower + 1.05
    upper[4] = lower[4] + 0.72
    ax.plot(xs, upper, "-o", color=BLUE, lw=2, ms=4)
    ax.text(4.08, upper[-1], "cloth B", color=BLUE, va="center", fontsize=12)
    v = np.array([xs[4], upper[4]])
    gap = v[1] - (lower[4] + r)
    bound = 0.45 * (v[1] - lower[4])
    ax.add_patch(Circle(v, bound, fill=False, ls="--", lw=1.4, color=GOLD))
    want = v + np.array([0.15, -0.75])
    ax.add_patch(FancyArrowPatch(v, want, arrowstyle="-|>", mutation_scale=12, color=RED,
                                 lw=1.2, ls=":"))
    step = v + (want - v) / np.linalg.norm(want - v) * bound
    ax.add_patch(FancyArrowPatch(v, step, arrowstyle="-|>", mutation_scale=14, color=RED, lw=2))
    ax.text(v[0] - 0.12, 0.62, "step taken", color=RED, fontsize=11, ha="right")
    ax.text(want[0] + 0.12, 0.28, "requested move", color=RED, fontsize=11)
    ax.text(v[0] + 0.25, upper.max() + 0.2, "move limit: less than half the\ndistance to the nearest surface",
            color=GOLD, fontsize=11, va="bottom")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.1, 5.0)
    ax.set_ylim(lower.min() - r - 0.45, upper.max() + 0.75)
    fig.tight_layout()
    fig.savefig(OUT / "09_ogc_sketch.png")
    plt.close(fig)
    print(f"\n=== Part 3: OGC sketch saved (gap to shell {gap:.2f}, move limit {bound:.2f} drawing units) ===")


# ---------------------------------------------------------------------------
# Viewer: the three balls of the video, in slow motion
# ---------------------------------------------------------------------------
def show_viewer(speed):
    import mujoco.viewer

    m, d = make_three_ball()
    keys = vh.Keys()
    trail = [[] for _ in SPEEDS]

    def reset():
        m2, d2 = make_three_ball()
        d.qpos[:], d.qvel[:], d.time = d2.qpos, d2.qvel, 0.0
        mujoco.mj_forward(m, d)
        for t in trail:
            t.clear()

    def panel():
        labels, values = [f"t = {d.time * 1000:.0f} ms"], ["ball centre above the sheet's middle"]
        for i, lab in enumerate(LABELS):
            z = d.body(f"ball{i}").xpos[2] * 1000
            labels.append(lab.split(":")[0])
            values.append(f"{z:8.1f} mm" + ("" if d.time < 0.07 else "   " + lab.split(": ")[1]))
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        v.cam.fixedcamid = 0
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    reset()
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    if d.time < T_VIDEO - 1e-9:
                        mujoco.mj_step(m, d)
                        for i in range(len(SPEEDS)):
                            trail[i].append(d.body(f"ball{i}").xpos.copy())
            with v.lock():
                v.user_scn.ngeom = 0
                add_trail(v.user_scn, [p for t in trail for p in t[:-1]])
            v.sync()
            # Overlays OUTSIDE v.lock() (inside it they deadlock the viewer).
            done = d.time >= T_VIDEO - 1e-9
            if not v.is_running():
                break
            v.set_texts([
                (vh.FONT, vh.GRID.mjGRID_TOPLEFT, *panel()),
                (vh.FONT, vh.GRID.mjGRID_BOTTOMLEFT,
                 *vh.key_help(keys.status(done, speed), backspace="throw again",
                              close="close: quit")),
            ])
            vh.sleep_until(frame_start, H, speed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-window", action="store_true", help="print and save only")
    ap.add_argument("--speed", type=float, default=0.02, help="viewer playback speed (0.02 = 50x slower)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    part1()
    save_video()
    part2()
    part3()
    if not args.no_window:
        show_viewer(args.speed)
