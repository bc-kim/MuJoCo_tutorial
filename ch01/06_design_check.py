"""Lecture 1, slide 9: design verification before any hardware is built.

Task: an arm lifts a 1 kg part to a hand-over point (red dot) next to a shelf.
Three candidate
designs differ only in link lengths. Simulation answers three questions:

  1. Reach      can the hand get to the target at all?
  2. Collision  does any link hit the shelf on the way?
  3. Load       what peak shoulder torque does the move need (mj_inverse)?
                Compare it with the motor we plan to buy.

Then the question a CAD user asks: "couldn't I check this in CAD?" A static
CAD check uses gravity at the worst pose. The script compares that number with
the torque the same move needs when it is done faster (slide 10).

After the tables a MuJoCo viewer runs the lift for the three designs side
by side (red dot = target, brown = shelf). A shelf that is hit turns red, a
red ball on the shoulder means the motor is over its limit, and a red line
shows how far a hand stays short. A live plot shows the shoulder torque
against the motor limit; a panel gives reach, collision and torque, and the
verdicts at the end. Space pauses, Right arrow steps, Backspace starts
again. Close the viewer to see the static-vs-moving bar chart.

Run:   python 06_design_check.py
       python 06_design_check.py --no-window   (files and tables only)
       (writes outputs/design_check.mp4, design_check_speed.png and prints tables)
macOS: mjpython 06_design_check.py           (the viewer needs mjpython)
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

if shutil.which("ffmpeg") is None:  # same fallback as 04_save_video.py
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

SHOULDER = np.array([0.0, 0.0, 0.62])   # shoulder joint position [m]
TARGET = np.array([0.55, 0.0, 0.95])    # where the payload must be held [m]
MOTOR_LIMIT = 15.0                      # peak torque of the planned motor [N m]
LINK_DENSITY = (3.0, 2.0)               # kg per metre of upper arm and forearm
PAYLOAD = 1.0                           # kg, carried in the hand
DESIGNS = {"A": (0.30, 0.25), "B": (0.40, 0.35), "C": (0.60, 0.55)}
T_MOVE, T_HOLD, FPS = 2.0, 1.0, 30
NO_CONTACT = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)


def arm_xml(l1: float, l2: float) -> str:
    m1, m2 = LINK_DENSITY[0] * l1, LINK_DENSITY[1] * l2
    return f"""
<mujoco>
  <option gravity="0 0 -9.81"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".85 .9 .87" width="64" height="64"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1"/>
    <geom type="plane" size="2 2 .1" rgba=".92 .92 .92 1"/>
    <geom name="pedestal" type="cylinder" pos="0 .15 .29" size=".06 .29" rgba=".45 .45 .45 1"/>
    <geom name="shelf" type="box" pos=".92 0 .78" size=".18 .2 .02" rgba=".65 .5 .35 1"/>
    <geom name="shelf_leg" type="box" pos="1.08 0 .39" size=".02 .2 .38" rgba=".65 .5 .35 1"/>
    <site name="target" pos="{TARGET[0]} 0 {TARGET[2]}" size=".03" rgba="1 .1 .1 1"/>
    <body name="upper" pos="{SHOULDER[0]} 0 {SHOULDER[2]}">
      <joint name="shoulder" type="hinge" axis="0 -1 0"/>
      <geom name="upper" type="capsule" fromto="0 0 0 {l1} 0 0" size=".03" mass="{m1}" rgba=".18 .31 .25 1"/>
      <body name="fore" pos="{l1} 0 0">
        <joint name="elbow" type="hinge" axis="0 -1 0"/>
        <geom name="fore" type="capsule" fromto="0 0 0 {l2} 0 0" size=".025" mass="{m2}" rgba=".3 .5 .4 1"/>
        <body name="hand" pos="{l2} 0 0">
          <geom name="payload" type="box" size=".04 .04 .04" mass="{PAYLOAD}" rgba=".85 .55 .15 1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def inverse_kinematics(l1, l2, target):
    """Analytic IK of a planar 2R arm in the x-z plane (elbow up).

    Returns (q, reachable, shortfall). If the target is too far, the arm
    points straight at it and the shortfall says how far it stays short.
    """
    dx, dz = target[0] - SHOULDER[0], target[2] - SHOULDER[2]
    d = np.hypot(dx, dz)
    if d > l1 + l2:
        return np.array([np.arctan2(dz, dx), 0.0]), False, d - (l1 + l2)
    c2 = (d**2 - l1**2 - l2**2) / (2 * l1 * l2)
    best = None
    for q2 in (np.arccos(c2), -np.arccos(c2)):
        q1 = np.arctan2(dz, dx) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        elbow_z = l1 * np.sin(q1)
        if best is None or elbow_z > best[0]:
            best = (elbow_z, np.array([q1, q2]))
    return best[1], True, 0.0


def cubic(t, T):
    """Cubic time scaling s(t) and its derivatives (rest to rest)."""
    tau = np.clip(t / T, 0, 1)
    return 3 * tau**2 - 2 * tau**3, (6 * tau - 6 * tau**2) / T, (6 - 12 * tau) / T**2 * (t <= T)


def check_design(name, l1, l2, renderer_size=(480, 640)):
    m = mujoco.MjModel.from_xml_string(arm_xml(l1, l2))
    d = mujoco.MjData(m)
    q_home = np.array([-np.pi / 2, 0.0])                  # hanging straight down
    q_goal, reachable, shortfall = inverse_kinematics(l1, l2, TARGET)

    arm_geoms = {m.geom(n).id for n in ("upper", "fore", "payload")}
    obstacles = {m.geom(n).id for n in ("shelf", "shelf_leg", "pedestal")}
    hits, peak_torque = set(), 0.0

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.35, 0, 0.6]
    cam.distance, cam.elevation, cam.azimuth = 2.1, -8, 90

    frames = []
    with mujoco.Renderer(m, *renderer_size) as r:
        n = int((T_MOVE + T_HOLD) / m.opt.timestep)
        for k in range(n + 1):
            t = k * m.opt.timestep
            s, sd, sdd = cubic(t, T_MOVE)
            d.qpos[:] = q_home + s * (q_goal - q_home)    # straight line in joint space
            d.qvel[:] = sd * (q_goal - q_home)
            d.qacc[:] = sdd * (q_goal - q_home)

            # Load: torque the motors must produce for this motion (inverse
            # dynamics). Contacts are switched off so only the arm counts.
            m.opt.disableflags |= NO_CONTACT
            mujoco.mj_inverse(m, d)
            peak_torque = max(peak_torque, abs(d.qfrc_inverse[0]))

            # Collision: switch contacts back on and list what the arm touches.
            m.opt.disableflags &= ~NO_CONTACT
            mujoco.mj_forward(m, d)
            for c in d.contact[: d.ncon]:
                pair = {c.geom1, c.geom2}
                if pair & arm_geoms and pair & obstacles and c.dist < 0:
                    hits.add(m.geom((pair & obstacles).pop()).name)
            if len(frames) < t * FPS:
                r.update_scene(d, camera=cam)
                frames.append(r.render())

    problems = []
    if not reachable:
        problems.append(f"{shortfall * 100:.0f} cm short")
    if hits:
        problems.append("hits the " + " and ".join(sorted({h.split('_')[0] for h in hits})))
    if peak_torque > MOTOR_LIMIT:
        problems.append(f"{peak_torque:.0f} N·m > {MOTOR_LIMIT:.0f} N·m motor")
    verdict = ("FAIL: " + "; ".join(problems)) if problems else f"PASS: peak {peak_torque:.1f} N·m"
    return dict(name=name, l1=l1, l2=l2, reachable=reachable, shortfall=shortfall,
                hits=sorted(hits), peak_torque=peak_torque, verdict=verdict, frames=frames)


def static_vs_moving(l1, l2, move_times=(2.0, 1.0, 0.7, 0.5)):
    """Shoulder torque: static check (gravity only, worst pose) vs the move at several speeds."""
    m = mujoco.MjModel.from_xml_string(arm_xml(l1, l2))
    d = mujoco.MjData(m)
    m.opt.disableflags |= NO_CONTACT
    q_home = np.array([-np.pi / 2, 0.0])
    q_goal = inverse_kinematics(l1, l2, TARGET)[0]
    static, moving = 0.0, {}
    for T in move_times:
        peak = 0.0
        for k in range(int(T / m.opt.timestep) + 1):
            s, sd, sdd = cubic(k * m.opt.timestep, T)
            d.qpos[:] = q_home + s * (q_goal - q_home)
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            mujoco.mj_inverse(m, d)                       # standing still at this pose
            static = max(static, abs(d.qfrc_inverse[0]))
            d.qvel[:] = sd * (q_goal - q_home)
            d.qacc[:] = sdd * (q_goal - q_home)
            mujoco.mj_inverse(m, d)                       # moving through it
            peak = max(peak, abs(d.qfrc_inverse[0]))
        moving[T] = peak
    return static, moving


def plot_static_vs_moving(name, static, moving):
    labels = ["static check\n(CAD)"] + [f"move in\n{T:g} s" for T in moving]
    values = [static] + list(moving.values())
    colours = ["#9aa5a0"] + ["#2e4e3f" if v <= MOTOR_LIMIT else "#c0392b" for v in moving.values()]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    bars = ax.bar(labels, values, color=colours, width=0.62)
    ax.axhline(MOTOR_LIMIT, color="k", ls="--", lw=1)
    ax.text(-0.4, MOTOR_LIMIT + 1, f"motor limit {MOTOR_LIMIT:.0f} N·m", ha="left", fontsize=10)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v - 1.2, f"{v:.1f}", ha="center", va="top",
                fontsize=10, color="white", fontweight="bold")
    ax.set(ylabel="peak shoulder torque [N·m]", ylim=(0, max(values) * 1.15),
           title=f"Design {name}: same path, different speeds")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "design_check_speed.png", dpi=200)


def label(frames, top, bottom, ok):
    """Write the design name on every frame and the verdict at the end."""
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    except Exception:  # pragma: no cover - any font will do
        font = ImageFont.load_default()
    out = []
    for i, f in enumerate(frames):
        im = Image.fromarray(f)
        dr = ImageDraw.Draw(im)
        dr.text((16, 12), top, fill=(30, 30, 30), font=font)
        if i > len(frames) * T_MOVE / (T_MOVE + T_HOLD):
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

    results = [check_design(k, *v) for k, v in DESIGNS.items()]

    print(f"Target {TARGET[[0, 2]]} m, payload {PAYLOAD} kg, motor limit {MOTOR_LIMIT} N·m\n")
    print(f"{'design':6} {'links [m]':>12} {'reach':>6} {'collision':>10} {'peak shoulder torque':>21}   verdict")
    for r in results:
        print(f"{r['name']:6} {r['l1']:.2f} + {r['l2']:.2f} {'yes' if r['reachable'] else 'no':>6} "
              f"{', '.join(r['hits']) or 'none':>10} {r['peak_torque']:18.1f} N·m   {r['verdict']}")

    panels = [label(r["frames"], f"Design {r['name']}: {r['l1']:.2f} + {r['l2']:.2f} m",
                    r["verdict"], r["verdict"].startswith("PASS")) for r in results]
    video = [np.concatenate(fs, axis=1) for fs in zip(*panels)]
    path = OUT / "design_check.mp4"
    media.write_video(str(path), video, fps=FPS)
    media.write_image(str(OUT / "design_check.png"), video[-1])
    print(f"\nSaved {path}")

    # Couldn't CAD do this? A static check sees gravity only.
    static, moving = static_vs_moving(*DESIGNS["B"])
    print("\nDesign B, peak shoulder torque")
    print(f"  static check (gravity only, worst pose): {static:5.1f} N·m")
    for T, v in moving.items():
        print(f"  same path in {T:3.1f} s:                    {v:5.1f} N·m"
              f"{'   > motor limit' if v > MOTOR_LIMIT else ''}")
    plot_static_vs_moving("B", static, moving)
    print("Saved outputs/design_check_speed.png")
    if not args.no_window:
        print("\nOpening the viewer: the three designs side by side. "
              "Close it to see the bar chart.")
        show_viewer(results)
        plt.show()


# ==========================================================================
# Viewer: the three designs side by side, doing the same lift
# ==========================================================================
COLOURS = [(0.35, 0.55, 0.9), (0.2, 0.65, 0.35), (0.6, 0.45, 0.85)]   # A, B, C
RED = (0.9, 0.15, 0.15)
DX = 1.5                              # distance between the designs [m]
SPEED = 0.5                           # playback speed (1 = real time)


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
    """The same computation as check_design, one time step per tick, for the
    three designs at once; the side-by-side model only displays the poses."""
    import mujoco.viewer

    arms = []
    for r in results:
        m = mujoco.MjModel.from_xml_string(arm_xml(r["l1"], r["l2"]))
        arms.append(dict(r=r, m=m, d=mujoco.MjData(m),
                         q_goal=inverse_kinematics(r["l1"], r["l2"], TARGET)[0],
                         arm_geoms={m.geom(n).id for n in ("upper", "fore", "payload")},
                         obstacles={m.geom(n).id for n in ("shelf", "shelf_leg", "pedestal")}))
    q_home = np.array([-np.pi / 2, 0.0])
    dt = arms[0]["m"].opt.timestep
    n = int((T_MOVE + T_HOLD) / dt)

    md = side_by_side([arm_xml(r["l1"], r["l2"]) for r in results], DX)
    dd = mujoco.MjData(md)
    prefix = [""] + [f"v{i}_" for i in range(1, len(arms))]
    for p, c in zip(prefix, COLOURS):           # arm colour = line colour in the plot
        for g in ("upper", "fore"):
            md.geom_rgba[md.geom(p + g).id, :3] = c
    shelf_rgba = md.geom_rgba[md.geom("shelf").id].copy()

    keys = viz.Keys()
    # MjvFigure rounds the axis limits outward to whole multiples of
    # 10^floor(log10(span)): 0..30 and 0..3 stay as they are.
    fig = viz.make_figure("shoulder torque [N m], limit 15", [0, T_MOVE + T_HOLD], [0, 30],
                          [(f"design {a['r']['name']}", c) for a, c in zip(arms, COLOURS)]
                          + [("motor limit", RED)],
                          xformat="%.0f", yformat="%.0f", grid=(4, 7))
    k = 0

    def reset():
        nonlocal k
        k = 0
        viz.clear(fig)
        viz.add_point(fig, 3, 0, MOTOR_LIMIT)
        viz.add_point(fig, 3, T_MOVE + T_HOLD, MOTOR_LIMIT)
        for a in arms:
            a.update(hits=set(), peak=0.0, tau=0.0)
        compute()
        show_state()

    def compute():
        """Pose, torque and contacts of every design at time k * dt."""
        t = k * dt
        s, sd, sdd = cubic(t, T_MOVE)
        for i, a in enumerate(arms):
            m, d = a["m"], a["d"]
            dq = a["q_goal"] - q_home
            d.qpos[:] = q_home + s * dq
            d.qvel[:] = sd * dq
            d.qacc[:] = sdd * dq
            m.opt.disableflags |= NO_CONTACT
            mujoco.mj_inverse(m, d)
            a["tau"] = abs(d.qfrc_inverse[0])
            a["peak"] = max(a["peak"], a["tau"])
            m.opt.disableflags &= ~NO_CONTACT
            mujoco.mj_forward(m, d)
            for c in d.contact[: d.ncon]:
                pair = {c.geom1, c.geom2}
                if pair & a["arm_geoms"] and pair & a["obstacles"] and c.dist < 0:
                    a["hits"].add(m.geom((pair & a["obstacles"]).pop()).name)
            a["gap"] = np.linalg.norm(d.body("hand").xpos - TARGET)
            if k % 10 == 0:
                viz.add_point(fig, i, t, a["tau"])
        for p, a in zip(prefix, arms):          # an obstacle that was hit turns red
            for name in ("shelf", "shelf_leg", "pedestal"):
                gid = md.geom(p + name).id
                if name in a["hits"]:
                    md.geom_rgba[gid, :3] = RED
                elif name.startswith("shelf"):
                    md.geom_rgba[gid] = shelf_rgba
                else:
                    md.geom_rgba[gid, :3] = 0.45

    def show_state():
        """Copy the poses into the side-by-side model (every frame: the
        viewer's own Backspace resets dd)."""
        for p, a in zip(prefix, arms):
            adr = md.joint(p + "shoulder").qposadr[0]
            dd.qpos[adr:adr + 2] = a["d"].qpos
        dd.time = k * dt
        mujoco.mj_forward(md, dd)

    def tick():
        nonlocal k
        if k < n:
            k += 1
            compute()

    def panel():
        done = k >= n
        labels = ["time", "design (links)"]
        values = [f"{k * dt:.2f} s (move {T_MOVE:g} s, hold {T_HOLD:g} s)",
                  "verdict" if done else "torque now (peak)   hand to target   collision"]
        for a in arms:
            r = a["r"]
            labels.append(f"{r['name']}  ({r['l1']:.2f} + {r['l2']:.2f} m)")
            if done:
                values.append(r["verdict"].replace("·", " "))
            else:
                values.append(f"{a['tau']:4.1f} ({a['peak']:4.1f}) N m"
                              f"{'!' if a['peak'] > MOTOR_LIMIT else ' '}   "
                              f"{a['gap'] * 100:5.1f} cm         "
                              f"{', '.join(sorted(a['hits'])) or 'none'}")
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for i, a in enumerate(arms):
            x = i * DX
            r = a["r"]
            text = f"Design {r['name']}"
            if k >= n:
                text += ": PASS" if r["verdict"].startswith("PASS") else ": FAIL"
            viz.add_label(scn, [x - 0.15, -0.35, 0.0], text)
            if a["tau"] > MOTOR_LIMIT:          # motor over its limit right now
                viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.07] * 3,
                             SHOULDER + [x, 0, 0], (*RED, 0.8))
            if k * dt >= T_MOVE and a["gap"] > 0.01:   # hand stays short
                hand = a["d"].body("hand").xpos + [x, 0, 0]
                viz.add_line(scn, hand, TARGET + [x, 0, 0], (*RED, 1), width=4)
                viz.add_label(scn, (hand + TARGET + [x, 0, 0]) / 2 + [0, 0, 0.05],
                              f"{a['gap'] * 100:.0f} cm short")

    per_frame = max(1, round(1 / 60 / dt * SPEED))   # ticks per 60 Hz frame
    frame_dt = per_frame * dt / SPEED
    reset()
    with mujoco.viewer.launch_passive(md, dd, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [DX + 0.8, 0, 0.85]          # room for the plot on the right
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 4.6, -10, 90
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
                 *viz.help_panel(keys, SPEED, step_text=f"{dt * 1000:g} ms",
                                 reset_text="start again")),
            ], [fig])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
