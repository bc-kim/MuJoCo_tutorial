"""Lecture 6, slides 26, 28-30: domain randomization and action delay, checked in code.

  1. What one randomized reset changes (slides 28-29): masses, motor strength,
     delay, noise. Nominal values are stored once and never touched.
  2. The bug slide 29 warns about: scaling the already randomized
     values makes the parameters drift further every episode.
  3. Motor strength of a POSITION actuator: scaling actuator_gear (the first
     version of slide 29) vs scaling gainprm[0] and biasprm[1] together (slide 29).
  4. The delay buffer of slide 30: when does a new command reach d.ctrl?
  5. Encoder noise goes into the observation, never into d.qpos.

The script prints all five parts to the terminal, then opens:
  1. MuJoCo viewer: five arms side by side, each its own ReachEnv (own
     mjModel). The grey one is nominal, the coloured ones are randomized
     (ReachEnv(randomize=True)). All receive the SAME joint-target commands,
     so every difference you see comes from the randomization: masses and
     motor strength change the sag, the delay makes an arm lag, a red arrow
     marks a push. The panel lists each arm's drawn parameters; the plot
     shows joint 2 of every arm against the command. Each 5 s episode ends
     with a new reset, i.e. a new draw.
     Space pauses, Right arrow does one 20 ms policy step while paused,
     Backspace resets all arms now (new parameters).
  2. Matplotlib: the compounding bug, the gear-vs-kp test and the delay buffer.

Run:   python 05_randomization.py
       python 05_randomization.py --no-window   (terminal output + saved plot)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from reach_env import ARM_XML, EPISODE_TIME, FRAME_SKIP, ReachEnv

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def hold_pose(m, target, steps=1500):
    """Hold joint targets for 3 s and return the settled joint angles."""
    d = mujoco.MjData(m)
    d.qpos[:] = target
    d.ctrl[:] = target
    mujoco.mj_step(m, d, nstep=steps)
    return d.qpos.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved plot only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")

    # ----------------------------------------------------------------------
    # 1. One randomized reset after another
    # ----------------------------------------------------------------------
    print("=== 1. Five randomized resets (ReachEnv(randomize=True)) ===")
    env = ReachEnv(randomize=True)
    m = env.m
    i2 = m.body("link2").id
    print(f"nominal: link2 mass {env.mass0[i2]:.2f} kg, kp of a2 {env.gain0[1]:.0f} N m/rad")
    print(f"{'reset':>5} {'link2 mass':>10} {'link2 Iyy':>9} {'kp a2':>6} "
          f"{'friction':>8} {'delay':>9} {'push [N]':>8}")
    for k in range(5):
        env.reset(seed=k)
        print(f"{k:5d} {m.body_mass[i2]:10.2f} {m.body_inertia[i2, 1]:9.4f} "
              f"{m.actuator_gainprm[1, 0]:6.0f} {m.geom_friction[0, 0]:8.2f} "
              f"{env.delay * 20:6d} ms {np.linalg.norm(env.push):8.1f}")
    ratio = m.body_mass[1:] / env.mass0[1:]
    print("Mass and inertia are scaled by the same factor, so each link stays a")
    print(f"consistent rigid body: inertia/mass ratio unchanged "
          f"({np.allclose(m.body_inertia[1:] / env.inertia0[1:], ratio[:, None])}).")

    # ----------------------------------------------------------------------
    # 2. Never scale the already randomized values
    # ----------------------------------------------------------------------
    print("\n=== 2. 1000 episodes: scale nominal vs scale the current value ===")
    rng = np.random.default_rng(0)
    mass0 = 2.5
    right = [mass0 * rng.uniform(0.8, 1.2) for _ in range(1000)]
    wrong, mass = [], mass0
    for _ in range(1000):
        mass *= rng.uniform(0.8, 1.2)       # BUG: compounds episode after episode
        wrong.append(mass)
    print(f"from nominal : min {min(right):.2f} kg, max {max(right):.2f} kg (stays in 2.0-3.0)")
    print(f"compounding  : after 10 episodes {wrong[9]:.2f} kg, after 1000 episodes "
          f"{wrong[-1]:.2e} kg (a random walk)")

    # ----------------------------------------------------------------------
    # 3. Motor strength for position actuators
    # ----------------------------------------------------------------------
    print("\n=== 3. 'Motor strength +10%' on the position servos of arm.xml ===")
    target = np.array([0, 1.0, 0, -1.5, 0, 0.5, 0])
    m0 = mujoco.MjModel.from_xml_path(str(ARM_XML))
    q_nom = hold_pose(m0, target)

    m_gear = mujoco.MjModel.from_xml_path(str(ARM_XML))
    m_gear.actuator_gear[:, 0] *= 1.1                     # first version of slide 29
    q_gear = hold_pose(m_gear, target)

    m_kp = mujoco.MjModel.from_xml_path(str(ARM_XML))
    m_kp.actuator_gainprm[:, 0] *= 1.1                    # slide 29
    m_kp.actuator_biasprm[:, 1] *= 1.1
    q_kp = hold_pose(m_kp, target)

    print(f"target joint 2 = {target[1]:.3f} rad (shoulder, carries the arm against gravity)")
    print(f"  nominal                : settles at {q_nom[1]:.3f} rad (sag {q_nom[1] - target[1]:+.3f})")
    print(f"  gear x 1.1             : settles at {q_gear[1]:.3f} rad (sag {q_gear[1] - target[1]:+.3f})")
    print(f"  gainprm, biasprm x 1.1 : settles at {q_kp[1]:.3f} rad (sag {q_kp[1] - target[1]:+.3f})")
    print("With a position actuator the 'length' is gear*q, so the servo drives")
    print("gear*q to ctrl: a larger gear moves the target to ctrl/gear (a calibration")
    print("error), and also multiplies the stiffness by gear^2. Scaling kp in gainprm[0]")
    print("and biasprm[1] together changes only the stiffness: a 10% stiffer servo sags 10% less.")
    print("actuator_gear is the right knob only for motor (torque) actuators.")

    # ----------------------------------------------------------------------
    # 4. The delay buffer (slide 30)
    # ----------------------------------------------------------------------
    print("\n=== 4. Delay buffer: a new command at policy step 3 ===")
    delayed = {}
    for delay in range(3):
        env = ReachEnv(delay_steps=delay)
        env.reset(seed=0)
        applied = []
        for k in range(7):
            a = np.full(7, 0.5 if k >= 3 else 0.0, dtype=np.float32)
            env.step(a)
            applied.append(f"{env.d.ctrl[0]:.1f}")
        delayed[delay] = [float(a) for a in applied]
        print(f"  delay {delay} ({delay * 20:2d} ms): ctrl[0] at steps 0-6 = "
              f"{' '.join(applied)}")
    print("The command chosen at step 3 reaches the motor at step 3 + delay.")

    # ----------------------------------------------------------------------
    # 5. Noise in the observation, not in the state
    # ----------------------------------------------------------------------
    print("\n=== 5. Encoder noise ===")
    env = ReachEnv(randomize=True)
    obs, _ = env.reset(seed=0)
    print(f"d.qpos[:3]  = {env.d.qpos[:3].round(4)}   (the true state)")
    print(f"obs[:3]     = {obs[:3].round(4)}   (what the policy sees, +- 5 mrad noise)")

    arms_video()
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer()
    plot_checks(right, wrong, target, q_nom, q_gear, q_kp, delayed,
                show=not args.no_window)


# ==========================================================================
# Viewer: randomized worlds side by side, the same commands for all
# ==========================================================================
N_WORLDS = 5
SPACING = 1.1                                   # [m] between the arms (y)
H = np.pi / 2                                   # j1 = 90 deg: the arms bend
POSES = np.array([                              # sideways, seen from the front
    [H, 0.0, 0, 0.0, 0, 0.0, 0],                # joint targets, 1 s each
    [H, 1.0, 0, -1.5, 0, 0.5, 0],
    [H, 0.6, 0, -0.6, 0, 0.3, 0],
    [H, 1.3, 0, -2.2, 0, 1.0, 0],
    [H, 0.3, 0, -1.2, 0, 0.9, 0],
])


def command(t):
    return POSES[min(int(t), len(POSES) - 1)].astype(np.float32)


def project(scn, p, w, h):
    """Pixel position of the world point p in the last rendered scene."""
    cams = [scn.camera[0], scn.camera[1]]          # left and right eye: average
    pos = np.mean([c.pos for c in cams], axis=0)
    fwd = np.mean([c.forward for c in cams], axis=0)
    up = np.mean([c.up for c in cams], axis=0)
    c = cams[0]
    right = np.cross(fwd, up)
    v = np.asarray(p) - pos
    z = v @ fwd
    half_h = (c.frustum_top - c.frustum_bottom) / 2
    half_w = half_h * w / h
    x = (v @ right) / z * c.frustum_near / half_w
    y = (v @ up) / z * c.frustum_near / half_h
    return (x + 1) / 2 * w, (1 - y) / 2 * h


def arms_video(path=OUT / "randomized_arms.mp4", episodes=2, fps=50):
    """Video for slide 26: the nominal arm and four randomized arms get the
    same joint commands (POSES, 1 s each). Two resets, so every arm draws new
    masses, motor strengths, delay and push. Joint 2 of every arm is plotted
    along the bottom against the command (white)."""
    import mediapy as media
    from PIL import Image, ImageDraw

    from viz import COLORS, add_arrow, add_geom, add_world, font, text, tint_arm

    W, H, PH = 1280, 720, 190                       # frame, plot strip height
    envs = [ReachEnv(randomize=(i > 0)) for i in range(N_WORLDS)]
    colors = [(0.6, 0.6, 0.6)] + COLORS[:N_WORLDS - 1]
    for e, rgb in zip(envs, colors):
        tint_arm(e.m, rgb)
        e.m.geom_rgba[e.m.body_geomadr[e.m.body("goal").id], 3] = 0   # no goal here
    m0 = envs[0].m
    m0.geom_size[m0.geom("floor").id, :2] = [1.5, SPACING * N_WORLDS]
    m0.geom_pos[m0.geom("floor").id, 1] = -SPACING * (N_WORLDS - 1) / 2
    offsets = [np.array([0.0, -SPACING * i, 0.0]) for i in range(N_WORLDS)]
    i2 = m0.body("link2").id
    renderer = mujoco.Renderer(m0, height=H - PH, width=W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, -SPACING * (N_WORLDS - 1) / 2, 0.5]
    cam.distance, cam.azimuth, cam.elevation = 3.3, 0, -6         # nominal on the left
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    fs, fn, fb = font(17), font(21, bold=True), font(24, bold=True)
    rgb255 = [tuple(int(255 * c) for c in col) for col in colors]
    frames = []
    for ep in range(1, episodes + 1):
        for i, e in enumerate(envs):
            e.reset(seed=1000 * ep + i)              # as in the viewer
        traces = [[] for _ in range(N_WORLDS + 1)]
        while envs[0].d.time < EPISODE_TIME - 1e-9:
            a = command(envs[0].d.time)
            for i, e in enumerate(envs):
                e.step(a)
                traces[i].append(e.d.qpos[1])
            traces[-1].append(a[1])
            renderer.update_scene(envs[0].d, camera=cam)
            scn = renderer.scene
            for i, e in enumerate(envs):
                if i > 0:
                    add_world(scn, opt, pert, e.m, e.d, offsets[i])
                    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.08, 0.05, 0],
                             offsets[i] + [0, 0, 0.05], [0.3, 0.3, 0.3, 1])
                fpush = e.d.xfrc_applied[e.push_body, :3]
                if np.any(fpush):
                    pt = e.d.xpos[e.push_body] + offsets[i]
                    n = np.linalg.norm(fpush)
                    add_arrow(scn, pt - fpush / n * (0.15 + n / 40), pt, [1, 0.1, 0.1, 1],
                              width=0.03)
            img = Image.new("RGB", (W, H), (255, 255, 255))
            img.paste(Image.fromarray(renderer.render()), (0, 0))
            draw = ImageDraw.Draw(img)
            text(draw, (20, 16), f"The same commands for five arms   reset {ep}   "
                 f"t = {envs[0].d.time:.2f} s", fb)
            for i, e in enumerate(envs):
                x, _ = project(scn, offsets[i] + [0, 0, 0.0], W, H - PH)
                n = np.linalg.norm(e.push)
                push = (f"push {n:.1f} N at {e.push_time:.1f} s" if 0 < n < 10 else
                        f"push {n:.0f} N at {e.push_time:.1f} s" if n else "no push")
                lines = ["nominal" if i == 0 else f"random {i}",
                         f"link 2: {e.m.body_mass[i2]:.2f} kg",
                         f"kp {e.m.actuator_gainprm[1, 0]:.0f}, delay {e.delay * 20} ms", push]
                for k, line in enumerate(lines):
                    text(draw, (x, H - PH - 112 + 26 * k), line, fn if k == 0 else fs,
                         fill=rgb255[i] if k == 0 and i > 0 else (30, 30, 30), anchor="ma")
            # plot strip: joint 2 of every arm and the command
            x0, x1, y0, y1 = 120, W - 30, H - PH + 30, H - 28
            draw.rectangle((x0, y0, x1, y1), outline=(160, 160, 160))
            draw.text((14, (y0 + y1) / 2), "joint 2\n[rad]", font=fs, fill=(60, 60, 60), anchor="lm")
            for v in (0.0, 0.5, 1.0, 1.5):
                yy = y1 - (v + 0.2) / 1.8 * (y1 - y0)
                draw.line((x0, yy, x1, yy), fill=(225, 225, 225))
                draw.text((x0 - 6, yy), f"{v:.1f}", font=fs, fill=(90, 90, 90), anchor="rm")
            for k, tr in enumerate(traces):
                if len(tr) < 2:
                    continue
                pts = [(x0 + (x1 - x0) * (j + 1) * 0.02 / EPISODE_TIME,
                        y1 - (q + 0.2) / 1.8 * (y1 - y0)) for j, q in enumerate(tr)]
                col = (40, 40, 40) if k == N_WORLDS else rgb255[k]
                draw.line(pts, fill=col, width=3 if k == N_WORLDS else 2)
            draw.text((x1, y0 - 6), "black: command   colours: the five arms",
                      font=fs, fill=(60, 60, 60), anchor="rd")
            frames.append(np.asarray(img))
        frames += [frames[-1]] * (fps // 2)         # half a second between resets
    renderer.close()
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    media.write_video(str(path), frames, fps=fps)
    print(f"Saved {path} ({len(frames)} frames, {episodes} resets)")


def show_viewer():
    from viz import (COLORS, GRID, Keys, add_arrow, add_geom, add_point, add_world,
                     clear_figure, key_help, launch, make_figure, pace, show_overlays,
                     tint_arm)

    envs = [ReachEnv(randomize=(i > 0)) for i in range(N_WORLDS)]
    colors = [(0.6, 0.6, 0.6)] + COLORS[:N_WORLDS - 1]
    names = ["nominal (grey)"] + [f"random {i} ({c})" for i, c in
                                  zip(range(1, N_WORLDS), ["blue", "orange", "green",
                                                           "red", "purple"])]
    offsets = [np.array([0.0, -SPACING * i, 0.0]) for i in range(N_WORLDS)]
    for e, rgb in zip(envs, colors):
        tint_arm(e.m, rgb)
        e.m.geom_rgba[e.m.body_geomadr[e.m.body("goal").id], 3] = 0   # no goal here
    for e in envs[1:]:                          # floor and pedestal: world 0 only
        e.m.geom_group[e.m.geom("floor").id] = 5
        e.m.geom_group[e.m.geom("pedestal").id] = 5
    m0 = envs[0].m
    m0.geom_size[m0.geom("floor").id, :2] = [1.5, SPACING * N_WORLDS]
    m0.geom_pos[m0.geom("floor").id, 1] = -SPACING * (N_WORLDS - 1) / 2
    i2 = m0.body("link2").id
    keys = Keys()
    fig = make_figure("joint 2 angle [rad]", "time [s]",
                      names=names + ["command"], colors=colors + [(1, 1, 1)],
                      xrange=(0, EPISODE_TIME), yrange=(-0.2, 1.6), grid=(6, 5))
    st = {"episode": 0}

    def reset():
        st["episode"] += 1
        for i, e in enumerate(envs):
            e.reset(seed=1000 * st["episode"] + i)   # a new draw for every arm
        clear_figure(fig, xrange=(0, EPISODE_TIME))

    def step():
        a = command(envs[0].d.time)
        for i, e in enumerate(envs):
            e.step(a)                           # the same command for every arm
            add_point(fig, i, e.d.time, e.d.qpos[1])
        add_point(fig, N_WORLDS, envs[0].d.time, a[1])

    def panel():
        labels = [f"episode {st['episode']}, t = {envs[0].d.time:.2f} s",
                  "arm"]
        values = ["", "link2 mass  kp a2   delay   push      joint-2 sag"]
        for i, (e, name) in enumerate(zip(envs, names)):
            push = (f"{np.linalg.norm(e.push):4.1f} N@{e.push_time:.1f}s"
                    if np.any(e.push) else "   -      ")
            sag = e.d.qpos[1] - e.d.ctrl[1]
            labels.append(name)
            values.append(f"{e.m.body_mass[i2]:5.2f} kg  {e.m.actuator_gainprm[1, 0]:4.0f}"
                          f"  {e.delay * 20:3d} ms  {push}  {sag:+.3f} rad")
        labels.append("nominal values")
        values.append(f"{envs[0].mass0[i2]:5.2f} kg  {envs[0].gain0[1]:4.0f}"
                      "    0 ms  (stored once, never changed)")
        return "\n".join(labels), "\n".join(values)

    dt = m0.opt.timestep * FRAME_SKIP
    with launch(m0, envs[0].d, keys, distance=5.0, elevation=-10, azimuth=180,
                lookat=[0.2, -SPACING * (N_WORLDS - 1) / 2, 0.75]) as v:
        with v.lock():
            reset()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset() or (not keys.paused
                                     and envs[0].d.time >= EPISODE_TIME - 1e-9):
                with v.lock():
                    reset()
            for _ in range(keys.steps(1)):
                with v.lock():
                    step()
            with v.lock():
                scn = v.user_scn
                scn.ngeom = 0
                for i, e in enumerate(envs):
                    if i > 0:
                        add_world(scn, v.opt, v.perturb, e.m, e.d, offsets[i])
                        add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.08, 0.05, 0],
                                 offsets[i] + [0, 0, 0.05], [0.3, 0.3, 0.3, 1])
                    f = e.d.xfrc_applied[e.push_body, :3]
                    if np.any(f):                # a push is acting right now
                        p = e.d.xpos[e.push_body] + offsets[i]
                        n = np.linalg.norm(f)
                        tail = p - f / n * (0.15 + n / 40)
                        add_arrow(scn, tail, p, [1, 0.1, 0.1, 1], width=0.03)
            v.sync()
            labels, values = key_help(keys, step="one policy step (20 ms)",
                                      reset="new reset = new parameters")
            show_overlays(v, [(GRID.mjGRID_TOPLEFT, *panel()),
                              (GRID.mjGRID_BOTTOMLEFT, labels, values)], [fig])
            pace(frame_start, dt)


def plot_checks(right, wrong, target, q_nom, q_gear, q_kp, delayed, show):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    ax.plot(right, ".", ms=2, label="scale the NOMINAL value (right)")
    ax.plot(wrong, lw=1, label="scale the CURRENT value (bug)")
    ax.set_yscale("log")
    ax.set(xlabel="episode", ylabel="link mass [kg] (log)",
           title="Randomize from the stored nominal value")
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["nominal", "gear x 1.1", "gainprm, biasprm\nx 1.1"]
    q2 = [q_nom[1], q_gear[1], q_kp[1]]
    ax.bar(labels, q2, color=["tab:gray", "tab:red", "tab:green"])
    ax.axhline(target[1], color="k", ls="--", label=f"target {target[1]:.1f} rad")
    for x, q in enumerate(q2):
        ax.text(x, q + 0.01, f"{q:.3f}", ha="center")
    ax.set_ylim(0.8, 1.15)
    ax.set(ylabel="settled shoulder angle [rad]",
           title="'Motor strength +10%' on a position servo")
    ax.legend(fontsize=8)

    ax = axes[2]
    for delay, ys in delayed.items():
        ax.step(range(len(ys)), np.array(ys) + 0.02 * delay, where="post",
                label=f"delay {delay} ({delay * 20} ms)")
    ax.axvline(3, color="gray", lw=0.8)
    ax.text(3.05, 0.25, "new command\nchosen at step 3", fontsize=8)
    ax.set(xlabel="policy step (20 ms)", ylabel="ctrl[0] applied to the motor",
           title="The delay buffer (slide 30)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "randomization.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
