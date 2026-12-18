"""Lecture 7, slides 28-29: contact turns small errors into big ones, and how to
measure the sim-to-real gap.

A finger pushes a tall box (40 x 40 x 120 mm, 0.2 kg) across the floor. While
the box slides, the push needs F = mu*m*g; the floor's friction acts at the
bottom, so pushing at height h also tips the box about its front edge. It
tips when mu*m*g*h > m*g*w/2, i.e. above h* = w / (2 mu) = 40 mm for mu = 0.5.

Part 1 (slide 28): sweep the push height and the friction.
  * In free space a 1 mm error in the finger's height stays a 1 mm error.
  * In contact 39 mm slides the box and 41 mm tips it over: 1 mm flips the
    outcome. At 38 mm, friction 0.55 instead of 0.5 tips it as well.
Part 2 (slide 29): measure the gap three ways. The simulator pushes at 38 mm
  with mu = 0.5. We have no real robot, so 20 'real' trials are simulated with
  what a real setup would vary: the push height 38 +- 1 mm (normal) and the
  floor friction between 0.45 and 0.6 (uniform, unknown). Then
  * outcome:    did the box slide in sim and in each trial?
  * trajectory: RMS difference of the box path and tilt over time;
  * force:      the mean push while sliding; compared with the simulator's
                force it estimates the real mu (F / (m g) alone reads about 10 %
                low, because MuJoCo's soft friction slides below mu N).
  Outcome is what a task is judged on, but it is binary; trajectory and force
  are graded, and the force even says which parameter is off.

Writes outputs/contact_gap.mp4 (the slide 28 video: 39 mm, 41 mm, and 38 mm
with mu 0.55, side by side, slowed down 2x) and outputs/contact_gap.png.
The viewer shows the same three pushes with a live tilt plot.

Run:   python 11_contact_gap.py
       python 11_contact_gap.py --no-window   (terminal and files only)
macOS: mjpython 11_contact_gap.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

import vis

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

W, D, H, M = 0.040, 0.040, 0.120, 0.20    # box width (push direction), depth, height, mass
R_F = 0.005                               # finger radius
V, T = 0.05, 2.0                          # finger speed [m/s], push time [s]
G = 9.81


def scene(pushes, spacing=0.15, boxes=True):
    """One box and one mocap finger per push; pushes = [(h, mu), ...] side by side in y.
    boxes=False leaves the fingers alone in free space."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = True
    spec.option.timestep = 0.001
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1],
                            rgba=[0.9, 0.9, 0.9, 1], friction=[1.0, 0.005, 0.0001])
    for k, (h, mu) in enumerate(pushes):
        y = (k - (len(pushes) - 1) / 2) * spacing
        box = spec.worldbody.add_body(name=f"box{k}", pos=[0 if boxes else 3.0, y, H / 2])
        box.add_freejoint()
        # Equal-priority geoms combine friction with max(): the floor gets 1.0 and the
        # box sets the pair's mu through a higher priority.
        box.add_geom(name=f"box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W / 2, D / 2, H / 2],
                     mass=M, friction=[mu, 0.005, 0.0001], priority=1,
                     rgba=[0.36, 0.55, 0.82, 1])
        f = spec.worldbody.add_body(name=f"finger{k}", mocap=True,
                                    pos=[-W / 2 - R_F - 0.001, y, h])
        f.add_geom(name=f"finger{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R_F, 0.03, 0],
                   euler=[90, 0, 0], condim=1, priority=2, rgba=[0.3, 0.3, 0.3, 1])
    return spec


def drive(m, d, pushes):
    for k, (h, _) in enumerate(pushes):
        b = m.body(f"finger{k}")
        x = -W / 2 - R_F - 0.001 + V * min(d.time, T)
        d.mocap_pos[b.mocapid[0]] = [x, b.pos[1], h]


def tilt(d, k):
    return np.degrees(np.arccos(np.clip(d.body(f"box{k}").xmat[8], -1, 1)))


def push_force(m, d, k):
    gb, gf = m.geom(f"box{k}").id, m.geom(f"finger{k}").id
    f6, total = np.zeros(6), 0.0
    for i, c in enumerate(d.contact[:d.ncon]):
        if {c.geom1, c.geom2} == {gb, gf}:
            mujoco.mj_contactForce(m, d, i, f6)
            total += f6[0]
    return total


def run(h, mu, record=False):
    """Push one box; return the outcome and, with record, x(t), tilt(t), force(t)."""
    pushes = [(h, mu)]
    m = scene(pushes).compile()
    d = mujoco.MjData(m)
    ts, xs, th, fs = [], [], [], []
    while d.time < T + 0.5:
        drive(m, d, pushes)
        mujoco.mj_step(m, d)
        if record and round(d.time / m.opt.timestep) % 10 == 0:
            ts.append(d.time)
            xs.append(d.body("box0").xpos[0])
            th.append(tilt(d, 0))
            fs.append(push_force(m, d, 0))
    out = dict(tipped=tilt(d, 0) > 45, x=d.body("box0").xpos[0], tilt=tilt(d, 0))
    if record:
        out.update(t=np.array(ts), xs=np.array(xs), th=np.array(th), f=np.array(fs))
    return out


def part1():
    print("=== Part 1 (slide 28): a 1 mm error in free space and in contact ===")
    print(f"box {W * 1e3:.0f} x {D * 1e3:.0f} x {H * 1e3:.0f} mm, {M:.1f} kg, pushed "
          f"{V * T * 1e3:.0f} mm at {V * 1e3:.0f} mm/s;  tips above h* = w/(2 mu) "
          f"= {W / (2 * 0.5) * 1e3:.0f} mm for mu = 0.5")
    pushes = [(0.039, 0.5), (0.040, 0.5)]
    m = scene(pushes, spacing=0.0, boxes=False).compile()     # the boxes are out of reach
    d = mujoco.MjData(m)
    while d.time < T:
        drive(m, d, pushes)
        mujoco.mj_step(m, d)
    gap = d.mocap_pos[1] - d.mocap_pos[0]
    print(f"free space: fingers at 39 and 40 mm end {np.linalg.norm(gap) * 1e3:.1f} mm apart "
          f"(dx {gap[0] * 1e3:.1f}, dz {gap[2] * 1e3:.1f} mm)")
    heights = [30, 35, 38, 39, 40, 41, 42, 45, 50]
    res = [run(h_mm * 1e-3, 0.5) for h_mm in heights]
    print("push height [mm] " + "".join(f"{h:7d}" for h in heights) + "    (mu = 0.5)")
    print("outcome          " + "".join(f"{'TIPPED' if r['tipped'] else 'slid':>7s}" for r in res))
    print("final tilt [deg] " + "".join(f"{r['tilt']:7.1f}" for r in res))
    mus = [0.45, 0.50, 0.55, 0.60]
    res = [run(0.038, mu) for mu in mus]
    print("friction mu      " + "".join(f"{mu:7.2f}" for mu in mus) + "    (h = 38 mm)")
    print("h* = w/(2 mu)    " + "".join(f"{W / (2 * mu) * 1e3:7.1f}" for mu in mus))
    print("outcome          " + "".join(f"{'TIPPED' if r['tipped'] else 'slid':>7s}" for r in res))


def part2(n=20, seed=0):
    print(f"\n=== Part 2 (slide 29): measuring the gap, sim vs {n} stand-in 'real' trials ===")
    print("sim: h = 38 mm, mu = 0.5;  'real': h ~ N(38, 1) mm, mu ~ U(0.45, 0.6)  "
          "(simulated stand-in, seed 0)")
    sim = run(0.038, 0.5, record=True)
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n):
        h = rng.normal(0.038, 0.001)
        mu = rng.uniform(0.45, 0.60)
        trials.append((h, mu, run(h, mu, record=True)))
    slid = [tr for tr in trials if not tr[2]["tipped"]]
    sliding = (sim["t"] > 0.5) & (sim["t"] < 1.5)

    def rms(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    print(f"outcome:    sim slid;  'real' slid in {len(slid)} of {n} trials, "
          f"tipped in {n - len(slid)}")
    dx = [rms(tr[2]["xs"], sim["xs"]) * 1e3 for tr in slid]
    dth = [rms(tr[2]["th"], sim["th"]) for tr in trials if tr[2]["tipped"]]
    print(f"trajectory: RMS path difference {np.median(dx):.1f} mm (median of the slid trials); "
          f"tilt difference {np.median(dth):.0f} deg (median of the tipped ones)")
    f_sim = sim["f"][sliding].mean()
    f_real = np.array([tr[2]["f"][sliding].mean() for tr in slid])
    mu_true = np.array([tr[1] for tr in slid])
    print(f"force:      mean push while sliding: sim {f_sim:.3f} N, 'real' "
          f"{f_real.mean():.3f} +- {f_real.std():.3f} N")
    print(f"            F / (m g) in sim reads {f_sim / (M * G):.3f} for mu = 0.5: MuJoCo's soft "
          "friction slides below mu N,")
    print("            so calibrate through the simulator: mu = 0.5 x F_real / F_sim")
    mu_est = 0.5 * f_real / f_sim
    err = np.abs(mu_est - mu_true)
    print(f"            per trial: mean error {err.mean():.3f}, max {err.max():.3f} "
          f"(true mu {mu_true.min():.2f} to {mu_true.max():.2f})")
    print("            -> identify mu from the force first, then randomize what is left")
    return sim, trials


def save_plot(sim, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8, 3), dpi=150)
    def smooth(f, n=5):              # 50 ms moving average: the contact force chatters
        return np.convolve(f, np.ones(n) / n, mode="same")

    for h, mu, r in trials:
        c = "#C0392B" if r["tipped"] else "#5B8BD0"
        ax[0].plot(r["t"], r["th"], color=c, lw=0.8, alpha=0.7)
        if not r["tipped"]:
            ax[1].plot(r["t"], smooth(r["f"]), color=c, lw=0.6, alpha=0.6)
    ax[0].plot(sim["t"], sim["th"], color="k", lw=2, label="sim")
    ax[1].plot(sim["t"], smooth(sim["f"]), color="k", lw=1.5, label="sim")
    ax[0].set(xlabel="time [s]", ylabel="box tilt [deg]", title="trajectory: tilt")
    ax[1].set(xlabel="time [s]", ylabel="push force [N]", title="force (slid trials, 50 ms mean)",
              ylim=(0, 1.5))
    ax[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = OUT / "contact_gap.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path} (blue: slid, red: tipped, black: sim)")


DEMO = [(0.039, 0.50, "39 mm, mu 0.5"), (0.041, 0.50, "41 mm, mu 0.5"),
        (0.038, 0.55, "38 mm, mu 0.55")]


def video(fps=30, slow=2.0):
    import mediapy
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib

    pushes = [(h, mu) for h, mu, _ in DEMO]
    spec = scene(pushes)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.08, 0, 0.045]
    cam.distance, cam.azimuth, cam.elevation = 0.5, 160, -14
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    big = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    frames = []
    seconds = T + 0.5
    with mujoco.Renderer(m, 720, 1280) as r:
        for i in range(int(round(seconds * slow * fps)) + 1):
            t = i / (fps * slow)
            while d.time < t - 1e-9:
                drive(m, d, pushes)
                mujoco.mj_step(m, d)
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            draw = ImageDraw.Draw(img)
            for k, (_, _, name) in enumerate(DEMO):
                state = "TIPPED" if tilt(d, k) > 45 else "slides"
                colour = (192, 57, 43) if state == "TIPPED" else (46, 78, 63)
                draw.text((230 + 410 * k, 40), name, font=big, fill=(40, 40, 40), anchor="mt")
                draw.text((230 + 410 * k, 80), state, font=big, fill=colour, anchor="mt")
            draw.text((24, 700), f"t = {d.time:.2f} s   {slow:g}x slower   push height h, "
                      f"floor friction mu;  tips above h* = w/(2 mu)", font=small,
                      fill=(60, 60, 60), anchor="lb")
            frames.append(np.asarray(img))
    frames += [frames[-1]] * fps
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    path = OUT / "contact_gap.mp4"
    mediapy.write_video(path, frames, fps=fps)
    print(f"Saved {path} (left to right: " + ", ".join(n for *_, n in DEMO) + ")")


def show_viewer():
    import mujoco.viewer

    pushes = [(h, mu) for h, mu, _ in DEMO]
    m = scene(pushes).compile()
    d = mujoco.MjData(m)
    keys = vis.Keys()
    cols = [(0.36, 0.55, 0.82), (0.75, 0.22, 0.17), (0.75, 0.54, 0.06)]
    fig = vis.make_figure("box tilt [deg]", xrange=[0, T + 0.5], yrange=[0, 90],
                          lines=[(n, c) for (*_, n), c in zip(DEMO, cols)], yformat="%.0f")

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        vis.clear(fig)

    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.08, 0, 0.045]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.5, 160, -14
        while v.is_running():
            start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    reset()
            for _ in range(keys.n_steps(10)):
                if d.time < T + 0.5:
                    drive(m, d, pushes)
                    mujoco.mj_step(m, d)
                    if round(d.time / m.opt.timestep) % 20 == 0:
                        for k in range(len(DEMO)):
                            vis.add_point(fig, k, d.time, tilt(d, k))
            v.sync()
            labels = [n for *_, n in DEMO]
            values = [f"{'TIPPED' if tilt(d, k) > 45 else 'slides'}   tilt {tilt(d, k):4.1f} deg   "
                      f"push {push_force(m, d, k):.2f} N   h* = {W / (2 * mu) * 1e3:.1f} mm"
                      for k, (_, mu, _) in enumerate(DEMO)]
            vis.overlay(v, [(vis.GRID.mjGRID_TOPLEFT, "\n".join(labels), "\n".join(values)),
                            (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(keys))], [fig])
            vis.pace(start, 10 * m.opt.timestep * 2)      # half speed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--no-video", action="store_true", help="skip the video")
    args = parser.parse_args()
    part1()
    sim, trials = part2()
    save_plot(sim, trials)
    if not args.no_video:
        video()
    if not args.no_window:
        print("\nOpening the viewer: the three pushes of the video, at half speed.")
        show_viewer()


if __name__ == "__main__":
    main()
