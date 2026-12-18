"""Lecture 3, slides 43-44: demo, one scene, three failures.

The scene (demo_scene.xml): a stack of three 1 kg boxes on a table, and a
two-finger gripper squeezing a 0.3 kg cylinder. Each experiment changes ONE
setting and measures the effect:

  Experiment 1  time step h = 1, 5, 20 ms with stiff contacts
                (solref="-30000 -30": stiff and lightly damped)
                -> the stack settles, jitters, then explodes
  Experiment 2  timeconst 5, 10, 20, 50 ms (h = 2 ms)
                -> how far the bottom box sinks into the table
  Experiment 3  pyramidal cone vs elliptic cone with impratio 10
                -> how fast the cylinder creeps out of the grasp

The script first prints every measurement (3 s per setting), and the first
fixes from the slide-43 table tried on the jittering case. Then the viewer
shows one experiment at a time, with ALL its settings side by side in one
scene (each its own mjModel), contact points and forces, a live plot, and
the measurement and real-time factor in the panel. Ask the audience to
predict first! Keys 1, 2, 3 pick the experiment, N goes to the next one.

Run:   python 11_demo_three_failures.py                 (all experiments)
       python 11_demo_three_failures.py --exp 1         (only experiment 1)
       python 11_demo_three_failures.py --no-window     (terminal output only)
macOS: mjpython 11_demo_three_failures.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
XML = str(HERE / "demo_scene.xml")
TABLE_TOP = 0.4
BOX_HALF = 0.05

STIFF = (-30000.0, -30.0)       # direct format: stiffness 3e4, damping 30

# (experiment, label, settings) -- settings are applied on top of the file
VARIANTS = [
    (1, "h = 1 ms, stiff contacts", dict(timestep=0.001, solref=STIFF)),
    (1, "h = 5 ms, stiff contacts", dict(timestep=0.005, solref=STIFF)),
    (1, "h = 20 ms, stiff contacts", dict(timestep=0.020, solref=STIFF)),
    (2, "timeconst 5 ms", dict(solref=(0.005, 1.0))),
    (2, "timeconst 10 ms", dict(solref=(0.01, 1.0))),
    (2, "timeconst 20 ms (default)", dict(solref=(0.02, 1.0))),
    (2, "timeconst 50 ms", dict(solref=(0.05, 1.0))),
    (3, "pyramidal cone (default)", dict()),
    (3, "elliptic cone, impratio 10", dict(cone="elliptic", impratio=10.0)),
]

# Slide 43, row "jitters at rest": the first fixes, tried at h = 5 ms.
FIXES = [
    ("no fix (h = 5 ms, solref -30000 -30)", dict(timestep=0.005, solref=STIFF)),
    ("dampratio 1 in direct form (-30000 -346)",
     dict(timestep=0.005, solref=(-30000.0, -2 * np.sqrt(30000.0)))),
    ("implicitfast", dict(timestep=0.005, solref=STIFF, integrator="implicitfast")),
    ("smaller h = 2.5 ms", dict(timestep=0.0025, solref=STIFF)),
    ("smaller h = 1 ms", dict(timestep=0.001, solref=STIFF)),
    ("discrete integrator (MuJoCo 4)", dict(timestep=0.005, solref=STIFF,
                                            integrator="discrete")),
    ("timeconst form, solref 0.01 1 (= 2h)", dict(timestep=0.005, solref=(0.01, 1.0))),
    # In the timeconst form, k ~ 1/dampratio^2: a low dampratio is also stiff.
    ("timeconst form, solref 0.01 0.1", dict(timestep=0.005, solref=(0.01, 0.1))),
    ("  same, implicitfast", dict(timestep=0.005, solref=(0.01, 0.1),
                                  integrator="implicitfast")),
    ("  same, dampratio 1 (solref 0.01 1)", dict(timestep=0.005, solref=(0.01, 1.0))),
]


def apply(m, ref, settings):
    """Restore the file's values, then apply one experiment's settings."""
    m.opt.timestep = settings.get("timestep", ref.opt.timestep)
    m.opt.integrator = getattr(mujoco.mjtIntegrator,
                               "mjINT_" + settings.get("integrator", "Euler").upper())
    m.opt.cone = getattr(mujoco.mjtCone,
                         "mjCONE_" + settings.get("cone", "pyramidal").upper())
    m.opt.impratio = settings.get("impratio", ref.opt.impratio)
    m.geom_solref[:] = ref.geom_solref
    if "solref" in settings:
        m.geom_solref[:] = settings["solref"]


def measure(exp, m, d, ids, state):
    """Update the running measurement and return a one-line summary."""
    if exp == 1:      # jitter: fastest box motion, and the highest box
        speed = np.abs(d.qvel[:18]).max()
        state["speed"] = max(state.get("speed", 0), speed) if state["t"] > 1.0 else 0.0
        state["ztop"] = max(state.get("ztop", 0), d.xpos[ids["box3"]][2])
        return (f"max box speed after 1 s {state['speed']:.3g} m/s, "
                f"top box max height {state['ztop']:.3f} m (start 0.65)")
    if exp == 2:      # sinking of the bottom box into the table
        sink = TABLE_TOP + BOX_HALF - d.xpos[ids["box1"]][2]
        return f"bottom box sinks {sink * 1000:.3f} mm into the table"
    slip = 0.7 - d.xpos[ids["cylinder"]][2]     # exp 3: creep of the cylinder
    return f"cylinder slipped {slip * 1000:.2f} mm"


def run_variant(m, d, ref, exp, label, settings, seconds):
    """Run one setting headless; return the measurement after `seconds`."""
    apply(m, ref, settings)
    mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
    ids = {n: m.body(n).id for n in ["box1", "box3", "cylinder"]}
    state = {"t": 0.0}
    nsteps = int(round(seconds / m.opt.timestep))
    exploded = False
    summary = measure(exp, m, d, ids, state)
    for i in range(nsteps):
        mujoco.mj_step(m, d)
        state["t"] = (i + 1) * m.opt.timestep     # d.time resets on blow-up
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number and not exploded:
            exploded = True
            summary_at_blowup = f"EXPLODED at t = {state['t']:.2f} s"
        summary = measure(exp, m, d, ids, state)
    if exploded:
        summary += f"  [{summary_at_blowup}]"
    return summary


def demo_video(ref, seconds=3.0, fps=30):
    """The video on the slide: experiment 1, the stack with stiff contacts at
    h = 1, 5 and 20 ms side by side, in real time (outputs/three_failures.mp4)."""
    import matplotlib
    import mediapy
    from PIL import Image, ImageDraw, ImageFont

    lanes = []
    for _, label, settings in [v for v in VARIANTS if v[0] == 1]:
        spec = mujoco.MjSpec.from_file(XML)
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[1, 1, 1], rgb2=[0.82, 0.86, 0.9], width=256, height=1536)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        m = spec.compile()
        apply(m, ref, settings)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("grasp").id)
        mujoco.mj_forward(m, d)
        lanes.append([label, m, d, 0, mujoco.Renderer(m, 600, 420)])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.6]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 90, -8
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 28)
    small = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    verdict = ["still", "jitters", "explodes"]
    frames = []
    for k in range(int(round(seconds * fps)) + 1):
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for i, lane in enumerate(lanes):
            label, m, d, done, r = lane
            target = int(round(k / fps / m.opt.timestep))
            while done < target:
                mujoco.mj_step(m, d)
                done += 1
            lane[3] = done
            r.update_scene(d, cam)
            canvas.paste(Image.fromarray(r.render()), (i * 430, 80))
            draw.text((i * 430 + 210, 18), label.replace(", stiff contacts", ""), font=font,
                      fill=(40, 40, 40), anchor="mt")
            draw.text((i * 430 + 210, 54), verdict[i], font=small, fill=(150, 60, 40) if i else (40, 120, 60),
                      anchor="mt")
        draw.text((24, 712), f"t = {k / fps:.2f} s   stiff contacts (solref -30000 -30), real time",
                  font=small, fill=(60, 60, 60), anchor="lb")
        frames.append(np.asarray(canvas))
    for lane in lanes:
        lane[4].close()
    frames += [frames[-1]] * fps
    mp4 = HERE / "outputs" / "three_failures.mp4"
    mp4.parent.mkdir(exist_ok=True)
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} (experiment 1: h = 1, 5, 20 ms)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", action="store_true",
                        help="terminal output only, no viewer")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3],
                        help="run only this experiment")
    parser.add_argument("--seconds", type=float, default=None,
                        help="simulated seconds per setting "
                             "(default: 3 in the terminal, 5 in the viewer)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    seconds = args.seconds or 3.0

    ref = mujoco.MjModel.from_xml_path(XML)     # untouched copy of the file
    m = mujoco.MjModel.from_xml_path(XML)       # the one we modify
    d = mujoco.MjData(m)
    variants = [v for v in VARIANTS if args.exp in (None, v[0])]

    for exp, label, settings in variants:
        summary = run_variant(m, d, ref, exp, label, settings, seconds)
        print(f"Experiment {exp} | {label:27} | after {seconds:g} s: {summary}")

    if args.exp in (None, 1):
        print("\n=== Slide 43, 'jitters at rest': first fixes at h = 5 ms "
              "(3 s each) ===")
        for label, settings in FIXES:
            summary = run_variant(m, d, ref, 1, label, settings, 3.0)
            print(f"{label:42}: {summary}")
        demo_video(ref)

    if not args.no_window:
        print("\nOpening the viewer: keys 1, 2, 3 pick the experiment, N the next.")
        show_viewer(ref, args.exp or 1, args.seconds or 5.0, args.speed)


# ==========================================================================
# Viewer: one experiment at a time, all its settings side by side
# ==========================================================================
COLORS = [(0.9, 0.3, 0.3), (0.9, 0.7, 0.2), (0.3, 0.8, 0.3), (0.3, 0.6, 1.0)]
KEY_1, KEY_N = 49, 78
DY = 1.0             # distance between the copies of the scene [m]
FIGS = {  # experiment: (title, y range, value from (world, state))
    1: ("fastest box speed [m/s]", [0, 4],
        lambda w, st: float(np.abs(w.d.qvel[:18]).max())),
    2: ("bottom box sink [mm]", [0, 1.2],
        lambda w, st: (TABLE_TOP + BOX_HALF - w.d.xpos[w.ids["box1"]][2]) * 1000),
    3: ("cylinder slip [mm]", [0, 40],
        lambda w, st: (0.7 - w.d.xpos[w.ids["cylinder"]][2]) * 1000),
}


def show_viewer(ref, first_exp, seconds, speed):
    import viewer_tools as vt

    stage = vt.stage_model(size=(1.5, 2.6), center=(0.3, 0))
    ds = mujoco.MjData(stage)
    st = {"exp": first_exp, "worlds": [], "t": 0.0, "wall": 0.0, "fig": None}

    def build(exp):
        """One World per setting of this experiment, side by side along y."""
        rows = [v for v in VARIANTS if v[0] == exp]
        worlds = []
        for i, (_, label, settings) in enumerate(rows):
            mw = mujoco.MjModel.from_xml_path(XML)
            apply(mw, ref, settings)
            y = DY * (i - (len(rows) - 1) / 2)
            w = vt.World(mw, label, offset=(0, y, 0), key=mw.key("grasp").id,
                         hide_planes=True, rgb=COLORS[i], blowup=1e3)
            w.ids = {n: mw.body(n).id for n in ["box1", "box3", "cylinder"]}
            w.state = {"t": 0.0}
            worlds.append(w)
        title, yr, _ = FIGS[exp]
        st["fig"] = vt.make_figure(title, [0, seconds], yr,
                                   [(w.name, w.rgb) for w in worlds],
                                   yformat="%.1f")
        st.update(exp=exp, worlds=worlds)
        reset()

    def reset():
        for w in st["worlds"]:
            w.reset()
            w.state = {"t": 0.0}
            measure(st["exp"], w.m, w.d, w.ids, w.state)
        st["t"], st["wall"] = 0.0, 0.0
        vt.clear_figure(st["fig"])

    def advance(dt):
        if st["t"] >= seconds:
            return
        start = time.perf_counter()
        st["t"] = min(st["t"] + dt, seconds)
        value = FIGS[st["exp"]][2]
        for i, w in enumerate(st["worlds"]):
            while not w.failed and w.t + 0.5 * w.h <= st["t"]:
                w.step()
                w.state["t"] = w.t
                measure(st["exp"], w.m, w.d, w.ids, w.state)
                if w.nsteps % max(1, int(0.01 / w.h)) == 0:
                    vt.add_point(st["fig"], i, w.t, value(w, w.state))
        st["wall"] += time.perf_counter() - start

    def draw(scn, opt, pert):
        for w in st["worlds"]:
            w.draw(scn, opt, pert)
            vt.add_label(scn, [0.0, w.offset[1] - 0.3, 0.95],
                         w.name + ("  [" + w.failed + "]" if w.failed else ""),
                         (1, 0.4, 0.4, 1) if w.failed else (*w.rgb, 1))

    def panel():
        rtf = st["t"] / st["wall"] if st["wall"] > 0 else 0.0
        left = [f"Experiment {st['exp']}", f"t = {st['t']:.2f} s of {seconds:g}"]
        right = [EXP_TITLES[st["exp"]],
                 f"computed {rtf:.0f}x faster than real time (all together)"]
        for w in st["worlds"]:
            left.append(w.name)
            right.append(short_summary(st["exp"], w)
                         + (f"  [{w.failed}]" if w.failed else ""))
        return "\n".join(left), "\n".join(right)

    def select(exp):
        return lambda: build(exp)

    def next_exp():
        build(st["exp"] % 3 + 1)

    build(first_exp)
    vt.run_viewer(stage, ds, advance=advance, reset=reset,
                  single=lambda: advance(0.001), draw=draw,
                  panels=lambda: [(vt.GRID.mjGRID_TOPLEFT, *panel())],
                  figures=lambda: [st["fig"]],
                  cam=dict(distance=4.4, elevation=-15, azimuth=150,
                           lookat=[0.35, 0, 0.55]),
                  contacts=True, speed=speed, single_help="+1 ms (when paused)",
                  extra_keys={KEY_1: ("1 / 2 / 3", "pick the experiment",
                                      select(1)),
                              KEY_1 + 1: ("", "", select(2)),
                              KEY_1 + 2: ("", "", select(3)),
                              KEY_N: ("N", "next experiment", next_exp)},
                  status=lambda: "finished: Backspace / N"
                  if st["t"] >= seconds else None)


def short_summary(exp, w):
    """The measurement of measure(), shorter, for the panel."""
    s = w.state
    if exp == 1:
        return (f"max speed after 1 s {s.get('speed', 0):.2g} m/s, "
                f"top box max {s.get('ztop', 0):.3f} m")
    return f"{FIGS[exp][0].split(' [')[0]} {FIGS[exp][2](w, s):.3f} mm"


EXP_TITLES = {1: "time step, stiff contacts (solref -30000 -30)",
              2: "timeconst: how far the bottom box sinks",
              3: "friction cone: does the cylinder creep?"}


if __name__ == "__main__":
    main()
