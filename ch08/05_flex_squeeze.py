"""Lecture 8, slide 18 (MuJoCo half): squeezing a soft cube with a gripper.

An 8 cm soft cube (young 5e4 Pa, poisson 0.3, 0.256 kg) sits on the floor.
Two position-controlled pads close from 12 cm to 4 cm apart (half the cube's
width), hold, then open again. Model: squeeze_flex.xml.

Three material models, same squeeze:
  A. StVK (the default flex elasticity, the slide's material)
  B. Neo-Hookean     flex.elastic3d = 1, set through MjSpec (no MJCF attribute)
  C. Elasto-plastic  StVK + <elasticity yield="0.05">  (new in MuJoCo 4.0)

Printed: the slide-18 table entries for Flex (shape under squeeze, recovery,
contact stability, time per simulated second). 08_genesis_squeeze.py does
the same with Genesis MPM and prints both columns side by side.

After the terminal output two windows open:
  1. MuJoCo viewer: A, B and C squeezed side by side (one model, three
     cubes, three grippers; left to right A, B, C). A panel shows the pad
     gap, cube width and height, grip force and inverted tetrahedra of each;
     live plots show grip force vs squeeze (closing and opening: the area
     between them is the energy lost) and the cube width over time.
     Space pauses, Right arrow steps one frame while paused, Backspace
     starts the squeeze again.
  2. Matplotlib: the same force and width curves from the terminal runs
     (also saved to outputs/05_flex_squeeze.png).

Run:   python 05_flex_squeeze.py               (experiments, then windows)
       python 05_flex_squeeze.py --speed 0.25  (slow-motion viewer)
       python 05_flex_squeeze.py --no-window   (terminal and files only)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib
import mediapy as media
import mujoco
import mujoco.viewer
import numpy as np

import viewer_helpers as vh

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
XML = (HERE / "squeeze_flex.xml").read_text()

# Squeeze schedule (the same in 08_genesis_squeeze.py). Half-gap = x of the
# right pad's inner face; the left pad mirrors it.
OPEN, CLOSED = 0.06, 0.02          # 12 cm and 4 cm between the pads
T_CLOSE0, T_CLOSE1 = 0.5, 2.0      # close linearly
T_OPEN0, T_OPEN1 = 3.0, 3.5        # hold, then open linearly
T_END = 5.0
T_HOLD = 2.9                       # "under squeeze" measurement time


def half_gap(t):
    if t < T_CLOSE0:
        return OPEN
    if t < T_CLOSE1:
        return OPEN + (CLOSED - OPEN) * (t - T_CLOSE0) / (T_CLOSE1 - T_CLOSE0)
    if t < T_OPEN0:
        return CLOSED
    if t < T_OPEN1:
        return CLOSED + (OPEN - CLOSED) * (t - T_OPEN0) / (T_OPEN1 - T_OPEN0)
    return OPEN


def shape(points):
    """Width (x, at mid-height), height (z) and depth (y, at mid-height)."""
    z_mid = 0.5 * (points[:, 2].min() + points[:, 2].max())
    mid = np.abs(points[:, 2] - z_mid) < 0.008
    return (np.ptp(points[mid, 0]), np.ptp(points[:, 2]), np.ptp(points[mid, 1]))


def tet_volumes(m, d):
    """Signed volume of every tetrahedron (negative = turned inside out)."""
    e = m.flex_elem[:4 * m.flex_elemnum[0]].reshape(-1, 4)
    p = d.flexvert_xpos
    a, b, c, q = (p[e[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), q - a) / 6


def pad_force(m, d, geom):
    """Total contact normal force on one pad geom [N] (the grip force)."""
    total, f6 = 0.0, np.zeros(6)
    for i in np.flatnonzero((d.contact.geom[:d.ncon] == geom).any(axis=1)):
        mujoco.mj_contactForce(m, d, i, f6)
        total += f6[0]
    return total


def build(variant):
    if variant == "A":
        return mujoco.MjModel.from_xml_string(XML)
    if variant == "B":
        # The Neo-Hookean model is experimental and only reachable via MjSpec.
        spec = mujoco.MjSpec.from_string(XML)
        spec.flexes[0].elastic3d = 1
        return spec.compile()
    if variant == "C":
        return mujoco.MjModel.from_xml_string(
            XML.replace('damping="0.002"/>', 'damping="0.002" yield="0.05"/>'))
    raise ValueError(variant)


def squeeze(m, render=True):
    d = mujoco.MjData(m)
    left, right = m.joint("left").qposadr[0], m.joint("right").qposadr[0]
    d.qpos[left], d.qpos[right] = -OPEN, OPEN
    mujoco.mj_forward(m, d)
    sign0 = np.sign(tet_volumes(m, d))          # orientation at rest
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.04]
    cam.distance, cam.elevation, cam.azimuth = 0.42, -20, 60
    renderer = mujoco.Renderer(m, 320, 427) if render else None
    frames, fps = [], 30
    r = {"speed_hold": 0.0}
    trace = {"t": [], "gap": [], "force": [], "width": []}
    pad_geom = m.body_geomadr[m.body("pad_right").id]
    physics_time = 0.0
    step = 0
    while d.time < T_END - 1e-12:
        g = half_gap(d.time)
        d.ctrl[:] = [-g, g]
        start = time.perf_counter()
        mujoco.mj_step(m, d)
        physics_time += time.perf_counter() - start
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            r["blowup"] = True
            break
        step += 1
        if step % 5 == 0:                     # every 10 ms, for the plots
            trace["t"].append(float(d.time))
            trace["gap"].append(float(d.qpos[right] - d.qpos[left]))
            trace["force"].append(pad_force(m, d, pad_geom))
            trace["width"].append(float(shape(d.flexvert_xpos)[0]))
        if T_HOLD - 0.4 < d.time <= T_HOLD:   # contact stability while holding
            r["speed_hold"] = max(r["speed_hold"], float(np.abs(d.qvel).max()))
        if abs(d.time - T_HOLD) < 0.5 * m.opt.timestep:
            r["squeezed"] = shape(d.flexvert_xpos)
            # How far the cube sinks into each pad: the flex surface is one
            # radius out from the points (mid-height width, both sides averaged).
            gap = d.qpos[right] - d.qpos[left]
            r["pad_gap"] = float(gap)
            r["pad_penetration"] = float(
                (r["squeezed"][0] + 2 * m.flex_radius[0] - gap) / 2)
            r["inverted_hold"] = int((tet_volumes(m, d) * sign0 < 0).sum())
        if renderer and len(frames) < d.time * fps:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
    r["released"] = shape(d.flexvert_xpos)
    r["inverted_end"] = int((tet_volumes(m, d) * sign0 < 0).sum())
    r["sec_per_sim_sec"] = physics_time / d.time
    r["trace"] = trace
    if renderer:
        renderer.close()
    return r, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and saved files only")
    parser.add_argument("--headless", action="store_true",
                        help=argparse.SUPPRESS)          # old name of --no-window
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed in the viewer (1 = real time)")
    args = parser.parse_args()
    show = not (args.no_window or args.headless)
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"A": "StVK (slide material)",
             "B": "Neo-Hookean (elastic3d=1)",
             "C": "StVK + yield=0.05 (plastic)"}
    m = build("A")
    print(f"Cube: {m.nflexvert} points, {m.flex_elemnum[0]} tetrahedra, "
          f"nv = {m.nv}; pads {2 * OPEN * 100:.0f} cm -> {2 * CLOSED * 100:.0f} cm "
          "-> open")
    results, videos = {}, []
    for key, name in names.items():
        r, frames = squeeze(build(key))
        results[key] = r
        videos.append(frames)
        w, h, dep = r["squeezed"]
        w2, h2, dep2 = r["released"]
        print(f"\n=== {key}. {name} ===")
        print(f"  under squeeze (t = {T_HOLD} s): width {w * 100:.2f} cm, height "
              f"{h * 100:.2f} cm, depth {dep * 100:.2f} cm (start 8 x 8 x 8)")
        print(f"  after release (t = {T_END} s):  width {w2 * 100:.2f} cm, height "
              f"{h2 * 100:.2f} cm, depth {dep2 * 100:.2f} cm")
        print(f"  contact: pads {r['pad_gap'] * 100:.2f} cm apart; max point speed "
              f"while holding {r['speed_hold']:.2e} m/s; the cube reaches "
              f"{r['pad_penetration'] * 1e3:.1f} mm into each pad")
        print(f"  inverted tetrahedra: {r['inverted_hold']} while holding, "
              f"{r['inverted_end']} after release (of {m.flex_elemnum[0]})")
        print(f"  {r['sec_per_sim_sec']:.2f} s of CPU time per simulated second "
              "(physics only; noisy, CPU shared)")

    print("\nWhat to notice:")
    print(" A: at 50 % squeeze many StVK tetrahedra turn inside out and stay that")
    print("    way: the cube does NOT spring back to 8 cm (StVK softens under strong")
    print("    compression). A 6 cm squeeze (25 %) springs back to ~8 cm.")
    print(" B: the Neo-Hookean model never inverts and recovers to 8 cm, but it")
    print("    pushes back much harder: the pads sink deep into the soft contact")
    print("    and the cube is only squeezed to ~6 cm. Contact is the weak point.")
    print(" C: with yield > 0 the flex is elasto-plastic and keeps its dent:")
    print("    MuJoCo 4 flex CAN show permanent deformation (many tetrahedra")
    print("    also invert here: 50 % is beyond what this coarse mesh handles well).")

    # One video, the three variants side by side (A | B | C).
    n = min(len(v) for v in videos)
    combined = [np.concatenate([v[i] for v in videos], axis=1) for i in range(n)]
    video = OUT / "05_flex_squeeze.mp4"
    media.write_video(str(video), combined, fps=30)
    print(f"\nSaved {video}  (left to right: A, B, C)")

    summary = {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                   for kk, vv in r.items()} for k, r in results.items()}
    (OUT / "05_flex_results.json").write_text(json.dumps(summary, indent=1))

    png = plot_results(plt, names, results)
    print(f"Saved {png}")
    if show:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(names, args.speed)
        plt.show()


def plot_results(plt, names, results):
    """Grip force vs squeeze and cube width vs time, for A, B and C."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, name in names.items():
        tr = results[key]["trace"]
        squeeze_mm = (2 * OPEN - np.array(tr["gap"])) * 1e3
        ax1.plot(squeeze_mm, tr["force"], label=f"{key}. {name}")
        ax2.plot(tr["t"], np.array(tr["width"]) * 100, label=f"{key}. {name}")
    ax1.set(xlabel="pad closure from 12 cm [mm]  (32 = first touch, 80 = half width)",
            ylabel="grip force: contact force on one pad [N]",
            title="Grip force vs squeeze (closing, then opening)")
    ax2.axvspan(T_CLOSE0, T_CLOSE1, color="0.9", label="closing")
    ax2.axvspan(T_OPEN0, T_OPEN1, color="0.8", label="opening")
    ax2.axhline(8, color="gray", lw=0.8)
    ax2.set(xlabel="time [s]", ylabel="cube width at mid-height [cm]",
            title="Width: does the cube spring back to 8 cm?")
    ax1.legend()
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "05_flex_squeeze.png"
    fig.savefig(png, dpi=120)
    return png


# ==========================================================================
# Viewer: A, B and C squeezed side by side in one model
# ==========================================================================
STEPS_PER_FRAME = 8          # 16 ms of simulation per drawn frame
SPACING_X = 0.3              # distance between the three set-ups [m]


def three_squeeze_model(keys):
    """squeeze_flex.xml with cube, pads and servos repeated for each variant.

    Variant B (Neo-Hookean) is set through MjSpec, variant C by yield.
    The pads are placed open, with joint ref = -OPEN / +OPEN: the joint
    value still is the x of the inner face, but qpos0 is now "open", so a
    reset (ours or the viewer's own Backspace) opens the gripper.
    """
    body_start = XML.index("<flexcomp name")
    body_end = XML.index("  </worldbody>")
    act_start = XML.index("<position name")
    act_end = XML.index("  </actuator>")
    body, act = XML[body_start:body_end], XML[act_start:act_end]
    bodies, acts = [], []
    for i, key in enumerate(keys):
        x = SPACING_X * (i - (len(keys) - 1) / 2)
        b = (body.replace('name="cube"', f'name="cube{key}"')
                 .replace('pos="0 0 .044"', f'pos="{x:.3f} 0 .044"')
                 .replace('name="pad_left" pos="0 0 .05"',
                          f'name="pad_left{key}" pos="{x - OPEN:.3f} 0 .05"')
                 .replace('name="pad_right" pos="0 0 .05"',
                          f'name="pad_right{key}" pos="{x + OPEN:.3f} 0 .05"')
                 .replace('name="left" type="slide"',
                          f'name="left{key}" ref="{-OPEN}" type="slide"')
                 .replace('name="right" type="slide"',
                          f'name="right{key}" ref="{OPEN}" type="slide"'))
        if key == "C":
            b = b.replace('damping="0.002"/>', 'damping="0.002" yield="0.05"/>')
        bodies.append(b)
        acts.append(act.replace('name="left" joint="left"',
                                f'name="left{key}" joint="left{key}"')
                       .replace('name="right" joint="right"',
                                f'name="right{key}" joint="right{key}"'))
    xml = (XML[:body_start] + "".join(bodies) + XML[body_end:act_start]
           + "".join(acts) + XML[act_end:])
    xml = xml[:xml.index("  <keyframe>")] + "</mujoco>\n"   # key is for one cube
    spec = mujoco.MjSpec.from_string(xml.replace('size="1 1 .1"', 'size="1 .5 .1"'))
    if "B" in keys:
        spec.flexes[keys.index("B")].elastic3d = 1
    return spec.compile()


def show_viewer(names, speed):
    keys_ = list(names)
    m = three_squeeze_model(keys_)
    d = mujoco.MjData(m)
    setups = []
    for i, key in enumerate(keys_):
        va, vn = m.flex_vertadr[i], m.flex_vertnum[i]
        en = m.flex_elemnum[i]
        setups.append(dict(
            key=key, v=slice(va, va + vn),
            elem=m.flex_elem[m.flex_elemdataadr[i]:m.flex_elemdataadr[i] + 4 * en]
            .reshape(-1, 4) + va,
            ql=m.joint(f"left{key}").qposadr[0], qr=m.joint(f"right{key}").qposadr[0],
            al=m.actuator(f"left{key}").id, ar=m.actuator(f"right{key}").id,
            pad=m.body_geomadr[m.body(f"pad_right{key}").id],
            sign0=None, peak=0.0))
    lines = [(f"{k}. {names[k].split(' (')[0]}", vh.COLORS[i])
             for i, k in enumerate(keys_)]
    fig_f = vh.make_figure("grip force [N] vs squeeze [mm]", "pad closure from 12 cm [mm]",
                           [0, 80], [0, 20], lines, extend=True,
                           xformat="%.0f", yformat="%.0f", grid=(5, 4))
    fig_w = vh.make_figure("cube width [cm]", "time [s]", [0, T_END], [3, 9],
                           lines, xformat="%.0f", yformat="%.0f", grid=(6, 4))
    keys = vh.Keys()

    def volumes(su):
        p = d.flexvert_xpos
        a, b, c, q = (p[su["elem"][:, j]] for j in range(4))
        return np.einsum("ij,ij->i", np.cross(b - a, c - a), q - a) / 6

    def measure(su):
        gap = d.qpos[su["qr"]] - d.qpos[su["ql"]]
        force = pad_force(m, d, su["pad"])
        w, h, _ = shape(d.flexvert_xpos[su["v"]])
        return gap, force, w, h

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        for su in setups:
            su["sign0"] = np.sign(volumes(su))
            su["peak"] = 0.0
        vh.clear(fig_f, fig_w)

    def panel():
        labels = [f"t = {d.time:.2f} s", "pads: target gap"]
        values = ["pad gap   width x height   grip force   inverted tets",
                  f"{2 * half_gap(d.time) * 100:.1f} cm   ("
                  f"{'closing' if T_CLOSE0 <= d.time < T_CLOSE1 else 'holding' if T_CLOSE1 <= d.time < T_OPEN0 else 'opening' if T_OPEN0 <= d.time < T_OPEN1 else 'open'})"]
        for i, su in enumerate(setups):
            gap, force, w, h = measure(su)
            inv = int((volumes(su) * su["sign0"] < 0).sum())
            labels.append(lines[i][0])
            values.append(f"{gap * 100:5.2f} cm   {w * 100:4.1f} x {h * 100:4.1f} cm   "
                          f"{force:6.1f} N (max {su['peak']:5.1f})   {inv:4d} / {len(su['elem'])}")
        return "\n".join(labels), "\n".join(values)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 0.04]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.0, -25, 90
        step = 0
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.reset:
                keys.reset = False
                with v.lock():
                    reset()
                step = 0
            for _ in range(keys.frames_to_run()):
                with v.lock():
                    for _ in range(STEPS_PER_FRAME):
                        if d.time >= T_END - 1e-9:
                            break
                        g = half_gap(d.time)
                        for su in setups:
                            d.ctrl[su["al"]], d.ctrl[su["ar"]] = -g, g
                        mujoco.mj_step(m, d)
                        step += 1
                        if step % 5 == 0:                 # plot every 10 ms
                            for i, su in enumerate(setups):
                                gap, force, w, _ = measure(su)
                                su["peak"] = max(su["peak"], force)
                                vh.add_point(fig_f, i, (2 * OPEN - gap) * 1e3, force)
                                vh.add_point(fig_w, i, d.time, w * 100)
            v.sync()

            # Overlays OUTSIDE v.lock() (inside it they deadlock the viewer).
            done = d.time >= T_END - 1e-9
            if not v.is_running():   # window closed: the call would wait forever
                break
            v.set_texts([
                (vh.FONT, vh.GRID.mjGRID_TOPLEFT, *panel()),
                (vh.FONT, vh.GRID.mjGRID_BOTTOMLEFT,
                 *vh.key_help(keys.status(done, speed), backspace="squeeze again",
                              close="close: show the plot")),
            ])
            vp = v.viewport
            if vp is not None and vp.width > 0:
                if not v.is_running():   # window closed: the call would wait forever
                    break
                v.set_figures(vh.right_column(vp, [fig_w, fig_f]))
            vh.sleep_until(frame_start, STEPS_PER_FRAME * m.opt.timestep, speed)


if __name__ == "__main__":
    main()
