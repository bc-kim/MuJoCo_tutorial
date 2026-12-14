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

Run:   python 05_flex_squeeze.py              (experiments, then the viewer)
       python 05_flex_squeeze.py --headless   (no window)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import mediapy as media
import mujoco
import mujoco.viewer
import numpy as np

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
    physics_time = 0.0
    while d.time < T_END - 1e-12:
        g = half_gap(d.time)
        d.ctrl[:] = [-g, g]
        start = time.perf_counter()
        mujoco.mj_step(m, d)
        physics_time += time.perf_counter() - start
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            r["blowup"] = True
            break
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
    if renderer:
        renderer.close()
    return r, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no viewer")
    args = parser.parse_args()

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

    if not args.headless:
        m = build("A")
        d = mujoco.MjData(m)
        d.qpos[m.joint("left").qposadr[0]] = -OPEN
        d.qpos[m.joint("right").qposadr[0]] = OPEN
        with mujoco.viewer.launch_passive(m, d) as viewer:
            while viewer.is_running():
                step_start = time.perf_counter()
                g = half_gap(d.time % (T_END + 1.0))   # repeat the squeeze
                d.ctrl[:] = [-g, g]
                mujoco.mj_step(m, d)
                viewer.sync()
                dt = m.opt.timestep - (time.perf_counter() - step_start)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    main()
