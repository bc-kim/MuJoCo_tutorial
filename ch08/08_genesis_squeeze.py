"""Lecture 8, slide 18 (Genesis half): the same squeeze with MPM.

Two 8 cm cubes in one GPU scene, each between its own parallel gripper
(squeeze_gripper.xml, the same pads as squeeze_flex.xml):

  left cube    gs.materials.MPM.Elastic        springs back
  right cube   gs.materials.MPM.ElastoPlastic  keeps the dent

Same nominal material as 05_flex_squeeze.py: E = 5e4 Pa, nu = 0.3,
rho = 500 kg/m^3, and the same squeeze schedule (12 cm -> 4 cm -> open).
If outputs/05_flex_results.json exists (run 05 first), the slide-18 table
is printed with both columns.

The first run compiles GPU kernels and can take several minutes.

Run:   python 08_genesis_squeeze.py              (headless, saves a video)
       python 08_genesis_squeeze.py --viewer     (also opens the Genesis viewer)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import genesis as gs
import mediapy as media
import numpy as np
import torch

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# Squeeze schedule: identical to 05_flex_squeeze.py.
OPEN, CLOSED = 0.06, 0.02
T_CLOSE0, T_CLOSE1 = 0.5, 2.0
T_OPEN0, T_OPEN1 = 3.0, 3.5
T_END = 5.0
T_HOLD = 2.9

E, NU, RHO = 5e4, 0.3, 500.0
DT, SUBSTEPS = 2e-3, 20          # 0.1 ms MPM substep for grid_density 128
GRID_DENSITY = 128               # 5 mm particles: ~4300 per cube
X_OFFSET = 0.2                   # the two set-ups sit at x = -0.2 and +0.2
KP, KV = 2e5, 650.0              # stiff pad servos (critically damped, 0.5 kg)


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


def shape(p):
    """Width (x, at mid-height), height (z), depth (y, at mid-height)."""
    z_mid = 0.5 * (p[:, 2].min() + p[:, 2].max())
    mid = np.abs(p[:, 2] - z_mid) < 0.008
    return (float(np.ptp(p[mid, 0])), float(np.ptp(p[:, 2])), float(np.ptp(p[mid, 1])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true", help="open the viewer")
    args = parser.parse_args()

    t0 = time.perf_counter()
    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=SUBSTEPS),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.35, -0.15, -0.05), upper_bound=(0.35, 0.15, 0.2),
            grid_density=GRID_DENSITY),
        show_viewer=args.viewer)
    scene.add_entity(gs.morphs.Plane())

    materials = {
        "Elastic": gs.materials.MPM.Elastic(E=E, nu=NU, rho=RHO),
        "ElastoPlastic": gs.materials.MPM.ElastoPlastic(E=E, nu=NU, rho=RHO),
    }
    setups = {}
    for i, (name, material) in enumerate(materials.items()):
        x = (2 * i - 1) * X_OFFSET
        gripper = scene.add_entity(gs.morphs.MJCF(file=str(HERE / "squeeze_gripper.xml"),
                                                  pos=(x, 0.0, 0.0)))
        cube = scene.add_entity(material=material,
                                morph=gs.morphs.Box(pos=(x, 0.0, 0.04),
                                                    size=(0.08, 0.08, 0.08)),
                                surface=gs.surfaces.Default(color=(0.9, 0.7, 0.2)))
        setups[name] = (gripper, cube)
    # Look along +y, between the pads' open ends.
    cam = scene.add_camera(res=(800, 450), pos=(0.0, -0.75, 0.3),
                           lookat=(0.0, 0.0, 0.04), fov=40)
    scene.build()
    print(f"built in {time.perf_counter() - t0:.0f} s (first run includes kernel "
          "compilation)")

    for name, (gripper, cube) in setups.items():
        dofs = [gripper.get_joint(j).dofs_idx_local[0] for j in ("left", "right")]
        gripper.set_dofs_kp([KP, KP], dofs)
        gripper.set_dofs_kv([KV, KV], dofs)
        gripper.set_dofs_force_range([-5e3, -5e3], [5e3, 5e3], dofs)
        gripper.set_dofs_position([-OPEN, OPEN], dofs)
        setups[name] = (gripper, cube, dofs)
        mat = cube.material
        extra = (f", von Mises yield stress {mat.von_mises_yield_stress:g} Pa"
                 if name == "ElastoPlastic" else "")
        print(f"{name:13s}: {cube.n_particles} particles, E = {mat.E:g} Pa, "
              f"nu = {mat.nu}, rho = {mat.rho}{extra}")

    def particles(cube):
        return cube.get_particles_pos().cpu().numpy()

    start_shape = {n: shape(particles(c)) for n, (_, c, _) in setups.items()}
    results = {n: {"speed_hold": 0.0} for n in setups}
    frames, fps = [], 30
    physics = 0.0
    n_steps = int(round(T_END / DT))
    for step in range(n_steps):
        t = step * DT
        g = half_gap(t)
        for gripper, _, dofs in setups.values():
            gripper.control_dofs_position([-g, g], dofs)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        scene.step()
        torch.cuda.synchronize()
        physics += time.perf_counter() - tic
        t = (step + 1) * DT
        for name, (gripper, cube, dofs) in setups.items():
            r = results[name]
            if T_HOLD - 0.4 < t <= T_HOLD + 1e-9:
                v = cube.get_particles_vel().abs().max()
                r["speed_hold"] = max(r["speed_hold"], float(v))
            if abs(t - T_HOLD) < 0.5 * DT:
                p = particles(cube)
                r["squeezed"] = shape(p)
                q = gripper.get_dofs_position(dofs).cpu().numpy()
                r["pad_gap"] = float(q[1] - q[0])
                # How far the cube sinks into each pad: particle centres sit
                # half a particle inside the surface (mid-height width).
                r["pad_penetration"] = float(
                    (r["squeezed"][0] + cube.particle_size - r["pad_gap"]) / 2)
        if len(frames) < t * fps:
            frames.append(cam.render()[0])
    for name, (_, cube, _) in setups.items():
        results[name]["released"] = shape(particles(cube))
        results[name]["sec_per_sim_sec"] = physics / T_END

    video = OUT / "08_genesis_squeeze.mp4"
    media.write_video(str(video), frames, fps=fps)

    for name, r in results.items():
        w0, h0, d0 = start_shape[name]
        w, h, d = r["squeezed"]
        w2, h2, d2 = r["released"]
        print(f"\n=== Genesis MPM.{name} ===")
        print(f"  particle extent at start:      width {w0 * 100:.2f}, height "
              f"{h0 * 100:.2f}, depth {d0 * 100:.2f} cm (centres, ~1 particle < 8 cm)")
        print(f"  under squeeze (t = {T_HOLD} s):    width {w * 100:.2f}, height "
              f"{h * 100:.2f}, depth {d * 100:.2f} cm")
        print(f"  after release (t = {T_END} s):     width {w2 * 100:.2f}, height "
              f"{h2 * 100:.2f}, depth {d2 * 100:.2f} cm")
        print(f"  contact: pads {r['pad_gap'] * 100:.2f} cm apart; max particle "
              f"speed while holding {r['speed_hold']:.2e} m/s; the cube reaches "
              f"{r['pad_penetration'] * 1e3:.1f} mm into each pad")
    print(f"\n{physics / T_END:.2f} s of GPU time per simulated second for BOTH "
          "cubes (physics only; GPU shared, noisy)")
    print(f"Saved {video}  (left: Elastic, right: ElastoPlastic)")

    # ----------------------------------------------------------------------
    # The slide-18 table, if 05_flex_squeeze.py has been run
    # ----------------------------------------------------------------------
    flex_file = OUT / "05_flex_results.json"
    if flex_file.exists():
        flex = json.loads(flex_file.read_text())["A"]
        gen = results["Elastic"]
        gp = results["ElastoPlastic"]

        def fmt(s):
            return f"{s[0] * 100:.1f} x {s[1] * 100:.1f} x {s[2] * 100:.1f} cm"

        rows = [
            ("Shape under squeeze (w x h x d)", fmt(flex["squeezed"]), fmt(gen["squeezed"])),
            ("Recovery after release", fmt(flex["released"]), fmt(gen["released"])),
            ("Max speed while holding", f"{flex['speed_hold']:.2f} m/s",
             f"{gen['speed_hold']:.2f} m/s"),
            ("Sinks into each pad", f"{flex['pad_penetration'] * 1e3:.1f} mm",
             f"{gen['pad_penetration'] * 1e3:.1f} mm"),
            ("Time per simulated second", f"{flex['sec_per_sim_sec']:.2f} s (CPU)",
             f"{gen['sec_per_sim_sec']:.2f} s (GPU, 2 cubes)"),
        ]
        print("\n=== Slide 18: Flex (StVK) vs Genesis MPM Elastic ===")
        print(f"  {'':34s} {'MuJoCo Flex':>26s} {'Genesis MPM':>26s}")
        for label, a, b in rows:
            print(f"  {label:34s} {a:>26s} {b:>26s}")
        print(f"  ElastoPlastic after release: {fmt(gp['released'])} (keeps the dent)")
    else:
        print("\n(Run 05_flex_squeeze.py first to print the side-by-side table.)")


if __name__ == "__main__":
    main()
