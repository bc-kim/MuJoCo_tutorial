"""Lecture 8, slide 16: controlling the robot and running in parallel.

The slide-16 pattern with Genesis 1.5.1: build many copies of the scene,
set PD gains per joint, and send batched position targets every step.

  1. scene.build(n_envs=256)       256 Panda arms on the GPU
  2. set_dofs_kp / set_dofs_kv     built-in PD, like a MuJoCo position actuator
  3. control_dofs_position         a (n_envs, n_dofs) tensor of targets per step
  4. Throughput and tracking error, also with control_dofs_position_velocity

Slide fix: Joint.dof_idx_local is deprecated in Genesis 1.5 (it prints a
warning); use Joint.dofs_idx_local, which returns a list.

Run:   python 07_genesis_control_parallel.py                 (256 arms, rigid only)
       python 07_genesis_control_parallel.py --with-cube --n-envs 16
                                         (adds one MPM soft cube per copy)
       python 07_genesis_control_parallel.py --viewer        (opens the viewer)
"""

import argparse
import math
import time
from pathlib import Path

import genesis as gs
import torch

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
# Gains from the Genesis Franka control example (N m/rad, N m s/rad).
KP = [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]
KV = [450, 450, 350, 350, 200, 200, 200, 10, 10]
DT = 0.01
FREQ = 0.5        # Hz, target sine frequency
N_RENDER = 4      # environments drawn in the video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--with-cube", action="store_true",
                        help="add an MPM soft cube to every copy")
    parser.add_argument("--viewer", action="store_true", help="open the viewer")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, logging_level="warning")
    t0 = time.perf_counter()

    kwargs = {}
    if args.with_cube:
        # MPM needs a smaller step (slide 14's 4 ms x 10 substeps).
        kwargs["mpm_options"] = gs.options.MPMOptions(
            lower_bound=(-0.2, -0.5, -0.1), upper_bound=(1.0, 0.5, 1.0))
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=4e-3 if args.with_cube else DT,
                                          substeps=10 if args.with_cube else 1),
        vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(min(N_RENDER, args.n_envs)))),
        show_viewer=args.viewer,
        **kwargs)
    scene.add_entity(gs.morphs.Plane())
    arm = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    if args.with_cube:
        scene.add_entity(material=gs.materials.MPM.Elastic(),
                         morph=gs.morphs.Box(pos=(0.6, 0.0, 0.05), size=(0.08, 0.08, 0.08)))
    # Copy i of the first row sits at y = 1.2 i (center_envs_at_origin=False);
    # the camera looks at the first N_RENDER copies.
    row_mid = 1.2 * (N_RENDER - 1) / 2
    cam = scene.add_camera(res=(640, 480), pos=(3.2, row_mid - 2.0, 1.6),
                           lookat=(0.2, row_mid, 0.35), fov=50)

    scene.build(n_envs=args.n_envs, env_spacing=(1.2, 1.2),
                center_envs_at_origin=False)   # n copies of the scene
    print(f"built {args.n_envs} environments in {time.perf_counter() - t0:.0f} s "
          "(first run includes kernel compilation)")

    # Slide: dofs = [arm.get_joint(name).dof_idx_local for name in joint_names]
    dofs = [arm.get_joint(name).dofs_idx_local[0] for name in JOINT_NAMES]
    arm.set_dofs_kp(KP, dofs)
    arm.set_dofs_kv(KV, dofs)
    lo, hi = arm.get_dofs_force_range(dofs)
    print(f"torque limits from the MJCF: {[round(float(x)) for x in hi]} N m")

    n, dev = args.n_envs, gs.device
    home = torch.tensor(HOME, device=dev)
    dt = scene.dt                         # time per scene.step()

    # Batched targets: every copy follows the same slow sine around the home
    # pose, with its own phase, on joints 1-7 (fingers stay open).
    phase = torch.linspace(0, 2 * math.pi, n + 1, device=dev)[:n, None]
    amp = torch.tensor([0.5, 0.3, 0.5, 0.3, 0.3, 0.3, 0.3, 0, 0], device=dev)
    w = 2 * math.pi * FREQ

    def targets(t):                       # shape (n_envs, 9)
        return home + amp * torch.sin(w * t + phase)

    def target_velocities(t):
        return amp * w * torch.cos(w * t + phase)

    def run(use_velocity, video=None):
        arm.set_dofs_position(targets(0.0), dofs, zero_velocity=True)
        if video:
            cam.start_recording(save_to_filename=str(video), fps=30)
        err2, count = torch.zeros(9, device=dev), 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(args.steps):
            t = step * dt
            if use_velocity:
                arm.control_dofs_position_velocity(targets(t), target_velocities(t), dofs)
            else:
                arm.control_dofs_position(targets(t), dofs)     # slide: batched targets
            scene.step()
            if step >= args.steps // 2:                        # skip the transient
                q = arm.get_dofs_position(dofs)                # (n_envs, 9) tensor
                err2 += ((q - targets(t + dt)) ** 2).mean(dim=0)
                count += 1
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        if video:
            cam.stop_recording()
        per_joint = (err2 / count).sqrt() * 180 / math.pi
        print("per-joint RMS error [deg]:", [round(float(e), 1) for e in per_joint[:7]])
        return float((err2[:7].mean() / count).sqrt()) * 180 / math.pi, wall, q

    sim_time = args.steps * dt
    print(f"\n=== control_dofs_position (slide 16), {args.steps} steps ===")
    rms, wall, q = run(False, OUT / "07_genesis_parallel.mp4")
    print(f"q shape {tuple(q.shape)}, device {q.device}")
    print(f"{args.steps} steps x {n} envs in {wall:.1f} s: "
          f"{args.steps * n / wall:,.0f} env-steps/s, "
          f"{n * sim_time / wall:,.1f} simulated s per wall s "
          f"(incl. recording {N_RENDER} envs; GPU shared, noisy)")
    print(f"RMS tracking error, joints 1-7: {rms:.2f} deg")

    print("\n=== control_dofs_position_velocity (target velocity too) ===")
    rms_v, wall, _ = run(True)
    print(f"RMS tracking error, joints 1-7: {rms_v:.2f} deg "
          f"({args.steps * n / wall:,.0f} env-steps/s, no recording)")
    print("control_dofs_position uses a zero target velocity, so the kv term")
    print("brakes every motion: the joint follows the target like a filter with")
    print(f"time constant kv/kp = {KV[0] / KP[0]:.2f} s, i.e. a phase lag of "
          f"{360 * FREQ * KV[0] / KP[0]:.0f} deg at {FREQ} Hz.")
    print("Giving the target velocity as well removes that lag.")
    print(f"Saved {OUT / '07_genesis_parallel.mp4'}")


if __name__ == "__main__":
    main()
