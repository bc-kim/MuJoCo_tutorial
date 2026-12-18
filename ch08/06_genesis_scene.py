"""Lecture 8, slides 22, 23, 26 and 27: a first Genesis scene, a Panda arm and a soft cube.

The slide-26 code, run with Genesis 1.5.1. Structure: a Scene with options,
entities made of a morph (shape or file) and a material (physics), then
build and step.

  1. The first version's bounds  its lower_bound z = 0.0 is refused:
                               the cube starts below the padded MPM domain
  2. Resolution (slide 27)     particle count vs grid_density, no stepping
  3. The slide's scene         with the bound fixed; 1000 steps (4 s);
                               the uncontrolled arm falls onto the soft cube
                               (control is the subject of 07)

The first run compiles GPU kernels and can take several minutes; later runs
reuse the cache.

Windows (skipped with --no-window):
  1. The Genesis viewer shows part 3 live (paced to real time). Mouse:
     drag to orbit, right-drag to pan, scroll to zoom; Genesis prints its
     key bindings in the window.
  2. After the run, Matplotlib plots what was logged at every step: the
     lowest, mean and highest cube particle and the height of the hand,
     i.e. the arm falling onto the soft cube and the cube's squash.

Run:   python 06_genesis_scene.py              (viewer, then the plot)
       python 06_genesis_scene.py --no-window  (headless: terminal, video, png)
"""

import argparse
import time
from pathlib import Path

import genesis as gs
import matplotlib
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="no Genesis viewer and no plot window")
    parser.add_argument("--viewer", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: the viewer is now the default
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    show = not args.no_window
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.perf_counter()
    gs.init(backend=gs.gpu, logging_level="warning")

    # ----------------------------------------------------------------------
    # 1. The first version's bounds: lower_bound=(-0.2, -0.5, 0.0)
    # ----------------------------------------------------------------------
    print("=== 1. The MPM bounds of the first version of slide 26 ===")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=4e-3, substeps=10),
        mpm_options=gs.options.MPMOptions(lower_bound=(-0.2, -0.5, 0.0),
                                          upper_bound=(1.0, 0.5, 1.0)),
        show_viewer=False)
    try:
        scene.add_entity(material=gs.materials.MPM.Elastic(),
                         morph=gs.morphs.Box(pos=(0.6, 0.0, 0.05),
                                             size=(0.08, 0.08, 0.08)))
        print("  accepted")
    except gs.GenesisException as e:
        print("  REFUSED: " + str(e).splitlines()[0])
        print("  The box spans z = 0.01 ... 0.09 m, but Genesis pads the MPM grid")
        print("  by a few cells, so the usable domain starts at z ~ 0.047 m.")
        print("  Fix used below: lower_bound z = -0.1, so the Plane is the floor.")
    # (this unbuilt scene is simply discarded)

    # ----------------------------------------------------------------------
    # 2. Particle count vs grid density (slide 27: particle density)
    # ----------------------------------------------------------------------
    print("\n=== 2. MPM resolution (8 cm cube), counted before build ===")
    for density in [32, 64, 128]:
        s = gs.Scene(mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.2, -0.5, -0.1), upper_bound=(1.0, 0.5, 1.0),
            grid_density=density), show_viewer=False)
        c = s.add_entity(material=gs.materials.MPM.Elastic(),
                         morph=gs.morphs.Box(pos=(0.6, 0.0, 0.05),
                                             size=(0.08, 0.08, 0.08)))
        print(f"  grid_density {density:4d} cells/m -> particle size "
              f"{s.sim.mpm_solver.particle_size * 1e3:4.1f} mm, {c.n_particles:6d} particles")
    print("  Doubling the density gives ~8x the particles (and memory).")

    # ----------------------------------------------------------------------
    # 3. The slide's scene, with the bound fixed
    # ----------------------------------------------------------------------
    print("\n=== 3. The slide-26 scene ===")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=4e-3, substeps=10),
        mpm_options=gs.options.MPMOptions(lower_bound=(-0.2, -0.5, -0.1),  # was 0.0
                                          upper_bound=(1.0, 0.5, 1.0)),
        viewer_options=gs.options.ViewerOptions(camera_pos=(1.5, -1.3, 0.9),
                                                camera_lookat=(0.35, 0.0, 0.25),
                                                camera_fov=40),
        show_viewer=show)
    scene.add_entity(gs.morphs.Plane())
    # The Panda MJCF ships inside the genesis package (genesis/assets/xml/...).
    arm = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    cube = scene.add_entity(material=gs.materials.MPM.Elastic(),
                            morph=gs.morphs.Box(pos=(0.6, 0.0, 0.05),
                                                size=(0.08, 0.08, 0.08)))
    cam = scene.add_camera(res=(640, 480), pos=(1.5, -1.3, 0.9),
                           lookat=(0.35, 0.0, 0.25), fov=40)
    scene.build()
    print(f"  built after {time.perf_counter() - t0:.0f} s since start "
          "(includes kernel compilation on the first run)")
    mat = cube.material
    print(f"  MPM.Elastic() defaults: E = {mat.E:g} Pa, nu = {mat.nu}, rho = "
          f"{mat.rho} kg/m^3, model = {mat.model}")
    print(f"  substep dt = {4e-3 / 10 * 1e3:.1f} ms, {cube.n_particles} particles, "
          f"arm DOFs = {arm.n_dofs}")

    cam.start_recording(save_to_filename=str(OUT / "06_genesis_scene.mp4"), fps=30)
    log = {"t": [], "zmin": [], "zmean": [], "zmax": [], "hand": []}
    start = time.perf_counter()
    for i in range(args.steps):
        scene.step()
        report = i in (0, 99, 249, args.steps - 1)
        if i % 5 != 4 and not report:               # log every 20 ms for the plot
            continue
        p = cube.get_particles_pos()                # (n_particles, 3) torch tensor
        h = arm.get_links_pos()[-3, 2]              # z of the hand link
        log["t"].append((i + 1) * 4e-3)
        log["zmin"].append(float(p[:, 2].min()))
        log["zmean"].append(float(p[:, 2].mean()))
        log["zmax"].append(float(p[:, 2].max()))
        log["hand"].append(float(h))
        if report:
            print(f"  t = {(i + 1) * 4e-3:5.2f} s: cube particles z = "
                  f"{float(p[:, 2].min()):.3f} ... {float(p[:, 2].max()):.3f} m, "
                  f"hand z = {float(h):.3f} m")
    wall = time.perf_counter() - start
    cam.stop_recording()
    sim_time = args.steps * 4e-3
    print(f"  {args.steps} steps = {sim_time:.1f} s simulated in {wall:.1f} s wall "
          f"({wall / sim_time:.2f} s per simulated second, incl. 30 fps "
          "rendering; GPU shared, noisy)")
    print("  Without position control (07) the Panda collapses under gravity and")
    print("  lands next to / on the soft cube: rigid-MPM coupling in action.")
    print(f"Saved {OUT / '06_genesis_scene.mp4'}")
    if show:
        print("(the timing above includes the viewer, paced to real time; "
              "--no-window for the headless number)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    t = np.array(log["t"])
    ax1.fill_between(t, log["zmin"], log["zmax"], color="tab:orange", alpha=0.3,
                     label="cube particles: lowest ... highest")
    ax1.plot(t, log["zmean"], color="tab:orange", label="cube particles: mean z")
    ax1.set(xlabel="time [s]", ylabel="z [m]", title="MPM cube (8 cm)")
    ax1.legend()
    ax2.plot(t, log["hand"], color="tab:blue")
    ax2.set(xlabel="time [s]", ylabel="hand link z [m]",
            title="Uncontrolled Panda: the hand falls")
    fig.tight_layout()
    png = OUT / "06_genesis_scene.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
