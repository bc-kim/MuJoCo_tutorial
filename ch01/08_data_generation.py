"""Lecture 1, slide 12: simulation as a source of learning data.

A box is pushed across the floor with a random speed on a floor with random
friction. How far does it slide? Each run is one labelled example
(inputs: speed, friction -> output: distance). A learning method needs
thousands of them; the simulator makes them in seconds.

  Part 1  16 experiments side by side, rendered to a video
  Part 2  2,000 experiments without rendering, timed, compared with the
          textbook answer d = v^2 / (2 mu g) and saved as a dataset

After both parts a MuJoCo viewer runs the 16 experiments of part 1 live,
seen from above. A label at the end of each lane gives speed, friction and
the textbook distance; a white ghost box sits where the formula says the
box stops. A panel counts the boxes still moving and compares simulated and
textbook distances, and a live plot puts each box's distance against the
formula (the boxes end on the diagonal). Space pauses, Right arrow steps,
Backspace starts again. Close the viewer to see the scatter plot of part 2.

Run:   python 08_data_generation.py
       python 08_data_generation.py --no-window   (files and terminal output only)
       (writes outputs/data_generation.mp4, .png and sliding_dataset.npz)
macOS: mjpython 08_data_generation.py           (the viewer needs mjpython)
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

import viz

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

G = 9.81
SPEED = (1.0, 3.0)       # initial speed range [m/s]
FRICTION = (0.15, 0.8)   # sliding friction range
T_END = 2.5              # long enough for every box to stop [s]
rng = np.random.default_rng(0)


def box_xml(n_rows=1, n_cols=1, spacing=0.0):
    """n_rows x n_cols boxes in lanes along x. Each box has its own geom, so
    each can get its own friction. Boxes in different lanes never touch."""
    bodies = []
    for i in range(n_rows * n_cols):
        y = (i - (n_rows * n_cols - 1) / 2) * spacing
        bodies.append(f"""
    <body name="box{i}" pos="0 {y:.3f} .05">
      <freejoint/>
      <geom name="box{i}" type="box" size=".05 .05 .05" mass="1" rgba=".85 .55 .15 1"/>
    </body>""")
    return f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 -{G}"/>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient=".35 .35 .35" diffuse=".3 .3 .3" specular="0 0 0"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".85 .9 .87" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .88 .87" rgb2=".74 .77 .75" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="4 4" texuniform="true" specular="0" shininess="0"/>
  </asset>
  <worldbody>
    <light directional="true" pos="1 -1 4" dir="-.2 .3 -1" diffuse=".45 .45 .45" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" pos="1.4 0 0" size="1.8 1.05 .1" material="grid"/>
    <geom name="start" type="box" pos="-.07 0 .001" size=".005 1.05 .001" rgba=".8 .1 .1 1" contype="0" conaffinity="0"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def slide_distance(m, d, speed, mu):
    """One experiment: push the box with `speed` on friction `mu`."""
    mujoco.mj_resetData(m, d)
    m.geom_friction[:, 0] = mu          # MuJoCo uses the larger of the two geoms' values
    d.qvel[0] = speed
    while d.time < T_END:
        mujoco.mj_step(m, d)
    return d.qpos[0]


def part1_video():
    n = 16
    m = mujoco.MjModel.from_xml_string(box_xml(n_rows=n, spacing=0.125))
    d = mujoco.MjData(m)
    speeds = rng.uniform(*SPEED, n)
    mus = rng.uniform(*FRICTION, n)
    floor = m.geom("floor").id
    for i in range(n):
        g = m.geom(f"box{i}").id
        m.geom_friction[g, 0] = mus[i]
        m.geom_rgba[g, :3] = matplotlib.colormaps["viridis"](1 - (mus[i] - FRICTION[0]) / np.ptp(FRICTION))[:3]
        d.qvel[6 * i] = speeds[i]       # 6 velocity numbers per free joint
    m.geom_friction[floor, 0] = FRICTION[0]   # the box value wins (it is larger)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [1.4, 0, 0]
    cam.distance, cam.elevation, cam.azimuth = 2.75, -89.9, 90  # straight down
    frames, fps = [], 30
    with mujoco.Renderer(m, 720, 1280) as r:
        while d.time < T_END:
            mujoco.mj_step(m, d)
            if len(frames) < d.time * fps:
                r.update_scene(d, camera=cam)
                frames.append(r.render())
    frames += [frames[-1]] * fps                  # hold the result for one second
    media.write_video(str(OUT / "data_generation.mp4"), frames, fps=fps)
    media.write_image(str(OUT / "data_generation_frame.png"), frames[-1])
    print(f"Part 1: {n} experiments in one scene -> outputs/data_generation.mp4")
    print("        colour = friction (yellow: slippery, purple: grippy); grid squares are 25 cm\n")
    return m, speeds, mus


def part2_dataset(n_runs=2000):
    m = mujoco.MjModel.from_xml_string(box_xml())
    d = mujoco.MjData(m)
    speeds = rng.uniform(*SPEED, n_runs)
    mus = rng.uniform(*FRICTION, n_runs)
    start = time.perf_counter()
    dist = np.array([slide_distance(m, d, v, mu) for v, mu in zip(speeds, mus)])
    wall = time.perf_counter() - start
    steps = n_runs * int(T_END / m.opt.timestep)
    theory = speeds**2 / (2 * mus * G)
    rel = np.abs(dist - theory) / theory

    print(f"Part 2: {n_runs} experiments, {steps / 1e6:.1f} million physics steps "
          f"in {wall:.1f} s on one CPU core ({n_runs / wall:.0f} experiments per second)")
    print(f"        simulated vs d = v^2/(2 mu g): median difference {np.median(rel) * 100:.1f} %")
    np.savez(OUT / "sliding_dataset.npz", speed=speeds, friction=mus, distance=dist)
    print("        saved outputs/sliding_dataset.npz (speed, friction -> distance)")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    sc = ax.scatter(theory, dist, c=mus, cmap="viridis_r", s=6)
    lim = [0, max(theory.max(), dist.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1, label="d = v² / (2 μ g)")
    ax.set(xlim=lim, ylim=lim, xlabel="textbook distance [m]", ylabel="simulated distance [m]",
           title=f"{n_runs} runs in {wall:.1f} s")
    fig.colorbar(sc, label="friction μ")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "data_generation.png", dpi=150)
    return wall


# ==========================================================================
# Viewer: the 16 experiments of part 1, live, against the formula
# ==========================================================================
def show_viewer(m, speeds, mus):
    import mujoco.viewer

    d = mujoco.MjData(m)
    n = len(speeds)
    lane_y = np.array([m.body(f"box{i}").pos[1] for i in range(n)])
    theory = speeds**2 / (2 * mus * G)               # where each box should stop
    colours = [m.geom_rgba[m.geom(f"box{i}").id, :3] for i in range(n)]
    keys = viz.Keys()
    # One short "+" per box (its own line, in its own colour) and the
    # diagonal. MjvFigure rounds the axis limits outward to whole multiples
    # of 10^floor(log10(span)): 0..3 stays 0..3.
    fig = viz.make_figure("simulated vs textbook distance [m]", [0, 3], [0, 3],
                          [("d = v^2/(2 mu g)", (0.6, 0.6, 0.6))]
                          + [("", c) for c in colours],
                          xlabel="textbook distance [m]",
                          xformat="%.1f", yformat="%.1f", grid=(7, 7), legend=False)

    def reset():
        mujoco.mj_resetData(m, d)
        for i in range(n):
            d.qvel[6 * i] = speeds[i]                # 6 velocity numbers per free joint
        mujoco.mj_forward(m, d)
        plot()

    def plot():
        viz.clear(fig)
        viz.add_point(fig, 0, 0, 0)
        viz.add_point(fig, 0, 3, 3)
        r = 0.08                                     # half size of the "+"
        for i in range(n):
            x, y = theory[i], d.qpos[7 * i]          # 7 position numbers per free joint
            for px, py in ((x - r, y), (x + r, y), (x, y), (x, y + r), (x, y - r)):
                viz.add_point(fig, 1 + i, px, py)

    def tick():
        if d.time < T_END:
            mujoco.mj_step(m, d)

    def panel():
        dist = d.qpos[7 * np.arange(n)]
        moving = int(np.sum(np.abs(d.qvel[6 * np.arange(n)]) > 1e-3))
        labels = ["time", "sliding", "ghost box", "colour"]
        values = [f"{d.time:.2f} s of {T_END:g} s", f"{moving} of {n} boxes",
                  "d = v^2 / (2 mu g)", "friction: yellow low, purple high"]
        if moving == 0:
            rel = np.abs(dist - theory) / theory
            labels.append("sim vs formula")
            values.append(f"median {np.median(rel) * 100:.1f} %, largest {rel.max() * 100:.1f} %")
        return "\n".join(labels), "\n".join(values)

    def decorate(scn):
        for i in range(n):
            viz.add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.052] * 3,
                         [theory[i], lane_y[i], 0.05], (1, 1, 1, 0.35))
            viz.add_label(scn, [max(theory[i], d.qpos[7 * i]) + 0.1, lane_y[i], 0.1],
                          f"{i}: {speeds[i]:.1f} m/s, mu {mus[i]:.2f} -> {theory[i]:.2f} m")

    per_frame = 8                                    # 8 x 2 ms: real time at 60 Hz
    frame_dt = per_frame * m.opt.timestep
    reset()
    with mujoco.viewer.launch_passive(m, d, key_callback=keys, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [1.4, 0, 0]
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.2, -89.9, 90   # straight down
        while v.is_running():
            frame_start = time.perf_counter()
            with v.lock():
                if keys.take_reset():
                    reset()
                for _ in range(keys.ticks(per_frame)):
                    tick()
                plot()
                v.user_scn.ngeom = 0
                decorate(v.user_scn)
            v.sync()
            # Overlays OUTSIDE v.lock() (inside, the viewer freezes).
            viz.show_overlays(v, [
                (viz.FONT, viz.GRID.mjGRID_TOPRIGHT, *panel()),
                (viz.FONT, viz.GRID.mjGRID_BOTTOMLEFT,
                 *viz.help_panel(keys, step_text="2 ms", reset_text="start again")),
            ], [fig])
            viz.pace(frame_start, frame_dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="files and terminal output only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    lanes = part1_video()
    part2_dataset()
    if not args.no_window:
        print("\nOpening the viewer: the 16 experiments of part 1, live. "
              "Close it to see the scatter plot.")
        show_viewer(*lanes)
        plt.show()


if __name__ == "__main__":
    main()
