"""Lecture 7, slides 33 and 37 (step 3): sim-to-sim before sim-to-real.

Take a Go1 joystick policy trained in MJX/Warp (07_train_ppo.py) and run it in
plain CPU MuJoCo (float64), with no JAX in the physics loop:

  nominal          the training model (feet-only collisions)
  full collisions  Playground's Go1 with every body part colliding
  low friction     all friction coefficients x 0.4
  pushes           a 1 m/s sideways velocity kick every 2 s
  delay            the action reaches the motors one control step late
  all of the above

The observation is rebuilt in NumPy from MuJoCo's sensors, exactly as
Playground's Go1JoystickFlatTerrain builds it (48 numbers). This rebuild is
itself a useful check: on hardware you must produce the same vector from real
sensors.

Which policy: --policy PATH, else the trained policy committed in
policies/ (from train_go1_colab.ipynb), else your own full run in outputs/,
else the --smoke policy, else 'zero' (hold the standing pose). Only a fully trained policy walks; with the smoke or zero
policy this script checks the pipeline, not the policy.

After the terminal output (and the saved video) a MuJoCo viewer runs the
same policy in both simulators side by side, live: left the training
simulator (Playground's MJX env.step, float32, feet-only collisions), right
plain CPU MuJoCo (float64) in the chosen scenario. Keys 1-6 pick the
scenario of the right robot (as in the table). Panels show the speed and
falls of each; the plot compares their forward speed with the command.
Space pauses, Right arrow does one control step while paused, Backspace
resets both robots. A robot that falls is reset on its own.

Run:   python 09_sim_to_sim.py
       python 09_sim_to_sim.py --policy zero
       python 09_sim_to_sim.py --no-window       (terminal + video only)
"""

import argparse
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mediapy as media
import mujoco
import numpy as np

import vis
from go1 import load_go1_mjx

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

CTRL_DT = 0.02          # policy rate, as in training (50 Hz)
ACTION_SCALE = 0.5      # motor target = home pose + 0.5 * action


class Go1Sim:
    """CPU MuJoCo Go1 driven by a policy at 50 Hz, Playground conventions."""

    def __init__(self, full_collisions=False, friction_scale=1.0,
                 push=0.0, delay=False, seed=0):
        self.m = load_go1_mjx(full_collisions=full_collisions)
        self.m.geom_friction[:, 0] *= friction_scale
        self.d = mujoco.MjData(self.m)
        self.home = self.m.key("home").qpos.copy()
        self.n_sub = int(round(CTRL_DT / self.m.opt.timestep))
        self.push, self.delay = push, delay
        self.rng = np.random.default_rng(seed)
        self.imu = self.m.site("imu").id
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        self.d.ctrl[:] = self.home[7:]
        mujoco.mj_forward(self.m, self.d)
        self.last_act = np.zeros(self.m.nu)    # what the observation shows
        self.info_last_act = np.zeros(self.m.nu)
        self.pending = np.zeros(self.m.nu)

    def obs(self, command):
        """The 48-number 'state' observation of Go1JoystickFlatTerrain."""
        d = self.d
        gravity = d.site_xmat[self.imu].reshape(3, 3).T @ [0, 0, -1]
        state = np.concatenate([
            d.sensor("local_linvel").data,         # 3
            d.sensor("gyro").data,                 # 3
            gravity,                               # 3
            d.qpos[7:] - self.home[7:],            # 12 joint angles
            d.qvel[6:],                            # 12 joint velocities
            self.last_act,                         # 12
            command,                               # 3
        ])
        # The critic's 'privileged_state' (123) is not used by the policy;
        # zeros keep the input structure the network expects.
        return {"state": jnp.asarray(state, jnp.float32),
                "privileged_state": jnp.zeros(123, jnp.float32)}

    def step(self, action, k):
        action = np.asarray(action, dtype=float)
        applied = self.pending if self.delay else action
        self.pending = action
        self.d.ctrl[:] = self.home[7:] + ACTION_SCALE * applied
        if self.push and k > 0 and k % int(2.0 / CTRL_DT) == 0:
            ang = self.rng.uniform(0, 2 * np.pi)
            self.d.qvel[0:2] += self.push * np.array([np.cos(ang),
                                                      np.sin(ang)])
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        # Playground quirk, copied on purpose: env.step builds the new
        # observation BEFORE it stores the new action, so the 'last action'
        # in the observation after step k is the action of step k-1.
        self.last_act = self.info_last_act
        self.info_last_act = action

    def fallen(self):
        up = self.d.site_xmat[self.imu].reshape(3, 3)[2, 2]
        return up < 0.0                     # Playground's termination test


def run(policy, sim, command, seconds, frames=None, renderer=None):
    key = jax.random.PRNGKey(0)
    vx, n = [], int(seconds / CTRL_DT)
    for k in range(n):
        action = policy(sim.obs(command), key)
        sim.step(action, k)
        # forward speed in the robot's heading frame (body x axis)
        R = sim.d.site_xmat[sim.imu].reshape(3, 3)
        vx.append(R[:, 0] @ sim.d.qvel[0:3])
        if renderer is not None:
            renderer.update_scene(sim.d, camera="track")
            frames.append(renderer.render())
        if sim.fallen():
            return (k + 1) * CTRL_DT, np.mean(vx)
    return seconds, np.mean(vx)


def check_observation():
    """Compare our NumPy observation with Playground's own (noise off).

    Start both from the same state, apply the same action for one control
    step, and compare the 48 numbers. Any bug here (wrong sign, frame,
    order, or timing) would make a good policy fail for no physical reason.
    """
    from mujoco_playground import registry

    cfg = registry.get_default_config("Go1JoystickFlatTerrain")
    cfg.impl = "jax"
    cfg.noise_config.level = 0.0           # Playground adds sensor noise
    env = registry.load("Go1JoystickFlatTerrain", config=cfg)
    state = env.reset(jax.random.PRNGKey(3))
    for _ in range(10):
        state = env.step(state, 0.3 * jnp.ones(12))

    sim = Go1Sim()
    for name in ["qpos", "qvel", "ctrl", "qacc_warmstart"]:
        getattr(sim.d, name)[:] = np.asarray(getattr(state.data, name))
    sim.last_act = sim.info_last_act = np.asarray(state.info["last_act"])
    command = np.asarray(state.info["command"])

    action = 0.2 * np.ones(12)
    state = env.step(state, jnp.asarray(action, jnp.float32))
    sim.step(action, 1)
    ours = np.asarray(sim.obs(command)["state"])
    err = np.abs(ours - np.asarray(state.obs["state"])).max()
    print(f"Observation check vs Playground (MJX, float32): max difference "
          f"{err:.1e} -> {'OK' if err < 1e-3 else 'MISMATCH'}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default=None)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--command", type=float, nargs=3,
                        default=[0.5, 0.0, 0.0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--no-check", action="store_true",
                        help="skip the observation check against Playground")
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and video only, no viewer")
    args = parser.parse_args()
    if not args.no_check:
        check_observation()

    path = args.policy
    if path is None:
        from policy import find_policy
        path = find_policy() or "zero"
    if path == "zero":
        policy = jax.jit(lambda obs, key: jnp.zeros(12))
    else:
        from policy import load_policy
        policy, _ = load_policy(path)
    print(f"Policy: {path}")
    if "smoke" in path or path == "zero":
        print("  (not a trained walker: this run checks the pipeline only)")
    command = np.array(args.command)
    print(f"Command: vx = {command[0]} m/s, vy = {command[1]} m/s, "
          f"yaw rate = {command[2]} rad/s; {args.seconds:.0f} s per run, "
          f"{args.seeds} seeds; CPU MuJoCo, float64\n")

    scenarios = {
        "nominal (training model)": dict(),
        "full collisions": dict(full_collisions=True),
        "low friction (x0.4)": dict(friction_scale=0.4),
        "pushes (1 m/s every 2 s)": dict(push=1.0),
        "1-step action delay": dict(delay=True),
        "all of the above": dict(full_collisions=True, friction_scale=0.4,
                                 push=1.0, delay=True),
    }
    print(f"{'scenario':28s} {'survived':>9s} {'mean time':>10s} "
          f"{'mean vx':>9s}")
    for name, kw in scenarios.items():
        times, vxs = [], []
        for seed in range(args.seeds):
            t, vx = run(policy, Go1Sim(seed=seed, **kw), command,
                        args.seconds)
            times.append(t)
            vxs.append(vx)
        alive = sum(t >= args.seconds for t in times)
        print(f"{name:28s} {alive:>5d}/{args.seeds:<3d} "
              f"{np.mean(times):9.1f}s {np.mean(vxs):+8.2f} m/s")

    print(f"\nA policy that passes: survives every row and keeps vx near "
          f"{command[0]} m/s.")
    print("If it fails a row, widen that randomisation in training (pushes,"
          "\nfriction, latency) before going near hardware (slide 33).")

    # Video of the hardest scenario
    frames = []
    sim = Go1Sim(full_collisions=True, friction_scale=0.4, push=1.0,
                 delay=True)
    with mujoco.Renderer(sim.m, height=360, width=480) as renderer:
        run(policy, sim, command, min(args.seconds, 6.0), frames, renderer)
    video = OUT / f"sim_to_sim_{Path(path).stem}.mp4"
    media.write_video(str(video), frames, fps=int(1 / CTRL_DT))
    print(f"Saved {video} (scenario 'all of the above')")

    if not args.no_window:
        print("\nOpening the viewer: MJX (left) vs CPU MuJoCo (right), live.")
        show_viewer(policy, path, command, scenarios)


# ==========================================================================
# Viewer: the policy in the training simulator and in CPU MuJoCo, side by side
# ==========================================================================
SIDE = np.array([0.0, 1.0, 0.0])       # CPU robot drawn 1 m to the side
CPU_RGB = (0.9, 0.55, 0.25)            # CPU robot tinted orange


def show_viewer(policy, path, command, scenarios):
    import mujoco.viewer
    from mujoco_playground import registry

    from policy import describe_policy

    cfg = registry.get_default_config("Go1JoystickFlatTerrain")
    cfg.impl = "jax"
    env = registry.load("Go1JoystickFlatTerrain", config=cfg)
    reset_m, step_m = jax.jit(env.reset), jax.jit(env.step)
    mjm = env.mj_model
    d_m = mujoco.MjData(mjm)                  # MJX state, copied for drawing
    torso = mjm.body("trunk").id
    names = list(scenarios)
    cmd = jnp.asarray(command, jnp.float32)

    st = {"scenario": len(names) - 1, "key": jax.random.PRNGKey(5),
          "falls": [0, 0], "t": [0.0, 0.0], "t_all": 0.0, "k": 0}

    def pick(i):
        def f():
            st["scenario"] = i
            st["new_cpu"] = True
        return f

    keys = vis.Keys({ord("1") + i: pick(i) for i in range(len(names))})
    fig = vis.make_figure("forward speed [m/s]", yrange=[-1.0, 1.5], lines=[
        ("command", (1, 1, 1)), ("MJX (training)", (0.3, 0.6, 1.0)),
        ("CPU MuJoCo", CPU_RGB)])

    def new_mjx():
        st["key"], k = jax.random.split(st["key"])
        st["state"] = reset_m(k)
        st["t"][0] = 0.0

    def new_cpu():
        st["sim"] = Go1Sim(seed=st["k"], **scenarios[names[st["scenario"]]])
        st["k_cpu"], st["t"][1], st["new_cpu"] = 0, 0.0, False

    def forward_speed(m, d):
        R = d.site_xmat[m.site("imu").id].reshape(3, 3)
        return R[:, 0] @ d.qvel[0:3]

    new_mjx()
    new_cpu()
    with mujoco.viewer.launch_passive(mjm, d_m, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.6, -20, 160
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                new_mjx()
                new_cpu()
                st["falls"] = [0, 0]
            if st.get("new_cpu"):
                new_cpu()
            n = keys.n_steps(1)
            for _ in range(n):
                st["key"], k1 = jax.random.split(st["key"])
                # left: the training simulator, exactly as in training
                state = st["state"]
                state.info["command"] = cmd
                st["state"] = step_m(state, policy(state.obs, k1))
                st["t"][0] += CTRL_DT
                if st["state"].done:
                    st["falls"][0] += 1
                    new_mjx()
                # right: CPU MuJoCo, observation rebuilt in NumPy
                sim = st["sim"]
                sim.step(policy(sim.obs(np.asarray(command)), k1),
                         st["k_cpu"])
                st["k_cpu"] += 1
                st["t"][1] += CTRL_DT
                if sim.fallen():
                    st["falls"][1] += 1
                    st["k"] += 1
                    new_cpu()
                st["t_all"] += CTRL_DT
            sim = st["sim"]
            with v.lock():
                keys.guard(v)               # undo the viewer's own toggles
                d_m.qpos[:] = np.asarray(st["state"].data.qpos)
                d_m.qvel[:] = np.asarray(st["state"].data.qvel)
                mujoco.mj_forward(mjm, d_m)
                v.user_scn.ngeom = 0
                vis.add_world(v.user_scn, sim.m, sim.d, v.opt, v.perturb,
                              SIDE, rgba=CPU_RGB)
                p_m = d_m.xpos[torso]
                p_c = sim.d.xpos[torso] + SIDE
                vis.add_label(v.user_scn, p_m + [0, 0, 0.3],
                              "MJX (training sim)")
                vis.add_label(v.user_scn, p_c + [0, 0, 0.3],
                              f"CPU MuJoCo, scenario {st['scenario'] + 1}")
                v.cam.lookat[:] = 0.5 * (p_m + p_c)
            vx = [forward_speed(mjm, d_m), forward_speed(sim.m, sim.d)]
            if n:
                vis.add_point(fig, 0, st["t_all"], command[0])
                vis.add_point(fig, 1, st["t_all"], vx[0])
                vis.add_point(fig, 2, st["t_all"], vx[1])
                vis.scroll_x(fig, st["t_all"], 5.0)
            v.sync()

            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT,
                 "policy\ncommand\n\nleft: MJX (training)\n"
                 "right: CPU MuJoCo (orange)\nright scenario",
                 f"{describe_policy(path)}\n"
                 f"vx {command[0]:+.2f} m/s, vy {command[1]:+.2f} m/s, "
                 f"yaw {command[2]:+.2f} rad/s\n"
                 "vx [m/s]   height [m]   alive [s]   falls\n"
                 f"{vx[0]:+.2f}   {d_m.qpos[2]:.3f}   {st['t'][0]:5.1f}   "
                 f"{st['falls'][0]}\n"
                 f"{vx[1]:+.2f}   {sim.d.qpos[2]:.3f}   {st['t'][1]:5.1f}   "
                 f"{st['falls'][1]}\n"
                 f"{st['scenario'] + 1}. {names[st['scenario']]}"),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(
                    keys, [(f"1-{len(names)}", "scenario of the right robot")]
                    + [(f"  {i + 1}", nm) for i, nm in enumerate(names)])),
            ], [fig])
            vis.pace(frame_start, CTRL_DT)


if __name__ == "__main__":
    main()
