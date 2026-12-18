"""Lecture 7, slides 24 and 37 (step 2): a MuJoCo Playground environment.

  1. List the registry and load Go1JoystickFlatTerrain with its default
     config (the slide-24 code).
  2. jit the environment's reset and step, roll out one robot with a
     policy, and render a video.
  3. vmap the same reset/step over a batch of robots: this is exactly what
     the PPO trainer in 07 does, with thousands of robots.

Policies: by default the trained policy committed in policies/ (trained with
train_go1_colab.ipynb on a Colab GPU), if present; otherwise 'random'. Also
'random' (uniform actions), 'zero' (hold the standing pose), or the path of a
policy saved by 07_train_ppo.py. Only a fully trained policy walks; the
--smoke policy from Windows does not.

Platform: JAX is CPU-only on native Windows, so this runs on the CPU here
(fine for one robot or a small batch). On Linux/WSL2 with
`pip install "jax[cuda12]"` (or jax[cuda13]) it runs on the GPU.

After the terminal output (and the saved video) a MuJoCo viewer runs the
same jit'd env.step live, one control step per frame. The camera follows the
Go1; a panel shows where the policy comes from (trained / smoke / random /
zero), the velocity command and the measured velocity; plots compare the
commanded and measured forward speed and yaw rate. Up/Down arrows change
the forward command. Space pauses, Right arrow does one control step while
paused, Backspace resets the robot (a fallen robot is reset automatically).

Run:   python 06_playground_rollout.py                 (trained policy if present)
       python 06_playground_rollout.py --policy random
       python 06_playground_rollout.py --policy zero
       python 06_playground_rollout.py --policy outputs/Go1JoystickFlatTerrain_params.pkl
       python 06_playground_rollout.py --no-window     (terminal + video only)
Linux server without a display:  MUJOCO_GL=egl python 06_playground_rollout.py
"""

import argparse
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mediapy as media
import numpy as np
from mujoco_playground import registry

import vis

# mediapy writes videos with ffmpeg. If ffmpeg is not on PATH (common on
# Windows), use the copy bundled with the imageio-ffmpeg package.
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Go1JoystickFlatTerrain")
    parser.add_argument("--policy", default="auto",
                        help="auto (trained policy if available, else "
                             "random) | random | zero | path to a .pkl")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--impl", choices=["jax", "warp"], default="jax",
                        help="MJX back end (Playground's Go1 default: warp)")
    parser.add_argument("--command", type=float, nargs=3,
                        default=[0.5, 0.0, 0.0],
                        help="velocity command: forward, sideways, yaw rate")
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and video only, no viewer")
    args = parser.parse_args()
    print(f"JAX devices: {jax.devices()}")

    # ----------------------------------------------------------------------
    # 1. The registry and the slide-24 code
    # ----------------------------------------------------------------------
    print(f"Playground registry: {len(registry.ALL_ENVS)} environments, e.g. "
          f"{', '.join(registry.ALL_ENVS[25:33])}, ...")
    cfg = registry.get_default_config(args.env)
    print(f"Default config of {args.env}: impl = {cfg.impl}, "
          f"ctrl_dt = {cfg.ctrl_dt} s, sim_dt = {cfg.sim_dt} s, "
          f"episode_length = {cfg.episode_length}, Kp = {cfg.Kp}")
    # The default impl of Go1 in playground 0.2 is 'warp' (MuJoCo Warp
    # through MJX). We use 'jax' by default: both work with CPU JAX, but
    # pure JAX needs no contact-buffer sizes. Pass --impl warp to compare.
    cfg.impl = args.impl
    t0 = time.perf_counter()
    env = registry.load(args.env, config=cfg)
    if args.impl == "warp":
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING     # no kernel-compile lines
        # Go1 uses opt.iterations = 1 on purpose; silence Warp's warning.
        env._mjx_model = env._mjx_model.tree_replace(
            {"opt._impl.warn_overflow": 0})
    print(f"Loaded in {time.perf_counter() - t0:.1f} s: observation sizes "
          f"{env.observation_size}, {env.action_size} actions")
    print("  'state' (48) is what the policy sees; 'privileged_state' (123)"
          " is extra\n  simulator-only information for the critic.")

    # ----------------------------------------------------------------------
    # 2. One robot: jit'd reset and step, then render
    # ----------------------------------------------------------------------
    if args.policy == "auto":
        from policy import find_policy
        args.policy = find_policy() or "random"
        print(f"Policy: {args.policy}")
    if args.policy == "zero":
        policy = jax.jit(lambda obs, key: jnp.zeros(env.action_size))
    elif args.policy == "random":
        policy = jax.jit(lambda obs, key: jax.random.uniform(
            key, (env.action_size,), minval=-1.0, maxval=1.0))
    else:
        from policy import load_policy
        policy, saved = load_policy(args.policy)
        print(f"Loaded policy {args.policy} (trained on {saved['env']})")

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    command = jnp.array(args.command)

    key = jax.random.PRNGKey(0)
    t0 = time.perf_counter()
    state = reset(key)
    state = jax.block_until_ready(step(state, jnp.zeros(env.action_size)))
    print(f"\nCompile reset + step: {time.perf_counter() - t0:.1f} s")

    state = reset(key)
    trajectory, rewards = [state], []
    n = int(args.seconds / env.dt)
    t0 = time.perf_counter()
    for i in range(n):
        key, k_act = jax.random.split(key)
        # Hold one velocity command for the whole video (the env would
        # otherwise resample it every few seconds).
        state.info["command"] = command
        action = policy(state.obs, k_act)
        state = step(state, action)
        trajectory.append(state)
        rewards.append(float(state.reward))
        if state.done:
            print(f"  episode ended (robot fell) at t = {(i + 1) * env.dt:.2f}"
                  " s")
            break
    dt = time.perf_counter() - t0
    print(f"Rolled out {len(rewards)} control steps ({len(rewards) * env.dt:.1f}"
          f" s simulated) in {dt:.1f} s, policy = {Path(args.policy).stem}")
    print(f"  total reward {sum(rewards):.3f}; torso height at end "
          f"{float(state.data.qpos[2]):.3f} m; forward velocity "
          f"{float(state.data.qvel[0]):+.2f} m/s (command "
          f"{args.command[0]:+.2f})")

    fps = int(round(1 / env.dt))                        # 50 Hz: one frame per
    frames = env.render(trajectory, height=360, width=480,  # control step
                        camera="track")
    video = OUT / f"playground_go1_{Path(args.policy).stem}.mp4"
    media.write_video(str(video), frames, fps=fps)
    print(f"Saved {video}")

    # ----------------------------------------------------------------------
    # 3. A batch of robots: vmap the same reset and step
    # ----------------------------------------------------------------------
    B = args.batch
    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))
    v_policy = jax.jit(jax.vmap(policy))
    keys = jax.random.split(jax.random.PRNGKey(1), B)
    states = v_reset(keys)
    states = jax.block_until_ready(v_step(states, jnp.zeros((B, env.action_size))))
    t0 = time.perf_counter()
    total, steps = jnp.zeros(B), 100
    for i in range(steps):
        keys = jax.vmap(lambda k: jax.random.split(k)[0])(keys)
        states = v_step(states, v_policy(states.obs, keys))
        total = total + states.reward
    jax.block_until_ready(states)
    dt = time.perf_counter() - t0
    print(f"\nBatch of {B} robots, {steps} control steps: {dt:.1f} s -> "
          f"{B * steps / dt:,.0f} env steps/s "
          f"({B * steps * round(env.dt / cfg.sim_dt) / dt:,.0f} physics "
          f"steps/s) on {jax.devices()[0].platform}")
    print(f"  return over 2 s: mean {float(total.mean()):.3f}, "
          f"min {float(total.min()):.3f}, max {float(total.max()):.3f}; "
          f"robots fallen: {int(states.done.sum())}")
    print("  (No auto-reset here: Brax's training wrapper adds it in 07.)")

    if not args.no_window:
        print("\nOpening the viewer: the policy live (close it to exit).")
        show_viewer(env, policy, args.policy, args.command, reset, step)


# ==========================================================================
# Viewer: the same jit'd env.step, live, with the velocity tracking
# ==========================================================================
def show_viewer(env, policy, policy_name, command, reset, step):
    import mujoco.viewer

    from policy import describe_policy

    mjm = env.mj_model
    d = mujoco.MjData(mjm)
    torso = mjm.body("trunk").id
    cmd = list(command)

    def faster():
        cmd[0] = min(cmd[0] + 0.25, 1.5)

    def slower():
        cmd[0] = max(cmd[0] - 0.25, -1.0)

    keys = vis.Keys({vis.KEY_UP: faster, vis.KEY_DOWN: slower})
    fig_v = vis.make_figure("forward speed [m/s]", yrange=[-1.0, 1.6],
                            lines=[("command", (1.0, 1.0, 1.0)),
                                   ("measured", (0.3, 0.8, 0.3))])
    fig_w = vis.make_figure("yaw rate [rad/s]", yrange=[-1.5, 1.5],
                            lines=[("command", (1.0, 1.0, 1.0)),
                                   ("measured", (0.95, 0.6, 0.2))])
    rng_key = jax.random.PRNGKey(2)
    state = reset(rng_key)
    t_ep, t_all, falls, ret = 0.0, 0.0, 0, 0.0
    v_meas = np.zeros(3)
    t_step = []                               # wall time per env.step

    with mujoco.viewer.launch_passive(mjm, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = torso
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.2, -20, 135
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                rng_key, k = jax.random.split(rng_key)
                state = reset(k)
                t_ep, ret = 0.0, 0.0
            n = keys.n_steps(1)
            for _ in range(n):
                rng_key, k_act = jax.random.split(rng_key)
                state.info["command"] = jnp.array(cmd)
                t0 = time.perf_counter()
                state = step(state, policy(state.obs, k_act))
                jax.block_until_ready(state.data.qpos)
                t_step.append(time.perf_counter() - t0)
                t_ep += env.dt
                t_all += env.dt
                ret += float(state.reward)
                if state.done:                    # fell: start again
                    falls += 1
                    rng_key, k = jax.random.split(rng_key)
                    state = reset(k)
                    t_ep, ret = 0.0, 0.0

            with v.lock():
                d.qpos[:] = np.asarray(state.data.qpos)
                d.qvel[:] = np.asarray(state.data.qvel)
                mujoco.mj_forward(mjm, d)         # sensors for the panel
                # body-frame velocity, as the reward measures it
                v_meas[:2] = d.sensor("local_linvel").data[:2]
                v_meas[2] = d.sensor("gyro").data[2]
                # arrows from the torso: commanded (white) and measured
                # (green) velocity, in the robot's heading frame
                R = d.xmat[torso].reshape(3, 3)
                p0 = d.xpos[torso] + [0, 0, 0.18]
                v.user_scn.ngeom = 0
                for vel, rgba in ((cmd, (1, 1, 1, 0.8)),
                                  (v_meas, (0.3, 0.8, 0.3, 0.9))):
                    vw = R @ [vel[0], vel[1], 0.0]
                    vw[2] = 0.0
                    if np.linalg.norm(vw) > 0.02:
                        vis.add_arrow(v.user_scn, p0, p0 + 0.6 * vw, rgba)
            if n:
                vis.add_point(fig_v, 0, t_all, cmd[0])
                vis.add_point(fig_v, 1, t_all, v_meas[0])
                vis.add_point(fig_w, 0, t_all, cmd[2])
                vis.add_point(fig_w, 1, t_all, v_meas[2])
                for f in (fig_v, fig_w):
                    vis.scroll_x(f, t_all, 5.0)
            v.sync()

            ms = 1e3 * np.mean(t_step[-50:]) if t_step else 0.0
            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT,
                 "policy\ncommand vx, vy, yaw\nmeasured vx, vy, yaw\n"
                 "torso height\nepisode time\nepisode reward\nfalls\n"
                 "env.step (jit, 1 robot)",
                 f"{describe_policy(policy_name)}\n"
                 f"{cmd[0]:+.2f} m/s, {cmd[1]:+.2f} m/s, {cmd[2]:+.2f} rad/s\n"
                 f"{v_meas[0]:+.2f} m/s, {v_meas[1]:+.2f} m/s, "
                 f"{v_meas[2]:+.2f} rad/s\n"
                 f"{d.qpos[2]:.3f} m\n{t_ep:.2f} s\n{ret:.2f}\n{falls}\n"
                 f"{ms:.1f} ms on {jax.devices()[0].platform} "
                 f"(real time needs < {env.dt * 1e3:.0f} ms)"),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(
                    keys, [("Up / Down", "forward command +/- 0.25 m/s"),
                           ("arrows on robot", "white command, green measured")
                           ])),
            ], [fig_v, fig_w])
            vis.pace(frame_start, env.dt)


if __name__ == "__main__":
    main()
