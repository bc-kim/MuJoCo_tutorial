"""Lecture 6, slides 15-16: the Gymnasium interface and the built-in MuJoCo environments.

Part 1 (slide 15): the reset/step loop with a random policy on Ant-v5.
Part 2 (slide 16): the built-in MuJoCo environments, with their real action and
observation sizes read from the installed Gymnasium.

The script prints both parts to the terminal, then opens:
  1. MuJoCo viewer: Ant-v5 under a random policy, one env.step per frame.
     A panel shows what step() hands back each time: the action that went
     in, parts of the 105-number observation, the reward, terminated and
     truncated. Plots show the reward and the torso height with the
     "healthy" window 0.2-1.0 m. When an episode ends the frame is held,
     then reset() starts a new one.
     Space pauses, Right arrow does one env.step while paused, Backspace
     calls reset().
  2. Matplotlib: action and observation sizes of the built-in environments.

Run:   python 01_gym_interface.py
       python 01_gym_interface.py --no-window   (prints only; --headless also works)
"""

import argparse
from pathlib import Path

import gymnasium as gym  # pip install "gymnasium[mujoco]"
import matplotlib
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

ENV_IDS = ["InvertedPendulum-v5", "Hopper-v5", "HalfCheetah-v5",
           "Walker2d-v5", "Ant-v5", "Humanoid-v5",
           # Not on the slide, but useful: the arm tasks
           "Reacher-v5", "Pusher-v5"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", "--headless", dest="no_window",
                        action="store_true", help="terminal output only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")

    # ----------------------------------------------------------------------
    # 1. Slide 15: two calls are the whole contract, reset and step
    # ----------------------------------------------------------------------
    env = gym.make("Ant-v5")
    obs, info = env.reset(seed=0)
    print(f"Ant-v5: observation {obs.shape}, action space {env.action_space}")

    episodes, ret, returns, ends = 0, 0.0, [], []
    for _ in range(1000):
        action = env.action_space.sample()        # a random policy
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
        if terminated or truncated:
            returns.append(ret)
            ends.append("terminated (unhealthy)" if terminated else "truncated (time limit)")
            ret = 0.0
            obs, info = env.reset()
    env.close()
    print(f"1000 random steps: {len(returns)} episode(s) ended")
    for r, e in list(zip(returns, ends))[:5]:
        print(f"  return {r:8.1f}  {e}")
    if len(returns) > 5:
        print(f"  ... mean return of all {len(returns)}: {sum(returns) / len(returns):.1f}")
    # Ant's time limit is 1000 steps, so in 1000 random steps an episode can
    # only end early: random kicks bounce the torso out of its "healthy"
    # height range of 0.2-1.0 m (02_ant_reward_terms.py looks at why).

    # ----------------------------------------------------------------------
    # 2. Slide 16: the built-in environments
    # ----------------------------------------------------------------------
    print("\n=== Built-in MuJoCo environments (slide 16) ===")
    print(f"{'Environment':24} {'actions':>7} {'observations':>12} {'time limit':>10}")
    sizes = []
    for env_id in ENV_IDS:
        e = gym.make(env_id)
        sizes.append((env_id, e.action_space.shape[0], e.observation_space.shape[0],
                      e.spec.max_episode_steps))
        print(f"{env_id:24} {e.action_space.shape[0]:7d} "
              f"{e.observation_space.shape[0]:12d} {e.spec.max_episode_steps:10d}")
        e.close()
    print("Each one is a short Python file that wraps an MJCF model:")
    print(f"  {gym.envs.mujoco.ant_v5.__file__}")
    env_gallery(sizes)

    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot of the built-in envs.")
        show_viewer()
    plot_sizes(sizes, show=not args.no_window)


# ==========================================================================
# Viewer: what reset() and step() hand back, live
# ==========================================================================
def show_viewer():
    from viz import (add_point, clear_figure, fmt, make_figure, run_gym_viewer,
                     scroll_x, set_hline)

    env = gym.make("Ant-v5")                  # no render_mode: we draw it ourselves
    u = env.unwrapped
    lo, hi = u._healthy_z_range
    fig_r = make_figure("reward per step", "step", names=["reward"],
                        xrange=(0, 200), yrange=(-2, 2), xformat="%.0f", grid=(3, 3))
    fig_z = make_figure("torso height z [m]", "step",
                        names=["z", "healthy min", "healthy max"],
                        xrange=(0, 200), yrange=(0, 1.4), xformat="%.0f",
                        grid=(3, 3))

    def on_reset(ep):
        clear_figure(fig_r, xrange=(0, 200))
        clear_figure(fig_z, xrange=(0, 200))

    def on_step(ep):
        add_point(fig_r, 0, ep.step, ep.reward)
        add_point(fig_z, 0, ep.step, u.data.qpos[2])
        for f in (fig_r, fig_z):
            scroll_x(f, ep.step, 200)
        x0, x1 = fig_z.range[0]
        set_hline(fig_z, 1, x0, x1, lo)              # healthy window: leaving it
        set_hline(fig_z, 2, x0, x1, hi)              # at either end terminates

    def policy(obs, ep):
        return env.action_space.sample()             # a random policy

    def panel(ep):
        o = ep.obs
        if ep.action is None:
            head, val = "obs, info = env.reset()", f"episode {ep.count}"
            act = "-"
        else:
            head, val = "env.step(action) ->", f"episode {ep.count}, step {ep.step}"
            act = fmt(ep.action, 1, 4)
        flag_t = "TRUE (unhealthy)" if ep.terminated else "False"
        flag_u = "TRUE (time limit)" if ep.truncated else "False"
        z = u.data.qpos[2]
        labels = [head, "action (8 torques, random)",
                  f"obs ({o.size} numbers)", "  [0] torso z", "  [5:13] joint angles",
                  "  [13:16] torso velocity", "reward", "return so far",
                  "terminated", "truncated"]
        values = [val, act, "",
                  f"{o[0]:.3f} m" + ("" if lo <= z <= hi else "  OUTSIDE 0.2-1.0"),
                  fmt(o[5:13], 1, 4), fmt(o[13:16], 2, 5),
                  f"{ep.reward:+.3f}", f"{ep.ret:+.1f}", flag_t, flag_u]
        return "\n".join(labels), "\n".join(values)

    run_gym_viewer(env, policy, dt=u.dt, seed=0, panel=panel, on_step=on_step,
                   on_reset=on_reset, figures=[fig_r, fig_z],
                   camera=dict(distance=4.5, elevation=-20, azimuth=120),
                   track_body="torso",
                   help_extra=[], title_text="Ant-v5, random policy")
    env.close()


def env_gallery(sizes, path=OUT / "builtin_envs_gallery.png"):
    """Picture for slide 16: six of the built-in environments after a reset and
    20 zero-action steps, each filmed by a camera that follows its body."""
    import mujoco
    from PIL import Image, ImageDraw

    from viz import font, text

    # environment, camera distance, azimuth, elevation
    views = [("InvertedPendulum-v5", 2.2, 90, -10), ("Hopper-v5", 2.8, 90, -12),
             ("HalfCheetah-v5", 3.2, 90, -12), ("Walker2d-v5", 3.0, 90, -12),
             ("Ant-v5", 3.6, 135, -25), ("Humanoid-v5", 3.4, 135, -12)]
    info = {env_id: (a, o) for env_id, a, o, _ in sizes}
    w, h = 640, 400
    sheet = Image.new("RGB", (3 * w, 2 * h), "white")
    f, fb = font(22), font(26, bold=True)
    for k, (env_id, dist, az, el) in enumerate(views):
        e = gym.make(env_id)
        e.reset(seed=0)
        for _ in range(20):
            e.step(np.zeros(e.action_space.shape))
        m, d = e.unwrapped.model, e.unwrapped.data
        m.vis.global_.offwidth, m.vis.global_.offheight = w, h
        renderer = mujoco.Renderer(m, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 1                       # the first body: cart or torso
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(d, camera=cam)
        tile = Image.fromarray(renderer.render())
        renderer.close()
        e.close()
        draw = ImageDraw.Draw(tile)
        a, o = info[env_id]
        text(draw, (16, 14), env_id, fb)
        text(draw, (16, 56), f"{a} action{'s' if a > 1 else ''}, {o} observations", f)
        sheet.paste(tile, ((k % 3) * w, (k // 3) * h))
    sheet.save(path)
    print(f"Saved {path}")


def plot_sizes(sizes, show):
    import matplotlib.pyplot as plt

    names = [s[0] for s in sizes]
    y = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for dy, col, label in [(-0.2, 1, "actions"), (0.2, 2, "observations")]:
        bars = ax.barh(y + dy, [s[col] for s in sizes], height=0.4, label=label)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, 700)
    ax.set(xlabel="size of the vector (log scale)",
           title="Built-in MuJoCo environments: what goes in and out of step()")
    ax.legend(loc="lower right")
    fig.tight_layout()
    png = OUT / "builtin_envs.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
