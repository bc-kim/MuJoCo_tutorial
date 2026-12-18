"""Lecture 7, slide 38 (Demo 3): GPU reinforcement learning on native Windows with
MuJoCo Warp (physics) + PyTorch (PPO), no JAX.

JAX has no CUDA build for native Windows, so Playground/Brax PPO (07) runs
on the CPU here. MuJoCo Warp and PyTorch both run on the GPU, and Warp
arrays can be shared with torch without copying. This script builds the
whole loop that Playground or Isaac Lab hide from you:

   physics: Warp, 4,096 worlds, one CUDA graph per control step
      | wp.to_torch(d.qpos)  (zero-copy view)
   observations, rewards, resets: torch ops on those views
      |
   policy: a small PyTorch MLP, Gaussian actions
      | ctrl_view.copy_(action)  (writes straight into d.ctrl)
   physics ...
   and after every rollout: the PPO update on the same GPU.

Nothing in the loop goes through the CPU; only the logged numbers are copied
back, once per iteration. The environment is in warp_env.py.

Task: cart-pole balance (default) or swing-up (--task swingup).

Outputs (outputs/): warp_ppo_<task>.pt (policy weights and observation
statistics), warp_ppo_<task>_reward.png (learning curve),
warp_ppo_<task>.mp4 (world 0 with the trained policy, rendered on the CPU).

After training two windows open (nothing is drawn during training, so it
is never slowed down):
  1. MuJoCo viewer: the trained policy, live. All worlds keep running on
     the GPU; 5 of them are copied back each frame and drawn side by side,
     with the learning curve and the pole angles as plots. P pushes the
     shown carts. Space pauses, Right arrow does one control step while
     paused, Backspace resets all worlds.
  2. Matplotlib: the learning curve (also saved as a PNG).

Run:   python 10_warp_torch_ppo.py                  (balance, under 1 min)
       python 10_warp_torch_ppo.py --task swingup   (about 1 min)
       python 10_warp_torch_ppo.py --envs 16384 --iterations 50
       python 10_warp_torch_ppo.py --no-window      (terminal + files only)
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
import torch
import torch.nn as nn
import warp as wp

import vis
from warp_env import WarpCartPole

wp.config.quiet = True                  # no Warp start-up banner
wp.config.log_level = wp.LOG_WARNING    # no per-kernel compile messages

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Policy and value networks
# ---------------------------------------------------------------------------
def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class ActorCritic(nn.Module):
    """Actor: Gaussian pi(a|s) with a learned, state-independent std.
    Critic: V(s), the expected discounted return from s."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor, self.critic = mlp(obs_dim, act_dim), mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class ObsNormalizer:
    """Running mean/variance of observations (all on the GPU)."""

    def __init__(self, dim, device):
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = 1e-4

    def update(self, x):                     # x: (batch, dim)
        b_mean, b_var, b = x.mean(0), x.var(0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b
        self.mean = self.mean + delta * b / tot
        self.var = (self.var * self.count + b_var * b
                    + delta ** 2 * self.count * b / tot) / tot
        self.count = tot

    def __call__(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


def measure_physics(env, launches=200):
    """Env steps/s of the CUDA graph alone, random actions."""
    env.reset()
    env.ctrl.uniform_(-1, 1)
    env.physics()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(launches):
        env.physics()
    wp.synchronize()
    return launches * env.n / (time.perf_counter() - t0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["balance", "swingup"], default="balance")
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=None,
                   help="PPO iterations (default 100 balance, 150 swingup)")
    p.add_argument("--rollout", type=int, default=32,
                   help="control steps per world per iteration")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-window", action="store_true",
                   help="terminal output and saved files only, no windows")
    p.add_argument("--show", action="store_true",
                   help="(default now; kept for old command lines)")
    args = p.parse_args()
    iters = args.iterations or (100 if args.task == "balance" else 150)

    if not args.device.startswith("cuda"):
        sys.exit(f"--device {args.device!r}: this example only runs on a "
                 "CUDA GPU (cuda or cuda:N). The point is the GPU loop; "
                 "for CPU training see 07_train_ppo.py --smoke.")
    if not torch.cuda.is_available():
        sys.exit("PyTorch cannot see a CUDA GPU (torch.cuda.is_available() "
                 f"is False, torch {torch.__version__}). Install a CUDA "
                 "build of torch (uv sync --all-extras) and check nvidia-smi.")
    dev = torch.device(args.device if ":" in args.device else "cuda:0")
    torch.manual_seed(args.seed)
    wp.init()
    wp.set_device(str(dev))
    # One CUDA stream for both libraries: torch ops and Warp graph launches
    # are then executed in the order we issue them, no explicit syncs needed.
    torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
    print(f"Warp {wp.__version__}, torch {torch.__version__}, "
          f"{torch.cuda.get_device_name(dev)}")

    # ------------------------------------------------------------------
    # 1. Environment: N worlds in one Warp Data, step captured in a graph
    # ------------------------------------------------------------------
    t_start = time.perf_counter()
    env = WarpCartPole(args.envs, task=args.task, seed=args.seed,
                       device=str(dev))
    env.capture()
    print(f"Cart-pole {args.task}: {args.envs} worlds, control "
          f"{1 / env.dt:.0f} Hz ({env.frame_skip} physics steps), episode "
          f"max {env.max_steps} steps; setup + kernel compile "
          f"{time.perf_counter() - t_start:.1f} s")
    phys = measure_physics(env)
    print(f"Physics only (CUDA graph): {phys:,.0f} env steps/s "
          f"= {phys * env.frame_skip:,.0f} mj steps/s")

    # ------------------------------------------------------------------
    # 2. PPO hyperparameters
    # ------------------------------------------------------------------
    gamma, lam = 0.99, 0.95        # discount, GAE lambda
    clip, epochs, minibatches = 0.2, 5, 16
    vf_coef, ent_coef, lr = 0.5, 0.0, 1e-3
    T, N = args.rollout, args.envs

    ac = ActorCritic(env.obs_dim, env.act_dim).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    norm = ObsNormalizer(env.obs_dim, dev)

    # Rollout storage, preallocated on the GPU: (T, N, ...)
    buf_obs = torch.zeros(T, N, env.obs_dim, device=dev)
    buf_act = torch.zeros(T, N, env.act_dim, device=dev)
    buf_logp, buf_val, buf_rew, buf_done = (
        torch.zeros(T, N, device=dev) for _ in range(4))

    obs = env.reset(stagger=True)
    history = []                   # (env steps, mean return, mean length)
    mean_ret = mean_len = float("nan")   # until the first episode ends
    t_train = time.perf_counter()
    t_rollout = 0.0
    for it in range(1, iters + 1):
        # --------------------------------------------------------------
        # 3. Rollout: T steps of all N worlds with the current policy
        # --------------------------------------------------------------
        t0 = time.perf_counter()
        raw_obs = []
        ep_sum = torch.zeros((), device=dev)
        ep_len = torch.zeros((), device=dev)
        ep_cnt = torch.zeros((), device=dev)
        with torch.no_grad():
            for t in range(T):
                o = norm(obs)
                pi = ac.dist(o)
                a = pi.sample()
                buf_obs[t], buf_act[t] = o, a
                buf_logp[t] = pi.log_prob(a).sum(-1)
                buf_val[t] = ac.value(o)
                raw_obs.append(obs)

                obs, r, term, trunc, final_obs, (done, ret, length) = \
                    env.step(a)
                # Time limit is not failure: bootstrap with V(final state)
                v_final = ac.value(norm(final_obs))
                r = torch.where(trunc, r + gamma * v_final, r)
                buf_rew[t], buf_done[t] = r, (term | trunc).float()
                # episode statistics, kept on the GPU
                ep_sum += (ret * done).sum()
                ep_len += (length * done).sum()
                ep_cnt += done.sum()

            # ----------------------------------------------------------
            # 4. Generalized Advantage Estimation (GAE)
            #    delta_t = r_t + gamma V(s_t+1) - V(s_t)
            #    A_t     = delta_t + gamma lambda A_t+1   (reset at episode end)
            # ----------------------------------------------------------
            adv = torch.zeros(T, N, device=dev)
            next_v, last = ac.value(norm(obs)), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                alive = 1.0 - buf_done[t]
                delta = buf_rew[t] + gamma * next_v * alive - buf_val[t]
                last = delta + gamma * lam * alive * last
                adv[t], next_v = last, buf_val[t]
            ret_target = adv + buf_val        # value-function target
        torch.cuda.current_stream().synchronize()
        t_rollout += time.perf_counter() - t0
        norm.update(torch.cat(raw_obs))       # statistics for next rollout

        # --------------------------------------------------------------
        # 5. PPO update: a few epochs of minibatch SGD on this batch
        # --------------------------------------------------------------
        b_obs, b_act = buf_obs.view(T * N, -1), buf_act.view(T * N, -1)
        b_logp, b_adv = buf_logp.view(-1), adv.view(-1)
        b_ret = ret_target.view(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        mb = T * N // minibatches
        for _ in range(epochs):
            perm = torch.randperm(T * N, device=dev)
            for k in range(minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                pi = ac.dist(b_obs[idx])
                logp = pi.log_prob(b_act[idx]).sum(-1)
                # probability ratio pi_new / pi_old, clipped objective
                ratio = torch.exp(logp - b_logp[idx])
                pg_loss = -torch.min(
                    ratio * b_adv[idx],
                    ratio.clamp(1 - clip, 1 + clip) * b_adv[idx]).mean()
                v_loss = (ac.value(b_obs[idx]) - b_ret[idx]).pow(2).mean()
                entropy = pi.entropy().sum(-1).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        # --------------------------------------------------------------
        # 6. Logging: the only GPU -> CPU copies, once per iteration
        # --------------------------------------------------------------
        if ep_cnt.item() > 0:           # else keep the previous values (nan)
            mean_ret = ep_sum.item() / ep_cnt.item()
            mean_len = ep_len.item() / ep_cnt.item()
        history.append((it * T * N, mean_ret, mean_len))
        if it == 1 or it % 10 == 0 or it == iters:
            el = time.perf_counter() - t_train
            print(f"iter {it:4d}  {it * T * N / 1e6:6.1f} M steps  "
                  f"return {mean_ret:7.1f}  length {mean_len:6.1f}  "
                  f"({int(ep_cnt.item())} episodes)  "
                  f"std {ac.log_std.exp().mean().item():.2f}  "
                  f"v_loss {v_loss.item():8.3f}  {el:5.1f} s")

    t_total = time.perf_counter() - t_train
    steps = iters * T * N
    print(f"\nTraining: {steps / 1e6:.1f} M env steps in {t_total:.1f} s -> "
          f"{steps / t_total:,.0f} env steps/s including PPO updates; "
          f"rollouts alone {steps / t_rollout:,.0f} env steps/s "
          f"(policy + physics + resets)")
    print(f"Total wall time including setup and compile: "
          f"{time.perf_counter() - t_start:.1f} s")

    # ------------------------------------------------------------------
    # 7. Evaluate: deterministic policy (mean action), one full episode
    # ------------------------------------------------------------------
    obs = env.reset()
    failed = torch.zeros(N, dtype=torch.bool, device=dev)
    total = torch.zeros(N, device=dev)
    traj = []                                 # world 0's qpos, on the GPU
    with torch.no_grad():
        for _ in range(env.max_steps):
            traj.append(env.qpos[0].clone())
            a = ac.actor(norm(obs))
            obs, r, term, _, final_obs, _ = env.step(a)
            total += r * ~failed
            failed |= term
    # final_obs of the last step = state at the time limit, before reset
    upright = (final_obs[:, 1] > 0.95) & ~failed     # cos(theta) > 0.95
    total = total.cpu().numpy()
    print(f"Evaluation, {N} worlds, deterministic policy, {env.max_steps} "
          f"steps: return mean {total.mean():.1f} (min {total.min():.1f}, "
          f"max {total.max():.1f}); failed: {int(failed.sum().item())}, "
          f"pole upright (within 18 deg) at the end: "
          f"{int(upright.sum().item())}")

    # ------------------------------------------------------------------
    # 8. Save weights, learning curve and a video of world 0
    # ------------------------------------------------------------------
    name = f"warp_ppo_{args.task}"
    torch.save({"model": ac.state_dict(), "obs_mean": norm.mean.cpu(),
                "obs_var": norm.var.cpu(), "task": args.task},
               OUT / f"{name}.pt")
    print(f"Saved {OUT / f'{name}.pt'}")

    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.array(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, label in ((axes[0], 1, "Mean episode return"),
                           (axes[1], 2, "Mean episode length (steps)")):
        ax.plot(h[:, 0] / 1e6, h[:, col], color="#257de0", lw=2)
        ax.set_xlabel("Environment steps (millions)")
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].axhline(env.max_steps, color="#666666", lw=1, ls="--")
    fig.suptitle(f"PPO on MuJoCo Warp + PyTorch: cart-pole {args.task}, "
                 f"{N} worlds", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_reward.png", dpi=120)
    print(f"Saved {OUT / f'{name}_reward.png'}")

    import mediapy as media
    if shutil.which("ffmpeg") is None:
        import imageio_ffmpeg
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    qs = torch.stack(traj).cpu().numpy().astype(np.float64)
    mjm, mjd = env.mjm, mujoco.MjData(env.mjm)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.0]
    cam.distance, cam.elevation, cam.azimuth = 5.5, -8, 90
    frames = []
    with mujoco.Renderer(mjm, height=480, width=640) as renderer:
        for q in qs:
            mjd.qpos[:] = q
            mujoco.mj_forward(mjm, mjd)          # positions -> geometry
            renderer.update_scene(mjd, camera=cam)
            frames.append(renderer.render())
    media.write_video(str(OUT / f"{name}.mp4"), frames, fps=round(1 / env.dt))
    print(f"Saved {OUT / f'{name}.mp4'} ({len(frames)} frames)")

    if not args.no_window:
        print("\nOpening the viewer: the trained policy, live (close it to see"
              " the learning curve).")
        show_viewer(env, ac, norm, history, args.task)
        plt.show()


# ===========================================================================
# Viewer: the trained policy on several GPU worlds, side by side
# ===========================================================================
N_SHOW = 5
Y_OFFSETS = [0.0, 0.8, -0.8, 1.6, -1.6]      # world k drawn at y = offset
KEY_P = ord("P")


def show_viewer(env, ac, norm, history, task):
    import mujoco.viewer

    n_show = min(N_SHOW, env.n)
    mjm = env.mjm
    datas = [mujoco.MjData(mjm) for _ in range(n_show)]
    st = {"push": False}

    def push():
        st["push"] = True

    keys = vis.Keys({KEY_P: push})
    h = np.array(history)
    fig_l = vis.make_figure("learning curve: mean return",
                            xlabel="env steps [M]",
                            xrange=[0, h[-1, 0] / 1e6],
                            yrange=[0, env.max_steps if task == "balance"
                                    else max(1.0, np.nanmax(h[:, 1], initial=0) * 1.1)],
                            lines=[("training", (0.3, 0.6, 1.0))],
                            yformat="%.0f")
    for x, y in zip(h[:, 0] / 1e6, h[:, 1]):
        if np.isfinite(y):
            vis.add_point(fig_l, 0, x, y)
    fig_a = vis.make_figure("pole angle [deg] (0 = upright)",
                            yrange=[-200, 200], yformat="%.0f", lines=[
                                (f"world {k}", vis.PALETTE[k])
                                for k in range(min(3, n_show))])
    obs = env.reset()
    t, n_steps = 0.0, 0

    with mujoco.viewer.launch_passive(mjm, datas[0], key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 8.0, -32, 90
        v.cam.lookat[:] = [0, 0, -0.2]
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                obs = env.reset()
                vis.clear(fig_a)
            if st["push"]:                       # kick the shown carts
                st["push"] = False
                kick = 4.0 * (2 * torch.rand(n_show, device=env.device) - 1)
                env.qvel[:n_show, 0] += kick     # in place, on the GPU
                obs = env.observe()
            n = keys.n_steps(1)
            with torch.no_grad():
                for _ in range(n):
                    a = ac.actor(norm(obs))      # deterministic: the mean
                    obs, *_ = env.step(a)        # all worlds, auto-reset
                    t += env.dt
                    n_steps += 1
            q = env.qpos[:n_show].cpu().numpy().astype(np.float64)
            ret = env.ep_return[:n_show].cpu().numpy()
            length = env.ep_len[:n_show].cpu().numpy()
            if n:
                for k in range(min(3, n_show)):
                    ang = np.degrees(np.arctan2(np.sin(q[k, 1]),
                                                np.cos(q[k, 1])))
                    vis.add_point(fig_a, k, t, ang)
                vis.scroll_x(fig_a, t, 5.0)

            with v.lock():
                keys.guard(v)               # undo the viewer's own toggles
                for k, dk in enumerate(datas):
                    dk.qpos[:] = q[k]
                    mujoco.mj_forward(mjm, dk)
                v.user_scn.ngeom = 0
                for k in range(1, n_show):
                    # mjCAT_ALL: also the rail (a static world geom)
                    vis.add_world(v.user_scn, mjm, datas[k], v.opt,
                                  v.perturb, [0, Y_OFFSETS[k], 0],
                                  catmask=mujoco.mjtCatBit.mjCAT_ALL)
                for k in range(n_show):
                    vis.add_label(v.user_scn, [-3.7, Y_OFFSETS[k], 0.0],
                                  f"world {k}: {ret[k]:.0f}")
            v.sync()

            vis.overlay(v, [
                (vis.GRID.mjGRID_TOPLEFT,
                 "task\nworlds\npolicy\ntraining\ntime\n"
                 "shown worlds\nreturn / steps",
                 f"cart-pole {task}\n{env.n} on the GPU (one CUDA graph)\n"
                 "trained, deterministic (mean action)\n"
                 f"{len(history)} iterations, {h[-1, 0] / 1e6:.1f} M steps,"
                 f" final mean return {h[-1, 1]:.0f}\n"
                 f"{t:.2f} s\n0-{n_show - 1} (qpos copied each frame)\n"
                 + "  ".join(f"{r:.0f}/{n_}" for r, n_ in zip(ret, length))),
                (vis.GRID.mjGRID_BOTTOMLEFT, *vis.help_panel(
                    keys, [("P", "push the shown carts")])),
            ], [fig_a, fig_l])
            vis.pace(frame_start, env.dt)


if __name__ == "__main__":
    main()
