"""Lecture 7, slides 26 and 37 (step 1): training Go1 joystick with PPO.

Everything stays on the device (slide 26): MJX/Warp physics for thousands of
environments, the policy network and the PPO update, all inside one
jit-compiled program (Brax's JAX PPO, as used by MuJoCo Playground).

  Full run    Playground's tuned settings: 8,192 environments, 200 M steps.
              Needs a GPU with CUDA JAX, i.e. Linux or WSL2 with
              `pip install "jax[cuda12]"` (or jax[cuda13]). Playground reports
              minutes on one modern GPU.
  --smoke     A tiny configuration that only checks the pipeline end to end
              (16 environments, ~20 k steps). This is what runs on Windows,
              where JAX is CPU-only. It does NOT learn to walk.

Outputs: outputs/<env>_params.pkl (policy weights, for 06 and 09),
         outputs/<env>_reward.png (reward curve).

When training has finished, a matplotlib window shows the learning curve
(eval reward against environment steps) and the training progress against
wall time (the first point includes compilation). Nothing is drawn during
training, so the window never slows it down. Then try the policy with
06_playground_rollout.py (viewer) or 09_sim_to_sim.py.

Run:   python 07_train_ppo.py --smoke                (Windows / CPU, ~1 min)
       python 07_train_ppo.py                        (Linux GPU, full run)
       python 07_train_ppo.py --timesteps 20000000   (Linux GPU, short run)
       python 07_train_ppo.py --smoke --no-window    (no window, files only)
"""

import argparse
import functools
import json
import pickle
import time
from pathlib import Path

import matplotlib

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Go1JoystickFlatTerrain")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny CPU-friendly configuration")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--impl", choices=["jax", "warp"], default=None,
                        help="MJX back end (default: the env's own; "
                             "jax with --smoke)")
    parser.add_argument("--no-randomization", action="store_true")
    parser.add_argument("--no-window", action="store_true",
                        help="save the plot only, no window")
    parser.add_argument("--show", action="store_true",
                        help="(default now; kept for old command lines)")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import jax
    import jax.numpy as jnp
    import numpy as np

    # Compatibility shim: brax 0.14.2 still calls jax.device_put_replicated,
    # which newer JAX (0.12) removed. This is the drop-in replacement from
    # JAX's pmap migration guide. Harmless when the function still exists.
    try:
        jax.device_put_replicated
    except AttributeError:
        def device_put_replicated(x, devices):
            mesh = jax.sharding.Mesh(np.array(devices), ("x",))
            sharding = jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec("x"))
            return jax.tree.map(lambda a: jax.device_put(
                jnp.stack([a] * len(devices)), sharding), x)
        jax.device_put_replicated = device_put_replicated

    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params

    print(f"JAX devices: {jax.devices()}")
    if jax.devices()[0].platform == "cpu" and not args.smoke:
        print("WARNING: JAX is on the CPU. The full run would take days; "
              "use --smoke here, or Linux/WSL2 with CUDA JAX.")

    # ----------------------------------------------------------------------
    # Environment and its tuned PPO settings (slide 24: Playground ships both)
    # ----------------------------------------------------------------------
    env_cfg = registry.get_default_config(args.env)
    ppo_cfg = locomotion_params.brax_ppo_config(args.env)
    impl = args.impl or ("jax" if args.smoke else env_cfg.impl)
    env_cfg.impl = impl

    if args.smoke:
        # Small enough to finish on a CPU. The PPO constraint is
        # batch_size * num_minibatches divisible by num_envs.
        env_cfg.episode_length = 100
        ppo_cfg.num_timesteps = 20_000
        ppo_cfg.num_envs = 16
        ppo_cfg.batch_size = 16
        ppo_cfg.num_minibatches = 4
        ppo_cfg.unroll_length = 10
        ppo_cfg.num_updates_per_batch = 2
        ppo_cfg.num_evals = 3
        ppo_cfg.episode_length = 100
        ppo_cfg.num_resets_per_eval = 0
        ppo_cfg.network_factory.policy_hidden_layer_sizes = (32, 32)
        ppo_cfg.network_factory.value_hidden_layer_sizes = (32, 32)
    if args.timesteps:
        ppo_cfg.num_timesteps = args.timesteps
    # Warp needs a contact buffer for the whole batch (naconmax). Flat-terrain
    # Go1 has at most 4 contacts per world (the feet); Playground sizes it so.
    if impl == "warp":
        env_cfg.naconmax = max(env_cfg.naconmax, 4 * ppo_cfg.num_envs)

    env = registry.load(args.env, config=env_cfg)
    eval_env = registry.load(args.env, config=env_cfg)
    if impl == "warp":
        # Go1 uses opt.iterations = 1 on purpose; stop MuJoCo Warp printing
        # 'solver iterations limit reached' from every step of every world.
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING     # no kernel-compile lines
        for e in (env, eval_env):
            e._mjx_model = e._mjx_model.tree_replace(
                {"opt._impl.warn_overflow": 0})
    randomizer = (None if args.no_randomization
                  else registry.get_domain_randomizer(args.env))
    print(f"Env {args.env}: impl = {impl}, obs = {env.observation_size}, "
          f"actions = {env.action_size}, control dt = {env.dt} s")
    print("PPO settings:")
    for k in ["num_timesteps", "num_envs", "batch_size", "num_minibatches",
              "unroll_length", "num_updates_per_batch", "num_evals",
              "learning_rate", "discounting"]:
        print(f"  {k:22s} {ppo_cfg[k]}")
    print(f"  network                {dict(ppo_cfg.network_factory)}")
    print(f"  domain randomization   {randomizer is not None}")

    # ----------------------------------------------------------------------
    # Train: Brax PPO, the environment and learner in one jit'd program
    # ----------------------------------------------------------------------
    history = []
    t_start = time.perf_counter()

    def progress(num_steps, metrics):
        t = time.perf_counter() - t_start
        r = float(metrics["eval/episode_reward"])
        history.append((num_steps, r, t))
        print(f"  steps {num_steps:>11,}  eval reward {r:8.3f}  "
              f"wall time {t:7.1f} s", flush=True)

    params = dict(ppo_cfg)
    net = params.pop("network_factory")
    train_fn = functools.partial(
        ppo.train, **params,
        network_factory=functools.partial(ppo_networks.make_ppo_networks,
                                          **net),
        randomization_fn=randomizer,
        progress_fn=progress,
        num_eval_envs=16 if args.smoke else 128,
    )
    print("\nTraining (the first progress line includes compilation)...")
    make_inference_fn, policy_params, _ = train_fn(
        environment=env, eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training)
    total = time.perf_counter() - t_start
    print(f"Done in {total:.0f} s.")
    if len(history) > 1:
        (s0, _, t0), (s1, _, t1) = history[1], history[-1]
        if t1 > t0:
            print(f"Training throughput after compilation: "
                  f"{(s1 - s0) / (t1 - t0):,.0f} env steps/s "
                  f"(each = {round(env.dt / env_cfg.sim_dt)} physics steps)")

    # ----------------------------------------------------------------------
    # Save the policy (for 06 and 09) and the reward curve
    # ----------------------------------------------------------------------
    tag = args.env + ("_smoke" if args.smoke else "")
    with open(OUT / f"{tag}_params.pkl", "wb") as f:
        pickle.dump({"params": jax.device_get(policy_params),
                     "network": {k: list(v) if isinstance(v, tuple) else v
                                 for k, v in dict(net).items()},
                     "obs_size": jax.tree.map(lambda x: x,
                                              dict(env.observation_size)),
                     "action_size": env.action_size,
                     "env": args.env}, f)
    with open(OUT / f"{tag}_history.json", "w") as f:
        json.dump(history, f)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    if history:
        s, r, t = zip(*history)
        ax.plot(s, r, "o-")
        ax2.plot((0,) + t, (0,) + s, "o-", color="#d9534f")
        ax2.axvspan(0, t[0], color="gray", alpha=0.15)
        ax2.text(t[0] / 2, max(s) * 0.5, "jit\ncompile", ha="center",
                 fontsize=9, color="dimgray")
        if len(history) > 1 and t[-1] > t[1]:
            ax2.set_title(f"{(s[-1] - s[1]) / (t[-1] - t[1]):,.0f} env steps/s"
                          " after compilation", loc="left", fontsize=10)
    ax.set(xlabel="environment steps", ylabel="eval episode reward",
           title=f"{args.env}{' (smoke test)' if args.smoke else ''}")
    ax2.set(xlabel="wall time [s]", ylabel="environment steps")
    for a in (ax, ax2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_reward.png", dpi=120)
    print(f"Saved {OUT / f'{tag}_params.pkl'} and {tag}_reward.png")
    if not args.no_window:
        print("Next: python 06_playground_rollout.py   (watch the policy in "
              "the viewer)")
        plt.show()


if __name__ == "__main__":
    main()
