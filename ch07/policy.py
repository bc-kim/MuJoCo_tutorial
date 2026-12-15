"""Helper shared by 06 and 09: load a Brax PPO policy saved by 07_train_ppo.py.

Not meant to be run on its own.
"""

import pickle
from pathlib import Path

import jax

HERE = Path(__file__).parent

# Where to look for a trained policy, best first:
#   policies/  the instructor's trained policy, committed to the repository
#              (trained with train_go1_colab.ipynb on a Colab GPU)
#   outputs/   your own full run of 07_train_ppo.py (Linux/WSL2 GPU)
#   outputs/   the --smoke run of 07 (pipeline check only: does not walk)
POLICY_SEARCH = [
    HERE / "policies" / "Go1JoystickFlatTerrain_params.pkl",
    HERE / "outputs" / "Go1JoystickFlatTerrain_params.pkl",
    HERE / "outputs" / "Go1JoystickFlatTerrain_smoke_params.pkl",
]


def find_policy():
    """Path of the best available trained policy, or None."""
    for path in POLICY_SEARCH:
        if path.exists():
            return str(path)
    return None


def load_policy(path):
    """Return (policy_fn, info). policy_fn(obs_dict, key) -> action (jit'd).

    The network is rebuilt with the same sizes as in training; the saved
    params are (observation normaliser, policy weights, value weights).
    """
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    with open(path, "rb") as f:
        saved = pickle.load(f)
    net_kwargs = {k: tuple(v) if isinstance(v, list) else v
                  for k, v in saved["network"].items()}
    nets = ppo_networks.make_ppo_networks(
        saved["obs_size"], saved["action_size"],
        preprocess_observations_fn=running_statistics.normalize,
        **net_kwargs)
    make_policy = ppo_networks.make_inference_fn(nets)
    # deterministic=True: use the mean action, no exploration noise.
    policy = make_policy(saved["params"], deterministic=True)
    return jax.jit(lambda obs, key: policy(obs, key)[0]), saved


def describe_policy(name):
    """Short text for the viewer panels: where the policy comes from."""
    if name in ("random", "zero"):
        return {"random": "random actions (falls)",
                "zero": "zero actions (stands still)"}[name]
    p = Path(name)
    if "smoke" in p.stem:
        return f"--smoke run: {p.name} (does NOT walk)"
    if p.parent.name == "policies":
        return f"trained (committed): policies/{p.name}"
    return f"trained: {p.parent.name}/{p.name}"
