"""Lecture 7, slides 9 and 18: what slows MJX down, and GPU pitfalls.

  A. Many possible contacts  full Menagerie Go1 vs Playground's MJX Go1
  B. Compile time            first call vs later calls; a new shape compiles again
  C. Copying to the CPU      converting to NumPy every step vs once at the end
  D. Unstable worlds         one exploding world, NaN detection and reset
  E. Out of memory           device memory per world, times the batch size

Runs on the CPU with JAX on Windows (no CUDA JAX there). The effects are the
same on a GPU, and B, C and E are larger there. Linux/WSL2 with
`pip install "jax[cuda12]"` (or jax[cuda13]) runs it on the GPU.

Run:   python 03_mjx_slowdowns.py
       python 03_mjx_slowdowns.py --skip-full    (skip the slow full model)
"""

import argparse
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from go1 import load_go1_full, load_go1_mjx, n_collision_geoms


def make_batch(m, batch, seed=0):
    """Device model + a batch of Go1 states near the 'home' pose."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.ctrl[:] = d.qpos[7:]
    mx = mjx.put_model(m)
    dx = mjx.put_data(m, d)
    keys = jax.random.split(jax.random.PRNGKey(seed), batch)
    bx = jax.vmap(lambda k: dx.replace(
        qpos=dx.qpos + 0.01 * jax.random.normal(k, dx.qpos.shape)))(keys)
    return mx, dx, bx


def time_steps(step, mx, bx, n):
    """Return (first-call time, steps/s over the next n calls)."""
    t0 = time.perf_counter()
    bx = jax.block_until_ready(step(mx, bx))
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        bx = step(mx, bx)
    jax.block_until_ready(bx)
    return t_first, n * bx.qpos.shape[0] / (time.perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-full", action="store_true")
    args = parser.parse_args()
    B = args.batch
    step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
    print(f"JAX devices: {jax.devices()}, batch = {B}")

    # ----------------------------------------------------------------------
    # A. Many possible contacts (slide 9, rows 1-2)
    # ----------------------------------------------------------------------
    print("\n=== A. Contacts: full model vs MJX-ready model ===")
    models = {"Playground MJX Go1 (feet only)": load_go1_mjx()}
    if not args.skip_full:
        models["Menagerie Go1 (full collisions)"] = load_go1_full()
    first = {}
    for name, m in models.items():
        mx, dx, bx = make_batch(m, B)
        first.setdefault("mjx", (m, mx, dx, bx))
        # MJX's arrays have fixed sizes: it reserves a contact slot for every
        # candidate geom pair, touching or not, and computes all of them.
        n_slots = dx._impl.contact.dist.shape[0]
        types = sorted({mujoco.mjtGeom(t).name[7:] for t, c, a in
                        zip(m.geom_type, m.geom_contype, m.geom_conaffinity)
                        if c | a})
        n_steps = 200 if n_slots < 50 else 5
        t_first, sps = time_steps(step, mx, bx, n_steps)
        print(f"{name}:\n  collision geoms {n_collision_geoms(m)} "
              f"({', '.join(types)}), contact slots per world {n_slots}\n"
              f"  first call {t_first:5.1f} s, then {sps:10,.0f} steps/s")
    print("Every candidate pair costs time in every world, touching or not.")
    print("Fixes: contype/conaffinity, explicit <pair>s, primitive feet.")

    # From here on: the MJX model only. Reuse the SAME mjx.Model object:
    # we measured that passing a new (identical) mjx.Model to an already
    # compiled function makes every call about 6x slower on the CPU (JAX
    # falls back to its slow dispatch path). Create the model once.
    m, mx, dx, bx = first["mjx"]

    # ----------------------------------------------------------------------
    # B. Compile time, and recompiling on a new shape (slide 9 row 5,
    #    slide 18 row 1)
    # ----------------------------------------------------------------------
    print("\n=== B. Compile once; a new shape compiles again ===")
    step_b = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
    for label, batch in [(f"batch {B}", bx), (f"batch {B} again", bx),
                         (f"batch {B // 2} (new shape)",
                          jax.tree.map(lambda x: x[:B // 2], bx))]:
        t0 = time.perf_counter()
        jax.block_until_ready(step_b(mx, batch))
        print(f"  {label:26s} {time.perf_counter() - t0:8.3f} s")
    print(f"  compiled versions cached: {step_b._cache_size()}")
    print("Keep shapes fixed: same batch size, same number of contacts.")

    # ----------------------------------------------------------------------
    # C. Copying to the CPU every step (slide 18 row 2)
    # ----------------------------------------------------------------------
    print("\n=== C. Copy to host every step vs once ===")
    n = 300
    jax.block_until_ready(step(mx, bx))      # make sure it is compiled
    for every_step in (False, True):
        b = bx
        log = []
        t0 = time.perf_counter()
        for i in range(n):
            b = step(mx, b)
            if every_step:
                log.append(np.asarray(b.qpos[:, 2]))   # forces a sync + copy
        log.append(np.asarray(b.qpos[:, 2]))
        dt = time.perf_counter() - t0
        print(f"  {'every step' if every_step else 'once at end':12s} "
              f"{n * B / dt:10,.0f} steps/s")
    print("On a CPU the gap is small; on a GPU each copy stalls the device.")
    print("Log every few hundred steps, or accumulate statistics on device.")

    # ----------------------------------------------------------------------
    # D. Unstable worlds: detect and reset (slide 18 row 3)
    # ----------------------------------------------------------------------
    print("\n=== D. One exploding world ===")
    # Give world 0 an absurd velocity so it blows up.
    bad = bx.replace(qvel=bx.qvel.at[0].set(1e30))
    for _ in range(5):
        bad = step(mx, bad)
    bad_world = jnp.any(~jnp.isfinite(bad.qpos), axis=1) | \
        jnp.any(~jnp.isfinite(bad.qvel), axis=1)
    print(f"  non-finite worlds: {np.flatnonzero(np.asarray(bad_world))}")
    print(f"  world 1 torso height: {float(bad.qpos[1, 2]):.4f} m "
          "(worlds are independent: the physics does not mix them)")
    print(f"  batch mean torso height: {float(bad.qpos[:, 2].mean())}  "
          "<- but batch statistics are poisoned")
    print("  In RL the NaN spreads through shared quantities: observation")
    print("  normalisation, advantages, the loss, and then the network.")

    # Reset only the bad worlds to a clean state, inside jit.
    @jax.jit
    def reset_bad(batch, clean, is_bad):
        def pick(x, x0):
            mask = is_bad.reshape((-1,) + (1,) * (x.ndim - 1))
            return jnp.where(mask, x0, x)
        return jax.tree.map(pick, batch, clean)

    fixed = reset_bad(bad, bx, bad_world)
    print(f"  after reset: non-finite worlds = "
          f"{int(jnp.sum(~jnp.isfinite(fixed.qpos).all(axis=1)))}, "
          f"batch mean height = {float(fixed.qpos[:, 2].mean()):.4f} m")
    print("  Many Playground envs (e.g. G1, Berkeley Humanoid) add a NaN test"
          "\n  to their termination: done = fall | isnan(qpos).any(); the"
          "\n  auto-reset wrapper then restores that world. (Go1 Joystick"
          "\n  only tests for a fall.)")

    # ----------------------------------------------------------------------
    # E. Memory: per world, times the batch (slide 18 row 4)
    # ----------------------------------------------------------------------
    print("\n=== E. Device memory for the state ===")
    for name, mm in models.items():
        _, dx1, _ = make_batch(mm, 1)
        nbytes = sum(x.nbytes for x in jax.tree.leaves(dx1)
                     if hasattr(x, "nbytes"))
        print(f"  {name}: {nbytes / 1024:7.1f} KiB per world -> "
              f"{nbytes * 4096 / 2**20:7.1f} MiB for 4,096 worlds")
    print("  Plus contacts, solver workspace, the policy's activations and")
    print("  the rollout history kept for PPO: these multiply by the batch.")


if __name__ == "__main__":
    main()
