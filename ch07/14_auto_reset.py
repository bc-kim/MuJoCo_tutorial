"""Lecture 7, slide 25: resetting finished worlds without leaving the device.

With thousands of environments, episodes end at different times in
different worlds. A CPU loop would stop, check each world in Python, and
reset the ones that ended. On a GPU that check is a copy to the host every
step (slide 34: copies cost more than physics). Instead the reset is part
of the compiled step, for every world at once, with jnp.where (slide 11):

    done = (abs(angle) > 0.4) | (abs(x) > 1.5) | isnan(qpos).any()
    qpos = jnp.where(done[:, None], qpos_start, qpos)   # only where done
    qvel = jnp.where(done[:, None], 0.0, qvel)

This is what Playground's auto-reset wrapper does around every environment.

Test: 1,024 cart-poles with random pushes (a policy that has not learned
anything), 2,000 steps of 10 ms, MJX on this CPU:
  on the device  done + reset inside the jitted step, a lax.scan of 2,000
  via the host   copy qpos to NumPy every step, find and reset the done
                 worlds in Python, copy back (the CPU-style loop)

Printed: episodes, lengths and the time per step of both. Saved:
outputs/auto_reset.png (episode lengths; when each world reset).
Then the plot window.

Run:   python 14_auto_reset.py
       python 14_auto_reset.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
N_WORLDS, N_STEPS = 1024, 2000

XML = """
<mujoco model="cart-pole">
  <option timestep="0.01"/>
  <worldbody>
    <body name="cart">
      <joint name="slider" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="box" size="0.1 0.05 0.03" mass="1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.6" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="slider" gear="10" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    OUT.mkdir(exist_ok=True)

    m = mujoco.MjModel.from_xml_string(XML)
    mx = mjx.put_model(m)
    dx0 = mjx.put_data(m, mujoco.MjData(m))
    key = jax.random.PRNGKey(0)
    q_start = jnp.zeros(m.nq)

    def start_states(key):
        q = 0.05 * jax.random.normal(key, (N_WORLDS, m.nq))
        return jax.vmap(lambda qi: dx0.replace(qpos=qi))(q)

    def is_done(dx):
        return ((jnp.abs(dx.qpos[:, 1]) > 0.4) | (jnp.abs(dx.qpos[:, 0]) > 1.5)
                | jnp.isnan(dx.qpos).any(axis=1))

    vstep = jax.vmap(mjx.step, in_axes=(None, 0))

    def one_step(carry, key):
        dx, t_ep = carry
        k1, k2 = jax.random.split(key)
        ctrl = jax.random.uniform(k1, (N_WORLDS, 1), minval=-1, maxval=1)
        dx = vstep(mx, dx.replace(ctrl=ctrl))
        done = is_done(dx)
        noise = 0.05 * jax.random.normal(k2, (N_WORLDS, m.nq))
        dx = dx.replace(qpos=jnp.where(done[:, None], q_start + noise, dx.qpos),
                        qvel=jnp.where(done[:, None], 0.0, dx.qvel))
        ep_len = jnp.where(done, t_ep + 1, 0)          # length of ended episodes
        t_ep = jnp.where(done, 0, t_ep + 1)
        return (dx, t_ep), (done, ep_len)

    @jax.jit
    def run(dx, keys):
        return jax.lax.scan(one_step, (dx, jnp.zeros(N_WORLDS, jnp.int32)), keys)

    dx = start_states(key)
    keys = jax.random.split(jax.random.PRNGKey(1), N_STEPS)
    t0 = time.perf_counter()
    run.lower(dx, keys).compile()
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    (_, _), (done, ep_len) = run(dx, keys)
    done.block_until_ready()
    t_dev = (time.perf_counter() - t0) / N_STEPS
    done, ep_len = np.asarray(done), np.asarray(ep_len)
    lens = ep_len[done] * m.opt.timestep

    # The CPU-style alternative: check and reset on the host every step.
    step_only = jax.jit(lambda dx, ctrl: vstep(mx, dx.replace(ctrl=ctrl)))
    dxh = start_states(key)
    rng = np.random.default_rng(1)
    step_only(dxh, jnp.zeros((N_WORLDS, 1))).qpos.block_until_ready()
    n_host = 200
    t0 = time.perf_counter()
    resets_host = 0
    for _ in range(n_host):
        dxh = step_only(dxh, jnp.asarray(rng.uniform(-1, 1, (N_WORLDS, 1))))
        q = np.array(dxh.qpos)                         # copy to the host
        dn = (np.abs(q[:, 1]) > 0.4) | (np.abs(q[:, 0]) > 1.5)
        if dn.any():
            q[dn] = 0.05 * rng.standard_normal((dn.sum(), m.nq))
            v = np.array(dxh.qvel)
            v[dn] = 0
            dxh = dxh.replace(qpos=jnp.asarray(q), qvel=jnp.asarray(v))
            resets_host += int(dn.sum())
    t_host = (time.perf_counter() - t0) / n_host

    print("=== 1,024 cart-poles, random pushes, 2,000 steps of 10 ms ===")
    print(f"episodes ended: {int(done.sum())} ({done.sum() / N_WORLDS:.1f} per world);"
          f" length {lens.min():.2f}-{lens.max():.2f} s, median {np.median(lens):.2f} s")
    print(f"most worlds reset in a step: {int(done.sum(axis=1).max())} of {N_WORLDS};"
          f" steps with no reset at all: {int((done.sum(axis=1) == 0).sum())}")
    print(f"on the device: compile {t_compile:.1f} s, then {t_dev * 1e3:.2f} ms per step"
          f" for all 1,024 worlds (done + reset included)")
    print(f"via the host:  {t_host * 1e3:.2f} ms per step ({t_host / t_dev:.1f}x slower"
          f" here; a GPU waits for every copy)")

    fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.1))
    ax[0].hist(lens, bins=40, color="tab:green")
    ax[0].set(xlabel="episode length [s]", ylabel="episodes",
              title=f"{int(done.sum())} episodes, every world on its own clock")
    w = np.arange(40)
    tt, ww = np.nonzero(done[:, :40])
    ax[1].plot(tt * m.opt.timestep, ww, "|", ms=6, color="tab:orange")
    ax[1].set(xlabel="time [s]", ylabel="world (first 40)",
              title="When each world was reset", xlim=(0, N_STEPS * m.opt.timestep))
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "auto_reset.png", dpi=150)
    print(f"Saved {OUT / 'auto_reset.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
