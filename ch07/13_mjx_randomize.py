"""Lecture 7, slide 15: every world different, one compiled step.

Domain randomization (Lecture 6, slides 23-26) on a GPU: instead of one
model per environment, the model itself gets a batch dimension for the
fields you randomize, and vmap maps over them together with the data.

    frictions = jax.vmap(lambda mu: mx.geom_friction.at[box, 0].set(mu))(mus)
    mx_batch = mx.tree_replace({"geom_friction": frictions})   # one row per world
    in_axes = jax.tree.map(lambda _: None, mx)        # everything shared
    in_axes = in_axes.tree_replace({"geom_friction": 0})  # ... except this
    step = jax.jit(jax.vmap(mjx.step, in_axes=(in_axes, 0)))

Test: 256 worlds, a 10 cm, 1 kg box sliding on the floor at 2 m/s, with
the box's friction drawn from U(0.2, 1.0) in each world (the floor has 0.1,
and MuJoCo uses the larger of the two, Lecture 6, slide 24). Coulomb
friction stops it after d = v0^2 / (2 mu g). At high friction the box can
instead tip forward onto its next face (a rigid cube tips at mu = 1).

Printed: the compile and step times and the fit. Saved:
outputs/mjx_randomize.png (slide distance against mu, all 256 worlds).
Then the plot window.

Run:   python 13_mjx_randomize.py
       python 13_mjx_randomize.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
N_WORLDS, V0, T_END = 256, 2.0, 1.5

XML = """
<mujoco model="sliding box">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.1 0.005 0.0001"/>
    <body name="box" pos="0 0 0.05">
      <freejoint/>
      <geom name="box" type="box" size="0.05 0.05 0.05" mass="1"
            friction="0.5 0.005 0.0001"/>
    </body>
  </worldbody>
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
    d = mujoco.MjData(m)
    d.qvel[0] = V0
    box = m.geom("box").id
    mx = mjx.put_model(m)
    dx = mjx.put_data(m, d)

    # one friction coefficient per world: a batched model field
    mus = jax.random.uniform(jax.random.PRNGKey(0), (N_WORLDS,), minval=0.2,
                             maxval=1.0)
    frictions = jax.vmap(lambda mu: mx.geom_friction.at[box, 0].set(mu))(mus)
    mx_batch = mx.tree_replace({"geom_friction": frictions})   # (256, ngeom, 3)
    in_axes = jax.tree.map(lambda _: None, mx)
    in_axes = in_axes.tree_replace({"geom_friction": 0})
    dx_batch = jax.vmap(lambda _: dx)(mus)            # same start everywhere

    n = int(round(T_END / m.opt.timestep))
    step = jax.vmap(mjx.step, in_axes=(in_axes, 0))

    @jax.jit
    def run(mxb, dxb):
        def body(dxb, _):
            return step(mxb, dxb), None
        dxb, _ = jax.lax.scan(body, dxb, None, length=n)
        return dxb

    t0 = time.perf_counter()
    run.lower(mx_batch, dx_batch).compile()
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = run(mx_batch, dx_batch)
    out.qpos.block_until_ready()
    t_run = time.perf_counter() - t0

    dist = np.asarray(out.qpos[:, 0])
    mu = np.asarray(mus)
    g = 9.81
    d_coulomb = V0**2 / (2 * mu * g)
    ratio = d_coulomb / dist            # = effective mu / mu
    print("=== 256 worlds, each with its own box friction, one compiled program ===")
    print(f"model field geom_friction: shared shape {mx.geom_friction.shape},"
          f" batched shape {mx_batch.geom_friction.shape}")
    print(f"compile {t_compile:.1f} s; {n} steps x {N_WORLDS} worlds in"
          f" {t_run:.2f} s -> {n * N_WORLDS / t_run:,.0f} world-steps/s (this CPU)")
    print(f"slide distance: {dist.min():.3f} m (mu {mu[np.argmin(dist)]:.2f}) to"
          f" {dist.max():.3f} m (mu {mu[np.argmax(dist)]:.2f})")
    ok = mu < 0.75
    print(f"Coulomb v0^2/(2 mu g) / simulated distance, mu < 0.75: mean"
          f" {ratio[ok].mean():.3f}, range {ratio[ok].min():.3f}-{ratio[ok].max():.3f}")
    quat = np.asarray(out.qpos[:, 3:7])
    tilt = np.degrees(2 * np.arccos(np.clip(np.abs(quat[:, 0]), 0, 1)))
    dev = np.abs(ratio - 1) > 0.05
    print(f"worlds more than 5 % off Coulomb: {int(dev.sum())}, all with mu >="
          f" {mu[dev].min():.2f}; their final rotation {tilt[dev].min():.0f}-{tilt[dev].max():.0f} deg"
          f" (the others: {tilt[~dev].max():.1f} deg max)")
    still = np.abs(np.asarray(out.qvel[:, 0])).max()
    print(f"largest remaining speed after {T_END} s: {still:.2e} m/s (all stopped)")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    order = np.argsort(mu)
    ax.plot(mu, dist, "o", ms=3.5, label="MJX, one dot per world (256)")
    ax.plot(mu[order], d_coulomb[order], "k-", lw=1.5,
            label="Coulomb: v0² / (2 μ g)")
    ax.set(xlabel="box friction μ in that world", ylabel="slide distance [m]",
           title="One compiled step, 256 different frictions")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "mjx_randomize.png", dpi=150)
    print(f"Saved {OUT / 'mjx_randomize.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
