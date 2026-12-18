"""Lecture 7, slides 17 and 18: jax.grad through mjx.step, and why contact
breaks it.

MJX is written in JAX, so jax.grad can differentiate a whole simulation
with respect to its inputs (slide 10 did it for one formula). MuJoCo Warp
cannot (slide 19).

Slide 17, free flight: a 0.1 kg ball is thrown from (0, 0, 0.5) m and
should be at the target (1.2, 0, 0.8) m after 0.5 s. The loss is the
squared miss distance; jax.grad gives d loss / d (launch velocity) through
250 steps of mjx.step, and plain gradient descent tunes the throw.

Slide 18, contact: the same ball slides along x toward a wall 0.6 m away,
without gravity, for 1 s. Where does it end, as a function of its speed?
  slow   no contact: x(1 s) = v * 1 s, the gradient dx/dv = 1 s
  fast   it bounces back: the faster it comes, the further back it ends,
         dx/dv turns negative
The gradient flips at the speed that just reaches the wall, and after it
the gradient is far steeper than the curve itself: it describes the
stiff soft-contact dynamics of the last step, not where the ball ends. Sampling planners (Lecture 5) and RL do not need gradients.
(With contacts the solver loops in a lax.while_loop, which jax.grad cannot
reverse; forward mode, jax.jacfwd, works and suits a single input.)

Printed: gradients against finite differences, the descent, and the kink.
Saved: outputs/mjx_grad.png. Then the plot window.

Run:   python 15_mjx_grad.py
       python 15_mjx_grad.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"

BALL = """
<mujoco model="ball">
  <option timestep="0.002" gravity="0 0 {g}"/>
  <worldbody>
    {wall}
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom type="sphere" size="0.03" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>"""
WALL = '<geom name="wall" type="box" pos="0.68 0 0.5" size="0.05 0.3 0.3"/>'
TARGET = np.array([1.2, 0.0, 0.8])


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

    # ------------------------------------------------------------ free flight
    m = mujoco.MjModel.from_xml_string(BALL.format(g=-9.81, wall=""))
    mx = mjx.put_model(m)
    dx0 = mjx.put_data(m, mujoco.MjData(m))
    n = 250                                       # 0.5 s at 2 ms

    def final_pos(v):
        dx = dx0.replace(qvel=jnp.concatenate([v, jnp.zeros(3)]))
        dx, _ = jax.lax.scan(lambda d, _: (mjx.step(mx, d), None), dx, None,
                             length=n)
        return dx.qpos[:3]

    def loss(v):
        return jnp.sum((final_pos(v) - TARGET) ** 2)

    grad = jax.jit(jax.value_and_grad(loss))
    v = jnp.array([1.0, 0.0, 1.0])
    t0 = time.perf_counter()
    val, g = grad(v)
    g.block_until_ready()
    t_first = time.perf_counter() - t0
    eps = 1e-3
    fd = np.array([(loss(v + eps * e) - loss(v - eps * e)) / (2 * eps)
                   for e in np.eye(3)])
    print("=== Slide 17: d(miss^2)/d(launch velocity) through 250 mjx.step ===")
    print(f"start v = {np.asarray(v)} m/s: miss {np.sqrt(float(val)) * 1e3:.0f} mm")
    print(f"jax.grad:            {np.asarray(g).round(4)}")
    print(f"finite differences:  {fd.round(4)}   (float32)")
    t0 = time.perf_counter()
    for _ in range(10):
        grad(v)[1].block_until_ready()
    t_grad = (time.perf_counter() - t0) / 10
    fwd = jax.jit(loss)
    fwd(v).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(10):
        fwd(v).block_until_ready()
    t_fwd = (time.perf_counter() - t0) / 10
    print(f"time: loss {t_fwd * 1e3:.1f} ms, loss + gradient {t_grad * 1e3:.1f} ms"
          f" ({t_grad / t_fwd:.1f}x), first call with compile {t_first:.1f} s")
    hist = []
    lr = 0.4
    for it in range(40):
        val, g = grad(v)
        hist.append(np.sqrt(float(val)))
        if hist[-1] < 1e-3:
            break
        v = v - lr * g
    print(f"gradient descent (step 0.4): miss {hist[0] * 1e3:.0f} mm ->"
          f" {hist[-1] * 1e3:.2f} mm after {len(hist) - 1} steps;"
          f" v = {np.asarray(v).round(3)} m/s")
    v_exact = np.array([TARGET[0] / 0.5, 0, (TARGET[2] - 0.5 + 0.5 * 9.81 * 0.25) / 0.5])
    print(f"   by hand (no drag): v = {v_exact.round(3)} m/s")

    # ------------------------------------------------------------ contact
    mw = mujoco.MjModel.from_xml_string(BALL.format(g=0, wall=WALL))
    mwx = mjx.put_model(mw)
    dw0 = mjx.put_data(mw, mujoco.MjData(mw))
    nw = 500                                      # 1 s

    def x_end(speed):
        dx = dw0.replace(qvel=jnp.zeros(6).at[0].set(speed))
        dx, _ = jax.lax.scan(lambda d, _: (mjx.step(mwx, d), None), dx, None,
                             length=nw)
        return dx.qpos[0]

    xf = jax.jit(jax.vmap(x_end))
    # With contacts the constraint solver iterates in a lax.while_loop, which
    # reverse mode (jax.grad) cannot differentiate; forward mode can, and for
    # one input (the speed) it is also the cheaper mode.
    dxdv = jax.jit(jax.vmap(jax.jacfwd(x_end)))
    speeds = jnp.linspace(0.2, 1.4, 121)
    xs, gs = np.asarray(xf(speeds)), np.asarray(dxdv(speeds))
    reach = 0.63 - 0.03                           # wall face minus radius
    print("\n=== Slide 18: a wall 0.6 m away, no gravity, 1 s ===")
    sp = np.asarray(speeds)
    for s in (0.3, 0.5, 0.62, 0.8, 1.1):
        k = int(np.argmin(np.abs(sp - s)))
        lo, hi = int(np.argmin(np.abs(sp - (sp[k] - 0.05)))), int(np.argmin(np.abs(sp - (sp[k] + 0.05))))
        slope = (xs[hi] - xs[lo]) / (sp[hi] - sp[lo])
        print(f"speed {sp[k]:.2f} m/s: ends at x = {xs[k]:.3f} m,"
              f" jax.jacfwd dx/dv = {gs[k]:+.3f} s, slope over +-0.05 m/s = {slope:+.3f} s")
    kink = float(speeds[np.argmax(xs)])
    print(f"the end point is largest at {kink:.2f} m/s (the ball just reaches the"
          f" wall at {reach:.2f} m); the gradient flips sign there")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].semilogy(np.array(hist) * 1e3, "o-")
    ax[0].set(xlabel="gradient-descent step", ylabel="miss distance [mm]",
              title="Free flight: jax.grad tunes the throw")
    ax[0].grid(alpha=0.3, which="both")
    ax[1].plot(speeds, xs, color="tab:blue", lw=2, label="end point x(1 s)")
    for s in (0.4, 0.55, 0.8, 1.1):
        k = int(np.argmin(np.abs(np.asarray(speeds) - s)))
        x0, y0, sl = float(speeds[k]), xs[k], gs[k]
        ax[1].plot([x0 - 0.1, x0 + 0.1], [y0 - 0.1 * sl, y0 + 0.1 * sl],
                   color="tab:red", lw=2, label="gradient (jax.jacfwd)" if s == 0.4 else None)
    ax[1].axvline(kink, color="0.5", ls=":")
    ax[1].text(kink + 0.01, 0.25, " just reaches\n the wall", fontsize=8, color="0.3")
    ax[1].set(xlabel="launch speed [m/s]", ylabel="x after 1 s [m]",
              title="Contact: the gradient flips")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "mjx_grad.png", dpi=150)
    for i, name in enumerate(("mjx_grad_flight.png", "mjx_grad_contact.png")):
        ext = ax[i].get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.dpi_scale_trans.inverted()).padded(0.05)
        fig.savefig(OUT / name, dpi=150, bbox_inches=ext)
    print(f"Saved {OUT / 'mjx_grad.png'} (+ _flight, _contact panels)")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
