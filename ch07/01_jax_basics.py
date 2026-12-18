"""Lecture 7, slides 9-10: JAX in three ideas, jit, vmap and grad.

  jit   compile a Python function; the first call compiles, later calls run
  vmap  turn a function for one item into one for a whole batch
  grad  get a function that returns the derivative of the original

The slide's example is the energy of one pendulum (unit mass and length).
vmap makes it work on 4,096 pendulums; later, mjx.step takes its place.

On native Windows JAX runs on the CPU only (no CUDA wheels). The code is the
same on a GPU: on Linux or WSL2 with `pip install "jax[cuda12]"` (or cuda13),
jax.devices() lists the GPU and every array below lives there.

After the terminal output a matplotlib window shows the same ideas:
  - jit: time per call (the first call compiles; a new shape compiles again)
  - jit vs no jit vs NumPy for batch sizes 1 ... 1,000,000
  - grad: the energy E(q) and dE/dq from jax.grad against 9.81 sin(q)
The figure is also saved to outputs/jax_basics.png.

Run:   python 01_jax_basics.py
       python 01_jax_basics.py --no-window   (terminal + saved plot only)
"""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output and saved plot only, no window")
args = parser.parse_args()
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

print(f"JAX {jax.__version__}, devices: {jax.devices()}")
print("(Windows: CPU only. Linux/WSL2 with jax[cuda12] shows a CudaDevice.)")


# --------------------------------------------------------------------------
# 1. The slide's code (slide 10)
# --------------------------------------------------------------------------
def energy(q, v):                      # one pendulum, unit mass and length
    return 0.5 * v**2 - 9.81 * jnp.cos(q)


fast = jax.jit(jax.vmap(energy))       # a batch, compiled
q, v = jnp.linspace(0, 1, 4096), jnp.zeros(4096)
print("\n=== Slide 10 ===")
print(fast(q, v).shape)                # (4096,)

dE_dq = jax.grad(energy)(0.3, 0.0)     # derivative with respect to q
print(f"dE/dq at q = 0.3: {dE_dq:.6f}   (by hand: 9.81 sin(0.3) = "
      f"{9.81 * np.sin(0.3):.6f})")

# grad differentiates with respect to the first argument by default.
# argnums picks others: here dE/dv = v.
dE_dv = jax.grad(energy, argnums=1)(0.3, 2.0)
print(f"dE/dv at v = 2.0: {dE_dv:.6f}   (by hand: v = 2.0)")

# --------------------------------------------------------------------------
# 2. jit: the first call compiles, later calls just run (slide 9)
# --------------------------------------------------------------------------
print("\n=== jit: compile once, run many times ===")
fast2 = jax.jit(jax.vmap(energy))      # a fresh function: nothing compiled yet
call_ms = []                           # for the plot at the end
for call in range(3):
    t0 = time.perf_counter()
    # JAX runs asynchronously: block_until_ready waits for the result, so
    # the timer measures the work and not just the dispatch.
    fast2(q, v).block_until_ready()
    call_ms.append((time.perf_counter() - t0) * 1e3)
    print(f"call {call}: {call_ms[-1]:8.3f} ms")
print("The first call includes compilation (tracing + XLA).")

# A new array shape means a new compile (slide 34, 'Recompiling every call').
t0 = time.perf_counter()
fast2(q[:100], v[:100]).block_until_ready()
call_ms.append((time.perf_counter() - t0) * 1e3)
print(f"new shape (100,): {call_ms[-1]:8.3f} ms  <- compiled again")

# --------------------------------------------------------------------------
# 3. vmap adds the batch dimension from outside
# --------------------------------------------------------------------------
print("\n=== vmap vs a Python loop ===")
loop = np.array([energy(qi, vi) for qi, vi in zip(q[:5], v[:5])])
print("Python loop (5 items):", loop)
print("vmap       (5 items):", np.asarray(fast(q, v)[:5]))

# in_axes says which arguments are batched. None = shared by all items.
# This is how mjx.step is batched on slide 14: model shared, data batched.
energy_g = lambda q, v, g: 0.5 * v**2 - g * jnp.cos(q)     # noqa: E731
shared_g = jax.vmap(energy_g, in_axes=(0, 0, None))
print("Moon gravity, shared by the batch:", shared_g(q[:3], v[:3], 1.62))

# --------------------------------------------------------------------------
# 4. grad + vmap: derivatives for the whole batch in one call
# --------------------------------------------------------------------------
dE_dq_batch = jax.jit(jax.vmap(jax.grad(energy)))(q, v)
err = np.max(np.abs(np.asarray(dE_dq_batch) - 9.81 * np.sin(np.asarray(q))))
print(f"\nBatched grad, 4096 values, max error vs 9.81 sin(q): {err:.2e}")
print("(float32: JAX's default precision, the same as MJX and Warp; slide 7)")

# --------------------------------------------------------------------------
# 5. The price: functional style (slide 9)
# --------------------------------------------------------------------------
print("\n=== Functional style ===")
x = jnp.zeros(5)
try:
    x[2] = 1.0                         # NumPy style: not allowed in JAX
except TypeError as e:
    print(f"x[2] = 1.0 fails: {type(e).__name__}: {str(e)[:60]}...")
y = x.at[2].set(1.0)                   # returns a NEW array
print(f"x.at[2].set(1.0) -> y = {y},  x is unchanged: {x}")
# mjx.Data works the same way: dx.replace(qpos=...) returns new data
# (slide 14), while MuJoCo's mjData and MuJoCo Warp change in place.


# --------------------------------------------------------------------------
# 6. jit vs no jit vs NumPy, as the batch grows (shown in the window)
# --------------------------------------------------------------------------
def best_ms(fn, *a, repeat=5):
    """Fastest of a few calls, in ms (the first call is a warm-up)."""
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3


def energy_np(q, v):
    return 0.5 * v**2 - 9.81 * np.cos(q)


print("\n=== jit vs no jit, time per call [ms] (warm, best of 5) ===")
print(f"{'batch':>9} {'no jit':>9} {'jit':>9} {'NumPy':>9}")
sizes = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]
slow = jax.vmap(energy)                # every jnp op dispatched one by one
t_nojit, t_jit, t_np = [], [], []
for n in sizes:
    qn, vn = jnp.linspace(0, 1, n), jnp.zeros(n)
    qh, vh = np.asarray(qn), np.asarray(vn)
    t_nojit.append(best_ms(slow, qn, vn))
    t_jit.append(best_ms(fast, qn, vn))   # compiles once per new shape
    t_np.append(best_ms(energy_np, qh, vh))
    print(f"{n:9,d} {t_nojit[-1]:9.3f} {t_jit[-1]:9.3f} {t_np[-1]:9.3f}")
print("Without jit every jnp operation is a separate dispatch; jit fuses the"
      "\nwhole function into one compiled program. Small batches are"
      "\ndominated by call overhead, large ones by the arithmetic.")


# --------------------------------------------------------------------------
# Window: the three ideas as plots
# --------------------------------------------------------------------------
def show_plots(show):
    from vis import setup_matplotlib
    plt = setup_matplotlib(not show)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    labels = ["call 0\n(compile)", "call 1", "call 2", "new shape\n(compile)"]
    colors = ["#d9534f", "#257de0", "#257de0", "#d9534f"]
    bars = ax.bar(labels, call_ms, color=colors)
    ax.set_yscale("log")
    ax.bar_label(bars, fmt="%.2f ms", fontsize=9)
    ax.set(ylabel="time per call [ms] (log)",
           title="jit: compile once, then fast")

    ax = axes[1]
    ax.loglog(sizes, t_nojit, "o-", label="jax.vmap, no jit")
    ax.loglog(sizes, t_jit, "s-", label="jax.jit(jax.vmap(...))")
    ax.loglog(sizes, t_np, "^--", label="NumPy")
    ax.set(xlabel="batch size (pendulums)", ylabel="time per call [ms]",
           title=f"jit vs no jit (JAX on {jax.devices()[0].platform.upper()})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[2]
    qs = jnp.linspace(-np.pi, np.pi, 200)
    e = jax.vmap(energy)(qs, jnp.zeros_like(qs))
    g = jax.vmap(jax.grad(energy))(qs, jnp.zeros_like(qs))
    ax.plot(qs, e, lw=2, label="E(q, v=0)")
    ax.plot(qs, g, lw=2, label="jax.grad(energy)(q)")
    ax.plot(qs[::10], 9.81 * np.sin(np.asarray(qs[::10])), "k.", ms=7,
            label="by hand: 9.81 sin(q)")
    ax.set(xlabel="pendulum angle q [rad]",
           title="grad: exact derivatives, batched with vmap")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    png = OUT / "jax_basics.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if show:
        plt.show()


show_plots(show=not args.no_window)
