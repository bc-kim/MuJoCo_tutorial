"""Lecture 7, slides 5-6: JAX in three ideas, jit, vmap and grad.

  jit   compile a Python function; the first call compiles, later calls run
  vmap  turn a function for one item into one for a whole batch
  grad  get a function that returns the derivative of the original

The slide's example is the energy of one pendulum (unit mass and length).
vmap makes it work on 4,096 pendulums; later, mjx.step takes its place.

On native Windows JAX runs on the CPU only (no CUDA wheels). The code is the
same on a GPU: on Linux or WSL2 with `pip install "jax[cuda12]"` (or cuda13),
jax.devices() lists the GPU and every array below lives there.

Run:   python 01_jax_basics.py
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

print(f"JAX {jax.__version__}, devices: {jax.devices()}")
print("(Windows: CPU only. Linux/WSL2 with jax[cuda12] shows a CudaDevice.)")


# --------------------------------------------------------------------------
# 1. The slide's code (slide 6)
# --------------------------------------------------------------------------
def energy(q, v):                      # one pendulum, unit mass and length
    return 0.5 * v**2 - 9.81 * jnp.cos(q)


fast = jax.jit(jax.vmap(energy))       # a batch, compiled
q, v = jnp.linspace(0, 1, 4096), jnp.zeros(4096)
print("\n=== Slide 6 ===")
print(fast(q, v).shape)                # (4096,)

dE_dq = jax.grad(energy)(0.3, 0.0)     # derivative with respect to q
print(f"dE/dq at q = 0.3: {dE_dq:.6f}   (by hand: 9.81 sin(0.3) = "
      f"{9.81 * np.sin(0.3):.6f})")

# grad differentiates with respect to the first argument by default.
# argnums picks others: here dE/dv = v.
dE_dv = jax.grad(energy, argnums=1)(0.3, 2.0)
print(f"dE/dv at v = 2.0: {dE_dv:.6f}   (by hand: v = 2.0)")

# --------------------------------------------------------------------------
# 2. jit: the first call compiles, later calls just run (slide 5)
# --------------------------------------------------------------------------
print("\n=== jit: compile once, run many times ===")
fast2 = jax.jit(jax.vmap(energy))      # a fresh function: nothing compiled yet
for call in range(3):
    t0 = time.perf_counter()
    # JAX runs asynchronously: block_until_ready waits for the result, so
    # the timer measures the work and not just the dispatch.
    fast2(q, v).block_until_ready()
    print(f"call {call}: {(time.perf_counter() - t0) * 1e3:8.3f} ms")
print("The first call includes compilation (tracing + XLA).")

# A new array shape means a new compile (slide 18, 'Recompiling every call').
t0 = time.perf_counter()
fast2(q[:100], v[:100]).block_until_ready()
print(f"new shape (100,): {(time.perf_counter() - t0) * 1e3:8.3f} ms  "
      "<- compiled again")

# --------------------------------------------------------------------------
# 3. vmap adds the batch dimension from outside
# --------------------------------------------------------------------------
print("\n=== vmap vs a Python loop ===")
loop = np.array([energy(qi, vi) for qi, vi in zip(q[:5], v[:5])])
print("Python loop (5 items):", loop)
print("vmap       (5 items):", np.asarray(fast(q, v)[:5]))

# in_axes says which arguments are batched. None = shared by all items.
# This is how mjx.step is batched on slide 8: model shared, data batched.
energy_g = lambda q, v, g: 0.5 * v**2 - g * jnp.cos(q)     # noqa: E731
shared_g = jax.vmap(energy_g, in_axes=(0, 0, None))
print("Moon gravity, shared by the batch:", shared_g(q[:3], v[:3], 1.62))

# --------------------------------------------------------------------------
# 4. grad + vmap: derivatives for the whole batch in one call
# --------------------------------------------------------------------------
dE_dq_batch = jax.jit(jax.vmap(jax.grad(energy)))(q, v)
err = np.max(np.abs(np.asarray(dE_dq_batch) - 9.81 * np.sin(np.asarray(q))))
print(f"\nBatched grad, 4096 values, max error vs 9.81 sin(q): {err:.2e}")
print("(float32: JAX's default precision, the same as MJX and Warp; slide 4)")

# --------------------------------------------------------------------------
# 5. The price: functional style (slide 5)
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
# (slide 8), while MuJoCo's mjData and MuJoCo Warp change in place.
