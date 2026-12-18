"""Lecture 7, slide 11: inside jit, Python sees tracers, not numbers.

jax.jit runs your Python function once with placeholders ("tracers") that
stand for arrays of a given shape and dtype, records the operations, and
compiles the record. So Python itself never sees the values. Three things
follow, each measured here on a small "reset the world if it fell" rule:

  1. An `if` on an array value fails under jit: the tracer has no value.
     jnp.where (both branches, then select) or lax.cond work, and both are
     fine under vmap, where every world takes its own branch.
  2. A Python value marked static (static_argnums) is baked into the
     program: every new value compiles again.
  3. A Python loop inside jit is unrolled: 1,000 iterations compile into
     1,000 copies. lax.fori_loop (or lax.scan) compiles the body once.

MJX steps are written in this style (slides 13-14), and Playground's
auto-reset (slide 25) is rule 1 applied to whole worlds.

Printed: the results. Saved: outputs/jit_control_flow.png (compile time
against loop length, Python loop vs fori_loop). Then the plot window.

Run:   python 12_jit_control_flow.py
       python 12_jit_control_flow.py --no-window   (terminal + PNG only)
"""

import argparse
import time
from pathlib import Path

import matplotlib

HERE = Path(__file__).parent
OUT = HERE / "outputs"

H_FALL = 0.15          # torso height [m] below which a Go1 counts as fallen
H_HOME = 0.28          # standing torso height [m]


def timed(fn, *args, repeat=1):
    t0 = time.perf_counter()
    for _ in range(repeat):
        out = fn(*args)
    if hasattr(out, "block_until_ready"):
        out.block_until_ready()
    return out, (time.perf_counter() - t0) / repeat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    import jax.numpy as jnp
    from jax import lax

    OUT.mkdir(exist_ok=True)
    print(f"JAX {jax.__version__} on {jax.devices()[0].platform}")

    # ------------------------------------------------------------ 1. if
    def reset_python(h):
        if h < H_FALL:                       # Python if on an array value
            return jnp.asarray(H_HOME)
        return h

    def reset_where(h):
        return jnp.where(h < H_FALL, H_HOME, h)   # both branches, then select

    def reset_cond(h):
        return lax.cond(h < H_FALL, lambda x: jnp.asarray(H_HOME, x.dtype),
                        lambda x: x, h)

    print("\n=== 1. An `if` on a value inside jit ===")
    print(f"plain Python, h = 0.10: {float(reset_python(jnp.asarray(0.10))):.2f}")
    try:
        jax.jit(reset_python)(jnp.asarray(0.10))
        print("jit(reset_python): ran (unexpected)")
    except Exception as e:                   # TracerBoolConversionError
        print(f"jit(reset_python): {type(e).__name__}")
    h = jnp.linspace(0.05, 0.35, 4096)       # torso heights of 4,096 worlds
    for name, f in (("where", reset_where), ("cond", reset_cond)):
        g = jax.jit(jax.vmap(f))
        out, t_first = timed(g, h)
        _, t_next = timed(g, h, repeat=200)
        print(f"jit(vmap(reset_{name})) on 4,096 worlds: "
              f"{int(jnp.sum(out == H_HOME))} reset, first call {t_first * 1e3:.1f} ms,"
              f" then {t_next * 1e6:.0f} us")

    # ------------------------------------------------------------ 2. static
    print("\n=== 2. A static Python value is baked into the program ===")

    def reset_thresh(h, h_fall):
        return jnp.where(h < h_fall, H_HOME, h)
    g = jax.jit(reset_thresh, static_argnums=1)
    for thr in (0.15, 0.20, 0.15, 0.25):
        _, t = timed(g, h, thr)
        print(f"h_fall = {thr:.2f} (static): call took {t * 1e3:7.2f} ms")
    print("new value -> compile again; a repeated value is cached."
          " Pass it as an array instead and nothing recompiles:")
    g2 = jax.jit(reset_thresh)
    for thr in (0.15, 0.20, 0.25):
        _, t = timed(g2, h, jnp.asarray(thr))
        print(f"h_fall = {thr:.2f} (array):  call took {t * 1e3:7.2f} ms")

    # ------------------------------------------------------------ 3. loops
    print("\n=== 3. A Python loop inside jit is unrolled ===")

    def body(x):
        return 0.99 * x + 0.01 * jnp.sin(x)  # stands for one physics step

    def run_python(x, n):
        for _ in range(n):
            x = body(x)
        return x

    def run_fori(x, n):
        return lax.fori_loop(0, n, lambda i, y: body(y), x)

    ns = (10, 100, 300, 1000, 3000)
    res = {"python": [], "fori": []}
    x0 = jnp.ones(4096)
    print(f"{'steps':>6} {'Python loop: compile':>22} {'fori_loop: compile':>20}")
    for n in ns:
        row = []
        for name, f in (("python", run_python), ("fori", run_fori)):
            g = jax.jit(f, static_argnums=1)
            t0 = time.perf_counter()
            g.lower(x0, n).compile()         # trace + compile only
            t = time.perf_counter() - t0
            res[name].append(t)
            row.append(t)
        print(f"{n:6d} {row[0]:20.2f} s {row[1]:18.3f} s")
    a = jax.jit(run_python, static_argnums=1)(x0, 300)
    b = jax.jit(run_fori, static_argnums=1)(x0, 300)
    print(f"same result: max difference {float(jnp.max(jnp.abs(a - b))):.1e}")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.loglog(ns, res["python"], "o-", label="Python for loop (unrolled)")
    ax.loglog(ns, res["fori"], "s-", label="lax.fori_loop (body once)")
    ax.set(xlabel="loop length inside jit", ylabel="trace + compile time [s]",
           title="Compile time of a jitted loop")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "jit_control_flow.png", dpi=150)
    print(f"Saved {OUT / 'jit_control_flow.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
