"""Lecture 7, slide 12: what the first call costs, and how to pay it once.

The first call of jit(vmap(mjx.step)) took 8 s on slide 13, a step after
that a few milliseconds. The first call does three things (JAX's
ahead-of-time API shows them separately):

  trace     run the Python code of mjx.step once with tracers (slide 11)
  lower     turn the recorded operations into XLA's program format
  compile   XLA optimizes and compiles it for the device

JAX can keep compiled programs on disk (the persistent compilation cache):
a second Python process with the same model, shapes and JAX version loads
the program instead of compiling it.

Test: Playground's Go1 (the slide-14 model), 256 worlds, each measurement
in a fresh Python process:
  no cache        trace, lower, compile, first step
  cache, cold     same, and the program is written to outputs/jax_cache/
  cache, warm     the next process finds it there

Printed: the table. Saved: outputs/compile_cost.png. Then the plot window.

Run:   python 16_compile_cost.py
       python 16_compile_cost.py --no-window   (terminal + PNG only)
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "outputs"
BATCH = 256


def child(cache_dir):
    """One measurement in a fresh process; prints one JSON line."""
    import jax
    if cache_dir:
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    mjx_env.ensure_menagerie_exists()
    from go1 import load_go1_mjx
    m = load_go1_mjx()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mx, dx = mjx.put_model(m), mjx.put_data(m, d)
    batch = jax.vmap(lambda _: dx)(jax.numpy.arange(BATCH))
    step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
    t = [time.perf_counter()]
    traced = step.trace(mx, batch)
    t.append(time.perf_counter())
    lowered = traced.lower()
    t.append(time.perf_counter())
    compiled = lowered.compile()
    t.append(time.perf_counter())
    out = compiled(mx, batch)
    out.qpos.block_until_ready()
    t.append(time.perf_counter())
    t0 = time.perf_counter()
    for _ in range(20):
        out = compiled(mx, out)
    out.qpos.block_until_ready()
    t_step = (time.perf_counter() - t0) / 20
    print(json.dumps({"trace": t[1] - t[0], "lower": t[2] - t[1],
                      "compile": t[3] - t[2], "first": t[4] - t[3],
                      "step": t_step}))


def run_child(cache_dir):
    r = subprocess.run([sys.executable, __file__, "--child", cache_dir or ""],
                       capture_output=True, text=True, cwd=HERE)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(line[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--child", default=None)
    args = parser.parse_args()
    if args.child is not None:
        child(args.child or None)
        return
    import matplotlib
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    cache = OUT / "jax_cache"
    shutil.rmtree(cache, ignore_errors=True)

    rows = [("no cache", run_child(None)),
            ("cache, cold (writes it)", run_child(str(cache))),
            ("cache, warm (reads it)", run_child(str(cache)))]
    size = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file())
    print(f"=== First call of jit(vmap(mjx.step)), Go1, {BATCH} worlds, fresh process each ===")
    print(f"{'':26} {'trace':>7} {'lower':>7} {'compile':>8} {'1st step':>9} {'later step':>11}")
    for name, r in rows:
        print(f"{name:26} {r['trace']:6.2f}s {r['lower']:6.2f}s {r['compile']:7.2f}s"
              f" {r['first'] * 1e3:7.1f}ms {r['step'] * 1e3:9.1f}ms")
    print(f"cache on disk: {size / 1e6:.1f} MB in {cache.name}/")
    print("Tracing and lowering run Python every time; only XLA's compile is saved.")
    print("The cache key includes the shapes, the model's static fields, the JAX"
          " version and the device: change any of them and it compiles again.")

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    names = [n for n, _ in rows][::-1]
    left = [0.0] * 3
    for part, col in (("trace", "#5B8BD0"), ("lower", "#C08A10"), ("compile", "#C0392B")):
        vals = [r[part] for _, r in rows][::-1]
        ax.barh(names, vals, left=left, color=col, label=part)
        left = [a + b for a, b in zip(left, vals)]
    ax.set(xlabel="seconds before the first step can run")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "compile_cost.png", dpi=150)
    print(f"Saved {OUT / 'compile_cost.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
