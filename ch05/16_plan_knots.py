"""Lecture 5, slide 29: a plan is a few knots.

Predictive sampling (slide 28, 09_predictive_sampling.py) does not search
over a control value for every time step. Over a 0.5 s horizon at the
planner's 10 ms step that would be 50 steps x 7 joints = 350 numbers per
plan. Instead a plan is a few knots (4 here) and the controls in between
are interpolated: 4 x 7 = 28 numbers. Fewer numbers to search, and the
noise added to them gives smooth plans, not jitter at every step.

Two choices (MJPC offers both as settings of the planner):
  interpolation  zero-order (hold each knot's value) or linear (first order)
  knots          how many: 2, 4 (baseline) or 8

Same task and cost as slide 28: move the hand to a target 412 mm away,
3 random seeds per setting.

Printed: the search size and the table. Saved: outputs/plan_knots.png
(one plan of joint 1: knots, interpolation, and noisy candidates).
Then the matplotlib window shows the plot (no viewer: the planner runs live
in 09_predictive_sampling.py).

Run:   python 16_plan_knots.py
       python 16_plan_knots.py --no-window   (terminal + PNG only)
"""

import argparse
import importlib

import matplotlib
import mujoco
import numpy as np

from panda_scene import OPEN, OUT, load_model, reset_home

ps = importlib.import_module("09_predictive_sampling")


class ZeroOrder(ps.PredictiveSampling):
    """Predictive sampling with zero-order hold between the knots."""

    def plan_values(self, knots, t_knots, t):
        idx = np.clip(np.searchsorted(t_knots, t, side="right") - 1, 0,
                      self.K - 1)
        return knots[..., idx, :]


SETTINGS = [
    ("linear, 4 knots (baseline)", ps.PredictiveSampling, dict(n_knots=4)),
    ("zero-order, 4 knots", ZeroOrder, dict(n_knots=4)),
    ("linear, 2 knots", ps.PredictiveSampling, dict(n_knots=2)),
    ("linear, 8 knots", ps.PredictiveSampling, dict(n_knots=8)),
]


def run_with(cls, m_real, m_plan, seed, **kw):
    """09's run(), with a different planner class."""
    orig = ps.PredictiveSampling
    ps.PredictiveSampling = lambda m, **k: cls(m, **k)
    try:
        return ps.run("x", m_real, m_plan, seed=seed, **kw)
    finally:
        ps.PredictiveSampling = orig


def picture(m_real, m_plan, plt):
    """One plan of joint 1 after 10 cycles: knots, both interpolations,
    and a few of the noisy candidates."""
    d = mujoco.MjData(m_real)
    reset_home(m_real, d)
    mpc = ps.PredictiveSampling(m_plan, seed=0)
    n_sub = int(round(ps.CTRL_DT / m_real.opt.timestep))
    for _ in range(10):
        d.ctrl[:7] = mpc.action(d, ps.TARGET)
        d.ctrl[7] = OPEN
        mujoco.mj_step(m_real, d, n_sub)
    tk = mpc.t_knots - mpc.t_knots[0]
    t = np.linspace(0, mpc.H, 200)
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for k in range(6):
        cand = mpc.knots + mpc.sigma * rng.standard_normal(mpc.knots.shape)
        ax.plot(t, mpc.plan_values(cand[None], tk, t)[0, :, 0], color="0.75",
                lw=1, zorder=1, label="noisy candidates" if k == 0 else None)
    zo = ZeroOrder(m_plan, n_knots=mpc.K)
    ax.step(t, zo.plan_values(mpc.knots[None], tk, t)[0, :, 0], where="post",
            color="tab:purple", lw=2, label="zero-order hold")
    ax.plot(t, mpc.plan_values(mpc.knots[None], tk, t)[0, :, 0],
            color="tab:green", lw=2.5, label="linear (the planner's)")
    ax.plot(tk, mpc.knots[:, 0], "o", ms=9, color="tab:green",
            markeredgecolor="k", zorder=5, label="the 4 knots")
    ax.set(xlabel="time into the plan [s]", ylabel="joint 1 target [rad]",
           title="One plan, joint 1: 4 knots over the 0.5 s horizon")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "plan_knots.png", dpi=150)
    print(f"Saved {OUT / 'plan_knots.png'}")
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    m_real = load_model(edit=ps.add_sensors)
    m_plan = load_model(edit=ps.add_sensors, timestep=0.01)
    nstep = int(round(0.5 / m_plan.opt.timestep))
    print("=== A plan is a few knots ===")
    print(f"every step free: {nstep} steps x 7 joints = {nstep * 7} numbers"
          f" per plan; 4 knots: 4 x 7 = 28; 2 knots: 14; 8 knots: 56")
    print(f"\n{'setting':28} {'reached 2 cm':>14} {'final error':>12}"
          f" {'jerkiness':>10}")
    print(f"{'':28} {'(runs, mean s)':>14} {'[mm]':>12} {'[rad/s]':>10}")
    for label, cls, kw in SETTINGS:
        res = [ps.metrics(run_with(cls, m_real, m_plan, seed, **kw))
               for seed in ps.SEEDS]
        t_r = np.array([r["t_reach"] for r in res])
        ok = int(np.sum(~np.isnan(t_r)))
        reach = f"{ok}/{len(res)}, " + (f"{np.nanmean(t_r):.2f}" if ok else "  - ")
        print(f"{label:28} {reach:>14}"
              f" {np.mean([r['final'] for r in res]) * 1e3:12.1f}"
              f" {np.mean([r['jerk'] for r in res]):10.3f}")
    print("\njerkiness: mean change of joint speed between control steps"
          " (as on slide 33).")
    fig = picture(m_real, m_plan, plt)
    if not args.no_window:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
