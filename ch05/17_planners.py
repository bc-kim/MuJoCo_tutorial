"""Lecture 5, slide 32: three ways to search, compared on the same task.

Slide 31 lists MJPC's planners. They all simulate futures from the current
state; they differ in how they turn the costs into the next plan:

  Predictive sampling   keep the single cheapest candidate (slide 28)
  MPPI-style averaging  weighted average of ALL candidates, weight
                        exp(-(J - J_min) / temperature): cheap ones count most
  Cross-entropy (CEM)   average of the best few candidates (the "elites")
  Gradient / iLQG       use derivatives of the dynamics and cost to improve
                        the plan directly; needs a smooth model (MJPC has
                        them; not reproduced here)

The first three are sampling planners: one call to mujoco.rollout per cycle,
no derivatives, so contact causes no trouble. Same task, cost and budget as
slide 28: 32 noisy candidates + the nominal plan, 0.5 s horizon, 50 Hz,
3 random seeds.

Printed: the table. Saved: outputs/planners.png (hand-target distance over
time, seed 0, one line per planner). Then the plot window.

Run:   python 17_planners.py
       python 17_planners.py --no-window   (terminal + PNG only)
"""

import argparse
import importlib

import matplotlib
import numpy as np

from panda_scene import OUT, load_model

ps = importlib.import_module("09_predictive_sampling")


class SamplingPlanner(ps.PredictiveSampling):
    """09's planner with the last line of a cycle made replaceable.

    action() is the same as in 09_predictive_sampling.py (shift, noisy
    candidates, one mujoco.rollout call, costs), but the new nominal plan
    comes from update(cands, costs) instead of always cands[argmin].
    """

    grip = ps.OPEN                                    # gripper command

    def update(self, cands, costs):
        return cands[int(np.argmin(costs))]          # predictive sampling

    def action(self, d, target):
        t_now = d.time
        t_new = t_now + np.linspace(0, self.H, self.K)
        if self.knots is None:
            self.knots = np.tile(d.qpos[:7], (self.K, 1))
        else:
            self.knots = self.plan_values(self.knots, self.t_knots, t_new)
        self.t_knots = t_new
        x0 = np.zeros(ps.mujoco.mj_stateSize(self.m, self.spec))
        ps.mujoco.mj_getState(self.m, d, x0, self.spec)
        x0[0] = 0.0
        noise = self.sigma * self.rng.standard_normal((self.N, self.K, 7))
        cands = np.clip(np.concatenate([self.knots[None], self.knots[None] + noise]),
                        self.lo, self.hi)
        t_roll = np.arange(self.nstep) * self.m.opt.timestep
        ctrl = np.empty((self.N + 1, self.nstep, self.m.nu))
        ctrl[:, :, :7] = self.plan_values(cands, t_new - t_now, t_roll)
        ctrl[:, :, 7] = self.grip
        state, sens = ps.rollout.rollout(self.m, self.datas,
                                         np.tile(x0, (self.N + 1, 1)), ctrl)
        costs = self.cost(state, sens, ctrl, target)
        self.knots = self.update(cands, costs)           # the only change
        self.last_costs, self.last_sens = costs, sens
        self.last_best = int(np.argmin(costs))
        self.last_cost = costs[self.last_best]
        return self.knots[0]


class Averaging(SamplingPlanner):
    """MPPI-style update: exponentially weighted average of all candidates."""

    def __init__(self, m, temperature=0.1, **kw):
        super().__init__(m, **kw)
        self.temperature = temperature

    def update(self, cands, costs):
        w = np.exp(-(costs - costs.min()) / (self.temperature * (costs.std() + 1e-12)))
        return np.tensordot(w / w.sum(), cands, axes=1)


class CrossEntropy(SamplingPlanner):
    """CEM-style update: mean of the n_elite cheapest candidates."""

    def __init__(self, m, n_elite=4, **kw):
        super().__init__(m, **kw)
        self.n_elite = n_elite

    def update(self, cands, costs):
        return cands[np.argsort(costs)[:self.n_elite]].mean(axis=0)


PLANNERS = [
    ("predictive sampling (keep best)", SamplingPlanner, {}),
    ("MPPI-style average (T = 0.1 std)", Averaging, dict(temperature=0.1)),
    ("MPPI-style average (T = 1 std)", Averaging, dict(temperature=1.0)),
    ("cross-entropy (mean of best 4)", CrossEntropy, dict(n_elite=4)),
]


def run_with(cls, m_real, m_plan, seed, **kw):
    orig = ps.PredictiveSampling
    ps.PredictiveSampling = lambda m, **k: cls(m, **k)
    try:
        return ps.run("x", m_real, m_plan, seed=seed, **kw)
    finally:
        ps.PredictiveSampling = orig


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
    print("=== Three ways to turn 33 simulated futures into the next plan ===")
    print(f"{'planner':34} {'reached 2 cm':>14} {'final error':>12} {'jerkiness':>10}")
    print(f"{'':34} {'(runs, mean s)':>14} {'[mm]':>12} {'[rad/s]':>10}")
    logs = []
    for label, cls, kw in PLANNERS:
        runs = [run_with(cls, m_real, m_plan, seed, **kw) for seed in ps.SEEDS]
        res = [ps.metrics(r) for r in runs]
        logs.append((label, runs[0]))
        t_r = np.array([r["t_reach"] for r in res])
        ok = int(np.sum(~np.isnan(t_r)))
        reach = f"{ok}/{len(res)}, " + (f"{np.nanmean(t_r):.2f}" if ok else "  - ")
        print(f"{label:34} {reach:>14}"
              f" {np.mean([r['final'] for r in res]) * 1e3:12.1f}"
              f" {np.mean([r['jerk'] for r in res]):10.3f}")
    print("\nAll four make one mujoco.rollout call of 33 x 50 steps per cycle:"
          " the cost per cycle is the same, only the update differs.")
    print("Gradient-based planners (MJPC: gradient descent, iLQG) need"
          " derivatives of the dynamics instead; not run here.")

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for label, log in logs:
        ax.plot(log["t"], log["err"] * 100, label=label)
    ax.axhline(2, color="0.5", ls=":", lw=1)
    ax.set(xlabel="time [s]", ylabel="hand-target distance [cm]",
           title="Same budget, different update (seed 0, first 1.5 s)",
           xlim=(0, 1.5), ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "planners.png", dpi=150)
    print(f"Saved {OUT / 'planners.png'}")
    if not args.no_window:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
