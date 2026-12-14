"""Lecture 5, slides 13, 15, 17 and 20: sampling-based MPC (predictive sampling).

MJPC is a C++ application built from source and is not available here, so
this is a small Python version of its simplest planner, predictive sampling
(Howell et al. 2022), on the Panda: move the hand to a target.

Every control step (50 Hz):
  1. Measure   read the state of the real simulation
  2. Imagine   roll out the nominal plan + N noisy copies of it over the
               horizon with mujoco.rollout (C++, multi-threaded), on a
               planning model with a coarser time step (10 ms, slide 14)
  3. Act       keep the cheapest plan, apply its first action, shift it

The plan: arm joint targets (ctrl of the position actuators) at a few knots,
linearly interpolated in time (a first-order spline).

Cost (slide 17):  J = sum over t of  sum_i  w_i * n_i(r_i)
  hand - target position   w = 1      smooth-abs norm sqrt(r^2 + p^2) - p
  control effort           w = 0.01   quadratic; for position actuators we
                                      use u - q (how hard the servo pushes)
  joint velocity           w = 0.001  quadratic

Experiments, as in slide 20 (the same task each time):
  baseline, raise the effort weight, lower the task weight, shorten the
  horizon, fewer samples, and a push on the hand.

Run:   python 09_predictive_sampling.py           (table, plot, MP4)
       python 09_predictive_sampling.py --show    (also opens the plot)
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np
from mujoco import rollout

from panda_scene import HOME, OPEN, OUT, load_model, make_camera, reset_home, \
    save_video

TARGET = np.array([0.35, 0.35, 0.45])   # hand goal, left of and above the box
T_END = 4.0                              # seconds of real simulation
CTRL_DT = 0.02                           # replanning period: 50 Hz
PUSH = dict(t0=2.5, t1=2.7, force=[0.0, -150.0, 0.0])   # N on the hand


def add_sensors(spec):
    """Sensors the cost needs, read from rollouts as sensordata."""
    spec.add_sensor(name="tcp_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tcp")


class PredictiveSampling:
    def __init__(self, m_plan, n_samples=32, horizon=0.5, n_knots=4,
                 sigma=0.05, w_task=1.0, w_effort=0.01, w_vel=0.001,
                 nthread=8, seed=0):
        self.m = m_plan
        self.N, self.H, self.K, self.sigma = n_samples, horizon, n_knots, sigma
        self.w = (w_task, w_effort, w_vel)
        self.nstep = max(1, int(round(horizon / m_plan.opt.timestep)))
        self.datas = [mujoco.MjData(m_plan) for _ in range(nthread)]
        self.rng = np.random.default_rng(seed)
        self.knots = None                 # (K, 7) arm joint targets
        self.t_knots = None               # times of the knots
        self.lo = m_plan.actuator_ctrlrange[:7, 0]
        self.hi = m_plan.actuator_ctrlrange[:7, 1]
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nq, self.nv = m_plan.nq, m_plan.nv

    def plan_values(self, knots, t_knots, t):
        """Evaluate the piecewise-linear plan(s) at times t."""
        # knots: (..., K, 7) -> (..., len(t), 7)
        idx = np.clip(np.searchsorted(t_knots, t) - 1, 0, self.K - 2)
        s = np.clip((t - t_knots[idx]) / (t_knots[idx + 1] - t_knots[idx]),
                    0, 1)[:, None]
        return (1 - s) * knots[..., idx, :] + s * knots[..., idx + 1, :]

    def cost(self, state, sens, ctrl, target):
        """Total cost of each rollout, shape (N + 1,)."""
        w_task, w_effort, w_vel = self.w
        qpos = state[:, :, 1:1 + self.nq]                 # state[0] is time
        qvel = state[:, :, 1 + self.nq:1 + self.nq + self.nv]
        r_task = np.linalg.norm(sens[:, :, 0:3] - target, axis=-1)
        p = 0.02                                          # smooth-abs width
        task = np.sqrt(r_task**2 + p**2) - p
        effort = np.sum((ctrl[:, :, :7] - qpos[:, :, :7]) ** 2, axis=-1)
        vel = np.sum(qvel[:, :, :7] ** 2, axis=-1)
        per_step = w_task * task + w_effort * effort + w_vel * vel
        return per_step.sum(axis=1) * self.m.opt.timestep

    def action(self, d, target):
        """One MPC cycle from the real state d. Returns the arm ctrl."""
        t_now = d.time
        t_new = t_now + np.linspace(0, self.H, self.K)
        if self.knots is None:
            self.knots = np.tile(d.qpos[:7], (self.K, 1))
        else:
            # Shift: re-sample the old nominal plan at the new knot times
            # (times past its end repeat its last value).
            self.knots = self.plan_values(self.knots, self.t_knots, t_new)
        self.t_knots = t_new

        # 1. Measure.
        x0 = np.zeros(mujoco.mj_stateSize(self.m, self.spec))
        mujoco.mj_getState(self.m, d, x0, self.spec)
        x0[0] = 0.0                                       # rollouts from t=0
        # 2. Imagine: candidate 0 is the nominal plan itself.
        noise = self.sigma * self.rng.standard_normal((self.N, self.K, 7))
        cands = np.concatenate([self.knots[None], self.knots[None] + noise])
        cands = np.clip(cands, self.lo, self.hi)
        t_roll = np.arange(self.nstep) * self.m.opt.timestep
        ctrl = np.empty((self.N + 1, self.nstep, self.m.nu))
        ctrl[:, :, :7] = self.plan_values(cands, t_new - t_now, t_roll)
        ctrl[:, :, 7] = OPEN
        state, sens = rollout.rollout(self.m, self.datas,
                                      np.tile(x0, (self.N + 1, 1)), ctrl)
        costs = self.cost(state, sens, ctrl, target)
        # 3. Act: keep the cheapest, apply its first action.
        best = int(np.argmin(costs))
        self.knots = cands[best]
        self.last_cost, self.last_best = costs[best], best
        return self.knots[0]


def run(label, m_real, m_plan, record=None, push=False, **planner_kw):
    """Closed-loop run. Returns a dict of time series."""
    d = mujoco.MjData(m_real)
    reset_home(m_real, d)
    mpc = PredictiveSampling(m_plan, **planner_kw)
    ee = m_real.site("tcp").id
    hand = m_real.body("hand").id
    log = {"t": [], "err": [], "speed": [], "plan_ms": []}
    n_sub = int(round(CTRL_DT / m_real.opt.timestep))
    while d.time < T_END:
        t0 = time.perf_counter()
        u = mpc.action(d, TARGET)
        log["plan_ms"].append((time.perf_counter() - t0) * 1e3)
        d.ctrl[:7] = u
        d.ctrl[7] = OPEN
        for _ in range(n_sub):
            d.xfrc_applied[hand, :3] = (PUSH["force"] if push and
                                        PUSH["t0"] <= d.time < PUSH["t1"]
                                        else 0.0)
            mujoco.mj_step(m_real, d)
            if record is not None:
                record(d)
        log["t"].append(d.time)
        log["err"].append(np.linalg.norm(d.site_xpos[ee] - TARGET))
        log["speed"].append(np.linalg.norm(d.qvel[:7]))
    log = {k: np.array(v) for k, v in log.items()}
    log["label"] = label
    return log


def metrics(log):
    err, t = log["err"], log["t"]
    reached = np.flatnonzero(err < 0.02)
    return {
        "t_reach": t[reached[0]] if len(reached) else np.nan,
        "final": err[t > T_END - 0.5].mean(),              # last 0.5 s
        "jerk": np.abs(np.diff(log["speed"])).mean(),
        "plan_ms": np.median(log["plan_ms"]),
    }


SEEDS = (0, 1, 2)     # sampling is random: average over a few seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    m_real = load_model(edit=add_sensors)                 # h = 2 ms
    m_plan = load_model(edit=add_sensors, timestep=0.01)  # coarser planner

    # The rows of slide 20, one change at a time.
    experiments = [
        ("baseline", {}),
        ("effort weight 0.01 -> 10", dict(w_effort=10.0)),
        ("task weight 1 -> 0.01", dict(w_task=0.01)),
        ("horizon 0.5 s -> 0.1 s", dict(horizon=0.1)),
        ("samples 32 -> 2", dict(n_samples=2)),
    ]
    d0 = mujoco.MjData(m_real)
    reset_home(m_real, d0)
    dist0 = np.linalg.norm(TARGET - d0.site_xpos[m_real.site("tcp").id])
    print(f"Target {TARGET}, {dist0 * 1e3:.0f} mm from the hand at the start."
          f" Mean of {len(SEEDS)} random seeds.")
    print(f"{'experiment':26} {'reached 2 cm':>14} {'final error':>12} "
          f"{'jerkiness':>10} {'plan time':>10}")
    print(f"{'':26} {'(runs, mean s)':>14} {'[mm]':>12} {'[rad/s]':>10} "
          f"{'[ms]':>10}")
    logs = []
    for label, kw in experiments:
        res = []
        for seed in SEEDS:
            log = run(label, m_real, m_plan, seed=seed, **kw)
            res.append(metrics(log))
            if seed == SEEDS[0]:
                logs.append(log)
        t_r = np.array([r["t_reach"] for r in res])
        n_ok = int(np.sum(~np.isnan(t_r)))
        reach = f"{n_ok}/{len(SEEDS)}, " + (f"{np.nanmean(t_r):.2f}"
                                             if n_ok else "  - ")
        print(f"{label:26} {reach:>14} "
              f"{np.mean([r['final'] for r in res]) * 1e3:12.1f} "
              f"{np.mean([r['jerk'] for r in res]):10.3f} "
              f"{np.mean([r['plan_ms'] for r in res]):10.1f}")

    # Push: the baseline planner, with a 150 N shove on the hand at t = 2.5 s.
    frames, fps = [], 30
    renderer = mujoco.Renderer(m_real, height=480, width=640)
    cam = make_camera(lookat=(0.4, 0.15, 0.35), distance=1.6, azimuth=120)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True

    def record(d):
        if len(frames) < d.time * fps:
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frames.append(renderer.render())

    log = run("baseline + push (150 N, 0.2 s)", m_real, m_plan, record=record,
              push=True)
    renderer.close()
    logs.append(log)
    err, t = log["err"], log["t"]
    after = t >= PUSH["t0"]
    back = np.flatnonzero((err < 0.02) & (t > PUSH["t1"]))
    print(f"\nPush of {abs(PUSH['force'][1]):.0f} N for "
          f"{PUSH['t1'] - PUSH['t0']:.1f} s at t = {PUSH['t0']} s: the hand is "
          f"knocked {err[after].max() * 1e3:.0f} mm off the target and is back "
          f"within 20 mm after {t[back[0]] - PUSH['t0']:.2f} s.")
    print("No retraining: the next replanning cycle starts from the new state.")
    print("\njerkiness: mean change of joint speed between control steps.")
    print("plan time: wall time per MPC cycle with 8 threads (shared machine,")
    print("so noisy). It must stay below 20 ms for 50 Hz in real time.")

    video = OUT / "predictive_sampling_push.mp4"
    save_video(video, frames, fps)
    print(f"\nSaved {video}")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for log in logs:
        ax.plot(log["t"], log["err"] * 100, label=log["label"])
    ax.axvspan(PUSH["t0"], PUSH["t1"], color="0.85", lw=0)
    ax.text(PUSH["t0"], 1, " push", fontsize=8)
    ax.set(xlabel="time [s]", ylabel="hand-target distance [cm]",
           title="Predictive sampling on the Panda: effect of weights, "
                 "horizon and samples", ylim=(0, None))
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = OUT / "predictive_sampling.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
