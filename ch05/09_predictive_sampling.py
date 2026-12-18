"""Lecture 5, slides 25, 28, 30, 33 and 38: sampling-based MPC (predictive sampling).

MJPC is a C++ application built from source and is not available here, so
this is a small Python version of its simplest planner, predictive sampling
(Howell et al. 2022), on the Panda: move the hand to a target.

Every control step (50 Hz):
  1. Measure   read the state of the real simulation
  2. Imagine   roll out the nominal plan + N noisy copies of it over the
               horizon with mujoco.rollout (C++, multi-threaded), on a
               planning model with a coarser time step (10 ms, slide 26)
  3. Act       keep the cheapest plan, apply its first action, shift it

The plan: arm joint targets (ctrl of the position actuators) at a few knots,
linearly interpolated in time (a first-order spline).

Cost (slide 33):  J = sum over t of  sum_i  w_i * n_i(r_i)
  hand - target position   w = 1      smooth-abs norm sqrt(r^2 + p^2) - p
  control effort           w = 0.01   quadratic; for position actuators we
                                      use u - q (how hard the servo pushes)
  joint velocity           w = 0.001  quadratic

Experiments, as in slide 38 (the same task each time):
  baseline, raise the effort weight, lower the task weight, shorten the
  horizon, fewer samples, and a push on the hand.

The script prints the table, saves the slide-38 video (the push, with the
imagined tcp paths drawn) and a plot to outputs/ and then opens two windows:
  1. MuJoCo viewer: the planner running live on the Panda. Every control
     step the N + 1 imagined tcp paths of the rollouts are drawn as faint
     lines and the cheapest one in yellow; the green sphere is the target.
     Panels show the planner settings, the best cost and the plan time;
     plots show the hand-target distance and the plan time.
     Space pause / resume, Right arrow one control step (20 ms) while
     paused, Backspace reset the arm, 1-5 switch to the planner of an
     experiment row (live, without reset), P push the hand (150 N, 0.2 s),
     T move the target.
  2. Matplotlib: the saved plot.

Run:   python 09_predictive_sampling.py
       python 09_predictive_sampling.py --speed 0.25  (slow-motion viewer)
       python 09_predictive_sampling.py --no-window   (table, PNG, MP4 only)
macOS: mjpython 09_predictive_sampling.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np
from mujoco import rollout

import viz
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
        self.last_costs = costs               # all N + 1 costs (slide 30)
        self.last_sens = sens                 # imagined tcp paths (viewer)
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
                record(d, mpc)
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


def one_cycle_numbers(m_real, m_plan, plt, cycles=10):
    """Slide 30: what one MPC cycle computes. Candidate 0 is the nominal
    plan; the other 32 are noisy copies. Prints the costs of the first
    cycles and saves outputs/one_cycle.png (the 33 costs of cycle 1, and
    the hand error over the first cycles)."""
    d = mujoco.MjData(m_real)
    reset_home(m_real, d)
    mpc = PredictiveSampling(m_plan, seed=0)
    ee = m_real.site("tcp").id
    n_sub = int(round(CTRL_DT / m_real.opt.timestep))
    print("\n=== One MPC cycle in numbers (baseline planner, seed 0) ===")
    print(f"{'cycle':>5} {'nominal cost':>13} {'cheapest':>9} {'which':>6}"
          f" {'beat the nominal':>17} {'hand error after':>17}")
    errs, first_costs = [np.linalg.norm(TARGET - d.site_xpos[ee])], None
    for c in range(cycles):
        d.ctrl[:7] = mpc.action(d, TARGET)
        d.ctrl[7] = OPEN
        for _ in range(n_sub):
            mujoco.mj_step(m_real, d)
        costs = mpc.last_costs
        if first_costs is None:
            first_costs = costs.copy()
        errs.append(np.linalg.norm(TARGET - d.site_xpos[ee]))
        if c < 5:
            print(f"{c + 1:5d} {costs[0]:13.4f} {costs.min():9.4f}"
                  f" {int(np.argmin(costs)):6d} {int(np.sum(costs[1:] < costs[0])):11d} of"
                  f" {len(costs) - 1} {errs[-1] * 1e3:14.1f} mm")
    print(f"hand error: {errs[0] * 1e3:.0f} mm at the start, {errs[-1] * 1e3:.0f} mm"
          f" after {cycles} cycles ({cycles * CTRL_DT:.1f} s)")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    order = np.argsort(first_costs)
    cols = ["tab:orange" if i == 0 else ("tab:green" if i == order[0] else "0.7")
            for i in order]
    ax[0].bar(range(len(first_costs)), first_costs[order], color=cols)
    ax[0].set(xlabel="the 33 candidate plans, sorted by cost",
              ylabel="cost J over the 0.5 s horizon",
              title="Cycle 1: orange = nominal, green = kept")
    ax[1].plot(np.arange(len(errs)) * CTRL_DT * 1e3, np.array(errs) * 1e3, "o-")
    ax[1].set(xlabel="time [ms] (one cycle = 20 ms)", ylabel="hand error [mm]",
              title="Hand-target distance over the first cycles")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "one_cycle.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'one_cycle.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="table, PNG and MP4 only, no windows")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="speed of the viewer (1 = real time)")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: now the default
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    m_real = load_model(edit=add_sensors)                 # h = 2 ms
    m_plan = load_model(edit=add_sensors, timestep=0.01)  # coarser planner

    # Slide 30: the first cycles of the baseline planner, in numbers.
    one_cycle_numbers(m_real, m_plan, plt)

    # The rows of slide 38, one change at a time.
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
    cam = make_camera(lookat=(0.35, 0.25, 0.42), distance=1.0, azimuth=120, elevation=-22)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True

    def record(d, mpc):
        """One frame: the arm, the target (green) and the planner's imagined
        tcp paths, the best one in yellow, as in the viewer."""
        if len(frames) < d.time * fps:
            renderer.update_scene(d, camera=cam, scene_option=opt)
            scn = renderer.scene
            viz.add_sphere(scn, TARGET, 0.02, (0.2, 1.0, 0.3, 0.9))
            sens = getattr(mpc, "last_sens", None)
            if sens is not None:
                every = max(1, mpc.nstep // 12)
                for k in range(sens.shape[0]):
                    if k != mpc.last_best:
                        viz.add_polyline(scn, sens[k, ::every, 0:3], 2, (0.85, 0.9, 1.0, 0.5))
                viz.add_polyline(scn, sens[mpc.last_best, ::every, 0:3], 5, (1.0, 0.9, 0.1, 1.0))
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
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer(m_real, m_plan, experiments, args.speed)
        plt.show()


# ==========================================================================
# Viewer: the planner live, with its imagined futures
# ==========================================================================
TARGETS = [TARGET, np.array([0.55, 0.15, 0.20]), np.array([0.25, 0.25, 0.70])]


def show_viewer(m_real, m_plan, experiments, speed):
    import mujoco.viewer

    d = mujoco.MjData(m_real)
    ee = m_real.site("tcp").id
    hand = m_real.body("hand").id
    n_sub = int(round(CTRL_DT / m_real.opt.timestep))
    st = {"exp": 0, "tgt": 0, "push_until": -1.0, "plan_ms": []}
    fig_e = viz.make_figure("distance to target [cm]", "", [0, 10],
                            [0, 50], [], yformat="%.0f")
    fig_t = viz.make_figure("plan time [ms]", "", [0, 10], [0, 20], [],
                            yformat="%.0f")
    fig_e.linergb[0] = (0.3, 1.0, 0.4)
    fig_t.linergb[0] = (1.0, 0.8, 0.3)
    scopes = [viz.Scope(fig_e, 10.0), viz.Scope(fig_t, 10.0)]
    mpc = {}

    def new_planner():
        mpc["p"] = PredictiveSampling(m_plan, **experiments[st["exp"]][1])

    def choose(i):
        st["exp"] = i
        st["new"] = True

    def push():
        st["push_until"] = d.time + (PUSH["t1"] - PUSH["t0"])

    def next_target():
        st["tgt"] = (st["tgt"] + 1) % len(TARGETS)

    extra = {viz.key(str(i + 1)): (lambda i=i: choose(i))
             for i in range(len(experiments))}
    extra[viz.key("P")] = push
    extra[viz.key("T")] = next_target
    keys = viz.Keys(extra)

    def restart():
        reset_home(m_real, d)
        new_planner()
        st.update(push_until=-1.0, plan_ms=[], new=False)
        for sc in scopes:
            sc.clear()

    def control_step():
        """One MPC cycle (50 Hz) and 20 ms of physics, as in run()."""
        if st.get("new"):
            st["new"] = False
            new_planner()                 # switch the planner, keep the arm
        tgt = TARGETS[st["tgt"]]
        t0 = time.perf_counter()
        u = mpc["p"].action(d, tgt)
        ms = (time.perf_counter() - t0) * 1e3
        st["plan_ms"] = (st["plan_ms"] + [ms])[-50:]
        d.ctrl[:7] = u
        d.ctrl[7] = OPEN
        for _ in range(n_sub):
            pushing = d.time < st["push_until"]
            d.xfrc_applied[hand, :3] = PUSH["force"] if pushing else 0.0
            mujoco.mj_step(m_real, d)
        scopes[0].add(0, d.time, np.linalg.norm(d.site_xpos[ee] - tgt) * 100)
        scopes[1].add(0, d.time, ms)

    def panel():
        p = mpc["p"]
        tgt = TARGETS[st["tgt"]]
        left = ["experiment", "samples, horizon", "weights task/effort/vel",
                "time", "hand-target distance", "best cost (candidate)",
                "plan time (median)"]
        best = getattr(p, "last_best", 0)
        right = [experiments[st["exp"]][0],
                 f"{p.N} + 1, {p.H:.1f} s ({p.nstep} steps)",
                 " / ".join(f"{w:g}" for w in p.w),
                 f"{d.time:.2f} s",
                 f"{np.linalg.norm(d.site_xpos[ee] - tgt) * 1e3:.0f} mm",
                 f"{getattr(p, 'last_cost', 0.0):.4f}  "
                 f"({'nominal' if best == 0 else f'#{best}'})",
                 f"{np.median(st['plan_ms']) if st['plan_ms'] else 0:.1f} ms"
                 " (budget 20)"]
        return "\n".join(left), "\n".join(right)

    frame_dt = CTRL_DT / speed
    with mujoco.viewer.launch_passive(m_real, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.35, 0.0, 0.35]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 160, -20
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                n = (0 if keys.paused else 1) + keys.take_single()
                for _ in range(n):
                    control_step()
                if n == 0:
                    mujoco.mj_forward(m_real, d)
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                tgt = TARGETS[st["tgt"]]
                viz.add_sphere(scn, tgt, 0.02, (0.2, 1.0, 0.3, 0.8))
                p = mpc["p"]
                sens = getattr(p, "last_sens", None)
                if sens is not None:
                    every = max(1, p.nstep // 12)     # about 12 segments
                    best = p.last_best
                    for k in range(sens.shape[0]):
                        if k != best:
                            pts = sens[k, ::every, 0:3]
                            viz.add_polyline(scn, pts, 2,
                                             (0.8, 0.85, 1.0, 0.4))
                    viz.add_polyline(scn, sens[best, ::every, 0:3], 5,
                                     (1.0, 0.9, 0.1, 1.0))
                if d.time < st["push_until"]:
                    x = d.xpos[hand]
                    f = np.asarray(PUSH["force"]) / 500   # 150 N -> 0.3 m
                    viz.add_arrow(scn, x - f, x, 0.01, (1, 0.2, 0.2, 1))
            v.sync()

            for sc in scopes:
                sc.update()
            status = "PAUSED" if keys.paused else f"running {speed:g}x"
            viz.overlay(v, [
                ("topleft", *panel()),
                ("bottomleft", *viz.help_panel(status, [
                    ("Space, Right", "pause, one control step"),
                    ("Backspace", "reset the arm"),
                    ("1-5", "planner of experiment row 1-5"),
                    ("P, T", "push the hand, move the target"),
                    ("lines", "imagined tcp paths, yellow = best"),
                ])),
            ], [fig_t, fig_e])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
