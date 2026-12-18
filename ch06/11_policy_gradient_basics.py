"""Lecture 6, slides 9, 11 and 14: the ideas under PPO, on a one-joint arm.

The task: a horizontal one-joint arm (MuJoCo, motor torque) must turn from
0 to 1 rad and stay there; 40 policy steps of 25 ms, reward = -|angle error|.
The policy is as small as possible, so every number can be printed: a
Gaussian whose mean is a linear PD law, a = k_p e + k_d (-w) + noise
(e = 1 - angle, w = joint speed, noise sigma = 0.5 N m). Learning changes
the two numbers (k_p, k_d).

Part 1 (slide 9)  Policy gradient, and why it is noisy. Try actions, score
    each episode, make the actions of good episodes more likely. Three
    estimates of the same gradient from 16 episodes, repeated 200 times:
    (a) the whole return weights every action; (b) only the reward that came
    after an action (causality); (c) that, minus the average for that step
    (a baseline). Same expected direction, very different noise; then 40
    updates of learning with each.
Part 2 (slide 11)  Why the step size must be limited. One batch from a good
    policy, then 1000 small gradient steps on PPO's objective for that batch:
    without a limit the policy runs far from the data it was judged on; the
    batch promises an improvement and fresh episodes show a loss. With PPO's
    clipping (no incentive beyond a ratio of 1 +- 0.2) the steps stop near
    the old policy and the promise holds. Scored on 400 fresh episodes.
Part 3 (slide 14)  Judging an action: Monte Carlo or TD. From the start
    state, 400 episodes: the Monte Carlo target (the reward actually
    collected to the end) against the TD target (one reward + the critic's
    guess for the next state), with a good critic and with a critic that is
    20 % off. GAE (lambda = 0.95, the Stable-Baselines3 default) sits in
    between.

The script prints first; then three matplotlib windows show the gradient
estimates as clouds with the learning curves (slide 9), the promised and
actual gains (slide 11) and the Monte Carlo / TD targets (slide 14). Saved as
outputs/pg_noise.png, pg_step.png and pg_mc_td.png.

Run:   python 11_policy_gradient_basics.py
       python 11_policy_gradient_basics.py --no-window   (terminal and the png only)
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint name="j" type="hinge" axis="0 0 1" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="j" ctrlrange="-3 3" ctrllimited="true"/></actuator>
</mujoco>
"""
STEPS, SUB, GAMMA, SIGMA, TARGET = 40, 5, 0.99, 0.5, 1.0
MODEL = mujoco.MjModel.from_xml_string(XML)
DATA = mujoco.MjData(MODEL)


def features(q, w):
    return np.array([TARGET - q, -w])


def episode(theta, rng):
    """One episode with policy mean theta . phi(s); returns phi, actions, rewards, states."""
    mujoco.mj_resetData(MODEL, DATA)
    phis, acts, rews, states = [], [], [], []
    for _ in range(STEPS):
        q, w = DATA.qpos[0], DATA.qvel[0]
        phi = features(q, w)
        a = phi @ theta + SIGMA * rng.standard_normal()
        DATA.ctrl[0] = a
        for _ in range(SUB):
            mujoco.mj_step(MODEL, DATA)
        phis.append(phi)
        acts.append(a)
        states.append((q, w))
        rews.append(-abs(TARGET - DATA.qpos[0]))
    return np.array(phis), np.array(acts), np.array(rews), states + [(DATA.qpos[0], DATA.qvel[0])]


def batch(theta, n, rng):
    return [episode(theta, rng) for _ in range(n)]


def to_go(r):
    g = np.zeros_like(r)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = r[t] + GAMMA * acc
        g[t] = acc
    return g


def grad_log_pi(theta, phi, a):
    """d log N(a; theta.phi, sigma^2) / d theta, one row per step."""
    return ((a - phi @ theta) / SIGMA ** 2)[:, None] * phi


def gradient(theta, eps, kind):
    """Policy gradient estimate from a batch, three ways."""
    gtg = np.array([to_go(r) for _, _, r, _ in eps])
    base = gtg.mean(axis=0)                       # average reward-to-go for each step
    total = np.zeros(2)
    for (phi, a, r, _), g in zip(eps, gtg):
        gl = grad_log_pi(theta, phi, a)
        if kind == "return":
            w = np.full(STEPS, g[0])              # (a) whole return for every action
        elif kind == "to_go":
            w = g                                 # (b) only what came after
        else:
            w = g - base                          # (c) minus a baseline
        total += (w[:, None] * gl).sum(axis=0)
    return total / len(eps)


def mean_return(theta, rng, n=200):
    return np.mean([to_go(r)[0] for _, _, r, _ in batch(theta, n, rng)])


# --------------------------------------------------------------------------
def part1(rng):
    print("=== Part 1 (slide 9): three estimates of the same policy gradient ===")
    theta0 = np.array([1.0, 0.2])
    print(f"policy: a = k_p e + k_d (-w) + N(0, {SIGMA}^2), start (k_p, k_d) = "
          f"({theta0[0]:.1f}, {theta0[1]:.1f}); 16 episodes per estimate, 200 estimates")
    clouds = {}
    for kind, name in [("return", "(a) whole return"), ("to_go", "(b) reward to go"),
                       ("baseline", "(c) to go - baseline")]:
        rng_k = np.random.default_rng(1)                       # same episodes for all three
        g = np.array([gradient(theta0, batch(theta0, 16, rng_k), kind) for _ in range(200)])
        clouds[kind] = g
        mean = g.mean(axis=0)
        noise = np.sqrt(np.trace(np.cov(g.T)))
        print(f"  {name:22s} mean ({mean[0]:6.2f}, {mean[1]:6.2f})   noise (std) {noise:6.2f}   "
              f"noise / |mean| {noise / np.linalg.norm(mean):4.2f}")
    print("learning: 40 updates, 16 episodes each, the same step size for all three")
    curves = {}
    for kind in ["return", "to_go", "baseline"]:
        rng_k = np.random.default_rng(2)
        theta = theta0.copy()
        rets = [mean_return(theta, np.random.default_rng(99))]
        for it in range(40):
            g = gradient(theta, batch(theta, 16, rng_k), kind)
            theta = theta + 0.02 * g / max(1.0, np.linalg.norm(g) / 25)   # same capped step
            if it % 10 == 9:
                rets.append(mean_return(theta, np.random.default_rng(99)))
        curves[kind] = rets
        print(f"  {kind:9s} return after 0/10/20/30/40 updates: "
              + " ".join(f"{x:6.2f}" for x in rets) + f"   (k_p, k_d) = ({theta[0]:.1f}, {theta[1]:.1f})")
    return clouds, curves


def surrogate_step(theta, eps, adv, clip, lr, epochs):
    """Gradient ascent on the PPO surrogate for one batch; clip=None: no limit."""
    phi = np.concatenate([e[0] for e in eps])
    a = np.concatenate([e[1] for e in eps])
    A = np.concatenate(adv)
    A = (A - A.mean()) / (A.std() + 1e-8)
    logp_old = -0.5 * ((a - phi @ theta) / SIGMA) ** 2
    th = theta.copy()
    for _ in range(epochs):
        logp = -0.5 * ((a - phi @ th) / SIGMA) ** 2
        ratio = np.exp(logp - logp_old)
        dlogp = ((a - phi @ th) / SIGMA ** 2)[:, None] * phi
        if clip is None:
            w = ratio * A
        else:                                   # gradient is zero where the clip is active
            active = ((A > 0) & (ratio > 1 + clip)) | ((A < 0) & (ratio < 1 - clip))
            w = np.where(active, 0.0, ratio * A)
        th = th + lr * (w[:, None] * dlogp).mean(axis=0)
    ratio = np.exp(-0.5 * ((a - phi @ th) / SIGMA) ** 2 - logp_old)
    return th, ratio


def part2(rng):
    print("\n=== Part 2 (slide 11): one batch, many steps on it, with and without a limit ===")
    theta = np.array([8.0, 0.6])                  # a good policy already
    eps = batch(theta, 16, rng)
    gtg = np.array([to_go(r) for _, _, r, _ in eps])
    A = gtg - gtg.mean(axis=0)                    # reward to go - baseline, as in Part 1
    old = mean_return(theta, np.random.default_rng(7), 400)
    print(f"old policy (k_p, k_d) = ({theta[0]:.1f}, {theta[1]:.1f}): return {old:.2f} "
          "(400 fresh episodes); one batch of 16 episodes, 640 actions")
    rows = {}
    for name, clip in [("no limit", None), ("PPO clip 0.2", 0.2)]:
        th, ratio = surrogate_step(theta, eps, list(A), clip, lr=0.1, epochs=1000)
        promised = ((ratio - 1) * A.ravel()).sum() / len(eps)    # what the batch predicts
        new = mean_return(th, np.random.default_rng(7), 400)
        outside = int(((ratio > 1.2) | (ratio < 0.8)).sum())
        rows[name] = (th, new, ratio, promised)
        print(f"  {name:13s} -> (k_p, k_d) = ({th[0]:5.2f}, {th[1]:4.2f}); the batch promised "
              f"{promised:+.2f}, fresh episodes gave {new - old:+.2f}")
        print(f"                  ratio new/old on the batch {ratio.min():.2f} .. {ratio.max():.1f}, "
              f"{outside} of {ratio.size} actions outside 0.8 .. 1.2")
    print("  The batch only shows what happens near the old policy; far from it the "
          "promise is a guess.")
    return old, rows


def part3(rng):
    print("\n=== Part 3 (slide 14): judging the first action, Monte Carlo vs TD ===")
    theta = np.array([4.0, 0.6])
    eps = batch(theta, 400, rng)
    # critic: least-squares fit of the reward-to-go on quadratic features (Monte Carlo fit)
    def vfeat(q, w, t):
        e = TARGET - q
        return np.array([1, e, w, e * e, e * w, w * w, t / STEPS])
    X, y = [], []
    for _, _, r, s in eps:
        g = to_go(r)
        for t in range(STEPS):
            X.append(vfeat(*s[t], t))
            y.append(g[t])
    coef = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]

    def V(q, w, t, scale=1.0):
        return 0.0 if t >= STEPS else scale * vfeat(q, w, t) @ coef

    mc = np.array([to_go(r)[0] for _, _, r, _ in eps])
    v0 = V(0.0, 0.0, 0)
    out = {}
    for scale, label in [(1.0, "good critic"), (0.8, "critic 20 % off")]:
        td = np.array([r[0] + GAMMA * V(*s[1], 1, scale) for _, _, r, s in eps])
        lam = 0.95
        gae = []
        for _, _, r, s in eps:                     # lambda-return of the first step
            vals = np.array([V(*s[t], t, scale) for t in range(STEPS + 1)])
            deltas = r + GAMMA * vals[1:] - vals[:-1]
            adv0 = sum((GAMMA * lam) ** k * deltas[k] for k in range(STEPS))
            gae.append(adv0 + vals[0])
        gae = np.array(gae)
        out[label] = (td, gae)
        print(f"  {label}:")
        print(f"    Monte Carlo target  mean {mc.mean():6.3f}  spread (std) {mc.std():.3f}")
        print(f"    TD target           mean {td.mean():6.3f}  spread (std) {td.std():.3f}   "
              f"bias {td.mean() - mc.mean():+.3f}")
        print(f"    GAE, lambda 0.95    mean {gae.mean():6.3f}  spread (std) {gae.std():.3f}   "
              f"bias {gae.mean() - mc.mean():+.3f}")
    print(f"  (the true value of the start state is the Monte Carlo mean, {mc.mean():.3f}; "
          f"the critic says {v0:.3f})")
    return mc, out


def plot(clouds, curves, step, mc, td_out, show):
    """Three pictures for the slides (8, 10, 13); with show, also one window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"return": "#C0392B", "to_go": "#C08A10", "baseline": "#2E4E3F"}
    names = {"return": "(a) whole return", "to_go": "(b) reward to go",
             "baseline": "(c) to go - baseline"}
    figs = []

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.1), dpi=150)
    for k, g in clouds.items():
        ax[0].scatter(g[:, 0], g[:, 1], s=5, alpha=0.4, color=cols[k], label=names[k])
    ax[0].set(xlabel="gradient for k_p", ylabel="gradient for k_d",
              title="200 estimates, 16 episodes each")
    ax[0].legend(fontsize=7, markerscale=2)
    for k, r in curves.items():
        ax[1].plot([0, 10, 20, 30, 40], r, "o-", color=cols[k], label=names[k])
    ax[1].set(xlabel="updates", ylabel="return (400 episodes)", title="learning, same step size")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    figs.append((fig, "pg_noise.png"))

    old, rows = step
    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=150)
    x = np.arange(len(rows))
    promised = [r[3] for r in rows.values()]
    actual = [r[1] - old for r in rows.values()]
    ax.bar(x - 0.18, promised, 0.36, color="#5B8BD0", label="promised by the batch")
    ax.bar(x + 0.18, actual, 0.36, color="#C08A10", label="fresh episodes")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, list(rows))
    ax.set(ylabel="change in return", title="one batch, 1000 small steps")
    ax.legend(fontsize=7)
    fig.tight_layout()
    figs.append((fig, "pg_step.png"))

    fig, ax = plt.subplots(figsize=(5.2, 3.1), dpi=150)
    td, gae = td_out["good critic"]
    td_bad, _ = td_out["critic 20 % off"]
    bins = np.linspace(mc.min(), mc.max(), 36)
    ax.hist(mc, bins, alpha=0.55, color="#5B8BD0", label="Monte Carlo")
    ax.hist(gae, bins, alpha=0.55, color="#2E4E3F", label="GAE, lambda 0.95")
    for v, c, lab in [(td.mean(), "#C08A10", "TD, good critic"),
                      (td_bad.mean(), "#C0392B", "TD, critic 20 % off")]:
        ax.axvline(v, color=c, lw=2.5, label=lab)
    ax.axvline(mc.mean(), color="k", lw=1, ls="--", label="true value")
    ax.set(xlabel="target for the first step", ylabel="episodes", title="400 episodes from the start")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    figs.append((fig, "pg_mc_td.png"))

    for f, name in figs:
        f.savefig(OUT / name)
        print(f"Saved {OUT / name}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true", help="terminal and png only")
    args = parser.parse_args()
    clouds, curves = part1(np.random.default_rng(0))
    step = part2(np.random.default_rng(5))
    mc, td_out = part3(np.random.default_rng(5))
    plot(clouds, curves, step, mc, td_out, not args.no_window)


if __name__ == "__main__":
    main()
