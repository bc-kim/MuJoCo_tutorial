"""Lecture 5, slide 7: IK near singular poses, and how damping helps.

The live demo from the speaker notes: ask the IK for a target beyond the
arm's reach. The arm must stretch out, which is a singular pose (J loses
rank), so the undamped step grows without bound.

Compared (position-only DLS from slide 6, starting at the home pose):
  lambda = 0              the pseudo-inverse
  lambda = 0.05           the starting value suggested on slide 5
  lambda = 0.2            heavier damping
  adaptive                lambda raised only when the smallest singular value
                          of J gets small (slide 7, row 3)
  lambda = 0.05 + cap     each joint step capped at 0.1 rad (slide 7, bottom)

  1. Target beyond reach: does the arm whip around, or stretch and stop?
  2. Target just inside reach: the price of damping (slower convergence).
  3. A posture term in the null space (slide 7, bottom).

Run:   python 03_singularity.py           (saves a plot to outputs/)
       python 03_singularity.py --show    (also opens the plot window)
"""

import argparse

import matplotlib
import mujoco
import numpy as np

from panda_scene import HOME, OUT, load_model, reset_home

m = load_model()
d = mujoco.MjData(m)
ee = m.site("tcp").id
LO, HI = m.jnt_range[:7, 0], m.jnt_range[:7, 1]   # arm joints are 0..6

VARIANTS = {
    "lambda = 0": dict(lam=0.0),
    "lambda = 0.05": dict(lam=0.05),
    "lambda = 0.2": dict(lam=0.2),
    "adaptive (0 ... 0.2)": dict(adaptive=True),
    "lambda = 0.05 + cap 0.1 rad": dict(lam=0.05, cap=0.1),
}


def dls_ik(target, lam=0.05, adaptive=False, cap=None, posture=0.0,
           iters=200, q_start=HOME, tol=0.0):
    """Position-only DLS IK; returns a history dict.

    adaptive: lambda = lam_max * sqrt(1 - (s_min / eps)^2) when s_min < eps,
              else 0, with eps = lam_max = 0.2 (a common rule, e.g. in
              Chiaverini, Siciliano and Egeland 1994).
    cap:      maximum norm of dq per iteration [rad].
    posture:  gain of a null-space term pulling q toward HOME.
    tol:      stop when the error is below tol (0: run all iterations).
    """
    reset_home(m, d)
    d.qpos[:7] = q_start
    J = np.zeros((3, m.nv))
    hist = {"err": [], "move": [], "smin": []}
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        e = target - d.site_xpos[ee]
        if np.linalg.norm(e) < tol:
            break
        mujoco.mj_jacSite(m, d, J, None, ee)
        Ja = J[:, :7]                                 # arm columns only
        s_min = np.linalg.svd(Ja, compute_uv=False)[-1]
        if adaptive:
            eps = lam_max = 0.2
            lam = lam_max * np.sqrt(max(0.0, 1 - (s_min / eps) ** 2))
        A = Ja @ Ja.T + lam**2 * np.eye(3)
        dq = Ja.T @ np.linalg.solve(A, e)
        if posture > 0:
            # Null-space projector N = I - J^+ J: motions in N do not move
            # the hand (to first order), so they can serve a second goal.
            N = np.eye(7) - Ja.T @ np.linalg.solve(A, Ja)
            dq += N @ (posture * (HOME - d.qpos[:7]))
        if cap is not None and np.linalg.norm(dq) > cap:
            dq *= cap / np.linalg.norm(dq)
        q_old = d.qpos[:7].copy()
        d.qpos[:7] = np.clip(d.qpos[:7] + dq, LO, HI)  # hinge joints: plain +
        hist["err"].append(np.linalg.norm(e))
        hist["move"].append(np.linalg.norm(d.qpos[:7] - q_old))  # real move
        hist["smin"].append(s_min)
    mujoco.mj_forward(m, d)
    hist["final"] = np.linalg.norm(target - d.site_xpos[ee])
    return {k: np.array(v) for k, v in hist.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    # 1. Target beyond reach
    # ----------------------------------------------------------------------
    target = np.array([1.2, 0.0, 0.4])
    print(f"=== 1. Target {target}: about 0.25 m beyond the arm's reach ===")
    print(f"{'variant':28} {'largest':>8} {'mean step':>10} {'final':>8}"
          f"   verdict")
    print(f"{'':28} {'step':>8} {'last 50':>10} {'error':>8}")
    print(f"{'':28} {'[rad]':>8} {'[rad]':>10} {'[m]':>8}")
    runs = {}
    for name, kw in VARIANTS.items():
        h = dls_ik(target, **kw)
        runs[name] = h
        settled = h["move"][-50:].mean() < 1e-3
        print(f"{name:28} {h['move'].max():8.3f} {h['move'][-50:].mean():10.4f}"
              f" {h['final']:8.4f}   "
              f"{'stretched and stopped' if settled else 'keeps jumping'}")
    print("Damping bounds the step, but the bound is |e| / (2 lambda): with a")
    print("target 25 cm away, lambda = 0.05 still allows 2.5 rad jumps. Here")
    print("lambda = 0.2 or the adaptive rule is needed to make the arm stop.")
    print("A step cap alone limits the size of the jumps but they continue.")

    # ----------------------------------------------------------------------
    # 2. Target just inside reach: damping is slower
    # ----------------------------------------------------------------------
    target2 = np.array([0.94, 0.0, 0.4])
    print(f"\n=== 2. Target {target2}: just inside reach ===")
    print(f"{'variant':28} {'iterations to 0.1 mm':>21} "
          f"{'error after 10 iterations [mm]':>31}")
    for name in ["lambda = 0", "lambda = 0.05", "lambda = 0.2",
                 "adaptive (0 ... 0.2)"]:
        h = dls_ik(target2, tol=1e-4, **VARIANTS[name])
        h10 = dls_ik(target2, iters=10, **VARIANTS[name])
        print(f"{name:28} {len(h['err']):21d} {h10['final'] * 1e3:31.3f}")
    print("Large damping is smooth but slow: with a fixed iteration budget it")
    print("misses the target slightly, as the slide's table says.")

    # ----------------------------------------------------------------------
    # 3. Null-space posture term on a reachable target
    # ----------------------------------------------------------------------
    print("\n=== 3. Posture term in the null space ===")
    target3 = np.array([0.45, 0.20, 0.25])
    q_twisted = HOME + np.array([0.0, 0.0, 0.8, 0.0, 0.8, 0.0, 0.0])
    print("Start from a twisted pose (joints 3 and 5 turned by 0.8 rad).")
    for gain in [0.0, 0.1]:
        h = dls_ik(target3, lam=0.05, posture=gain, cap=0.2, iters=300,
                   q_start=q_twisted)
        dist = np.linalg.norm(d.qpos[:7] - HOME)
        print(f"posture gain {gain:.1f}: error {h['final'] * 1e3:6.3f} mm, "
              f"|q - q_home| = {dist:.3f} rad")
    print("Both reach the target; the posture term also untwists the arm,")
    print("using the redundant 7th degree of freedom.")

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, h in runs.items():
        axes[0].plot(h["err"], label=name)
        axes[1].semilogy(h["move"] + 1e-6, label=name)
        axes[2].semilogy(h["smin"] + 1e-6, label=name)
    axes[0].set(xlabel="iteration", ylabel="position error [m]",
                title="Target beyond reach: error")
    axes[1].set(xlabel="iteration", ylabel="joint motion per iteration [rad]",
                title="Step size (large = arm whips around)")
    axes[2].set(xlabel="iteration", ylabel="smallest singular value of J",
                title="Closeness to the singularity (small = close)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    png = OUT / "singularity.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
