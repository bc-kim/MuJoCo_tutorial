"""Lecture 5, slides 11 and 13: IK near singular poses, and how damping helps.

The live demo from the speaker notes: ask the IK for a target beyond the
arm's reach. The arm must stretch out, which is a singular pose (J loses
rank), so the undamped step grows without bound.

Compared (position-only DLS from slide 12, starting at the home pose):
  lambda = 0              the pseudo-inverse
  lambda = 0.05           the default of solve_ik (slide 12)
  lambda = 0.2            heavier damping
  adaptive                lambda raised only when the smallest singular value
                          of J gets small (slide 13, second card)
  lambda = 0.05 + cap     each joint step capped at 0.1 rad (slide 13, third card)

  1. Target beyond reach: does the arm whip around, or stretch and stop?
  2. Target just inside reach: the price of damping (slower convergence).
  3. A posture term in the null space (slide 13, bottom band).

The script prints the tables, saves a plot and the slide-13 video
(outputs/singularity.mp4: lambda = 0 next to lambda = 0.2, one IK iteration
per frame) to outputs/ and then opens two windows:
  1. MuJoCo viewer: the IK iterations animated for one variant at a time
     (keys 1-5), toward the red target. The translucent ellipsoid at the tcp
     is the manipulability ellipsoid of J (axes = singular vectors, radii =
     singular values): it flattens as the arm stretches toward the
     singularity. Plots: the smallest singular value and the joint step per
     iteration, one line per variant you have run.
     Space pause / resume, Right arrow one iteration while paused,
     Backspace restart, 1-5 variant, T target beyond / just inside reach,
     N null-space posture term on/off.
  2. Matplotlib: the saved plot.

Run:   python 03_singularity.py
       python 03_singularity.py --no-window   (terminal + PNG only)
macOS: mjpython 03_singularity.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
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


def dls_step(dd, target, lam=0.05, adaptive=False, cap=None, posture=0.0):
    """One DLS iteration on MjData dd (arm joints only).

    adaptive: lambda = lam_max * sqrt(1 - (s_min / eps)^2) when s_min < eps,
              else 0, with eps = lam_max = 0.2 (a common rule, e.g. in
              Chiaverini, Siciliano and Egeland 1994).
    cap:      maximum norm of dq per iteration [rad].
    posture:  gain of a null-space term pulling q toward HOME.
    Returns (|e| before the step, joint motion, s_min, lambda used, Ja).
    """
    mujoco.mj_forward(m, dd)
    e = target - dd.site_xpos[ee]
    J = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, dd, J, None, ee)
    Ja = J[:, :7]                                     # arm columns only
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
        dq += N @ (posture * (HOME - dd.qpos[:7]))
    if cap is not None and np.linalg.norm(dq) > cap:
        dq *= cap / np.linalg.norm(dq)
    q_old = dd.qpos[:7].copy()
    dd.qpos[:7] = np.clip(dd.qpos[:7] + dq, LO, HI)   # hinge joints: plain +
    move = np.linalg.norm(dd.qpos[:7] - q_old)        # real move
    return np.linalg.norm(e), move, s_min, lam, Ja


def dls_ik(target, lam=0.05, adaptive=False, cap=None, posture=0.0,
           iters=200, q_start=HOME, tol=0.0):
    """Position-only DLS IK from q_start (see dls_step); returns a history
    dict. tol: stop when the error is below tol (0: run all iterations)."""
    reset_home(m, d)
    d.qpos[:7] = q_start
    hist = {"err": [], "move": [], "smin": []}
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        if np.linalg.norm(target - d.site_xpos[ee]) < tol:
            break
        err, move, s_min, _, _ = dls_step(d, target, lam, adaptive, cap,
                                          posture)
        hist["err"].append(err)
        hist["move"].append(move)
        hist["smin"].append(s_min)
    mujoco.mj_forward(m, d)
    hist["final"] = np.linalg.norm(target - d.site_xpos[ee])
    return {k: np.array(v) for k, v in hist.items()}


def singularity_video(target=np.array([1.2, 0.0, 0.4]), iters=120, fps=12):
    """The video on slide 13: DLS iterations toward a target 25 cm beyond
    reach, lambda = 0 (left) and lambda = 0.2 (right); one frame per
    iteration. Saved to outputs/singularity.mp4."""
    import mediapy
    from PIL import Image, ImageDraw
    from panda_scene import make_camera

    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    lanes = []
    for title, kw in [("lambda = 0", dict(lam=0.0)), ("lambda = 0.2", dict(lam=0.2))]:
        dd = mujoco.MjData(m)
        reset_home(m, dd)
        mujoco.mj_forward(m, dd)
        lanes.append(dict(title=title, kw=kw, d=dd, move=0.0, err=np.linalg.norm(target - dd.site_xpos[ee])))
    cam = make_camera(lookat=(0.62, 0.0, 0.42), distance=1.95, azimuth=90, elevation=-6)
    big, mid = viz.font(30, bold=True), viz.font(24)
    frames = []
    with mujoco.Renderer(m, 716, 636) as r:
        for k in range(iters + 1):
            canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
            for i, ln in enumerate(lanes):
                dd = ln["d"]
                if k > 0:
                    ln["err"], ln["move"], *_ = dls_step(dd, target, **ln["kw"])
                mujoco.mj_forward(m, dd)
                r.update_scene(dd, cam)
                viz.add_sphere(r.scene, target, 0.025, (0.9, 0.2, 0.2, 1))
                viz.add_line(r.scene, dd.site_xpos[ee], target, 3, (0.9, 0.2, 0.2, 0.8))
                tile = Image.fromarray(r.render())
                draw = ImageDraw.Draw(tile)
                viz.text(draw, (18, 18), ln["title"], big)
                viz.text(draw, (18, 640), f"iteration {k:3d}   step {ln['move']:.3f} rad", mid)
                viz.text(draw, (18, 690), f"error {np.linalg.norm(target - dd.site_xpos[ee]):.3f} m", mid,
                         fill=(46, 78, 63), anchor="ls")
                canvas.paste(tile, (i * 640 + 2, 2))
            frames.append(np.asarray(canvas))
    frames += [frames[-1]] * fps
    mp4 = OUT / "singularity.mp4"
    import shutil
    if shutil.which("ffmpeg") is None:  # no ffmpeg on PATH: use the copy from pip (imageio-ffmpeg)
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    mediapy.write_video(mp4, frames, fps=fps)
    print(f"Saved {mp4} (red: the target, 25 cm beyond reach)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only, no windows")
    parser.add_argument("--show", action="store_true",
                        help=argparse.SUPPRESS)   # old flag: now the default
    args = parser.parse_args()
    if args.no_window:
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
    # 1b. What lambda does, direction by direction (slide 11)
    # ----------------------------------------------------------------------
    # The DLS step splits along the singular directions of J:
    #   dq = sum_i  s_i / (s_i^2 + lambda^2) * v_i * (u_i . e)
    # lambda = 0 gives 1 / s_i, which blows up when s_i -> 0; with lambda > 0
    # the gain is never more than 1 / (2 lambda) (reached at s_i = lambda).
    print("\n=== 1b. The DLS gain along each singular direction of J ===")
    poses = {}
    reset_home(m, d)
    mujoco.mj_forward(m, d)
    Jh = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, Jh, None, ee)
    poses["home"] = np.linalg.svd(Jh[:, :7], compute_uv=False)
    # Walk toward the far target with lambda = 0.2 and stop at the first pose
    # whose smallest singular value is below 0.05: the arm is nearly straight.
    reset_home(m, d)
    for it in range(200):
        _, _, s_min, _, _ = dls_step(d, target, lam=0.2)
        if s_min < 0.05:
            break
    mujoco.mj_forward(m, d)
    Js = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, Js, None, ee)
    Us, ss, _ = np.linalg.svd(Js[:, :7])
    poses["nearly straight"] = ss
    for k, sv in poses.items():
        print(f"singular values of J, {k:15} pose: {np.round(sv, 4)} m/rad")
    e_far = target - d.site_xpos[ee]
    e_weak = abs(Us[:, -1] @ e_far)
    print(f"nearly straight pose (iteration {it} of the lambda = 0.2 run): error"
          f" {np.linalg.norm(e_far):.3f} m, {e_weak:.3f} m of it along the weakest"
          f" direction (s = {ss[-1]:.4f})")
    print(f"{'lambda':>7} {'gain s/(s^2+lambda^2)':>22} {'joint step for that part':>25}")
    for lam in (0.0, 0.05, 0.2):
        g = ss[-1] / (ss[-1] ** 2 + lam ** 2)
        print(f"{lam:7.2f} {g:16.3g} rad/m {g * e_weak:19.3g} rad"
              f"   (never more than 1/(2 lambda) = "
              f"{'inf' if lam == 0 else f'{1 / (2 * lam):.1f}'} rad/m)")
    sig = np.logspace(-3, 0, 400)
    figg, axg = plt.subplots(figsize=(6.4, 4.0))
    for lam, col in ((0.0, "tab:red"), (0.05, "tab:orange"), (0.2, "tab:green")):
        axg.loglog(sig, sig / (sig ** 2 + lam ** 2), color=col, lw=2.2,
                   label="lambda = 0  (1/s)" if lam == 0 else f"lambda = {lam}")
    for k, sv, ls in (("home", poses["home"][-1], ":"), ("nearly straight", ss[-1], "--")):
        axg.axvline(sv, color="0.35", ls=ls, lw=1.2)
        axg.text(sv * 1.08, 400, f"{k}\nsmallest s = {sv:.3f}", fontsize=8.5, va="top")
    axg.set(xlabel="singular value s of J [m/rad]",
            ylabel="joint step per metre of error [rad/m]",
            title="DLS gain s / (s^2 + lambda^2)", ylim=(0.05, 1500))
    axg.legend(fontsize=9, loc="lower left")
    axg.grid(True, which="both", alpha=0.25)
    figg.tight_layout()
    OUT.mkdir(exist_ok=True)
    figg.savefig(OUT / "dls_gain.png", dpi=150)
    print(f"Saved {OUT / 'dls_gain.png'}")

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
    singularity_video()
    if not args.no_window:
        print("\nOpening the viewer: close it to see the plot.")
        show_viewer()
        plt.show()


# ==========================================================================
# Viewer: the iterations, the manipulability ellipsoid and the step size
# ==========================================================================
VAR_NAMES = list(VARIANTS)
VAR_RGB = [(0.95, 0.3, 0.3), (0.95, 0.65, 0.2), (0.3, 0.9, 0.3),
           (0.3, 0.7, 1.0), (0.8, 0.45, 1.0)]
TARGETS = [("beyond reach", np.array([1.2, 0.0, 0.4])),
           ("just inside reach", np.array([0.94, 0.0, 0.4]))]
ITERS = 200
ITER_DT = (0.4, 0.05)   # wall seconds per shown iteration: slow for the
SLOW_ITERS = 15         # first 15 (the big jumps happen there), then fast
ELLIPSOID_SCALE = 0.15  # metres of radius per (m/rad) of singular value


def show_viewer():
    import mujoco.viewer

    dv = mujoco.MjData(m)
    st = {"var": 0, "tgt": 0, "posture": False, "it": 0, "clock": 0.0,
          "err": 0.0, "move": 0.0, "smin": 0.0, "lam": 0.0, "max_move": 0.0}
    fig_s = viz.make_figure("smallest singular value", "", [0, ITERS],
                            [0, 0.3], [], xformat="%.0f", yformat="%.2f",
                            grid=(3, 3))
    fig_m = viz.make_figure("log10 step [rad] / iter.", "", [0, ITERS],
                            [-4, 1], [(n, c) for n, c in
                                      zip(VAR_NAMES, VAR_RGB)],
                            xformat="%.0f", yformat="%.0f", grid=(3, 3))
    for i, c in enumerate(VAR_RGB):
        fig_s.linergb[i] = c

    def choose(i):
        st["var"] = i
        keys.reset = True

    def other_target():
        st["tgt"] = 1 - st["tgt"]
        viz.clear(fig_s, fig_m)
        keys.reset = True

    def toggle_posture():
        st["posture"] = not st["posture"]
        keys.reset = True

    extra = {viz.key(str(i + 1)): (lambda i=i: choose(i)) for i in range(5)}
    extra[viz.key("T")] = other_target
    extra[viz.key("N")] = toggle_posture
    keys = viz.Keys(extra)

    def restart():
        reset_home(m, dv)
        st.update(it=0, clock=0.0, move=0.0, max_move=0.0)
        fig_s.linepnt[st["var"]] = 0
        fig_m.linepnt[st["var"]] = 0

    def iterate():
        if st["it"] >= ITERS:
            return
        kw = dict(VARIANTS[VAR_NAMES[st["var"]]])
        if st["posture"]:
            kw["posture"] = 0.1
        err, move, s_min, lam, _ = dls_step(dv, TARGETS[st["tgt"]][1], **kw)
        st["it"] += 1
        st.update(err=err, move=move, smin=s_min, lam=lam,
                  max_move=max(st["max_move"], move))
        viz.add_point(fig_s, st["var"], st["it"], s_min)
        viz.add_point(fig_m, st["var"], st["it"],
                      np.log10(max(move, 1e-4)))

    def panel():
        name = VAR_NAMES[st["var"]]
        lam = st["lam"]
        bound = st["err"] / (2 * lam) if lam > 0 else np.inf
        left = ["variant", "target", "iteration", "|e|", "lambda now",
                "step |dq|", "largest step", "bound |e| / 2 lambda",
                "s_min of J"]
        right = [name + (" + posture" if st["posture"] else ""),
                 TARGETS[st["tgt"]][0], f"{st['it']} / {ITERS}",
                 f"{st['err'] * 1e3:.1f} mm", f"{lam:.3f}",
                 f"{st['move']:.3f} rad", f"{st['max_move']:.3f} rad",
                 "none" if np.isinf(bound) else f"{bound:.2f} rad",
                 f"{st['smin']:.4f}"]
        return "\n".join(left), "\n".join(right)

    frame_dt = 1 / 60
    with mujoco.viewer.launch_passive(m, dv, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.55, 0.0, 0.4]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 110, -15
        with v.lock():
            restart()
        while v.is_running():
            frame_start = time.perf_counter()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                if not keys.paused:
                    st["clock"] += frame_dt
                    dt = ITER_DT[st["it"] >= SLOW_ITERS]
                    if st["clock"] >= dt:
                        st["clock"] = 0.0
                        iterate()
                for _ in range(keys.take_single()):
                    iterate()
                mujoco.mj_forward(m, dv)
                tgt = TARGETS[st["tgt"]][1]
                x = dv.site_xpos[ee].copy()
                J = np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, dv, J, None, ee)
                U, S, _ = np.linalg.svd(J[:, :7])
                if np.linalg.det(U) < 0:
                    U[:, 2] *= -1                 # proper rotation matrix
                keys.guard(v)               # undo the viewer's own toggles
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_sphere(scn, tgt, 0.02, (1, 0.2, 0.2, 0.9))
                viz.add_line(scn, x, tgt, 3, (1, 0.3, 0.3, 1))
                viz.add_ellipsoid(scn, x, U, ELLIPSOID_SCALE * S,
                                  (0.3, 0.7, 1.0, 0.35))
                # Direction the hand cannot move in (smallest singular value).
                viz.add_arrow(scn, x, x + 0.15 * U[:, 2], 0.004,
                              (1, 1, 0.2, 0.9))
            v.sync()

            status = ("finished" if st["it"] >= ITERS else
                      "PAUSED" if keys.paused else "running")
            viz.overlay(v, [
                ("topleft", *panel()),
                ("bottomleft", *viz.help_panel(status, [
                    ("Space, Right", "pause, one iteration"),
                    ("Backspace", "restart from home"),
                    ("1-5", "variant (lambda, adaptive, cap)"),
                    ("T", "target beyond / just inside reach"),
                    ("N", "null-space posture term "
                          + ("on" if st["posture"] else "off")),
                ])),
            ], [fig_m, fig_s])
            viz.pace(frame_start, frame_dt)


if __name__ == "__main__":
    main()
