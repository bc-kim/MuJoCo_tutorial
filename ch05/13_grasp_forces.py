"""Lecture 5, slides 19 and 20: reading a grasp from the contact forces.

Slide 18 lists the settings that make a grasp hold. Here we look at the
forces themselves, on the baseline pick-and-place of slides 21-22
(06_pick_and_place.py), and then ask when the box slips.

Slide 19. Every step, the contact forces between each finger and the box
are summed in the world frame and split into
    normal      along the closing direction (the squeeze)
    tangential  along the pad (mostly vertical: carrying the weight)
The two tangential forces need not be equal: holding the box with two
fingers is statically indeterminate, so only their sum is fixed (= m g).
A pad can push sideways at most mu x normal (Coulomb, Lecture 3, slide 33),
so tangential / (mu x normal) is the share of the friction cone in use:
below 1 the box sticks, at 1 it slips. The box weighs 0.1 kg x 9.81 = 0.98 N,
so each finger must carry about 0.49 N.

Slide 20. Squeeze and friction together decide hold or drop. The gripper
servo squeezes with kp x 25 mm (the box half-width, slide 18): 1.25 N per
finger for Menagerie's kp = 100 N/m. Two fingers hold the box if
    2 x mu x F_normal >= m g    ->    mu x kp x 0.025 >= 0.98 N
The script runs the pick-and-place on a grid of gripper gains kp and
friction coefficients mu (set on both the pads and the box: MuJoCo uses the
larger of the two geoms' friction, Lecture 6, slide 27) and measures the
slip in the hand while the box is held in the air.

Printed: the force numbers and the grid. Saved: outputs/grasp_forces.png
(slide 19) and outputs/grasp_map.png (slide 20).
Then a MuJoCo viewer: the baseline run replayed with the finger forces as
arrows (green normal, orange tangential) and the friction use per finger.
  Space pause, Right arrow one point while paused, Backspace restart.

Run:   python 13_grasp_forces.py
       python 13_grasp_forces.py --no-window   (terminal + PNGs only)
macOS: mjpython 13_grasp_forces.py
"""

import argparse
import importlib
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import OUT, load_model

pp = importlib.import_module("06_pick_and_place")     # names start with a digit
gs = importlib.import_module("07_grasp_settings")

KPS = (20, 30, 40, 60, 80, 100, 150)        # gripper gain [N/m]
MUS = (0.2, 0.3, 0.4, 0.5, 0.7, 1.0)        # friction coefficient
WEIGHT = 0.1 * 9.81


def finger_force_vectors(m, d, obj="box"):
    """World-frame contact force of the box on each finger, and the closing
    direction (the axis of the finger slide joint). Returns {finger: (F (3,), n (3,))}."""
    box = m.body(obj).id
    out = {}
    n_close = d.xaxis[m.joint("finger_joint1").id].copy()     # closing direction
    for name in ("left_finger", "right_finger"):
        fid = m.body(name).id
        F = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if {b1, b2} != {fid, box}:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            frame = c.frame.reshape(3, 3)            # rows: normal, t1, t2
            f_world = frame.T @ f6[:3]               # force on geom2 from geom1
            F += f_world if b2 == fid else -f_world  # force ON the finger
        out[name] = (F, n_close)
    return out


def split(F, n):
    fn = abs(F @ n)
    ft = np.linalg.norm(F - (F @ n) * n)
    return fn, ft


def baseline_forces():
    m = load_model()
    log = {"t": [], "state": [], "fn": [], "ft": [], "frames": []}
    mu = 1.0

    def on_step(d):
        fv = finger_force_vectors(m, d)
        fn, ft = zip(*(split(*fv[k]) for k in ("left_finger", "right_finger")))
        log["t"].append(d.time)
        log["fn"].append(fn)
        log["ft"].append(ft)
        log["frames"].append((d.qpos.copy(), {k: v[0] for k, v in fv.items()}))

    res = pp.pick_and_place(m, on_step=on_step, verbose=False)
    log["state"] = res["state"]
    log = {k: (np.array(v) if k != "frames" else v) for k, v in log.items()}
    return m, log, res, mu


def report_forces(log, mu):
    hold = log["state"] == "hold"
    fn, ft = log["fn"][hold].mean(0), log["ft"][hold].mean(0)
    use = ft / (mu * np.maximum(fn, 1e-9))
    print("=== Slide 19: the finger forces while the box is held in the air ===")
    print(f"box weight m g = {WEIGHT:.2f} N  ->  about {WEIGHT / 2:.2f} N per finger")
    for i, name in enumerate(("left", "right")):
        print(f"  {name:5} finger: normal {fn[i]:.2f} N, tangential {ft[i]:.2f} N,"
              f" friction use {use[i] * 100:.0f} % of mu x normal (mu = {mu})")
    print(f"  tangential sum {ft.sum():.2f} N  (weight {WEIGHT:.2f} N)")
    lift = log["state"] == "lift"
    use_all = log["ft"] / (mu * np.maximum(log["fn"], 1e-9))
    use_all[log["fn"] < 0.05] = 0
    print(f"  peak friction use during the lift: {use_all[lift].max() * 100:.0f} %"
          f" (the hand accelerates upward, so the fingers carry more than m g)")
    k = int(np.argmax(use))
    print(f"  the weight is not shared equally: the split between the fingers"
          f" is not unique, only the sum ({ft.sum():.2f} N) is fixed")
    print(f"  margin: the busier finger uses {use[k] * 100:.0f} % of its cone, so"
          f" the squeeze could fall to {use[k] * fn[k]:.2f} N before it slips")
    return use_all


def run_grid():
    print("\n=== Slide 20: squeeze x friction, slip while held in the air ===")
    print(f"prediction: hold if mu x kp x 0.025 >= {WEIGHT:.2f} N"
          f"  (kp in N/m)")
    slip = np.zeros((len(MUS), len(KPS)))
    lifted = np.zeros_like(slip)
    for i, mu in enumerate(MUS):
        def edit(spec, mu=mu):
            spec.body("box").first_geom().friction = [mu, 0.005, 0.0001]
        m = load_model(pad_friction=mu, edit=edit)
        for j, kp in enumerate(KPS):
            gs.set_gripper(m, kp, 10, 100)
            log = pp.pick_and_place(m, verbose=False, hold_steps=200)
            hold = log["state"] == "hold"
            z = log["box_z"][hold]
            rel = z - log["tcp_z"][hold]               # box height in the hand
            lifted[i, j] = z.min() - log["z0"]
            slip[i, j] = (rel[0] - rel[-1]) * 1e3      # sink in the hand [mm]
    print(f"{'mu \\ kp':>8} " + " ".join(f"{kp:7d}" for kp in KPS))
    print(f"{'squeeze':>8} " + " ".join(f"{kp * 0.0125:6.2f}N" for kp in KPS)
          + "   <- per finger")
    for i, mu in enumerate(MUS):
        cells = []
        for j, kp in enumerate(KPS):
            if lifted[i, j] < 0.05:
                cells.append("   drop")
            else:
                cells.append(f"{slip[i, j]:7.1f}")
        print(f"{mu:8.1f} " + " ".join(cells))
    print("cells: how far the box sank in the hand during the 2 s hold [mm];"
          " 'drop' = not lifted (it stayed behind or fell).")
    return slip, lifted


def plot(log, use_all, slip, lifted, plt):
    t, st = log["t"], log["state"]
    lift0 = t[st == "lift"][0]
    keep = np.isin(st, ["close", "lift", "hold", "move"]) & (t >= lift0 - 0.5)
    t0 = lift0
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
    for i, (name, c) in enumerate((("left", "tab:green"), ("right", "tab:olive"))):
        ax[0].plot(t[keep] - t0, log["fn"][keep, i], color=c, label=f"normal, {name}")
        ax[0].plot(t[keep] - t0, log["ft"][keep, i], color=c, ls="--",
                   label=f"tangential, {name}")
        ax[1].plot(t[keep] - t0, use_all[keep, i] * 100, color=c, label=name)
    ax[0].axhline(WEIGHT / 2, color="0.4", lw=1, ls=":")
    ax[0].text(-0.45, WEIGHT / 2 + 0.05, "half the weight, 0.49 N", fontsize=8,
               color="0.3")
    ax[1].axhline(100, color="tab:red", lw=1, ls=":")
    ax[1].text(-0.45, 92, "slip at 100 %", fontsize=8, color="tab:red")
    for a in ax:
        for s in ("lift", "hold", "move"):
            sel = st[keep] == s
            if np.any(sel):
                x = t[keep][sel] - t0
                a.axvspan(x[0], x[-1], color="0.93", lw=0, zorder=0)
                if a is ax[0]:
                    a.text(x[0] + 0.05, 2.2, s, fontsize=9, color="0.25")
        a.grid(alpha=0.3)
    ax[0].set(ylabel="force per finger [N]", ylim=(0, 2.5),
              title="Finger forces on the box: lift, hold in the air, move")
    ax[0].legend(fontsize=7, ncol=2, loc="center right")
    ax[1].set(xlabel="time since the lift started [s]",
              ylabel="friction use [%]", ylim=(0, 110))
    ax[1].legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "grasp_forces.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    held = lifted >= 0.05
    from matplotlib.colors import ListedColormap
    ax.imshow(held.astype(float), origin="lower", aspect="auto", vmin=0, vmax=1,
              cmap=ListedColormap(["#F6D5D1", "#2E4E3F"]))
    for i in range(len(MUS)):
        for j in range(len(KPS)):
            txt = f"held\n{slip[i, j]:.1f} mm" if held[i, j] else "drop"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if held[i, j] else "#C0392B")
    kk = np.linspace(KPS[0], KPS[-1], 200)
    mu_line = WEIGHT / (kk * 0.025)
    xj = np.interp(kk, KPS, range(len(KPS)))
    yi = np.interp(mu_line, MUS, range(len(MUS)), left=np.nan, right=np.nan)
    ax.plot(xj, yi, "--", color="#D98C26", lw=2.5)   # prediction: 2 mu F_n = m g
    ax.set_xticks(range(len(KPS)), [f"{k}\n{k * 0.0125:.2f} N" for k in KPS])
    ax.set_yticks(range(len(MUS)), [str(u) for u in MUS])
    ax.set(xlabel="gripper kp [N/m]  /  squeeze per finger",
           ylabel="friction mu (pads and box)",
           title="Held or dropped? Orange dashes: 2 mu F_n = m g")
    fig.tight_layout()
    fig.savefig(OUT / "grasp_map.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'grasp_forces.png'} and {OUT / 'grasp_map.png'}")


def show_viewer(m, log, mu):
    import mujoco.viewer

    d = mujoco.MjData(m)
    st = {"i": 0}
    keys = viz.Keys()
    frames = log["frames"]
    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.45, -0.1, 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.9, 135, -20
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset():
                st["i"] = 0
            n = (0 if keys.paused else 1) + keys.take_single()
            st["i"] = min(st["i"] + n, len(frames) - 1)
            qpos, forces = frames[st["i"]]
            with v.lock():
                d.qpos[:] = qpos
                mujoco.mj_forward(m, d)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                n_close = d.xaxis[m.joint("finger_joint1").id]
                for name, F in forces.items():
                    p = d.xpos[m.body(name).id] + d.xmat[m.body(name).id].reshape(3, 3) @ [0, 0, 0.045]
                    fn = (F @ n_close) * n_close
                    viz.add_arrow(scn, p, p + 0.05 * fn, 0.003, (0.2, 0.9, 0.3, 1))
                    viz.add_arrow(scn, p, p + 0.05 * (F - fn), 0.003, (1.0, 0.55, 0.1, 1))
            v.sync()
            i = st["i"]
            use = log["ft"][i] / (mu * np.maximum(log["fn"][i], 1e-9))
            use[log["fn"][i] < 0.05] = 0
            viz.overlay(v, [
                ("topleft", "state\nnormal L / R\ntangential L / R\nfriction use L / R",
                 f"{log['state'][i]}\n{log['fn'][i][0]:.2f} / {log['fn'][i][1]:.2f} N\n"
                 f"{log['ft'][i][0]:.2f} / {log['ft'][i][1]:.2f} N\n"
                 f"{use[0] * 100:.0f} / {use[1] * 100:.0f} %"),
                ("bottomleft", *viz.help_panel(
                    "PAUSED" if keys.paused else "running",
                    [("Space, Right", "pause, one point (10 ms)"),
                     ("Backspace", "restart"),
                     ("green / orange", "normal / tangential force (5 cm/N)")]))])
            viz.pace(t0, 0.01)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNGs only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    m, log, res, mu = baseline_forces()
    use_all = report_forces(log, mu)
    slip, lifted = run_grid()
    plot(log, use_all, slip, lifted, plt)
    if not args.no_window:
        show_viewer(m, log, mu)


if __name__ == "__main__":
    main()
