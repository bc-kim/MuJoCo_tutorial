"""Lecture 5, slide 17: the weld is a constraint, solved in stage 5.

Slide 16 pulls the hand onto a mocap body with a weld. A weld is an
equality constraint: it adds 6 rows (3 position, 3 rotation) to the same
constraint problem that holds the contacts, stage 5 of mj_step (Lecture 3,
slides 12-13). Like a contact, it is soft: its solref sets how fast a
violation is corrected (Lecture 3, slide 37), so the hand lags behind a
moving target.

  solref="timeconst dampratio"   default 0.02 s, 1 (critically damped)

Experiments on the mocap scene of slide 16 (hand welded onto the target):
  1. The rows: how many constraint rows the weld adds, next to contacts.
  2. Step: the target jumps 5 cm; how long until the hand is within 1 mm?
  3. Lag against speed: the target circles (10 cm radius) at 5 speeds,
     for timeconst 0.005 s (the stiffest MuJoCo allows at h = 2 ms is
     2 h = 0.004 s), 0.02 s (default) and 0.1 s.

Printed: the tables. Saved: outputs/weld_softness.png.
Then a MuJoCo viewer: the target circles; the red line is the lag.
  Space pause, Right arrow one step while paused, Backspace restart,
  1-3 timeconst 0.005 / 0.02 / 0.1 s, Up / Down arrow circle faster / slower.

Run:   python 12_weld_softness.py
       python 12_weld_softness.py --no-window   (terminal + PNG only)
macOS: mjpython 12_weld_softness.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import HERE, OUT, PANDA_DIR, reset_home

TIMECONSTS = (0.005, 0.02, 0.1)        # s; 0.02 is MuJoCo's default
PERIODS = (8.0, 4.0, 2.0, 1.0, 0.5)    # s per circle of radius 0.1 m
RADIUS = 0.1


def load(timeconst=0.02):
    text = (HERE / "mocap_scene.xml").read_text()
    text = text.replace("PANDA_DIR", PANDA_DIR.as_posix())
    text = text.replace('relpose="0 0 0 1 0 0 0"',
                        f'relpose="0 0 0 1 0 0 0" solref="{timeconst} 1"')
    return mujoco.MjModel.from_xml_string(text)


def start(m, d):
    reset_home(m, d)
    hand = m.body("hand").id
    d.mocap_pos[0] = d.xpos[hand]
    d.mocap_quat[0] = d.xquat[hand]
    return hand


def step(m, d):
    d.ctrl[:7] = d.qpos[:7]      # servos follow instead of fighting the weld
    mujoco.mj_step(m, d)


def rows_report():
    m = load()
    d = mujoco.MjData(m)
    start(m, d)
    for _ in range(50):
        step(m, d)
    kinds = {mujoco.mjtConstraint.mjCNSTR_EQUALITY: "equality (the weld)",
             mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT: "joint limits",
             mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF: "dof friction",
             mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC: "contacts (elliptic)",
             mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL: "contacts (pyramidal)"}
    print("=== 1. The constraint rows of stage 5, at t = 0.1 s ===")
    print(f"total rows nefc = {d.nefc}, contacts ncon = {d.ncon}")
    for k, name in kinds.items():
        sel = d.efc_type == k
        if not np.any(sel):
            continue
        if k == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            for eq in np.unique(d.efc_id[sel]):
                n = int(np.sum(sel & (d.efc_id == eq)))
                kind = mujoco.mjtEq(m.eq_type[eq]).name[5:].lower()
                print(f"  equality {m.eq(eq).name or '(unnamed)'} ({kind}): {n} rows")
        else:
            print(f"  {name:22}: {int(np.sum(sel))} rows")
    print("The weld is solved together with every contact, by the same solver.")


def step_response(timeconst):
    m = load(timeconst)
    d = mujoco.MjData(m)
    hand = start(m, d)
    p0 = d.mocap_pos[0].copy()
    d.mocap_pos[0] = p0 + [0.05, 0, 0]
    ts, gaps = [], []
    while d.time < 1.0:
        step(m, d)
        ts.append(d.time)
        gaps.append(np.linalg.norm(d.xpos[hand] - d.mocap_pos[0]))
    ts, gaps = np.array(ts), np.array(gaps)
    above = np.flatnonzero(gaps > 1e-3)
    t_settle = ts[above[-1] + 1] if len(above) and above[-1] + 1 < len(ts) else np.nan
    return ts, gaps, t_settle


def circle_lag(timeconst, period):
    m = load(timeconst)
    d = mujoco.MjData(m)
    hand = start(m, d)
    c = d.mocap_pos[0].copy()
    w = 2 * np.pi / period
    errs = []
    while d.time < 2 * period:
        d.mocap_pos[0] = c + RADIUS * np.array([np.cos(w * d.time) - 1,
                                                np.sin(w * d.time), 0])
        step(m, d)
        if d.time > period:
            errs.append(np.linalg.norm(d.xpos[hand] - d.mocap_pos[0]))
    return np.mean(errs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    rows_report()

    print("\n=== 2. Step: the target jumps 5 cm ===")
    steps = {}
    for tc in TIMECONSTS:
        ts, gaps, t_settle = step_response(tc)
        steps[tc] = (ts, gaps)
        when = (f"hand within 1 mm of the target after {t_settle * 1e3:4.0f} ms"
                if np.isfinite(t_settle) else "hand never within 1 mm in 1 s")
        print(f"timeconst {tc:5.3f} s: {when}; gap at 1 s {gaps[-1] * 1e3:.2f} mm")

    print("\n=== 3. Mean lag [mm], target on a 10 cm circle ===")
    speeds = [RADIUS * 2 * np.pi / p for p in PERIODS]
    print(f"{'timeconst':>10} " + " ".join(f"{s:7.2f}" for s in speeds)
          + "   <- target speed [m/s]")
    lags = {}
    for tc in TIMECONSTS:
        lags[tc] = [circle_lag(tc, p) * 1e3 for p in PERIODS]
        print(f"{tc:9.3f}s " + " ".join(f"{v:7.1f}" for v in lags[tc]))
    tc0 = TIMECONSTS[1]
    print(f"\nAt the default timeconst the lag grows about linearly with speed:"
          f" {lags[tc0][0]:.1f} mm at {speeds[0]:.2f} m/s,"
          f" {lags[tc0][-1]:.1f} mm at {speeds[-1]:.2f} m/s.")
    print(f"lag / speed ~ {lags[tc0][2] / 1e3 / speeds[2] * 1e3:.0f} ms at"
          f" {speeds[2]:.2f} m/s: of the order of the time constant.")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for tc in TIMECONSTS:
        ts, gaps = steps[tc]
        ax[0].plot(ts * 1e3, gaps * 1e3, label=f"timeconst {tc} s")
        ax[1].plot(speeds, lags[tc], "o-", label=f"timeconst {tc} s")
    ax[0].axhline(1, color="0.5", ls=":", lw=1)
    ax[0].set(xlabel="time after the jump [ms]", ylabel="hand-target gap [mm]",
              title="Target jumps 5 cm", xlim=(0, 1000))
    ax[1].set(xlabel="target speed [m/s]", ylabel="mean lag [mm]",
              title="Target on a 10 cm circle")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "weld_softness.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'weld_softness.png'}")

    if not args.no_window:
        show_viewer()


def show_viewer():
    import mujoco.viewer

    st = {"tc": 1, "period": 2.0}
    models = [load(tc) for tc in TIMECONSTS]
    datas = [mujoco.MjData(mm) for mm in models]
    keys = viz.Keys({viz.key(str(i + 1)): (lambda i=i: st.update(tc=i, new=True))
                     for i in range(3)} |
                    {265: lambda: st.update(period=max(0.5, st["period"] / 2)),
                     264: lambda: st.update(period=min(8.0, st["period"] * 2))})
    m, d = models[st["tc"]], datas[st["tc"]]

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.45, 0.0, 0.4]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.4, 140, -25

        def restart():
            mm, dd = models[st["tc"]], datas[st["tc"]]
            st["hand"] = start(mm, dd)
            st["c"] = dd.mocap_pos[0].copy()
            st["lag"] = []

        with v.lock():
            restart()
        while v.is_running():
            t0 = time.perf_counter()
            if st.pop("new", False):
                # The viewer is bound to one model; the three models only
                # differ in solref, so copy the weld setting into it.
                m.eq_solref[0] = models[st["tc"]].eq_solref[0]
                with v.lock():
                    st["c"] = d.mocap_pos[0].copy()
            if keys.take_reset():
                with v.lock():
                    restart()
            with v.lock():
                n = (0 if keys.paused else 10) + keys.take_single()
                for _ in range(n):
                    w = 2 * np.pi / st["period"]
                    d.mocap_pos[0] = st["c"] + RADIUS * np.array(
                        [np.cos(w * d.time) - 1, np.sin(w * d.time), 0])
                    step(m, d)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                viz.add_line(scn, d.xpos[st["hand"]], d.mocap_pos[0], 4,
                             (1, 0.2, 0.2, 1))
            v.sync()
            lag = np.linalg.norm(d.xpos[st["hand"]] - d.mocap_pos[0]) * 1e3
            viz.overlay(v, [
                ("topleft", "weld solref timeconst\ntarget speed\nlag now",
                 f"{m.eq_solref[0][0]:.3f} s\n"
                 f"{RADIUS * 2 * np.pi / st['period']:.2f} m/s\n{lag:.1f} mm"),
                ("bottomleft", *viz.help_panel(
                    "PAUSED" if keys.paused else "running",
                    [("Space, Right", "pause, one step"),
                     ("Backspace", "restart"),
                     ("1-3", "timeconst 0.005 / 0.02 / 0.1 s"),
                     ("Up / Down", "faster / slower circle"),
                     ("red line", "hand-target lag")]))])
            viz.pace(t0, 0.02)


if __name__ == "__main__":
    main()
