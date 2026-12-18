"""Lecture 5, slide 9: one IK step in numbers, on a two-link arm.

Slides 7-8 say that IK runs x_dot = J q_dot backwards. Here is one step of
it with every number shown, on the simplest arm: two hinges in a plane
(two_link_arm.xml, links 0.30 m and 0.25 m). A 2-D target and two joints
make J a square 2 x 2 matrix, so the step is just

    dq = J^-1 e,        e = target - tip

J is exact only for small steps, so the tip lands close to the target but
not on it, and we repeat. (Slide 10 replaces J^-1 by damped least squares,
which also works when J is not square or nearly singular.)

The script prints every quantity of each iteration, saves
outputs/ik_one_step.png (the arm after each iteration, the predicted and
the actual tip move) and then opens a MuJoCo viewer:
  the arm from above; earlier iterations as faint ghosts, the target in red,
  the white line is the move J dq predicts, the tip's real path in orange.
  Right arrow   one IK iteration (the viewer starts paused)
  Space         run the iterations one per second
  Backspace     back to the start pose
  T             a new random target

Run:   python 10_ik_one_step.py
       python 10_ik_one_step.py --no-window   (terminal + PNG only)
macOS: mjpython 10_ik_one_step.py
"""

import argparse
import time

import matplotlib
import mujoco
import numpy as np

import viz
from panda_scene import HERE, OUT

Q0 = np.array([0.2, 1.4])            # start pose [rad]
TARGET = np.array([0.40, 0.15])      # hand target in the x-y plane [m]
TOL = 1e-6                           # stop at 0.001 mm

m = mujoco.MjModel.from_xml_path(str(HERE / "two_link_arm.xml"))
d = mujoco.MjData(m)
tip = m.site("tip").id


def tip_xy(q):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    return d.site_xpos[tip][:2].copy()


def jac_xy(q):
    """2 x 2 Jacobian of the tip's x and y with respect to q1, q2."""
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, None, tip)
    return jacp[:2, :]


def ik_iterations(q0, target, max_iter=10):
    """Newton steps dq = J^-1 e. Returns one dict per iteration."""
    q = q0.copy()
    rows = []
    for k in range(max_iter):
        x = tip_xy(q)
        e = target - x
        if np.linalg.norm(e) < TOL:
            break
        J = jac_xy(q)
        dq = np.linalg.solve(J, e)              # exact for a square J
        x_pred = x + J @ dq                     # = target, by construction
        q_new = q + dq
        x_new = tip_xy(q_new)
        rows.append(dict(k=k, q=q.copy(), x=x, e=e, J=J, dq=dq,
                         x_pred=x_pred, q_new=q_new, x_new=x_new,
                         err_new=np.linalg.norm(target - x_new)))
        q = q_new
    return rows


def arm_points(q):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    return np.array([d.xpos[m.body("link1").id][:2],
                     d.xpos[m.body("link2").id][:2], d.site_xpos[tip][:2]])


def report(rows):
    print("=== One IK step in numbers: two-link arm, links 0.30 m and 0.25 m ===")
    print(f"target {TARGET} m, start q = {np.degrees(Q0).round(1)} deg\n")
    r = rows[0]
    print("Iteration 1, every number:")
    print(f"  tip x          = [{r['x'][0]:.4f} {r['x'][1]:.4f}] m")
    print(f"  error e        = target - x = [{r['e'][0]:+.4f} {r['e'][1]:+.4f}] m"
          f"   |e| = {np.linalg.norm(r['e']) * 1e3:.1f} mm")
    print(f"  J (mj_jacSite) = [[{r['J'][0, 0]:+.4f} {r['J'][0, 1]:+.4f}]"
          f"   (m/rad)\n                   [{r['J'][1, 0]:+.4f} {r['J'][1, 1]:+.4f}]]")
    print(f"  dq = J^-1 e    = [{r['dq'][0]:+.4f} {r['dq'][1]:+.4f}] rad"
          f" = {np.degrees(r['dq']).round(1)} deg")
    print(f"  J dq predicts the tip at [{r['x_pred'][0]:.4f} {r['x_pred'][1]:.4f}]"
          f" (exactly the target)")
    print(f"  the real tip lands at    [{r['x_new'][0]:.4f} {r['x_new'][1]:.4f}],"
          f" {r['err_new'] * 1e3:.1f} mm from the target\n")
    print(f"{'iter':>4} {'q1 [deg]':>9} {'q2 [deg]':>9} {'|e| before [mm]':>16}"
          f" {'|dq| [deg]':>11} {'|e| after [mm]':>15}")
    for r in rows:
        print(f"{r['k'] + 1:4d} {np.degrees(r['q'][0]):9.2f} {np.degrees(r['q'][1]):9.2f}"
              f" {np.linalg.norm(r['e']) * 1e3:16.4f}"
              f" {np.degrees(np.linalg.norm(r['dq'])):11.3f} {r['err_new'] * 1e3:15.6f}")
    print("\nEach error is roughly the square of the previous one (in metres):"
          " Newton's method converges quadratically once it is close.")
    print("J is exact only for small steps: the first, large step lands"
          f" {rows[0]['err_new'] * 1e3:.1f} mm off, the next ones much closer.")


def plot(rows, plt):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    n = len(rows) + 1
    poses = [rows[0]["q"]] + [r["q_new"] for r in rows]
    cols = plt.cm.viridis(np.linspace(0.15, 0.85, n))
    for i, q in enumerate(poses[:4]):
        p = arm_points(q)
        lab = "start" if i == 0 else f"after iteration {i}"
        ax.plot(p[:, 0], p[:, 1], "-o", color=cols[i], lw=3 if i else 4,
                alpha=0.55 if i < 3 else 1.0, label=lab, ms=5)
    r = rows[0]
    ax.annotate("", r["x_pred"], r["x"], arrowprops=dict(arrowstyle="->",
                ls="--", color="0.3", lw=1.4))
    ax.text(*(0.5 * (r["x"] + r["x_pred"]) + [0.012, 0.0]), "J dq: predicted",
            fontsize=9, color="0.3")
    path = np.array([tip_xy(r["q"] + s * r["dq"]) for s in np.linspace(0, 1, 30)])
    ax.plot(path[:, 0], path[:, 1], color="tab:orange", lw=2,
            label="tip path of step 1")
    ax.plot(*TARGET, "o", ms=11, color="tab:red", label="target")
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title="Two-link arm: the pose after each IK iteration")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    png = OUT / "ik_one_step.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"Saved {png}")


def show_viewer():
    import mujoco.viewer

    st = {"q": Q0.copy(), "target": TARGET.copy(), "ghosts": [], "path": [],
          "pred": None, "k": 0, "last": 0.0}
    rng = np.random.default_rng(1)
    keys = viz.Keys({viz.key("T"): lambda: st.update(new_target=True)},
                    paused=True)

    def restart():
        st.update(q=Q0.copy(), ghosts=[], path=[], pred=None, k=0)

    def one_iteration():
        q, tgt = st["q"], st["target"]
        x = tip_xy(q)
        e = tgt - x
        if np.linalg.norm(e) < TOL:
            return
        J = jac_xy(q)
        dq = np.linalg.solve(J, e)
        st["ghosts"].append(q.copy())
        st["pred"] = (x, x + J @ dq)
        st["path"] = [tip_xy(q + s * dq) for s in np.linspace(0, 1, 20)]
        st["q"] = q + dq
        st["k"] += 1
        st.update(e=e, J=J, dq=dq)

    with mujoco.viewer.launch_passive(m, d, key_callback=keys,
                                      show_left_ui=False,
                                      show_right_ui=False) as v:
        v.cam.lookat[:] = [0.2, 0.15, 0.0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 90, -89
        while v.is_running():
            t0 = time.perf_counter()
            if keys.take_reset():
                restart()
            if st.pop("new_target", False):
                ang, rad = rng.uniform(-1.2, 1.6), rng.uniform(0.15, 0.5)
                st["target"] = rad * np.array([np.cos(ang), np.sin(ang)])
                restart()
            n = keys.take_single()
            if not keys.paused and time.perf_counter() - st["last"] > 1.0:
                n += 1
                st["last"] = time.perf_counter()
            with v.lock():
                for _ in range(n):
                    one_iteration()
                d.qpos[:] = st["q"]
                mujoco.mj_forward(m, d)
                keys.guard(v)
                scn = v.user_scn
                scn.ngeom = 0
                z = 0.05
                viz.add_sphere(scn, [*st["target"], z], 0.018, (0.9, 0.2, 0.2, 1))
                for i, q in enumerate(st["ghosts"][-4:]):
                    p = arm_points(q)
                    for a, b in zip(p[:-1], p[1:]):
                        viz.add_capsule(scn, [*a, z], [*b, z], 0.008,
                                        (0.5, 0.5, 0.5, 0.25))
                if st["pred"] is not None:
                    a, b = st["pred"]
                    viz.add_line(scn, [*a, z + 0.03], [*b, z + 0.03], 3, (1, 1, 1, 1))
                    viz.add_polyline(scn, [[*p, z + 0.03] for p in st["path"]], 4,
                                     (1.0, 0.55, 0.1, 1))
                keys.guard(v)
            v.sync()
            err = np.linalg.norm(st["target"] - tip_xy(st["q"]))
            left = ["iteration", "q [deg]", "error |e|"]
            right = [str(st["k"]), str(np.degrees(st["q"]).round(1)),
                     f"{err * 1e3:.4f} mm"]
            if "J" in st:
                left += ["J (last step)", "", "dq = J^-1 e"]
                right += [str(st["J"][0].round(3)), str(st["J"][1].round(3)),
                          f"{np.degrees(st['dq']).round(2)} deg"]
            status = "PAUSED" if keys.paused else "running"
            viz.overlay(v, [("topleft", "\n".join(left), "\n".join(right)),
                            ("bottomleft", *viz.help_panel(status, [
                                ("Right", "one IK iteration"),
                                ("Space", "one iteration per second"),
                                ("Backspace", "start pose"),
                                ("T", "new random target"),
                                ("white / orange", "J dq predicted / real path"),
                            ]))])
            viz.pace(t0, 1 / 30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true",
                        help="terminal output and PNG only, no windows")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    rows = ik_iterations(Q0, TARGET)
    report(rows)
    plot(rows, plt)
    if not args.no_window:
        show_viewer()


if __name__ == "__main__":
    main()
