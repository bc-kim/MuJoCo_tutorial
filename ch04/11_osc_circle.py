"""Lecture 4, slides 17, 18 and 20: operational space control, drawing a circle.

The end-effector site "ee" of the torque-controlled Panda (ctrl = joint
torque, see panda_torque.py) follows

    x*(t) = c + r (cos wt, sin wt, 0),   r = 0.1 m, one turn every 4 s

with two controllers (slide 20, steps 1 and 2):

  jt   Jacobian transpose   tau = J^T (Kp e_x + Kd de_x) + c(q, qdot)
  osc  full OSC (slide 18)  F = Lam (xdd* + Kp e_x + Kd de_x), tau = J^T F + c

Both add a null-space posture term (slide 17: the Panda has 7 joints for 3
position coordinates). Step 3, "push the arm", applies a 10 N force to the
hand while it holds a point, and measures how far it yields.

Run:   python 11_osc_circle.py --headless          (both controllers, no window,
                                                    prints numbers, saves a plot)
       python 11_osc_circle.py --mode jt           (viewer, Jacobian transpose)
       python 11_osc_circle.py --mode osc          (viewer, full OSC)
macOS: mjpython 11_osc_circle.py --mode osc
In the viewer: double-click the hand, then Ctrl + right-drag to push it.
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from panda_torque import Q_HOME, load_panda_torque

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

R, PERIOD = 0.1, 4.0                 # circle radius [m], seconds per turn
W = 2 * np.pi / PERIOD
KP, KD = 400.0, 40.0                 # task-space gains (same numbers for both)
SOFT = (50.0, 14.0)                  # low gains: makes the JT ellipse visible
KP_NULL, KD_NULL = 10.0, 2.0         # posture gains in the null space


class Controller:
    def __init__(self, m, d, mode, kp=KP, kd=KD):
        self.mode, self.kp, self.kd = mode, kp, kd
        self.ee = m.site("ee").id
        # Circle centre: start the circle at the current hand position.
        self.c = d.site_xpos[self.ee] - np.array([R, 0, 0])
        self.hold = None             # if set, hold this point instead
        self.J = np.zeros((3, m.nv))
        self.M = np.zeros((m.nv, m.nv))

    def target(self, t):
        if self.hold is not None:
            return self.hold, np.zeros(3), np.zeros(3)
        s, c = np.sin(W * t), np.cos(W * t)
        x = self.c + R * np.array([c, s, 0])
        dx = R * W * np.array([-s, c, 0])
        ddx = -R * W ** 2 * np.array([c, s, 0])
        return x, dx, ddx

    def __call__(self, m, d):
        x_des, dx_des, xdd_des = self.target(d.time)
        ee, J, M = self.ee, self.J, self.M
        # ---- slide 18, line by line ------------------------------------
        mujoco.mj_jacSite(m, d, J, None, ee)         # position Jacobian of the site
        mujoco.mj_fullM(m, d, M)
        Minv = np.linalg.inv(M)
        Lam = np.linalg.inv(J @ Minv @ J.T)
        x, dx = d.site_xpos[ee], J @ d.qvel
        if self.mode == "osc":
            F = Lam @ (xdd_des + self.kp * (x_des - x) + self.kd * (dx_des - dx))
        else:                                        # Jacobian transpose
            F = self.kp * (x_des - x) + self.kd * (dx_des - dx)
        tau = J.T @ F + d.qfrc_bias
        # ---- null space: hold a comfortable posture without moving the hand
        # Dynamically consistent projector N = I - J^T Jbar^T, Jbar = M^-1 J^T Lam
        N = np.eye(m.nv) - J.T @ Lam @ J @ Minv
        tau += N @ (KP_NULL * (Q_HOME - d.qpos) - KD_NULL * d.qvel)
        d.ctrl[:] = tau
        return x.copy(), x_des


def run_headless(mode, kp=KP, kd=KD, T=8.0):
    """Two turns of the circle, then the push test. Returns numbers + path."""
    m, d = load_panda_torque()
    ctl = Controller(m, d, mode, kp, kd)
    path, errs = [], []
    while d.time < T:
        x, x_des = ctl(m, d)
        mujoco.mj_step(m, d)
        path.append(x)
        errs.append(np.linalg.norm(x_des - x))
    path, errs = np.array(path), np.array(errs)
    # Second turn only (the first includes the start-up transient).
    turn2 = path[int(PERIOD / m.opt.timestep):]
    rel = turn2 - ctl.c
    radius_x, radius_y = np.ptp(rel[:, 0]) / 2, np.ptp(rel[:, 1]) / 2

    # ---- step 3: push the hand while it holds a point -------------------
    # The 10 N force acts AT the ee site: its joint-space equivalent is
    # J^T F, written to qfrc_applied every step. (d.xfrc_applied would push
    # at the hand's centre of mass, a few cm away, adding a moment.)
    ctl.hold = d.site_xpos[ctl.ee].copy()
    Jp = np.zeros((3, m.nv))
    pushes = {}
    for axis, name in [(0, "x"), (1, "y"), (2, "z")]:
        t_end = d.time + 1.5
        while d.time < t_end:                       # settle
            ctl(m, d)
            mujoco.mj_step(m, d)
        x0 = d.site_xpos[ctl.ee].copy()
        force = np.zeros(3)
        force[axis] = 10.0                          # 10 N at the ee site
        t_end = d.time + 2.0
        while d.time < t_end:                       # let it settle under load
            mujoco.mj_jacSite(m, d, Jp, None, ctl.ee)
            d.qfrc_applied[:] = Jp.T @ force
            ctl(m, d)
            mujoco.mj_step(m, d)
        disp = d.site_xpos[ctl.ee] - x0
        # Lambda at this pose, for the prediction
        J = np.zeros((3, m.nv)); M = np.zeros((m.nv, m.nv))
        mujoco.mj_jacSite(m, d, J, None, ctl.ee)
        mujoco.mj_fullM(m, d, M)
        Lam = np.linalg.inv(J @ np.linalg.inv(M) @ J.T)
        pushes[name] = (disp[axis], Lam)
        d.qfrc_applied[:] = 0
    return dict(path=path, c=ctl.c, rms=np.sqrt(np.mean(errs[len(errs) // 2:] ** 2)),
                rx=radius_x, ry=radius_y, pushes=pushes)


def add_trail_point(scn, p_prev, p, rgba):
    """Append a short line segment to the viewer's user scene (the trail)."""
    if scn.ngeom >= scn.maxgeom:
        scn.ngeom = 0                                # start over when full
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                        np.zeros(3), np.zeros(9), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 3, p_prev, p)
    scn.ngeom += 1


def run_viewer(mode):
    m, d = load_panda_torque()
    ctl = Controller(m, d, mode)
    print(f"mode = {mode}. Red trail: hand path. Close the window to quit.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        last = d.site_xpos[ctl.ee].copy()
        k = 0
        while viewer.is_running():
            t0 = time.time()
            ctl(m, d)
            mujoco.mj_step(m, d)
            k += 1
            if k % 10 == 0:                          # a trail point every 20 ms
                with viewer.lock():
                    p = d.site_xpos[ctl.ee].copy()
                    add_trail_point(viewer.user_scn, last, p, [1, 0, 0, 1])
                    last = p
            viewer.sync()
            dt = m.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)                       # roughly real time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["jt", "osc"], default="osc")
    parser.add_argument("--headless", action="store_true",
                        help="no window: run both controllers and save a plot")
    parser.add_argument("--show", action="store_true", help="open the plot (headless)")
    args = parser.parse_args()

    if not args.headless:
        run_viewer(args.mode)
        return

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    for row, (kp, kd) in enumerate([(KP, KD), SOFT]):
        for ax, (mode, title) in zip(axs[row], [("jt", "Step 1: Jacobian transpose"),
                                                ("osc", "Step 2: full OSC")]):
            r = run_headless(mode, kp, kd)
            print(f"=== {title} (Kp = {kp:.0f}, Kd = {kd:.0f}) ===")
            print(f"RMS tracking error (last 4 s): {r['rms'] * 1e3:6.1f} mm")
            print(f"second turn: half-width in x {r['rx'] * 1e3:6.1f} mm, "
                  f"in y {r['ry'] * 1e3:6.1f} mm (target 100 mm)")
            if row == 0:
                print("push 10 N at the hand, measured displacement vs predictions:")
                for name, (disp, Lam) in r["pushes"].items():
                    i = "xyz".index(name)
                    f_ext = np.zeros(3)
                    f_ext[i] = 10.0
                    pred_osc = (np.linalg.inv(Lam) @ f_ext)[i] / kp
                    print(f"  {name}: {disp * 1e3:6.2f} mm | F/Kp = {10 / kp * 1e3:5.1f} mm"
                          f" | Lam^-1 F / Kp = {pred_osc * 1e3:6.2f} mm"
                          f" (Lam_{name}{name} = {Lam[i, i]:.2f} kg)")
            p, c = r["path"], r["c"]
            ax.plot(p[:, 0] - c[0], p[:, 1] - c[1], lw=1, label="hand path")
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(R * np.cos(th), R * np.sin(th), "k--", lw=1, label="target circle")
            ax.set(title=f"{title}, Kp = {kp:.0f}", xlabel="x - c_x [m]",
                   ylabel="y - c_y [m]")
            ax.set_aspect("equal")
            ax.locator_params(nbins=5)
            ax.legend(fontsize=8)
            print()
    print("Jacobian transpose: the hand yields by F/Kp in every direction (a spring")
    print("of stiffness Kp). Full OSC as on slide 17 yields by Lam^-1 F / Kp: its")
    print("stiffness is Lam*Kp, which differs per direction and per pose.")
    fig.tight_layout()
    png = OUT / "osc_circle.png"
    fig.savefig(png, dpi=120)
    print(f"Saved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
