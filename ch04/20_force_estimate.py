"""Lecture 4, slide 33: measuring a contact force without a force sensor.

The motor torques you command already "feel" the contact. With the model,
everything that is not the contact can be subtracted; what is left is the
contact force pulled back through the Jacobian (tau = J^T F, slide 31):

    M q'' + c(q, q') = tau_motor + tau_passive + J^T F_contact
    F_hat = pinv(J^T) (c - tau_motor - tau_passive)          (slow motion: q'' ~ 0)

This is how many arms without a wrist sensor detect and limit contact
forces (from motor currents). It is only as good as the model.

Test: the torque-controlled Panda (panda_torque.py) with a 12 mm probe at the
ee site above a table. A Cartesian spring (Kp 1000 N/m, Kd 60 N s/m) plus
qfrc_bias and a null-space posture term pulls the probe down: the target
goes 2 cm into the table, so the contact force should reach about 20 N.
F_hat uses the controller's own model: exact, then 10 % too heavy.

Printed: true and estimated forces. Saved: outputs/20_force_estimate.png.
Then the plot window.

Run:   python 20_force_estimate.py
       python 20_force_estimate.py --no-window   (terminal + PNG only)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from panda_torque import Q_HOME, panda_torque_spec

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

KP, KD, KQ, DQ = 1000.0, 60.0, 20.0, 4.0
PROBE_R, T_END = 0.012, 4.0


def build(mass_scale=1.0, table_z=None, table_x=0.55):
    spec = panda_torque_spec()
    spec.body("hand").add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                               size=[PROBE_R, 0, 0], pos=[0, 0, 0.1034], rgba=[1, 0.5, 0, 1])
    if table_z is not None:
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[0.15, 0.15, 0.01], pos=[table_x, 0, table_z - 0.01],
                                rgba=[0.6, 0.6, 0.65, 1])
    m = spec.compile()
    if mass_scale != 1.0:
        links = [m.body(f"link{i}").id for i in range(1, 8)] + [m.body("hand").id]
        m.body_mass[links] *= mass_scale
        m.body_inertia[links] *= mass_scale
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m0 = build()
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = Q_HOME
    mujoco.mj_forward(m0, d0)
    x_home = d0.site("ee").xpos.copy()
    table_top = x_home[2] - PROBE_R - 0.03                 # 3 cm below the probe
    tx = x_home[0]
    m = build(table_z=table_top, table_x=tx)
    models = {"exact": build(table_z=table_top, table_x=tx),
              "10 % heavier": build(1.1, table_z=table_top, table_x=tx)}
    datas = {k: mujoco.MjData(v) for k, v in models.items()}
    d = mujoco.MjData(m)
    d.qpos[:] = Q_HOME
    mujoco.mj_forward(m, d)
    ee, probe, table = m.site("ee").id, m.geom("probe").id, m.geom("table").id
    J = np.zeros((3, m.nv))
    f6 = np.zeros(6)
    rec = {k: [] for k in ("t", "true", "exact", "10 % heavier", "target_depth")}
    while d.time < T_END - 1e-12:
        t = d.time
        # target: from 3 cm above the table to 2 cm into it, over 2 s
        z_d = table_top + PROBE_R + 0.03 - 0.05 * min(t / 2.0, 1.0)
        x_d = np.array([x_home[0], x_home[1], z_d])
        mujoco.mj_jacSite(m, d, J, None, ee)
        x, dx = d.site_xpos[ee], J @ d.qvel
        F = KP * (x_d - x) - KD * dx
        Jpinv = np.linalg.pinv(J)
        null = np.eye(m.nv) - Jpinv @ J
        tau = J.T @ F + d.qfrc_bias + null @ (KQ * (Q_HOME - d.qpos) - DQ * d.qvel)
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        # true contact force on the probe (normal, world z)
        fz = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {probe, table}:
                mujoco.mj_contactForce(m, d, i, f6)
                fz += f6[0] * c.frame[2]                     # normal along world z
        rec["true"].append(abs(fz))
        # estimates from torques, each with the controller's own model
        for name, mc in models.items():
            dc = datas[name]
            dc.qpos[:], dc.qvel[:] = d.qpos, d.qvel
            mujoco.mj_forward(mc, dc)
            tau_used = np.clip(tau, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            Jc = np.zeros((3, mc.nv))
            mujoco.mj_jacGeom(mc, dc, Jc, None, probe)
            F_hat = np.linalg.pinv(Jc.T) @ (dc.qfrc_bias - tau_used - dc.qfrc_passive)
            rec[name].append(F_hat[2])
        rec["t"].append(d.time)
        rec["target_depth"].append(max(table_top + PROBE_R - z_d, 0.0))
    r = {k: np.array(v) for k, v in rec.items()}
    hold = r["t"] > 3.0
    print(f"Probe 3 cm above the table; target 2 cm into it, Kp {KP:g} N/m -> about {KP * 0.02:.0f} N")
    print(f"\n  after 3 s:  true contact force {r['true'][hold].mean():6.2f} N")
    for name in ("exact", "10 % heavier"):
        err = r[name][hold] - r["true"][hold]
        print(f"  estimate, {name:12s} model: {r[name][hold].mean():6.2f} N   (error {err.mean():+.2f} N)")
    air = (r["t"] > 0.3) & (r["true"] == 0)
    print(f"\n  in free air, moving down (0.3 s to contact): exact model reads up to"
          f" {np.abs(r['exact'][air]).max():.2f} N (q'' ignored), 10 % heavier"
          f" {r['10 % heavier'][air].mean():.2f} N: the model error looks like a contact")
    touch = np.argmax(r["true"] > 1.0)
    late = r["t"] > 0.3
    cross = np.argmax(late & (r["exact"] > 1.0))
    print(f"  true force passes 1 N at {r['t'][touch]:.3f} s; the exact-model estimate at {r['t'][cross]:.3f} s")

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot(r["t"], r["true"], "k", lw=2, label="true contact force")
    ax.plot(r["t"], r["exact"], color="#2E4E3F", lw=1, label="from torques, exact model")
    ax.plot(r["t"], r["10 % heavier"], color="#C0392B", lw=1, label="from torques, 10 % heavier model")
    ax.set(xlabel="time [s]", ylabel="vertical force [N]", title="Contact force without a force sensor")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "20_force_estimate.png", dpi=150)
    print(f"\nSaved {OUT / '20_force_estimate.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
