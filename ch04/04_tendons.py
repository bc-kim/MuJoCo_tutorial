"""Lecture 4, slide 8: tendons, coupling joints and routing cables.

1. Fixed tendon: one motor on the tendon "finger" = pip + dip bends both
   joints. The tendon force is applied to every joint, times its coef.
2. Spatial tendon as a cable: a weight hangs from a cable over a pulley.
   Lifted and dropped, the cable is slack while the weight falls and then
   catches it at its maximum length (range = 0 .. 0.9 m).
3. The Menagerie Panda gripper: one actuator on a fixed tendon "split"
   drives both fingers.

Run:   python 04_tendons.py                 (saves a plot to outputs/)
       python 04_tendons.py --show
       python -m mujoco.viewer --mjcf=tendons.xml
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="open the plot")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_path(str(HERE / "tendons.xml"))
    d = mujoco.MjData(m)

    # ----------------------------------------------------------------------
    # 1. One motor, two joints
    # ----------------------------------------------------------------------
    print("=== 1. Fixed tendon: finger = 1*pip + 1*dip, one motor ===")
    pip, dip = m.joint("pip").dofadr[0], m.joint("dip").dofadr[0]
    for u in [0.0, 0.2, 0.4]:
        mujoco.mj_resetData(m, d)
        d.actuator("finger").ctrl = u            # tendon force [N*m per rad of tendon]
        while d.time < 3.0:                      # let the springs settle
            mujoco.mj_step(m, d)
        print(f"ctrl {u:.1f}: pip = {d.qpos[m.joint('pip').qposadr[0]]:.3f} rad, "
              f"dip = {d.qpos[m.joint('dip').qposadr[0]]:.3f} rad, "
              f"tendon length = {d.ten_length[m.tendon('finger').id]:.3f}, "
              f"qfrc_actuator on pip/dip = {d.qfrc_actuator[pip]:.2f} / "
              f"{d.qfrc_actuator[dip]:.2f}")
    print("The same torque reaches both joints (coef = 1), so with equal springs")
    print("(k = 0.5) both bend by about ctrl / k; small differences come from gravity.")

    # ----------------------------------------------------------------------
    # 2. Spatial tendon: a cable that goes slack but cannot stretch
    # ----------------------------------------------------------------------
    print("\n=== 2. Spatial tendon: weight on a 0.9 m cable over a pulley ===")
    mujoco.mj_resetData(m, d)
    cable = m.tendon("cable").id
    drop = m.joint("drop").qposadr[0]
    mujoco.mj_forward(m, d)
    L0 = d.ten_length[cable]
    print(f"cable length at the start: {L0:.3f} m (range {m.tendon_range[cable]})")
    d.qpos[drop] = 0.3          # lift the weight 0.3 m: the cable goes slack
    mujoco.mj_forward(m, d)
    print(f"weight lifted 0.3 m: cable path length {d.ten_length[cable]:.3f} m (slack)")

    ts, lengths, z = [], [], []
    while d.time < 2.0:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        lengths.append(d.ten_length[cable])
        z.append(d.qpos[drop])
    ts, lengths = np.array(ts), np.array(lengths)
    taut = ts[np.argmax(lengths >= 0.9 - 1e-3)]
    print(f"cable becomes taut at t = {taut:.3f} s "
          f"(free fall of 0.3 m takes {np.sqrt(2 * 0.3 / 9.81):.3f} s)")
    print(f"longest cable length during the catch: {lengths.max():.4f} m "
          "(the soft limit lets it stretch by a few mm)")
    print(f"final cable length: {lengths[-1]:.4f} m, "
          f"the limit is a constraint: efc rows of type "
          f"{[mujoco.mjtConstraint(t).name for t in set(d.efc_type)]}")

    # ----------------------------------------------------------------------
    # 3. A fixed tendon in the Menagerie Panda gripper
    # ----------------------------------------------------------------------
    print("\n=== 3. Menagerie Panda: one actuator, two fingers ===")
    from robot_descriptions import panda_mj_description
    pm = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
    t = pm.tendon("split")
    print(f"tendon 'split' couples {pm.tendon_num[t.id]} joints: "
          f"{[pm.joint(pm.wrap_objid[pm.tendon_adr[t.id] + k]).name for k in range(pm.tendon_num[t.id])]}, "
          f"coef {[pm.wrap_prm[pm.tendon_adr[t.id] + k] for k in range(pm.tendon_num[t.id])]}")
    a = pm.actuator("actuator8")
    print(f"actuator8 drives tendon {pm.tendon(a.trnid[0]).name!r}; "
          f"it is a position-like <general>: gain {a.gainprm[0]:.4f}, "
          f"bias {a.biasprm[:3]}, ctrl 0..255 (0 = closed, 255 = open)")

    # ----------------------------------------------------------------------
    # Plot the cable
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ts, lengths, label="cable length")
    ax.axhline(0.9, color="gray", ls="--", lw=0.8, label="range limit 0.9 m")
    ax.set(xlabel="time [s]", ylabel="tendon length [m]",
           title="Spatial tendon: slack, then caught at its length")
    ax.legend()
    fig.tight_layout()
    png = OUT / "tendon_cable.png"
    fig.savefig(png, dpi=120)
    print(f"\nSaved {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
