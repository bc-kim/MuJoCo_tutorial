"""Lecture 7, slide 21: float32 and chaos: same physics, different numbers.

MJX and MuJoCo Warp compute in float32; CPU MuJoCo in float64 (slide 7).
Slides 7 and 14 compared them after a few seconds and found tiny
differences (1e-5). For a chaotic system "tiny" does not stay tiny. Here a
double pendulum (two 0.3 m links, no friction) starts at 120 degrees:

  A  CPU MuJoCo, float64                     the reference
  B  CPU MuJoCo, float64, start 1e-9 rad off  a perturbation 1e7 x smaller
                                             than any sensor could measure
  C  MJX, float32 (JAX on this CPU)          the same model and start as A

Both B and C leave A after a few seconds: float32 round-off acts like a
tiny perturbation, and the chaotic motion amplifies any perturbation
exponentially. The energy, a statistic of the motion, stays close in all
three. So compare GPU and CPU runs (and sim and real) by statistics and
outcomes, not by trajectories of chaotic motion.

Printed: when B and C leave A, and the energy drift. Saved:
outputs/float32_chaos.png and outputs/float32_chaos.mp4 (A and C side by
side). Then the plot window.

Run:   python 17_float32_chaos.py
       python 17_float32_chaos.py --no-window   (terminal, PNG, MP4 only)
"""

import argparse
import shutil
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "outputs"
T_END, H = 10.0, 0.001
Q0 = np.radians([120.0, 0.0])

PEND = """
<mujoco model="double pendulum">
  <option timestep="{h}" integrator="RK4" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.86 0.89 0.91"
             width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0 -1 2" dir="0 0.5 -1"/>
    {bodies}
  </worldbody>
</mujoco>"""
ONE = """
    <body name="l1{s}" pos="{x} 0 1.0">
      <joint name="a{s}" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.025" mass="1"
            rgba="{c}" contype="0" conaffinity="0"/>
      <body name="l2{s}" pos="0 0 -0.3">
        <joint name="b{s}" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.025" mass="1"
              rgba="{c}" contype="0" conaffinity="0"/>
      </body>
    </body>"""


def model(n=1):
    cols = ["0.18 0.31 0.25 1", "0.85 0.45 0.1 1"]
    bodies = "".join(ONE.format(s=i, x=0.75 * (i - (n - 1) / 2), c=cols[i])
                     for i in range(n))
    return mujoco.MjModel.from_xml_string(PEND.format(h=H, bodies=bodies))


def energy(m, d):
    mujoco.mj_energyPos(m, d)
    mujoco.mj_energyVel(m, d)
    return d.energy[0] + d.energy[1]


def run_cpu(q0):
    m = model()
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    n = int(round(T_END / H))
    qs, es = np.zeros((n, 2)), np.zeros(n)
    for k in range(n):
        mujoco.mj_step(m, d)
        qs[k] = d.qpos
        es[k] = energy(m, d)
    return qs, es


def run_mjx(q0):
    import jax
    from mujoco import mjx
    m = model()
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    mx = mjx.put_model(m)
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    dx = mjx.put_data(m, d)
    n = int(round(T_END / H))

    @jax.jit
    def sim(dx):
        def body(dx, _):
            dx = mjx.step(mx, dx)
            return dx, (dx.qpos, dx.qvel)
        return jax.lax.scan(body, dx, None, length=n)

    _, (qs, vs) = sim(dx)
    print(f"MJX dtype: {dx.qpos.dtype}")
    qs = np.asarray(qs, dtype=np.float64)
    vs = np.asarray(vs, dtype=np.float64)
    es = np.zeros(n)
    dd = mujoco.MjData(m)
    for k in range(n):               # energy of each float32 state, in float64
        dd.qpos[:], dd.qvel[:] = qs[k], vs[k]
        mujoco.mj_forward(m, dd)
        es[k] = energy(m, dd)
    return qs, es


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)

    qa, ea = run_cpu(Q0)
    qb, eb = run_cpu(Q0 + [1e-9, 0.0])
    qc, ec = run_mjx(Q0)
    t = np.arange(1, len(qa) + 1) * H
    print("=== Double pendulum from 120 deg: float64, float64 + 1e-9 rad, float32 ===")
    for name, q in (("B: float64, start 1e-9 rad off", qb), ("C: MJX float32", qc)):
        dq = np.abs(q - qa).max(axis=1)
        def when(th):
            k = np.flatnonzero(dq > th)
            return f"{t[k[0]]:.2f} s" if len(k) else "never"
        print(f"{name:32}: differs from A by 1e-6 rad at {when(1e-6)},"
              f" 1e-3 rad at {when(1e-3)}, 0.1 rad at {when(0.1)}")
    e0 = ea[0]
    for name, e in (("A", ea), ("B", eb), ("C", ec)):
        print(f"energy drift {name}: max |E - E0| = {np.abs(e[10:] - e0).max():.2e} J"
              f" (E0 = {e0:.3f} J)")
    print("Trajectories part after a few seconds in both B and C; the energy,"
          " a statistic of the motion, stays close to its start in all three.")

    fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.1))
    ax[0].semilogy(t, np.abs(qb - qa).max(axis=1) + 1e-16,
                   label="B: float64, start 1e-9 rad off")
    ax[0].semilogy(t, np.abs(qc - qa).max(axis=1) + 1e-16, label="C: MJX float32")
    ax[0].set(xlabel="time [s]", ylabel="largest angle difference to A [rad]",
              title="Distance from the float64 reference", ylim=(1e-12, 10))
    ax[0].legend(fontsize=8)
    ax[1].plot(t, ea - e0, label="A float64")
    ax[1].plot(t, ec - e0, label="C float32", alpha=0.8)
    ax[1].set(xlabel="time [s]", ylabel="E − E0 [J]", title="Energy stays close")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "float32_chaos.png", dpi=150)
    print(f"Saved {OUT / 'float32_chaos.png'}")

    # Video: A (green, left) and C (orange, right), 8 s at 30 fps.
    import cv2
    import mediapy as media
    m2 = model(2)
    d2 = mujoco.MjData(m2)
    r = mujoco.Renderer(m2, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.85]
    cam.distance, cam.azimuth, cam.elevation = 1.75, 90, 0
    frames = []
    fps = 30
    for k in range(0, int(8.0 / H), int(1 / (fps * H))):
        d2.qpos[:2], d2.qpos[2:] = qa[k], qc[k]
        mujoco.mj_forward(m2, d2)
        r.update_scene(d2, cam)
        img = np.ascontiguousarray(r.render())
        cv2.rectangle(img, (12, 12), (1000, 62), (30, 40, 35), -1)
        cv2.putText(img, f"green: CPU float64   orange: MJX float32   t = {t[k]:.1f} s",
                    (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)
        frames.append(img)
    r.close()
    if shutil.which("ffmpeg") is None:
        import imageio_ffmpeg
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    media.write_video(str(OUT / "float32_chaos.mp4"), frames, fps=fps)
    print(f"Saved {OUT / 'float32_chaos.mp4'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
