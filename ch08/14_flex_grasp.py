"""Lecture 8, slide 18: grasping a soft cube: friction decides, soft contact slips.

The squeeze of slide 32 with a lift added: the two pads of squeeze_flex.xml
sit on a hand that can move up. Each run squeezes the 8 cm, 0.256 kg cube
(0.8 s), lifts it 6 cm (1 s) and holds it (2 s).

Lecture 5, slides 19-20: two pads hold a weight m g while 2 mu N >= m g. Here
mu = 1, so the pads need N >= 1.26 N. With MuJoCo's default contact
(pyramidal friction cone, impratio 1) the cube is lifted but keeps sliding
down while held, at any grip force: the soft contact turns a steady
tangential load into a slow slip. MuJoCo's documented remedy is an elliptic
cone with a larger impratio, which makes friction "harder" than the normal
contact. (noslip_iterations, the other remedy, is refused for flexes with the
discrete integrator: the error is printed.)

  1. default contact vs cone="elliptic" impratio="10", two grip forces:
     lag at the end of the lift, slip speed while holding, CPU time
  2. with elliptic + impratio 10: the smallest grip force that lifts the
     cube, found by bisection on the pad gap, against the 1.26 N of Coulomb
  3. a video of the two contact settings side by side

Printed: the tables. Saved: outputs/14_flex_grasp.mp4 and 14_flex_grasp.png.
Then the plot window.

Run:   python 14_flex_grasp.py
       python 14_flex_grasp.py --no-window   (terminal + files only)
"""

import argparse
import shutil
import time
from pathlib import Path

import matplotlib
import mediapy as media
import mujoco
import numpy as np

if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

MASS, MU, G = 0.256, 1.0, 9.81
OPEN, LIFT = 0.06, 0.06
T_SQUEEZE, T_LIFT0, T_LIFT, T_END = 0.8, 1.2, 1.0, 4.2
ELLIPTIC = 'cone="elliptic" impratio="10"'


def model(option=""):
    """squeeze_flex.xml with the pads mounted on a hand on a vertical slide."""
    x = (HERE / "squeeze_flex.xml").read_text()
    x = x.replace('<option integrator="discrete" timestep="0.002"/>',
                  f'<option integrator="discrete" timestep="0.002" {option}/>')
    x = x.replace('    <body name="pad_left" pos="0 0 .05">', '''    <body name="hand">
    <joint name="lift" type="slide" axis="0 0 1" range="0 .2"/>
    <geom type="box" size=".07 .01 .005" pos="0 0 .105" mass=".1" rgba=".3 .3 .35 1"
          contype="0" conaffinity="0"/>
    <body name="pad_left" pos="0 0 .05">''', 1)
    x = x.replace('''    </body>
  </worldbody>''', '''    </body>
    </body>
  </worldbody>''', 1)
    x = x.replace('  </actuator>', '''    <position name="lift" joint="lift" kp="2e5" dampratio="1" ctrlrange="0 .2"/>
  </actuator>''')
    x = x.replace('<key name="open" qpos="0" ctrl="-.06 .06"/>', '')
    return mujoco.MjModel.from_xml_string(x)


def grip_force(m, d, geom):
    f6, total = np.zeros(6), 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if geom in (c.geom1, c.geom2):
            mujoco.mj_contactForce(m, d, i, f6)
            total += f6[0]
    return total


def run(gap, option="", renderer=None, cam=None, t_end=T_END):
    """Squeeze to half-gap `gap`, lift, hold. Returns numbers (and frames)."""
    m = model(option)
    d = mujoco.MjData(m)
    left, right = m.joint("left").qposadr[0], m.joint("right").qposadr[0]
    d.qpos[left], d.qpos[right] = -OPEN, OPEN
    pad = m.body_geomadr[m.body("pad_right").id]
    r, frames, trace = {}, [], {"t": [], "hand": [], "cube": []}
    physics = 0.0                       # CPU time of mj_step only
    z_start = None
    while d.time < t_end - 1e-12:
        t = d.time
        g = OPEN + (gap - OPEN) * min(t / T_SQUEEZE, 1.0)
        lift = 0.0 if t < T_LIFT0 else LIFT * min((t - T_LIFT0) / T_LIFT, 1.0)
        d.ctrl[:] = [-g, g, lift]
        start = time.perf_counter()
        mujoco.mj_step(m, d)
        physics += time.perf_counter() - start
        z = d.flexvert_xpos[:, 2].mean()
        if z_start is None and d.time >= T_LIFT0 - 0.01:
            z_start, r["N"] = z, grip_force(m, d, pad)
        if "z_lifted" not in r and d.time >= T_LIFT0 + T_LIFT:
            r["z_lifted"] = z
        if z_start is not None and int(round(d.time / 0.002)) % 10 == 0:
            trace["t"].append(d.time)
            trace["hand"].append(d.qpos[m.joint("lift").qposadr[0]] * 1e3)
            trace["cube"].append((z - z_start) * 1e3)
        if renderer is not None and len(frames) < d.time * 30:
            renderer.update_scene(d, cam)
            frames.append(renderer.render())
    r["cpu"] = physics / t_end
    r["rise"] = r["z_lifted"] - z_start
    r["lag"] = LIFT - r["rise"]
    hold = t_end - (T_LIFT0 + T_LIFT)
    r["slip"] = (r["z_lifted"] - d.flexvert_xpos[:, 2].mean()) / hold
    r["trace"] = trace
    return r, frames


def label(frame):
    """Write the two contact settings on top of a side-by-side frame."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:                      # Pillow < 10.1
        font = ImageFont.load_default()
    w = im.width // 2
    for k, text in enumerate(["default contact", "elliptic cone, impratio 10"]):
        dr.rectangle([k * w + 8, 8, k * w + 300, 38], fill=(30, 36, 33))
        dr.text((k * w + 16, 12), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    need = MASS * G / (2 * MU)
    print(f"Cube {MASS} kg, mu = {MU}: Coulomb needs 2 mu N >= m g, i.e. N >= {need:.2f} N")
    try:
        model('noslip_iterations="10"')
    except ValueError as e:
        print(f"noslip_iterations: refused: {str(e).splitlines()[0]}")

    print("\n=== 1. Lift 6 cm, then hold 2 s ===")
    print("  contact                        pad gap   grip N    lag at lift end   slip while held   CPU s per sim s")
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.07]
    cam.distance, cam.elevation, cam.azimuth = 0.42, -12, 70
    results, videos = {}, {}
    for option, name in [("", "default (pyramidal, impratio 1)"), (ELLIPTIC, "elliptic, impratio 10")]:
        for gap in (0.040, 0.036):
            render = gap == 0.040
            ren = mujoco.Renderer(model(option), 360, 400) if render else None
            r, frames = run(gap, option, ren, cam)
            if ren is not None:
                ren.close()
                videos[name] = frames
            results[(name, gap)] = r
            print(f"  {name:31s} {2 * gap * 100:4.1f} cm  {r['N']:6.2f} N   {r['lag'] * 1e3:6.1f} mm"
                  f"         {r['slip'] * 1e3:6.2f} mm/s       {r['cpu']:.1f}")
    a = results[("default (pyramidal, impratio 1)", 0.040)]
    b = results[("elliptic, impratio 10", 0.040)]
    print(f"\n  slip while held: {a['slip'] * 1e3:.1f} -> {b['slip'] * 1e3:.2f} mm/s "
          f"({a['slip'] / b['slip']:.0f}x less), at {b['cpu'] / a['cpu']:.1f}x the CPU time")
    print("  more grip force does not stop the default slip: it is the contact model, not friction")

    print("\n=== 2. Smallest grip force that lifts the cube (elliptic, impratio 10) ===")
    lo, hi = 0.0434, 0.0440           # half-gaps: lo lifts, hi does not (checked first)
    for gap in (lo, hi):
        r, _ = run(gap, ELLIPTIC, t_end=2.4)
        print(f"  pad gap {2 * gap * 100:.2f} cm: grip {r['N']:.2f} N, rises {r['rise'] * 1e3:5.1f} mm of 60")
    held = {}
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        r, _ = run(mid, ELLIPTIC, t_end=2.4)
        ok = r["rise"] > 0.5 * LIFT
        held[mid] = (r["N"], ok)
        print(f"  pad gap {2 * mid * 100:.3f} cm: grip {r['N']:.2f} N, rises {r['rise'] * 1e3:5.1f} mm"
              f" -> {'lifted' if ok else 'stays down'}")
        lo, hi = (mid, hi) if ok else (lo, mid)
    n_ok = min(v[0] for v in held.values() if v[1]) if any(v[1] for v in held.values()) else float("nan")
    n_bad = max((v[0] for v in held.values() if not v[1]), default=float("nan"))
    print(f"  threshold between {n_bad:.2f} N (stays down) and {n_ok:.2f} N (lifted); Coulomb: {need:.2f} N")

    frames = [label(np.concatenate([fa, fb], 1)) for fa, fb in
              zip(videos["default (pyramidal, impratio 1)"], videos["elliptic, impratio 10"])]
    media.write_video(OUT / "14_flex_grasp.mp4", frames, fps=30)
    print(f"\nSaved {OUT / '14_flex_grasp.mp4'} (left: default contact, right: elliptic, impratio 10)")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ta = np.array(a["trace"]["t"])
    ax.plot(ta, a["trace"]["hand"], "k--", lw=1, label="hand")
    ax.plot(ta, a["trace"]["cube"], color="#C0392B", label="cube, default contact")
    ax.plot(np.array(b["trace"]["t"]), b["trace"]["cube"], color="#2E4E3F",
            label="cube, elliptic + impratio 10")
    ax.axvspan(T_LIFT0 + T_LIFT, T_END, color="0.92")
    ax.text(T_LIFT0 + T_LIFT + 0.05, 4, "hold", fontsize=8, color="0.4")
    ax.set(xlabel="time [s]", ylabel="height gained [mm]",
           title=f"Lift with {a['N']:.0f} N of grip (12x what Coulomb needs)")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "14_flex_grasp.png", dpi=150)
    print(f"Saved {OUT / '14_flex_grasp.png'}")
    if not args.no_window:
        plt.show()


if __name__ == "__main__":
    main()
