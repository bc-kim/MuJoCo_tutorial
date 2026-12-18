"""Lecture 3, slides 22 and 24-26, 28: four ways to take one time step, and when the choice matters.

(These slides and this code came from Lecture 1. Slides 14 and 23 repeat Lecture 1
slides 27 and 28; their code is ch01/03_reading_state.py and ch01/12_integrators.py.)

  explicit Euler        x+ = x + h v           v+ = v + h a(x, v)     (moves with the OLD velocity)
  semi-implicit Euler   v+ = v + h a(x, v)     x+ = x + h v+          (MuJoCo's default "Euler")
  implicit Euler        v+ = v + h a(x+, v+)   x+ = x + h v+          (force at the NEW state)
  RK4                   four slope evaluations per step, averaged

Slide 17: the falling box of Lecture 1, first steps with a large h = 0.1 s,
          drawn as z(t) against z0 - 1/2 g t^2. With gravity only, a = -g
          everywhere, so semi-implicit and implicit Euler give the same result.
Slide 24: a mass on a spring (1 Hz, h = 20 ms, 3 s). Now the force depends on
          position, a = -omega^2 x, so semi-implicit and implicit Euler differ:
          explicit Euler gains energy, implicit Euler loses it, semi-implicit
          Euler keeps it and RK4 is exact. MuJoCo runs the same spring with
          "Euler", "RK4" and "implicit". MuJoCo's "implicit" treats only
          velocity-dependent forces implicitly, so on a spring it matches "Euler".
Slide 25: a light body with strong damping (10 g, 20 N s/m, h = 2 ms, h b/m = 4):
          semi-implicit Euler (x(-3) per step) and RK4 (x5) blow up, implicit
          Euler (x0.2) settles. Exact: x e^-4 = 0.018 per step.
Slide 26: the same damper with smaller h: the velocity factor per step, ours
          and MuJoCo's, at h = 2, 1, 0.5 and 0.2 ms.
Slide 28: in MuJoCo, the same braking force from joint damping or from a
          velocity actuator, with "Euler" and "implicitfast". Euler treats joint
          damping implicitly but actuator forces like any other force;
          implicitfast treats both implicitly.

Run:   python 13_four_integrators.py
       python 13_four_integrators.py --no-window   (terminal + saved files only)
       (writes outputs/integrator_step_*.png, outputs/integrators_spring.png,
        outputs/integrators_stiff.png, outputs/integrators_stiff_small_h.png
        and outputs/integrators_mujoco_damping.png)
"""

import argparse
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

import matplotlib.pyplot as plt  # noqa: E402  (backend: Agg with --no-window)

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

G = 9.81
Z0 = 1.0               # box centre starts 1 m up (the Lecture 1 falling box)
COLOURS = {"explicit Euler": "#c0392b", "semi-implicit Euler": "#2e4e3f",
           "implicit Euler": "#5b8bd0", "RK4": "#d08a10"}
NAMES = list(COLOURS)


# ---------------------------------------------------------------- slide 22: the first steps
H_DEMO, N_DEMO = 0.1, 4   # a large step so the steps show


def first_steps(name, h=H_DEMO, n=N_DEMO):
    """z after each step of free fall (no floor), with a = -g."""
    z, v, zs = Z0, 0.0, [Z0]
    for _ in range(n):
        if name == "explicit Euler":
            z, v = z + h * v, v - G * h
        elif name in ("semi-implicit Euler", "implicit Euler"):
            v = v - G * h          # implicit uses a(z+, v+), but with gravity only a = -g everywhere
            z = z + h * v
        else:                      # RK4 on (z, v) with a = -g
            k1 = np.array([v, -G])
            k2 = np.array([v + h / 2 * k1[1], -G])
            k3 = np.array([v + h / 2 * k2[1], -G])
            k4 = np.array([v + h * k3[1], -G])
            dz, dv = h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            z, v = z + dz, v + dv
        zs.append(z)
    return np.array(zs)


def step_diagram(name, fname):
    col = COLOURS[name]
    zs = first_steps(name)
    t = np.arange(N_DEMO + 1) * H_DEMO
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    tt = np.linspace(0, N_DEMO * H_DEMO, 200)
    ax.plot(tt, Z0 - 0.5 * G * tt**2, color="0.55", lw=1.3, ls="--", zorder=1)
    ax.plot(t, zs, "-", color=col, lw=1.2, alpha=0.55, zorder=2)
    ax.plot(t[1:], zs[1:], "o", color=col, ms=6, zorder=4)
    ax.plot(0, Z0, "o", color="k", ms=6, zorder=5)
    arrow = dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=16, shrinkA=0, shrinkB=0)
    ax.annotate("", (H_DEMO, zs[1]), (0, Z0), arrowprops=arrow, zorder=3)
    fs = 10.5
    if name == "explicit Euler":
        ax.text(0.012, Z0 + 0.04, "slope at the start: v = 0", color=col, fontsize=fs)
    elif name == "semi-implicit Euler":
        ax.text(0.115, zs[1] + 0.02, "slope at the end:\nv⁺ = −g h", color=col, fontsize=fs, va="bottom")
    elif name == "implicit Euler":
        ax.text(0.115, zs[1] + 0.02, "gravity only: a = −g,\nsame as semi-implicit", color=col,
                fontsize=fs, va="bottom")
    else:
        for tk in (0.0, 0.05, 0.1):
            zk, vk = Z0 - 0.5 * G * tk**2, -G * tk
            ax.plot([tk - 0.022, tk + 0.022], [zk - vk * 0.022, zk + vk * 0.022], color=col, lw=2, zorder=3)
        ax.text(0.115, zs[1] + 0.02, "average of 4 slopes\n= the mean speed", color=col, fontsize=fs, va="bottom")
    exact = Z0 - 0.5 * G * t[-1] ** 2
    err = zs[-1] - exact
    if abs(err) > 0.01:
        ax.annotate("", (t[-1] + 0.012, zs[-1]), (t[-1] + 0.012, exact),
                    arrowprops=dict(arrowstyle="<->", color="k", lw=1.2, shrinkA=0, shrinkB=0))
        ax.text(t[-1] - 0.01, (zs[-1] + exact) / 2, f"{err * 100:+.1f} cm", fontsize=fs, ha="right", va="center")
    else:
        ax.text(t[-1] - 0.01, exact + 0.08, "on the curve", fontsize=fs, ha="right", color=col)
    ax.set(xlim=(-0.01, N_DEMO * H_DEMO + 0.04), ylim=(-0.05, 1.12))
    ax.set_xlabel("time [s]", fontsize=10)
    ax.set_ylabel("box height z [m]", fontsize=10)
    ax.set_xticks(t)
    ax.tick_params(labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / fname, dpi=220)
    plt.close(fig)
    return zs


# ---------------------------------------------------------------- slide 24: a spring
W = 2 * np.pi          # natural frequency [rad/s] (1 Hz)
H_SPRING = 0.02        # time step [s]
T_END = 3.0
X0, V0 = 0.1, 0.0      # start 10 cm from rest, at rest


def accel(x):
    return -W**2 * x   # spring force / mass: depends on position


def explicit_euler(x, v, h):
    return x + h * v, v + h * accel(x)


def semi_implicit_euler(x, v, h):
    v = v + h * accel(x)
    return x + h * v, v


def implicit_euler(x, v, h):
    # v+ = v + h a(x+), x+ = x + h v+  ->  two linear equations for a spring, solved directly
    v_new = (v - h * W**2 * x) / (1 + (h * W) ** 2)
    return x + h * v_new, v_new


def rk4(x, v, h):
    def f(s):
        return np.array([s[1], accel(s[0])])
    s = np.array([x, v])
    k1 = f(s)
    k2 = f(s + h / 2 * k1)
    k3 = f(s + h / 2 * k2)
    k4 = f(s + h * k3)
    s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[0], s[1]


METHODS = {"explicit Euler": explicit_euler, "semi-implicit Euler": semi_implicit_euler,
           "implicit Euler": implicit_euler, "RK4": rk4}


def run(step):
    xs, vs = [X0], [V0]
    x, v = X0, V0
    for _ in range(int(round(T_END / H_SPRING))):
        x, v = step(x, v, H_SPRING)
        xs.append(x)
        vs.append(v)
    return np.array(xs), np.array(vs)


def energy(x, v):
    return 0.5 * v**2 + 0.5 * W**2 * x**2


def mujoco_spring(integrator):
    xml = f"""
    <mujoco>
      <option timestep="{H_SPRING}" gravity="0 0 0" integrator="{integrator}"/>
      <worldbody>
        <body>
          <joint name="x" type="slide" axis="1 0 0" stiffness="{W**2}" springref="0"/>
          <geom type="sphere" size=".05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0], d.qvel[0] = X0, V0
    xs = [X0]
    for _ in range(int(round(T_END / H_SPRING))):
        mujoco.mj_step(m, d)
        xs.append(d.qpos[0])
    return np.array(xs)


# ---------------------------------------------------------------- slides 25, 26, 28: a stiff damper
M_LIGHT, B_DAMP, H_STIFF, N_STIFF = 0.01, 20.0, 0.002, 5


def stiff_ours():
    z = -H_STIFF * B_DAMP / M_LIGHT           # h * lambda for dv/dt = -(b/m) v
    factors = {"semi-implicit Euler": 1 + z,                      # force from the old velocity
               "implicit Euler": 1 / (1 - z),                     # force from the new velocity
               "RK4": 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
               "exact": np.exp(z)}
    return {k: f ** np.arange(N_STIFF + 1) for k, f in factors.items()}


def stiff_mujoco(integrator, eulerdamp=True):
    xml = f"""
    <mujoco>
      <option timestep="{H_STIFF}" gravity="0 0 0" integrator="{integrator}"/>
      <worldbody>
        <body>
          <joint type="slide" axis="1 0 0" damping="{B_DAMP}"/>
          <geom type="sphere" size=".01" mass="{M_LIGHT}"/>
        </body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    if not eulerdamp:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    d = mujoco.MjData(m)
    d.qvel[0] = 1.0
    vs = [1.0]
    for _ in range(N_STIFF):
        mujoco.mj_step(m, d)
        vs.append(d.qvel[0])
    return np.array(vs)


def main(keep_figures=False):
    # slide 22
    exact1 = 0.5 * G * H_DEMO**2
    print(f"First steps of the falling box with h = {H_DEMO} s (no floor). Exact drop after one step: "
          f"{exact1 * 100:.1f} cm; after {N_DEMO} steps the formula gives z = "
          f"{Z0 - 0.5 * G * (N_DEMO * H_DEMO) ** 2:.3f} m")
    for name in NAMES:
        zs = step_diagram(name, f"integrator_step_{name.split()[0].lower()}.png")
        err = zs[-1] - (Z0 - 0.5 * G * (N_DEMO * H_DEMO) ** 2)
        print(f"  {name:20} first step drops {(Z0 - zs[1]) * 100:4.1f} cm   z at {N_DEMO * H_DEMO:.1f} s = "
              f"{zs[-1]:.3f} m ({err * 100:+.1f} cm)")

    # slide 24
    t = np.arange(int(round(T_END / H_SPRING)) + 1) * H_SPRING
    exact = X0 * np.cos(W * t)
    E0 = energy(X0, V0)
    print(f"\nMass on a spring, 1 Hz, h = {H_SPRING * 1000:.0f} ms ({W * H_SPRING:.3f} rad per step), {T_END:.0f} s")
    print(f"{'method':22} {'amplitude after 3 s':>20} {'energy / start':>15} {'max error vs exact':>19}")
    results = {}
    for name, step in METHODS.items():
        x, v = run(step)
        results[name] = (x, v)
        amp = np.max(np.abs(x[t > T_END - 1.0]))
        print(f"  {name:20} {amp * 100:16.1f} cm {energy(x[-1], v[-1]) / E0:15.3f} "
              f"{np.max(np.abs(x - exact)) * 100:15.2f} cm")
    print("MuJoCo on the same spring:")
    for integ, ours in (("Euler", "semi-implicit Euler"), ("RK4", "RK4"), ("implicit", "semi-implicit Euler")):
        xm = mujoco_spring(integ)
        print(f"  integrator=\"{integ}\": largest difference from our {ours}: "
              f"{np.max(np.abs(xm - results[ours][0])):.1e} m")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    a1.plot(t, exact * 100, color="k", lw=1, ls="--", label="exact")
    for name, (x, v) in results.items():
        a1.plot(t, x * 100, color=COLOURS[name], lw=1.8 if name != "RK4" else 1.2, label=name)
        a2.plot(x * 100, v * 100 / W, color=COLOURS[name], lw=1.2)
    a1.set(xlabel="time [s]", ylabel="position x [cm]", xlim=(0, T_END))
    a1.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    a1.spines[["top", "right"]].set_visible(False)
    th = np.linspace(0, 2 * np.pi, 200)
    a2.plot(10 * np.cos(th), 10 * np.sin(th), color="k", lw=1, ls="--")
    a2.set(xlabel="x [cm]", ylabel="v / ω [cm]", title="phase plot: exact is a circle", aspect="equal")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "integrators_spring.png", dpi=200)
    if not keep_figures:
        plt.close(fig)

    # slides 25, 26, 28
    ours = stiff_ours()
    mj = {"MuJoCo Euler (default)": stiff_mujoco("Euler"),
          "MuJoCo Euler, implicit damping off": stiff_mujoco("Euler", eulerdamp=False),
          "MuJoCo implicitfast": stiff_mujoco("implicitfast"),
          "MuJoCo RK4": stiff_mujoco("RK4")}
    print(f"\nStiff damper: m = {M_LIGHT} kg, b = {B_DAMP} N s/m, h = {H_STIFF * 1000:.0f} ms, "
          f"h b / m = {H_STIFF * B_DAMP / M_LIGHT:.0f}.  Velocity after each step, starting at 1 m/s:")
    for k, v in list(ours.items()) + list(mj.items()):
        print(f"  {k:36} " + "  ".join(f"{x:9.3g}" for x in v))
    z_small = -0.0002 * B_DAMP / M_LIGHT          # h = 0.2 ms: h b / m = 0.4
    print(f"  one step with h = 0.2 ms: exact {np.exp(z_small):.4f}, RK4 {1 + z_small + z_small**2 / 2 + z_small**3 / 6 + z_small**4 / 24:.4f}, "
          f"implicit {1 / (1 - z_small):.4f}, semi-implicit {1 + z_small:.4f}")
    steps = np.arange(N_STIFF + 1)
    # slide 25: our own four methods
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    labels = {"semi-implicit Euler": "\u00d7(\u22123) per step", "RK4": "\u00d75 per step",
              "implicit Euler": "\u00d70.2 per step"}
    for k in ("RK4", "semi-implicit Euler", "implicit Euler"):
        ax.plot(steps, np.abs(ours[k]), "-o", color=COLOURS[k], lw=2, ms=5, label=k)
        ax.text(N_STIFF + 0.12, abs(ours[k][-1]), labels[k], color=COLOURS[k], fontsize=9, va="center")
    ax.plot(steps, np.abs(ours["exact"]), "--", color="k", lw=1.2, label="exact")
    ax.text(N_STIFF + 0.12, abs(ours["exact"][-1]), "\u00d70.018 per step", fontsize=9, va="center")
    ax.text(2.2, 60, "sign flips every step", fontsize=8.5, color=COLOURS["semi-implicit Euler"], ha="right")
    ax.set_yscale("log")
    ax.set(xlabel=f"step (h = {H_STIFF * 1000:.0f} ms)", ylabel="|velocity| [m/s]", ylim=(1e-9, 1e5),
           xlim=(-0.2, N_STIFF + 1.5))
    ax.set_xticks(steps)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "integrators_stiff.png", dpi=220)
    if not keep_figures:
        plt.close(fig)
    # slide 26: the same damper with smaller steps
    print("\nThe same damper with other steps: velocity factor per step (ours | MuJoCo)")
    print(f"  {'h':>7} {'h b/m':>6} {'semi-implicit':>22} {'implicit':>20} {'RK4':>20} {'exact':>8}")
    for h in (0.002, 0.001, 0.0005, 0.0002):
        z = -h * B_DAMP / M_LIGHT
        ours_f = (1 + z, 1 / (1 - z), 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
        mj_f = []
        for integ, damp in (("Euler", False), ("Euler", True), ("RK4", True)):
            m = mujoco.MjModel.from_xml_string(f"""
            <mujoco><option timestep="{h}" gravity="0 0 0" integrator="{integ}"/>
              <worldbody><body><joint type="slide" axis="1 0 0" damping="{B_DAMP}"/>
                <geom type="sphere" size=".01" mass="{M_LIGHT}"/></body></worldbody></mujoco>""")
            if not damp:
                m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
            d = mujoco.MjData(m)
            d.qvel[0] = 1.0
            mujoco.mj_step(m, d)
            mj_f.append(d.qvel[0])
        cells = "".join(f"{o:10.4f} | {j:<8.4f}" for o, j in zip(ours_f, mj_f))
        print(f"  {h * 1000:5.1f}ms {-z:6.1f} {cells} {np.exp(z):8.4f}")
    print("  (MuJoCo columns: Euler with implicit damping off, Euler default, RK4)")
    # slide 28: the same braking force from a joint or from an actuator, in MuJoCo
    print("\nSame braking force (20 N s/m on 10 g, h = 2 ms) from two sources, velocity after each step:")
    seqs = {}
    for source, joint, act in (("joint damping", 'damping="20"', ""),
                               ("velocity actuator", "", '<actuator><velocity joint="s" kv="20"/></actuator>')):
        for integ in ("Euler", "implicitfast"):
            m = mujoco.MjModel.from_xml_string(f"""
            <mujoco><option timestep="{H_STIFF}" gravity="0 0 0" integrator="{integ}"/>
              <worldbody><body><joint name="s" type="slide" axis="1 0 0" {joint}/>
                <geom type="sphere" size=".01" mass="{M_LIGHT}"/></body></worldbody>{act}</mujoco>""")
            d = mujoco.MjData(m)
            d.qvel[0] = 1.0
            vs = [1.0]
            for _ in range(3):
                mujoco.mj_step(m, d)
                vs.append(d.qvel[0])
            seqs[(source, integ)] = np.array(vs)
            print(f"  {source:18} {integ:12}: " + " -> ".join(f"{v:g}" for v in vs))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    st = np.arange(4)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(st, seqs[("velocity actuator", "Euler")], "s-", color="#c0392b", lw=2, ms=6,
            label="Euler, velocity actuator")
    ax.plot(st, seqs[("joint damping", "Euler")], "o-", color=COLOURS["implicit Euler"], lw=2, ms=6,
            label="Euler, joint damping")
    ax.plot(st, seqs[("velocity actuator", "implicitfast")], "D--", color="#2e4e3f", lw=1.4, ms=7, mfc="none",
            label="implicitfast, either source")
    ax.text(2.05, 9, "sign flips every step", fontsize=8.5, color="#c0392b", va="center")
    ax.set(xlabel=f"step (h = {H_STIFF * 1000:.0f} ms)", ylabel="velocity [m/s]", ylim=(-30, 12))
    ax.set_xticks(st)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "integrators_mujoco_damping.png", dpi=220)
    if not keep_figures:
        plt.close(fig)
    hs = 0.0002
    n = 15
    zs = -hs * B_DAMP / M_LIGHT
    t = np.arange(n + 1) * hs * 1000
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    tt = np.linspace(0, n * hs, 200)
    ax.plot(tt * 1000, np.exp(-B_DAMP / M_LIGHT * tt), "--", color="k", lw=1.3, label="exact")
    curves = {"semi-implicit Euler": 1 + zs, "implicit Euler": 1 / (1 - zs),
              "RK4": 1 + zs + zs**2 / 2 + zs**3 / 6 + zs**4 / 24}
    for k, f in curves.items():
        ax.plot(t, f ** np.arange(n + 1), "o-" if k != "RK4" else "D", color=COLOURS[k], ms=4 if k != "RK4" else 5,
                lw=1.4, mfc="none" if k == "RK4" else COLOURS[k], label=k)
    ax.axvline(0.5, color="0.6", lw=0.8, ls=":")
    ax.text(0.53, 0.92, "37% at 0.5 ms", fontsize=8.5, color="0.4")
    ax.set(xlabel="time [ms]", ylabel="velocity [m/s]", xlim=(0, n * hs * 1000), ylim=(0, 1.02),
           title=f"h = {hs * 1000:.1f} ms (h b/m = {-zs:.1f}): linear axis")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "integrators_stiff_small_h.png", dpi=220)
    if not keep_figures:
        plt.close(fig)
    print(f"\nSaved figures to {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-window", action="store_true", help="terminal output and saved files only")
    args = parser.parse_args()
    if args.no_window:
        matplotlib.use("Agg")
    main(keep_figures=not args.no_window)
    if not args.no_window:
        plt.show()
