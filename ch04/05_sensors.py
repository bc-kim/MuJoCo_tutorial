"""Lecture 4, slides 16-17: what a simulated robot can measure.

Loads sensors.xml (one of every sensor on slide 16), lets it settle, and
  1. reads every sensor and checks the reading against physics,
  2. reads the same values by name and by slicing d.sensordata,
  3. shows that the noise attribute is stored but NOT applied,
  4. adds noise and bias yourself.

Then a MuJoCo viewer runs sensors.xml for 10 s: the servo tilts the arm
smoothly to 0.25 rad and back between 3 s and 6 s, and at 7.5 s the IMU base
is dropped from 0.3 m with a spin (Enter drops it again): the accelerometer reads
0 in free fall, +g at rest, and the gyro shows the spin. The panel lists
every sensor next to the value physics predicts; arrows show the
accelerometer (orange) and the wrist force (green), the red line is the
rangefinder ray. Plots: q1 exact vs with your own noise,
touch and |force|, accelerometer z and gyro z.
Space pauses, Right arrow steps 2 ms, Backspace restarts.

Run:   python 05_sensors.py
       python 05_sensors.py --no-window     (terminal output only)
       python -m mujoco.viewer --mjcf=sensors.xml
macOS: mjpython 05_sensors.py
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import live_view as lv

parser = argparse.ArgumentParser()
parser.add_argument("--no-window", action="store_true",
                    help="terminal output only, no viewer")
parser.add_argument("--speed", type=float, default=1.0,
                    help="playback speed in the viewer (1 = real time)")
args = parser.parse_args()

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "sensors.xml"))
d = mujoco.MjData(m)

# Let everything settle: the base and the load come to rest, the servo holds
# the arm at q = 0.
while d.time < 2.0:
    mujoco.mj_step(m, d)

g = -m.opt.gravity[2]

# --------------------------------------------------------------------------
# 1. Every sensor, with what it should read
# --------------------------------------------------------------------------
print("=== 1. Sensor readings after 2 s at rest ===")
for i in range(m.nsensor):
    s = m.sensor(i)
    print(f"{s.name:10} dim {s.dim[0]}  {np.array2string(d.sensor(s.name).data, precision=4, suppress_small=True)}")

acc = d.sensor("acc").data
print(f"\naccelerometer z = {acc[2]:.3f} m/s^2: a resting IMU reads +g "
      "upward (it measures the support force, not gravity)")
m_hand_load = m.body("hand").mass[0] + m.body("load").mass[0]
print(f"touch = {d.sensor('tip').data[0]:.3f} N, load weight 0.2 * g = {0.2 * g:.3f} N")
print(f"force sensor |F| = {np.linalg.norm(d.sensor('ft_f').data):.3f} N, "
      f"(hand + load) weight = {m_hand_load * g:.3f} N")
# The torque at the wrist is the moment of that weight about the wrist site.
print(f"torque sensor |T| = {np.linalg.norm(d.sensor('ft_t').data):.3f} N*m "
      "(weight of hand + load acting ~8 cm away from the wrist)")
print(f"actuatorfrc = {d.sensor('tau1').data[0]:.3f} N*m holds arm + hand + load")
print(f"rangefinder = {d.sensor('dist').data[0]:.4f} m, site height "
      f"{d.site('range').xpos[2]:.4f} m above the floor")

# --------------------------------------------------------------------------
# 2. Two ways to read: named access, or slicing the packed vector (slide 17)
# --------------------------------------------------------------------------
print("\n=== 2. Named access vs slicing d.sensordata ===")
mujoco.mj_step(m, d)
acc = d.sensor("acc").data           # 3 values
tip = d.sensor("tip").data[0]
a = m.sensor("acc").adr[0]
acc_sliced = d.sensordata[a:a + 3]
print(f"d.sensor('acc').data      = {acc}")
print(f"d.sensordata[{a}:{a + 3}]       = {acc_sliced}")
print(f"m.sensor('acc').adr = {m.sensor('acc').adr}, total nsensordata = {m.nsensordata}")

# --------------------------------------------------------------------------
# 3. The noise attribute is stored, not applied
# --------------------------------------------------------------------------
print("\n=== 3. noise='0.01' on q1 ===")
print(f"m.sensor('q1').noise = {m.sensor('q1').noise}")
# Make the joint move so that the test means something.
d.joint("j1").qvel = 2.0
readings = []
for _ in range(200):
    q_before = d.joint("j1").qpos[0]
    mujoco.mj_step(m, d)
    # mj_step computes sensors at the start of the step, then integrates.
    # So after the step, sensordata belongs to the state BEFORE the step
    # (slide 23 notes): compare with q_before, not with the new d.qpos.
    readings.append(d.sensor("q1").data[0] - q_before)
print(f"sensor - true joint angle over 200 steps: std = {np.std(readings):.2e}, "
      f"max |diff| = {np.max(np.abs(readings)):.2e}  -> exact, no noise added")

# --------------------------------------------------------------------------
# 4. Add noise and bias yourself
# --------------------------------------------------------------------------
print("\n=== 4. Your own noisy sensor ===")
rng = np.random.default_rng(0)
gyro_bias = np.array([0.01, -0.02, 0.005])           # rad/s, constant per run


def read_noisy(name, bias=0.0):
    """Exact reading + bias + Gaussian noise with the std stored in the model."""
    s = m.sensor(name)
    exact = d.sensor(name).data
    std = s.noise[0] if s.noise[0] > 0 else 0.0
    return exact + bias + rng.normal(0.0, std, size=exact.shape)


samples = np.array([read_noisy("q1") for _ in range(1000)]).ravel()
print(f"q1 with model noise: mean {samples.mean():+.4f}, std {samples.std():.4f} "
      f"(true {d.sensor('q1').data[0]:+.4f}, noise 0.01)")
print(f"gyro with bias: {read_noisy('gyr', bias=gyro_bias)} (true ~ 0)")


# ==========================================================================
# Viewer: every sensor, live, next to what physics predicts
# ==========================================================================
T_VIEW = 10.0
KEY_DROP = lv.KEY_ENTER


def servo_target(t):
    """Smooth tilt 0 -> 0.25 rad -> 0 between 3 s and 6 s (the load stays on)."""
    if 3.0 <= t < 6.0:
        return 0.25 * np.sin(np.pi * (t - 3.0) / 3.0) ** 2
    return 0.0


def show_viewer(speed):
    rng_v = np.random.default_rng(1)
    base_free = m.joint(0).dofadr[0]          # the base's free joint
    base_qpos = m.joint(0).qposadr[0]
    st = {"drops": [7.5], "drop_now": False}
    w_hand_load = m_hand_load * g

    f_q = lv.make_figure("q1 [rad]: sensor vs your noise", [0, T_VIEW], [-0.1, 0.5],
                         [("sensordata", lv.COLORS[1]),
                          ("+ N(0, 0.01)", lv.COLORS[0])])
    f_f = lv.make_figure("touch, |force| [N]", [0, T_VIEW], [0, 8],
                         [("touch", lv.COLORS[0]), ("|F| wrist", lv.COLORS[2])])
    f_a = lv.make_figure("acc z [m/s^2], gyro z [rad/s]", [0, T_VIEW], [-5, 15],
                         [("acc z", lv.COLORS[3]), ("gyro z", lv.COLORS[4])],
                         yformat="%.0f")

    def reset():
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        st["drops"] = [7.5]
        lv.clear(f_q, f_f, f_a)

    def tick():
        if (st["drops"] and d.time >= st["drops"][0]) or st["drop_now"]:
            if st["drops"] and d.time >= st["drops"][0]:
                st["drops"].pop(0)
            st["drop_now"] = False
            d.qpos[base_qpos + 2] += 0.3          # lift the base 0.3 m ...
            d.qvel[base_free:base_free + 6] = [0, 0, 0, 0, 0, 3.0]  # ... spin, drop
        d.ctrl[0] = servo_target(d.time)
        mujoco.mj_step(m, d)
        if round(d.time / m.opt.timestep) % 5 == 0 and d.time <= T_VIEW:
            t = d.time
            q1 = d.sensor("q1").data[0]
            lv.add_point(f_q, 1, t, q1 + rng_v.normal(0, m.sensor("q1").noise[0]))
            lv.add_point(f_q, 0, t, q1)
            lv.add_point(f_f, 0, t, d.sensor("tip").data[0])
            lv.add_point(f_f, 1, t, np.linalg.norm(d.sensor("ft_f").data))
            lv.add_point(f_a, 0, t, np.clip(d.sensor("acc").data[2], -5, 15))
            lv.add_point(f_a, 1, t, np.clip(d.sensor("gyr").data[2], -5, 15))

    def draw(scn):
        # Accelerometer: the vector in the IMU frame, rotated to world.
        imu = d.site("imu")
        acc_w = imu.xmat.reshape(3, 3) @ d.sensor("acc").data
        lv.add_arrow(scn, imu.xpos, imu.xpos + 0.02 * acc_w, (1, 0.5, 0, 1), 0.012)
        # Force sensor: force on the hand from the arm, site frame -> world.
        wr = d.site("wrist")
        f_w = wr.xmat.reshape(3, 3) @ d.sensor("ft_f").data
        lv.add_arrow(scn, wr.xpos, wr.xpos + 0.04 * f_w, (0.2, 0.8, 0.2, 1), 0.01)
        # Rangefinder: along the site's +z axis, as far as it reads.
        rs = d.site("range")
        dist = d.sensor("dist").data[0]
        if dist > 0:
            end = rs.xpos + dist * rs.xmat.reshape(3, 3)[:, 2]
            lv.add_segment(scn, rs.xpos, end, (0.9, 0.1, 0.1, 1), 0.003)
        lv.add_label(scn, imu.xpos + [-0.1, 0, 0.25], "accelerometer")
        lv.add_label(scn, wr.xpos + [-0.1, 0, 0.3], "wrist force")

    def panel():
        r = lambda name: d.sensor(name).data
        fmt = lambda v: np.array2string(np.asarray(v), precision=3,
                                        suppress_small=True, floatmode="fixed")
        rows = [
            ("q1 jointpos", f"{r('q1')[0]:+.4f} rad   noise={m.sensor('q1').noise[0]}"
                            " stored, NOT applied"),
            ("qd1 jointvel", f"{r('qd1')[0]:+.4f} rad/s"),
            ("tau1 actuatorfrc", f"{r('tau1')[0]:+.3f} N*m"),
            ("acc accelerometer", f"{fmt(r('acc'))}   at rest +{g:.2f} on z, "
                                  "free fall 0"),
            ("gyr gyro", f"{fmt(r('gyr'))} rad/s"),
            ("base_quat framequat", fmt(r("base_quat"))),
            ("tip touch", f"{r('tip')[0]:.3f} N   load 0.2 g = {0.2 * g:.3f} N"),
            ("ft_f force", f"|F| {np.linalg.norm(r('ft_f')):.3f} N   (hand+load) g"
                           f" = {w_hand_load:.3f} N"),
            ("ft_t torque", f"|T| {np.linalg.norm(r('ft_t')):.3f} N*m"),
            ("dist rangefinder", f"{r('dist')[0]:.4f} m   site height "
                                 f"{d.site('range').xpos[2]:.4f} m"),
            ("time", f"{d.time:.2f} s   (servo target {servo_target(d.time):.1f} rad)"),
        ]
        return [(lv.GRID.mjGRID_TOPLEFT, "\n".join(a for a, _ in rows),
                 "\n".join(b for _, b in rows))]

    def camera(cam):
        cam.distance, cam.elevation, cam.azimuth = 2.3, -12, 90
        cam.lookat[:] = [0.05, 0, 0.45]

    def drop_key():
        st["drop_now"] = True

    lv.run(m, d, tick=tick, reset=reset, sim_dt=m.opt.timestep, speed=speed,
           draw=draw, panels=panel, plots=lambda: [f_a, f_f, f_q],
           camera=camera, keys=lv.Keys({KEY_DROP: ("Enter: drop + spin the IMU base", drop_key)}),
           finished=lambda: d.time >= T_VIEW - 1e-9)


if not args.no_window:
    print("\nOpening the viewer: every sensor, live. Close it to end.")
    show_viewer(args.speed)
