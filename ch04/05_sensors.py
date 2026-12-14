"""Lecture 4, slides 9-10: what a simulated robot can measure.

Loads sensors.xml (one of every sensor on slide 9), lets it settle, and
  1. reads every sensor and checks the reading against physics,
  2. reads the same values by name and by slicing d.sensordata,
  3. shows that the noise attribute is stored but NOT applied,
  4. adds noise and bias yourself.

Run:   python 05_sensors.py
       python -m mujoco.viewer --mjcf=sensors.xml
"""

from pathlib import Path

import mujoco
import numpy as np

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
# 2. Two ways to read: named access, or slicing the packed vector (slide 10)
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
    # (slide 12 notes): compare with q_before, not with the new d.qpos.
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
