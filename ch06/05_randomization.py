"""Lecture 6, slides 15-18: domain randomization and action delay, checked in code.

  1. What one randomized reset changes (slides 16-17): masses, motor strength,
     delay, noise. Nominal values are stored once and never touched.
  2. The bug the slide 17 note warns about: scaling the already randomized
     values makes the parameters drift further every episode.
  3. Motor strength of a POSITION actuator: scaling actuator_gear (slide 17
     code) vs scaling gainprm[0] and biasprm[1] together (slide 17 notes).
  4. The delay buffer of slide 18: when does a new command reach d.ctrl?
  5. Encoder noise goes into the observation, never into d.qpos.

Run:   python 05_randomization.py
"""

import mujoco
import numpy as np

from reach_env import ARM_XML, ReachEnv


def hold_pose(m, target, steps=1500):
    """Hold joint targets for 3 s and return the settled joint angles."""
    d = mujoco.MjData(m)
    d.qpos[:] = target
    d.ctrl[:] = target
    mujoco.mj_step(m, d, nstep=steps)
    return d.qpos.copy()


def main():
    # ----------------------------------------------------------------------
    # 1. One randomized reset after another
    # ----------------------------------------------------------------------
    print("=== 1. Five randomized resets (ReachEnv(randomize=True)) ===")
    env = ReachEnv(randomize=True)
    m = env.m
    i2 = m.body("link2").id
    print(f"nominal: link2 mass {env.mass0[i2]:.2f} kg, kp of a2 {env.gain0[1]:.0f} N m/rad")
    print(f"{'reset':>5} {'link2 mass':>10} {'link2 Iyy':>9} {'kp a2':>6} "
          f"{'friction':>8} {'delay':>9} {'push [N]':>8}")
    for k in range(5):
        env.reset(seed=k)
        print(f"{k:5d} {m.body_mass[i2]:10.2f} {m.body_inertia[i2, 1]:9.4f} "
              f"{m.actuator_gainprm[1, 0]:6.0f} {m.geom_friction[0, 0]:8.2f} "
              f"{env.delay * 20:6d} ms {np.linalg.norm(env.push):8.1f}")
    ratio = m.body_mass[1:] / env.mass0[1:]
    print("Mass and inertia are scaled by the same factor, so each link stays a")
    print(f"consistent rigid body: inertia/mass ratio unchanged "
          f"({np.allclose(m.body_inertia[1:] / env.inertia0[1:], ratio[:, None])}).")

    # ----------------------------------------------------------------------
    # 2. Never scale the already randomized values
    # ----------------------------------------------------------------------
    print("\n=== 2. 1000 episodes: scale nominal vs scale the current value ===")
    rng = np.random.default_rng(0)
    mass0 = 2.5
    right = [mass0 * rng.uniform(0.8, 1.2) for _ in range(1000)]
    wrong, mass = [], mass0
    for _ in range(1000):
        mass *= rng.uniform(0.8, 1.2)       # BUG: compounds episode after episode
        wrong.append(mass)
    print(f"from nominal : min {min(right):.2f} kg, max {max(right):.2f} kg (stays in 2.0-3.0)")
    print(f"compounding  : after 10 episodes {wrong[9]:.2f} kg, after 1000 episodes "
          f"{wrong[-1]:.2e} kg (a random walk)")

    # ----------------------------------------------------------------------
    # 3. Motor strength for position actuators
    # ----------------------------------------------------------------------
    print("\n=== 3. 'Motor strength +10%' on the position servos of arm.xml ===")
    target = np.array([0, 1.0, 0, -1.5, 0, 0.5, 0])
    m0 = mujoco.MjModel.from_xml_path(str(ARM_XML))
    q_nom = hold_pose(m0, target)

    m_gear = mujoco.MjModel.from_xml_path(str(ARM_XML))
    m_gear.actuator_gear[:, 0] *= 1.1                     # slide 17 code
    q_gear = hold_pose(m_gear, target)

    m_kp = mujoco.MjModel.from_xml_path(str(ARM_XML))
    m_kp.actuator_gainprm[:, 0] *= 1.1                    # slide 17 notes
    m_kp.actuator_biasprm[:, 1] *= 1.1
    q_kp = hold_pose(m_kp, target)

    print(f"target joint 2 = {target[1]:.3f} rad (shoulder, carries the arm against gravity)")
    print(f"  nominal                : settles at {q_nom[1]:.3f} rad (sag {q_nom[1] - target[1]:+.3f})")
    print(f"  gear x 1.1             : settles at {q_gear[1]:.3f} rad (sag {q_gear[1] - target[1]:+.3f})")
    print(f"  gainprm, biasprm x 1.1 : settles at {q_kp[1]:.3f} rad (sag {q_kp[1] - target[1]:+.3f})")
    print("With a position actuator the 'length' is gear*q, so the servo drives")
    print("gear*q to ctrl: a larger gear moves the target to ctrl/gear (a calibration")
    print("error), and also multiplies the stiffness by gear^2. Scaling kp in gainprm[0]")
    print("and biasprm[1] together changes only the stiffness: a 10% stiffer servo sags 10% less.")
    print("actuator_gear is the right knob only for motor (torque) actuators.")

    # ----------------------------------------------------------------------
    # 4. The delay buffer (slide 18)
    # ----------------------------------------------------------------------
    print("\n=== 4. Delay buffer: a new command at policy step 3 ===")
    for delay in range(3):
        env = ReachEnv(delay_steps=delay)
        env.reset(seed=0)
        applied = []
        for k in range(7):
            a = np.full(7, 0.5 if k >= 3 else 0.0, dtype=np.float32)
            env.step(a)
            applied.append(f"{env.d.ctrl[0]:.1f}")
        print(f"  delay {delay} ({delay * 20:2d} ms): ctrl[0] at steps 0-6 = "
              f"{' '.join(applied)}")
    print("The command chosen at step 3 reaches the motor at step 3 + delay.")

    # ----------------------------------------------------------------------
    # 5. Noise in the observation, not in the state
    # ----------------------------------------------------------------------
    print("\n=== 5. Encoder noise ===")
    env = ReachEnv(randomize=True)
    obs, _ = env.reset(seed=0)
    print(f"d.qpos[:3]  = {env.d.qpos[:3].round(4)}   (the true state)")
    print(f"obs[:3]     = {obs[:3].round(4)}   (what the policy sees, +- 5 mrad noise)")


if __name__ == "__main__":
    main()
