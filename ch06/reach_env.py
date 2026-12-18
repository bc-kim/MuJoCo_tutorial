"""Lecture 6, slides 20, 21, 29, 30: a custom Gymnasium environment for a 7-joint arm.

ReachEnv wraps arm.xml as a Gymnasium environment: the code of slide 20 (shortened
there), plus the domain randomization of slides 29 and 30:

  observation  7 joint angles + 7 joint velocities + 3 goal coordinates = 17
  action       7 target joint angles (position actuators), ctrlrange of arm.xml
  reward       -distance from the end-effector site "ee" to the goal [m]
  terminated   distance < 1 cm (the task itself ended: goal reached)
  truncated    5 s of simulated time have passed (we stopped watching)

With randomize=True every reset draws new link masses, motor strengths and an
action delay, and the observation gets encoder noise (slides 26, 28-30).

The test-condition arguments (mass_scale, strength_scale, push_force,
delay_steps) are used by 09_compare_dr.py to test a trained policy on a
changed robot.

This file is a module, imported by the numbered scripts. Quick check:
Run:   python reach_env.py
"""

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

HERE = Path(__file__).parent
ARM_XML = HERE / "arm.xml"

FRAME_SKIP = 10        # 10 physics steps of 2 ms = one policy step of 20 ms (50 Hz)
EPISODE_TIME = 5.0     # [s] time limit -> truncated
SUCCESS_DIST = 0.01    # [m] goal reached -> terminated
MAX_DELAY = 2          # action delay of 0, 1 or 2 policy steps (0-40 ms), slide 30


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, randomize=False, render_mode=None,
                 mass_scale=1.0, strength_scale=1.0, push_force=0.0,
                 delay_steps=0):
        # --- slide 20: load the model, define the spaces --------------------
        self.m = mujoco.MjModel.from_xml_path(str(ARM_XML))
        self.d = mujoco.MjData(self.m)
        lo, hi = self.m.actuator_ctrlrange.T
        # Box casts the float64 ctrlrange to float32, as on the slide.
        self.action_space = gym.spaces.Box(lo.astype(np.float32),
                                           hi.astype(np.float32), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

        self.randomize = randomize
        self.render_mode = render_mode
        self._renderer = None

        # Fixed test conditions (used by 09_compare_dr.py, not during training).
        self.mass_scale = mass_scale
        self.strength_scale = strength_scale
        self.push_force = push_force
        self.fixed_delay = delay_steps

        # --- slide 29: store the nominal values ONCE ------------------------
        # Randomization always scales from these. Scaling the already
        # randomized values would make the parameters drift a little further
        # every episode (05_randomization.py shows this bug).
        self.mass0 = self.m.body_mass.copy()
        self.inertia0 = self.m.body_inertia.copy()
        self.friction0 = self.m.geom_friction.copy()
        self.gain0 = self.m.actuator_gainprm[:, 0].copy()   # kp of each servo
        self.bias0 = self.m.actuator_biasprm[:, 1].copy()   # -kp of each servo
        self.ee = self.m.site("ee").id
        self.push_body = self.m.body("link7").id
        self.goal = np.zeros(3)

    # ------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random

        # --- slide 29: domain randomization in reset -------------------------
        if self.randomize:
            s = r.uniform(0.8, 1.2, self.m.nbody)                 # masses +-20 %
            k = r.uniform(0.9, 1.1, self.m.nu)                    # motor strength +-10 %
            # The first version of slide 29 set friction to an absolute value; scaling the nominal
            # value is consistent with "scale from the nominal values".
            # (This arm has no contacts, so friction has no effect here.)
            f = r.uniform(0.5, 1.5)
            self.delay = int(r.integers(0, MAX_DELAY + 1))        # slide 30
        else:
            s, k, f = np.ones(self.m.nbody), np.ones(self.m.nu), 1.0
            self.delay = self.fixed_delay
        s = s * self.mass_scale
        k = k * self.strength_scale

        self.m.body_mass[:] = self.mass0 * s                  # keep inertia consistent
        self.m.body_inertia[:] = self.inertia0 * s[:, None]
        self.m.geom_friction[:, 0] = self.friction0[:, 0] * f
        # Motor strength. The first version of slide 29 scaled actuator_gear, which is right for
        # motor (torque) actuators. These are POSITION actuators: their
        # stiffness lives in gainprm[0] (= kp) and biasprm[1] (= -kp), and both
        # must change together. Scaling the gear of a position actuator would
        # move its target angle instead (see 05_randomization.py).
        self.m.actuator_gainprm[:, 0] = self.gain0 * k
        self.m.actuator_biasprm[:, 1] = self.bias0 * k

        mujoco.mj_resetData(self.m, self.d)
        if self.randomize:
            # Random initial state (slide 28): small offsets from the home pose.
            self.d.qpos[:] = r.uniform(-0.1, 0.1, self.m.nq)

        # Slide 20: goal in a 0.6 m cube in front of the robot.
        self.goal = r.uniform(-0.3, 0.3, 3) + [0.5, 0, 0.3]
        self.d.mocap_pos[0] = self.goal                       # move the green marker

        # Pushes (slide 28 / slide 34): a force on the hand for 0.1 s.
        self.push = np.zeros(3)
        self.push_time = 0.2
        if self.push_force > 0:                               # fixed test push
            ang = r.uniform(0, 2 * np.pi)
            self.push = self.push_force * np.array([np.cos(ang), np.sin(ang), 0.0])
        elif self.randomize and r.random() < 0.5:             # random training push
            ang = r.uniform(0, 2 * np.pi)
            self.push = r.uniform(0, 30) * np.array([np.cos(ang), np.sin(ang), 0.0])
            self.push_time = r.uniform(0.0, 2.0)

        # --- slide 30: action delay buffer ----------------------------------
        self.buf = deque([np.zeros(self.m.nu)] * (MAX_DELAY + 1), maxlen=MAX_DELAY + 1)

        mujoco.mj_forward(self.m, self.d)
        return self._obs(), {}

    # ------------------------------------------------------------------------
    def step(self, action):
        # Slide 30: the command applied now is the one chosen `delay` steps ago.
        self.buf.append(np.array(action, dtype=np.float64))   # copy: SB3 may reuse arrays
        self.d.ctrl[:] = self.buf[-1 - self.delay]

        # External push during [push_time, push_time + 0.1 s)
        pushing = self.push_time <= self.d.time < self.push_time + 0.1
        self.d.xfrc_applied[self.push_body, :3] = self.push if pushing else 0.0

        mujoco.mj_step(self.m, self.d, nstep=FRAME_SKIP)  # policy at 50 Hz with h = 2 ms
        dist = np.linalg.norm(self.d.site(self.ee).xpos - self.goal)
        terminated = bool(dist < SUCCESS_DIST)            # goal reached
        truncated = bool(self.d.time > EPISODE_TIME - 1e-9)   # time limit
        return self._obs(), -dist, terminated, truncated, {"dist": dist,
                                                            "is_success": terminated}

    # ------------------------------------------------------------------------
    def _obs(self):
        """Slide 20 notes: 7 joint angles + 7 joint velocities + goal = 17 numbers.

        Everything here is something a real arm can sense (slide 21): encoder
        angles, their rates, and the commanded goal in the robot base frame.
        With randomize=True the angles get encoder noise (slide 29). The noise
        goes into the observation only, never into d.qpos itself.
        """
        q = self.d.qpos.copy()
        if self.randomize:
            q += self.np_random.normal(0, 0.005, self.m.nq)  # encoder noise
        return np.concatenate([q, self.d.qvel, self.goal])

    # ------------------------------------------------------------------------
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=480, width=640)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0.38, 0, 0.42]
            self._cam.distance = 1.7
            self._cam.azimuth = 135
            self._cam.elevation = -20
        self._renderer.update_scene(self.d, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_reach_env(**kwargs):
    """ReachEnv with the policy's actions scaled to [-1, 1].

    Slide 20 uses the actuator ctrlrange (here about +-2.8 rad) directly as the
    action space. PPO starts with an action spread of std = 1 and works best
    when the actions are of unit size, so Stable-Baselines3 recommends a
    symmetric [-1, 1] action space (check_env warns about it). RescaleAction
    maps -1 .. 1 linearly onto the ctrlrange of each actuator. In our tests this
    halved the remaining distance after 1 M steps of training
    (-57 -> -29 mean episode reward). All training and test scripts use it.
    """
    return gym.wrappers.RescaleAction(ReachEnv(**kwargs), -1.0, 1.0)


def load_policy(name_or_path):
    """Load a policy saved by 06_train_reach.py, with its observation normalizer.

    Training wraps the envs in VecNormalize (slide 21: "normalize to roughly
    unit size"), so the policy expects normalized observations. The running
    mean and std are saved next to the model as vecnormalize_<name>.pkl and
    must be applied at test time too. Returns policy(obs) -> action, using
    deterministic=True, the action you would deploy (slide 32).
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    path = Path(name_or_path)
    if not path.suffix:
        path = HERE / "outputs" / f"ppo_reach_{name_or_path}.zip"
    stats = path.with_name(path.stem.replace("ppo_reach_", "vecnormalize_") + ".pkl")
    model = PPO.load(path, device="cpu")
    vn = VecNormalize.load(str(stats), DummyVecEnv([make_reach_env]))
    vn.training = False                       # freeze the statistics

    def policy(obs, deterministic=True):
        action, _ = model.predict(vn.normalize_obs(obs), deterministic=deterministic)
        return action

    policy.model = model
    policy.vecnormalize = vn                  # for the critic plot in 04_actor_critic.py
    return policy



def closest_reach(goal, starts=6, iters=200, damping=0.05, seed=0):
    """How close can the hand get to `goal` at all? [m] (slides 36-37)

    A goal the arm cannot reach is a failure for any policy. This solves the
    inverse kinematics with damped least squares (Math for Robotics 7-2),
    joint limits respected, from the home pose and 5 random poses, and returns
    the smallest remaining distance: about 0 for a reachable goal.
    """
    m = mujoco.MjModel.from_xml_path(str(ARM_XML))
    d = mujoco.MjData(m)
    ee = m.site("ee").id
    lo, hi = m.jnt_range.T
    rng = np.random.default_rng(seed)
    J = np.zeros((3, m.nv))
    best = np.inf
    for s in range(starts):
        q = np.zeros(m.nq) if s == 0 else rng.uniform(lo, hi)
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e = np.asarray(goal) - d.site_xpos[ee]
            if np.linalg.norm(e) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, J, None, ee)
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), e)
            q = np.clip(q + dq, lo, hi)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        best = min(best, float(np.linalg.norm(np.asarray(goal) - d.site_xpos[ee])))
        if best < 1e-3:
            break
    return best

if __name__ == "__main__":
    env = ReachEnv()
    obs, _ = env.reset(seed=0)
    print(f"observation shape {obs.shape}, action shape {env.action_space.shape}")
    print(f"goal = {env.goal}")
    total, steps = 0.0, 0
    while True:
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        total += rew
        steps += 1
        if term or trunc:
            break
    print(f"random policy: {steps} steps, return {total:.1f}, "
          f"final distance {info['dist']:.3f} m, terminated={term}, truncated={trunc}")
