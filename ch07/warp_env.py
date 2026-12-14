"""Batched cart-pole on MuJoCo Warp, seen from PyTorch (helper for 10_*.py).

N worlds live in one mujoco_warp Data on the GPU. Everything the RL loop
needs is a torch op on a zero-copy view of a Warp array:

    qpos = wp.to_torch(d.qpos)     # (N, nq) float32, same GPU memory
    ctrl = wp.to_torch(d.ctrl)     # writing ctrl[:] = a  sets the actions

so observations, rewards, terminations and per-world resets never leave
the GPU. The physics step itself (frame_skip x mjw.step) is recorded once
in a CUDA graph and replayed with one call per control step.

Tasks
  balance  start near upright, +1 per step, episode ends if the pole tips
           past 0.4 rad (23 deg) or the cart moves more than 2 m off centre
  swingup  start hanging down, reward in [0, 1] = how upright, centred,
           calm and cheap it is (dm_control style); no failure, only the
           time limit. (Terminating at the rail end does not work here: with
           ~0 reward while hanging, crashing early costs the policy nothing.)
"""

import math

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

# Cart 1 kg on a slider, 1 m pole of 0.1 kg on a hinge, 10 N motor.
# hinge = 0 is upright. The rail ends at +-2.4 m (a slider joint limit, the
# only constraint); no contacts (contype=0), so the solver has little to do.
CARTPOLE_XML = """
<mujoco model="cartpole">
  <option timestep="0.01"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4"
             rgb2=".1 .2 .3" width="300" height="300" mark="edge" markrgb=".2 .3 .4"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos="0 -2 4" dir="0 0.4 -1"/>
    <geom name="floor" type="plane" pos="0 0 -1.2" size="4 2 0.1" material="grid" contype="0" conaffinity="0"/>
    <geom name="rail" type="capsule" fromto="-2.4 0 0 2.4 0 0" size="0.02" rgba=".5 .5 .5 1" contype="0" conaffinity="0"/>
    <body name="cart">
      <joint name="slider" type="slide" axis="1 0 0" limited="true" range="-2.4 2.4"/>
      <geom type="box" size="0.2 0.12 0.06" mass="1" rgba=".9 .6 .2 1" contype="0" conaffinity="0"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 1" size="0.03" mass="0.1" rgba=".3 .6 .9 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="slider" gear="10" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class WarpCartPole:
    obs_dim = 5   # x, cos(theta), sin(theta), x_dot, theta_dot
    act_dim = 1   # cart force in [-1, 1] (times gear 10 N)

    def __init__(self, nworld, task="balance", frame_skip=2, max_steps=500,
                 seed=0, device="cuda:0"):
        self.n, self.task = nworld, task
        self.frame_skip, self.max_steps = frame_skip, max_steps
        self.device = torch.device(device)
        self.mjm = mujoco.MjModel.from_xml_string(CARTPOLE_XML)
        self.dt = self.mjm.opt.timestep * frame_skip    # control period, s

        with wp.ScopedDevice(device):
            self.m = mjw.put_model(self.mjm)
            self.d = mjw.put_data(self.mjm, mujoco.MjData(self.mjm),
                                  nworld=nworld, nconmax=1, njmax=2)

        # Zero-copy torch views of the Warp arrays (same GPU memory).
        self.qpos = wp.to_torch(self.d.qpos)            # (N, 2)
        self.qvel = wp.to_torch(self.d.qvel)            # (N, 2)
        self.ctrl = wp.to_torch(self.d.ctrl)            # (N, 1)
        self.warm = wp.to_torch(self.d.qacc_warmstart)  # (N, 2)
        self.time = wp.to_torch(self.d.time)            # (N,)

        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        # steps: time-limit counter; ep_len, ep_return: episode statistics
        self.steps = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.ep_len = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.ep_return = torch.zeros(nworld, device=self.device)
        self.graph = None

    # -- physics -----------------------------------------------------------
    def capture(self):
        """Compile the kernels, then record frame_skip steps in a CUDA graph."""
        mjw.step(self.m, self.d)                 # first call compiles
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(self.frame_skip):
                mjw.step(self.m, self.d)
        self.graph = cap.graph

    def physics(self):
        wp.capture_launch(self.graph)            # frame_skip x mjw.step

    # -- per-world reset, on the GPU ------------------------------------------
    def _rand(self, *shape, scale=1.0):
        u = torch.rand(*shape, generator=self.gen, device=self.device)
        return (2 * u - 1) * scale

    def reset_worlds(self, mask):
        """Give the worlds where mask is True a fresh random start state."""
        q0 = torch.stack([self._rand(self.n, scale=0.1),
                          self._rand(self.n, scale=0.1)], dim=1)
        if self.task == "swingup":
            q0[:, 1] += math.pi                  # hanging down
        v0 = self._rand(self.n, 2, scale=0.05)
        m = mask[:, None]
        # torch.where + copy_ writes into the Warp arrays in place
        self.qpos.copy_(torch.where(m, q0, self.qpos))
        self.qvel.copy_(torch.where(m, v0, self.qvel))
        self.warm.masked_fill_(m, 0.0)           # solver warm start
        self.time.masked_fill_(mask, 0.0)
        self.steps.masked_fill_(mask, 0)
        self.ep_len.masked_fill_(mask, 0)
        self.ep_return.masked_fill_(mask, 0.0)

    def reset(self, stagger=False):
        """Reset all worlds. stagger=True starts each world at a random
        point of its time limit, so that the episodes do not all end at the
        same step (smoother statistics, a better mixed batch)."""
        self.reset_worlds(torch.ones(self.n, dtype=torch.bool,
                                     device=self.device))
        if stagger:
            self.steps.random_(0, self.max_steps, generator=self.gen)
        return self.observe()

    # -- observation, reward, termination: torch ops on the views -------------
    def observe(self):
        x, th = self.qpos[:, 0], self.qpos[:, 1]
        return torch.stack([x, torch.cos(th), torch.sin(th),
                            self.qvel[:, 0], self.qvel[:, 1]], dim=1)

    def step(self, action):
        """One control step for all worlds. Returns
        (obs, reward, terminated, truncated, final_obs, finished_returns_mask).
        obs is after auto-reset; final_obs is the last obs before it."""
        u = action.clamp(-1.0, 1.0)
        self.ctrl.copy_(u)                       # actions -> Warp, no copy
        self.physics()

        x, th = self.qpos[:, 0], self.qpos[:, 1]
        if self.task == "balance":
            reward = torch.ones(self.n, device=self.device)
            terminated = (x.abs() > 2.0) | (torch.cos(th) < math.cos(0.4))
        else:
            upright = 0.5 * (1 + torch.cos(th))
            centred = 0.5 * (1 + torch.exp(-x * x))
            small_u = 0.8 + 0.2 * torch.exp(-u[:, 0] ** 2)
            slow = 0.5 * (1 + torch.exp(-0.1 * self.qvel[:, 1] ** 2))
            reward = upright * centred * small_u * slow
            terminated = torch.zeros_like(x, dtype=torch.bool)   # time limit only
        bad = ~torch.isfinite(self.qpos).all(dim=1)   # exploded world
        terminated = terminated | bad
        reward = torch.where(bad, torch.zeros_like(reward), reward)

        self.steps += 1
        self.ep_len += 1
        self.ep_return += reward
        truncated = (self.steps >= self.max_steps) & ~terminated
        done = terminated | truncated

        final_obs = self.observe()
        finished = (done, self.ep_return.clone(), self.ep_len.clone())
        self.reset_worlds(done)
        return self.observe(), reward, terminated, truncated, final_obs, \
            finished
