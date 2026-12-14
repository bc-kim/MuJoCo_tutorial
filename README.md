# Robot Simulation with MuJoCo: Example Code

Example code for an 8-lecture course on robot simulation with MuJoCo and Genesis,
from BEAR Lab (Bioinspired Embodied AI and Robotics Lab), SKKU.

| # | Lecture | Code |
|---|---|---|
| 1 | Robot simulation overview and MuJoCo basics | [ch01](ch01/) |
| 2 | MJCF modeling and collision geometry | coming soon |
| 3 | Computation pipeline and contact tuning | coming soon |
| 4 | Actuators, sensors and control | coming soon |
| 5 | Manipulation and model predictive control | coming soon |
| 6 | Reinforcement learning with MuJoCo | coming soon |
| 7 | GPU parallel simulation with MJX and MuJoCo Warp | coming soon |
| 8 | Deformable simulation with MuJoCo Flex and Genesis | coming soon |

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12 on Windows.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone <this repository>
cd <repository folder>
uv sync
cd ch01
uv run python 05_analytic_check.py
```

With pip:

```bash
pip install mujoco mediapy matplotlib numpy imageio-ffmpeg
```

Each lecture folder has its own README listing which script goes with which slide.
