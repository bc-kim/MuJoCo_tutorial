# Robot Simulation with MuJoCo: Example Code

Example code for an 8-lecture course on robot simulation with MuJoCo and Genesis,
from BEAR Lab (Bioinspired Embodied AI and Robotics Lab), SKKU.

| # | Lecture | Code |
|---|---|---|
| 1 | Robot simulation overview and MuJoCo basics | [ch01](ch01/) |
| 2 | MJCF modeling and collision geometry | [ch02](ch02/) |
| 3 | Computation pipeline and contact tuning | [ch03](ch03/) |
| 4 | Actuators, sensors and control | [ch04](ch04/) |
| 5 | Manipulation and model predictive control | [ch05](ch05/) |
| 6 | Reinforcement learning with MuJoCo | [ch06](ch06/) |
| 7 | GPU parallel simulation with MJX and MuJoCo Warp | [ch07](ch07/) |
| 8 | Deformable simulation with MuJoCo Flex and Genesis | [ch08](ch08/) |

## Setup

Tested with MuJoCo 4.1.0 and Python 3.12 on Windows 11 (RTX 5090).

Install [uv](https://docs.astral.sh/uv/) (Windows: `winget install astral-sh.uv`), then:

```bash
git clone <this repository>
cd <repository folder>
uv sync                      # Lectures 1-5: MuJoCo, NumPy, SciPy, Menagerie models
uv sync --extra rl           # + Lecture 6: Gymnasium, Stable-Baselines3, PyTorch
uv sync --extra gpu          # + Lecture 7: MJX (JAX), MuJoCo Warp, MuJoCo Playground
uv sync --extra deformable   # + Lecture 8: Genesis
uv sync --all-extras         # everything
```

Run a script from its lecture folder:

```bash
cd ch01
uv run python 05_analytic_check.py
```

Notes:
- Robot models from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) are downloaded
  on first use by `robot_descriptions` (into `~/.cache/robot_descriptions`).
- PyTorch is installed from the CUDA 13.0 wheel index on Windows and Linux.
- JAX has no GPU support on native Windows, so MJX runs on the CPU there; use Linux or WSL2 for MJX on a GPU.
  MuJoCo Warp and Genesis use the NVIDIA GPU on Windows too.
- Generated videos, plots and trained models go to each lecture's `outputs/` folder, which is not committed.

Each lecture folder has its own README listing which script goes with which slide.
