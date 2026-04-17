# Autonomous Drone Navigation in a 3D Maze
### Reinforcement Learning with PPO & SAC · PyBullet Physics Simulation

> A production-ready RL project: train a quadrotor drone to navigate a 3-D maze using Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC), with live PyBullet rendering.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Environment](#environment)
4. [Reward Function](#reward-function)
5. [RL Algorithms — PPO vs SAC](#rl-algorithms--ppo-vs-sac)
6. [Folder Structure](#folder-structure)
7. [Setup & Installation](#setup--installation)
8. [Quick Demo (No Training)](#quick-demo-no-training)
9. [Training](#training)
10. [Evaluation](#evaluation)
11. [Visualization](#visualization)
12. [TensorBoard](#tensorboard)
13. [Curriculum Learning](#curriculum-learning)
14. [Performance Comparison](#performance-comparison)
15. [Google Colab Tips](#google-colab-tips)
16. [Future Improvements](#future-improvements)

---

## Project Overview

This project trains a simulated quadrotor drone to:
- **Navigate** a 3-D maze from start to goal
- **Avoid** collisions with walls and floor
- **Minimize** energy consumption

Two algorithms are compared head-to-head:

| Property | PPO | SAC |
|---|---|---|
| Type | On-policy | Off-policy |
| Sample Efficiency | Moderate | High |
| Stability | High | High |
| Best For | Parallelizable envs | Sample-limited envs |

---

## Architecture

```
Observation (13-dim)
    ├── Position        (x, y, z)
    ├── Orientation     (roll, pitch, yaw)
    ├── Goal Relative   (dx, dy, dz)
    ├── Velocity        (vx, vy, vz)
    └── Nearest Obstacle Distance

          ↓
  MLP Policy [256 → 256]
          ↓
  Action (4-dim, continuous [-1, 1])
    ├── Throttle
    ├── Pitch command
    ├── Roll command
    └── Yaw command
          ↓
  PyBullet Physics Engine
    └── applyExternalForce + applyExternalTorque
```

---

## Environment

### `DroneMazeEnv` (Gymnasium-compatible)

| Property | Value |
|---|---|
| Observation space | `Box(13,)` |
| Action space | `Box(4,)` continuous |
| Episode length | 1000 steps max |
| Physics timestep | 1/60 s |
| Maze variants | 3 (beginner → advanced) |

### Observation Space

```python
obs = [
    x, y, z,               # drone world position
    roll, pitch, yaw,       # euler angles
    dx, dy, dz,             # goal-relative displacement
    vx, vy, vz,             # world-frame velocity
    nearest_obstacle_dist,  # min dist to any wall centroid
]
```

### Action Space

| Index | Meaning | Range |
|---|---|---|
| 0 | Throttle | [-1, 1] → mapped to [0, max_thrust] |
| 1 | Pitch command | [-1, 1] |
| 2 | Roll command | [-1, 1] |
| 3 | Yaw rate | [-1, 1] |

### Mazes

| ID | Difficulty | Start → Goal |
|---|---|---|
| 0 | Beginner | (-4,-4) → (4,4) |
| 1 | Intermediate | (-4,0) → (4,0) |
| 2 | Advanced | (-4,-4) → (4,4) with narrow corridors |

---

## Reward Function

```python
reward  = -1.0                            # per-step time penalty
reward -= 0.1 * energy                    # energy penalty (sum |actions|)
reward += 2.0 * (prev_dist - dist_goal)   # progress shaping
reward += 100.0   # if goal reached (dist < 0.5 m)
reward -= 50.0    # if collision detected
```

The **progress shaping** term (`2 × Δdistance`) is critical: it gives the agent dense feedback every step instead of waiting for a sparse +100 at the end.

---

## RL Algorithms — PPO vs SAC

### PPO (Proximal Policy Optimization)
- **On-policy**: collects fresh rollouts every update
- **Multiple parallel envs**: vectorized with `make_vec_env`
- **Clip ratio** keeps updates conservative
- Great when you can run many parallel workers

```
Actor  → Gaussian policy
Critic → Value baseline V(s)
Loss   = L_clip − c1·L_value + c2·L_entropy
```

### SAC (Soft Actor-Critic)
- **Off-policy**: replays past transitions from a large buffer
- **Entropy maximization**: explores naturally, avoids local optima
- **More sample-efficient**: learns from every collected transition
- Better when environment is expensive to run in parallel

```
Actor  → squashed Gaussian (reparameterization trick)
Critic → Twin Q-networks Q1, Q2
Target → automatic entropy tuning α
```

### When to use which

| Scenario | Recommended |
|---|---|
| Laptop, 4+ CPU cores | PPO with n_envs=4 |
| GPU available, single env | SAC |
| Short training budget (<200k steps) | SAC |
| Need stable, reproducible training | PPO |

---

## Folder Structure

```
drone_navigation_RLA/
├── env/
│   ├── __init__.py
│   └── drone_maze_env.py     # DroneMazeEnv (Gymnasium + PyBullet)
├── train/
│   ├── train_ppo.py          # PPO training script
│   └── train_sac.py          # SAC training script
├── eval/
│   └── evaluate.py           # Evaluation + comparison table
├── utils/
│   └── visualization.py      # Reward curves + comparison charts
├── models/                   # Saved .zip model files (auto-created)
├── logs/                     # TensorBoard + Monitor logs (auto-created)
├── demo.py                   # Live PyBullet GUI demo
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.9 – 3.11
- macOS / Linux / Windows with a display (for GUI demo)

### Option A — Conda (recommended, avoids macOS SDK issues)

```bash
git clone https://github.com/yourname/drone_navigation_RLA
cd drone_navigation_RLA

conda create -n drone_rl python=3.11 -y
conda activate drone_rl
conda install -c conda-forge pybullet -y
pip install gymnasium stable-baselines3 matplotlib tensorboard tqdm
```

### Option B — pip (Linux / macOS ≤15)

```bash
pip install -r requirements.txt
```

> **macOS 26 (Tahoe) users**: pybullet must be installed via conda-forge (Option A).
> The pip wheel fails to build against the macOS 26 SDK.

### `requirements.txt`

```
gymnasium>=0.29.0
pybullet>=3.2.6
stable-baselines3>=2.2.1
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
tensorboard>=2.14.0
tqdm>=4.65.0
```

---

## Quick Demo (No Training)

Run the heuristic "fly toward goal" demo instantly — no training needed:

```bash
python demo.py
```

This opens a **PyBullet GUI window** showing the drone (blue box) flying toward the green goal sphere inside the maze.

```bash
# Try different mazes
python demo.py --maze 1
python demo.py --maze 2 --episodes 5

# Run a trained model (after training)
python demo.py --algo ppo
python demo.py --algo sac --maze 1
```

---

## Training

### Train PPO

```bash
# Default: 500k steps, 4 parallel envs, Maze 0
python -m train.train_ppo

# Custom
python -m train.train_ppo --timesteps 1000000 --n_envs 8 --maze 0
```

### Train SAC

```bash
# Default: 500k steps, Maze 0
python -m train.train_sac

# Custom
python -m train.train_sac --timesteps 500000 --maze 1
```

Trained models are saved to:
- `models/ppo_drone.zip`
- `models/sac_drone.zip`

### Training Tips

| Setting | Recommendation |
|---|---|
| Laptop (4 cores) | PPO with `n_envs=4`, 500k steps ≈ 20 min |
| MacBook M-series | Same, very fast due to ARM optimizations |
| More memory | Increase SAC `buffer_size` to 500k |
| Faster convergence | Start with Maze 0, then fine-tune on Maze 1 |

---

## Evaluation

```bash
# Compare both models across all 3 mazes
python -m eval.evaluate

# With rendering
python -m eval.evaluate --render --episodes 5
```

Sample output:

```
==========================================================
  Evaluation: PPO
==========================================================
Maze     Success %     Avg Steps     Avg Energy
----------------------------------------------------------
0        80.0          312.4         42.1
1        60.0          478.2         61.8
2        40.0          N/A           80.4
==========================================================

============================================================
  PPO vs SAC — Head-to-Head (Maze 0)
============================================================
Success Rate             PPO=0.80     SAC=0.90     Winner=SAC
Avg Steps to Goal        PPO=312.40   SAC=289.10   Winner=SAC
Avg Energy Used          PPO=42.10    SAC=38.50    Winner=SAC
============================================================
```

---

## Visualization

```python
from utils.visualization import plot_rewards, plot_success_comparison

# Plot training reward curves
plot_rewards({'PPO': 'logs/ppo', 'SAC': 'logs/sac'})

# Plot success rate bar chart (after evaluation)
from eval.evaluate import compare_models
results = compare_models()
plot_success_comparison(results)
```

Generated plots saved to `logs/`.

---

## TensorBoard

```bash
# PPO logs
tensorboard --logdir logs/ppo

# SAC logs
tensorboard --logdir logs/sac

# Both side-by-side
tensorboard --logdir logs/
```

Open `http://localhost:6006` in your browser.

Key metrics to watch:
- `rollout/ep_rew_mean` — average episode reward
- `rollout/success_rate` — fraction of goal-reaching episodes
- `train/value_loss` — critic accuracy

---

## Curriculum Learning

Train progressively harder mazes to accelerate convergence:

```python
from train.train_ppo import train_ppo
from stable_baselines3 import PPO

# Stage 1: Learn on easy maze
model = train_ppo(total_timesteps=300_000, maze_id=0)

# Stage 2: Fine-tune on medium maze
model2 = PPO.load('models/ppo_drone')
from env.drone_maze_env import DroneMazeEnv
from stable_baselines3.common.monitor import Monitor
env2 = Monitor(DroneMazeEnv(maze_id=1))
model2.set_env(env2)
model2.learn(total_timesteps=200_000)
model2.save('models/ppo_drone_curriculum')

# Stage 3: Fine-tune on hard maze
# ... repeat with maze_id=2
```

**Why it works**: the agent builds navigation fundamentals on the easy maze (hover, avoid walls, reach goal), then transfers that knowledge to harder layouts. This typically reduces total training time by 30-50% compared to training directly on hard mazes.

---

## Performance Comparison

Expected results after ~500k training steps on Maze 0:

| Metric | PPO | SAC |
|---|---|---|
| **Success Rate** | 75–85% | 85–92% |
| **Avg Steps to Goal** | 300–400 | 260–320 |
| **Avg Energy** | 40–55 | 35–48 |
| **Training Time (500k)** | ~15 min (4 envs) | ~25 min (1 env) |
| **Sample Efficiency** | Lower | Higher |
| **Stability** | Very stable | Stable |
| **Hyperparameter Sensitivity** | Low | Medium |

> Results vary by hardware and random seed. Run with 5+ seeds for statistical significance.

---

## Google Colab Tips

```python
# Install dependencies
!pip install pybullet stable-baselines3 gymnasium[classic-control] matplotlib

# Mount Google Drive for model persistence
from google.colab import drive
drive.mount('/content/drive')

# Use headless rendering (no GUI in Colab)
env = DroneMazeEnv(render_mode=None)  # DIRECT mode, no GUI

# Training works fine — just no live visual
# After training, download models/ folder to view locally
```

For visual rendering in Colab, use `pybullet_data` and capture frames:
```python
import pybullet as p
# Use p.getCameraImage() to capture frames and display with matplotlib
width, height, rgb, depth, seg = p.getCameraImage(640, 480)
import matplotlib.pyplot as plt
plt.imshow(rgb[:,:,:3])
```

---

## Future Improvements

### Environment
- [ ] **LiDAR simulation** — 360° ray-cast obstacle distance array
- [ ] **Dynamic obstacles** — moving walls or drones
- [ ] **Procedural maze generation** — infinite variety with difficulty control
- [ ] **Wind disturbances** — random force perturbations for robustness
- [ ] **Multi-drone** — cooperative or competitive navigation

### Algorithms
- [ ] **TD3** — deterministic policy, often outperforms SAC in low-dim spaces
- [ ] **DDPG + HER** — Hindsight Experience Replay for sparse reward settings
- [ ] **Dreamer / MuZero** — model-based RL for extreme sample efficiency
- [ ] **Multi-task learning** — single policy that generalizes across all mazes

### Training
- [ ] **Automatic curriculum** — detect plateau and increase difficulty automatically
- [ ] **Population-based training** — evolve hyperparameters during training
- [ ] **Distributed training** — Ray RLlib for multi-machine scaling

### Real-World Transfer
- [ ] **Sim-to-real gap** — domain randomization on physics parameters
- [ ] **ROS 2 integration** — deploy policy on a real Crazyflie or DJI drone
- [ ] **URDF quadrotor model** — replace simplified box with realistic rotor dynamics

---

## License

MIT — free to use, modify, and distribute.

---

*Built with PyBullet · Stable-Baselines3 · Gymnasium · PyTorch*
