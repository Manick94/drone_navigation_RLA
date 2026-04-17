You are an expert AI researcher and robotics engineer.

Your task is to generate a COMPLETE, PRODUCTION-READY project in a SINGLE Markdown (.md) file.

Project Title:
Autonomous Drone Navigation in a Simulated 3D Maze Using Reinforcement Learning (PPO & SAC)

---

## OUTPUT REQUIREMENTS (VERY IMPORTANT)

- Output EVERYTHING in ONE `.md` file
- The markdown must be clean, structured, and GitHub-ready
- Include:
  - Explanation
  - Architecture
  - Code (Python)
  - Setup instructions
  - Folder structure
  - Training scripts
  - Evaluation scripts
  - Visualization

- Use proper markdown headings (#, ##, ###)
- Use code blocks with language tags (`python, `bash)
- Make it directly usable as a GitHub README + project guide

---

## PROJECT SPECIFICATIONS

### Problem:

Build an RL-based autonomous drone that navigates a 3D maze while:

- Avoiding obstacles
- Reaching a goal efficiently
- Minimizing energy usage

### Environment:

- Use PyBullet (preferred) or AirSim
- Simulate a quadrotor drone
- 3D maze with:
  - Walls, gaps, varying heights
  - Dynamic obstacles (optional advanced)

- Include physics simulation

### Observation Space:

- Drone position (x, y, z)
- Orientation (roll, pitch, yaw)
- Goal relative position (dx, dy, dz)
- Velocity
- Distance to nearest obstacle
- (Optional) LiDAR or depth simulation

### Action Space:

- Continuous control:
  - Throttle
  - Pitch
  - Roll
  - Yaw

---

## IMPLEMENTATION REQUIREMENTS

### 1. Environment Code

- Create a custom Gymnasium environment
- Name: `DroneMazeEnv`
- Include:
  - reset()
  - step()
  - reward function
  - collision detection
  - goal detection

### 2. Reward Function

- +100 → reaching goal
- -50 → collision
- -1 → per timestep
- -0.1 \* energy usage

### 3. RL Algorithms

Implement BOTH:

- PPO (using Stable-Baselines3)
- SAC (using Stable-Baselines3)

### 4. Training Pipeline

- Training script for PPO
- Training script for SAC
- Logging (TensorBoard)
- Model saving

### 5. Evaluation

- Test on unseen mazes
- Print:
  - Success rate
  - Time to goal
  - Energy consumption

### 6. Visualization

- Render drone movement in PyBullet GUI
- Plot:
  - Rewards vs episodes
  - Success rate comparison (PPO vs SAC)

---

## PROJECT STRUCTURE (MANDATORY)

Include this:

project/
│── env/
│ └── drone_maze_env.py
│── train/
│ ├── train_ppo.py
│ └── train_sac.py
│── eval/
│ └── evaluate.py
│── utils/
│ └── visualization.py
│── models/
│── logs/
│── requirements.txt
│── README.md

---

## ADDITIONAL REQUIREMENTS

- Include installation steps (pip install ...)
- Include requirements.txt content
- Use clean, well-commented Python code
- Keep code lightweight (can run on laptop)
- Avoid GPU-heavy dependencies
- Add tips for running on Google Colab

---

## ADVANCED (IMPORTANT)

- Add curriculum learning suggestion
- Add explanation of PPO vs SAC differences
- Add performance comparison table
- Add future improvements section

---

## FINAL OUTPUT FORMAT

Return ONLY the markdown file content.

Do NOT add explanations outside markdown.

The markdown should look like a professional open-source GitHub project.

Make it impressive, clean, and ready to deploy.
