"""
demo.py — Live PyBullet demo of the Drone Maze environment.

Usage:
    # Heuristic policy (no training needed)
    python demo.py

    # Load a trained PPO model
    python demo.py --algo ppo

    # Load a trained SAC model
    python demo.py --algo sac --maze 1 --episodes 5
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env.drone_maze_env import DroneMazeEnv


# ------------------------------------------------------------------ #
#  Heuristic "fly toward goal" policy                                  #
# ------------------------------------------------------------------ #

def heuristic_policy(obs: np.ndarray) -> np.ndarray:
    """Simple proportional controller: point toward goal, adjust height."""
    goal_rel = obs[6:9]   # (dx, dy, dz) to goal
    vel      = obs[9:12]

    dist = np.linalg.norm(goal_rel)
    if dist < 1e-3:
        return np.zeros(4, dtype=np.float32)

    direction = goal_rel / dist

    # Throttle: go up if below goal, down if above
    throttle = float(np.clip(direction[2] * 2.0 - vel[2] * 0.5, -0.9, 0.9))
    pitch    = float(np.clip(direction[0] * 1.5 - vel[0] * 0.3, -1.0, 1.0))
    roll     = float(np.clip(direction[1] * 1.5 - vel[1] * 0.3, -1.0, 1.0))
    yaw      = 0.0

    return np.array([throttle, pitch, roll, yaw], dtype=np.float32)


# ------------------------------------------------------------------ #
#  Main demo loop                                                      #
# ------------------------------------------------------------------ #

def run_demo(algo: str = 'heuristic', maze_id: int = 0, episodes: int = 3):
    print()
    print('=' * 52)
    print(f'  Drone Maze Demo')
    print(f'  Algorithm : {algo.upper()}')
    print(f'  Maze      : {maze_id}')
    print(f'  Episodes  : {episodes}')
    print('=' * 52)

    model = None
    if algo in ('ppo', 'sac'):
        try:
            from stable_baselines3 import PPO, SAC
        except ImportError:
            print('[ERROR] stable-baselines3 not installed. Run: pip install stable-baselines3')
            sys.exit(1)

        path = f'models/{algo}_drone.zip'
        cls  = PPO if algo == 'ppo' else SAC

        if os.path.exists(path):
            print(f'Loading {algo.upper()} model from {path} ...')
            model = cls.load(path)
        else:
            print(f'[WARN] No model found at {path}. Falling back to heuristic.')

    env = DroneMazeEnv(render_mode='human', maze_id=maze_id)

    print('\nPyBullet window should now be open. Close it or press Ctrl+C to stop.\n')

    try:
        for ep in range(1, episodes + 1):
            obs, _ = env.reset()
            done   = False
            total_reward = 0.0

            while not done:
                action = model.predict(obs, deterministic=True)[0] if model else heuristic_policy(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

            if info['reached_goal']:
                status = 'REACHED GOAL ✓'
            elif info['collision']:
                status = 'COLLISION ✗'
            else:
                status = 'TIMEOUT'

            print(
                f'  Episode {ep:2d}/{episodes}  [{status:<15}]  '
                f'steps={info["steps"]:>4}  '
                f'energy={info["total_energy"]:>7.1f}  '
                f'reward={total_reward:>8.1f}'
            )

    except KeyboardInterrupt:
        print('\nStopped by user.')

    finally:
        env.close()
        print('\nDemo finished.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Drone Navigation Live Demo')
    ap.add_argument(
        '--algo', choices=['heuristic', 'ppo', 'sac'], default='heuristic',
        help='Policy to run (default: heuristic)',
    )
    ap.add_argument('--maze',     type=int, default=0,  choices=[0, 1, 2], help='Maze ID (0-2)')
    ap.add_argument('--episodes', type=int, default=3,  help='Number of episodes')
    args = ap.parse_args()

    run_demo(algo=args.algo, maze_id=args.maze, episodes=args.episodes)
