"""Train a PPO agent on DroneMazeEnv using Stable-Baselines3."""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from env.drone_maze_env import DroneMazeEnv


def _make_env(maze_id: int = 0):
    def _init():
        return Monitor(DroneMazeEnv(maze_id=maze_id))
    return _init


def train_ppo(
    total_timesteps: int = 500_000,
    n_envs: int = 4,
    maze_id: int = 0,
    save_path: str = 'models/ppo_drone',
    log_path: str = 'logs/ppo',
):
    os.makedirs('models',  exist_ok=True)
    os.makedirs(log_path, exist_ok=True)

    env      = make_vec_env(_make_env(maze_id=maze_id), n_envs=n_envs)
    eval_env = Monitor(DroneMazeEnv(maze_id=maze_id))

    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=log_path,
        verbose=1,
    )

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=save_path + '_best',
            log_path=log_path,
            eval_freq=10_000,
            n_eval_episodes=5,
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=50_000,
            save_path=save_path + '_checkpoints',
            name_prefix='ppo_drone',
        ),
    ]

    print(f'Training PPO for {total_timesteps:,} timesteps on maze {maze_id}...')
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)

    model.save(save_path)
    print(f'Saved -> {save_path}.zip')
    env.close()
    eval_env.close()
    return model


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--timesteps', type=int, default=500_000)
    ap.add_argument('--n_envs',   type=int, default=4)
    ap.add_argument('--maze',     type=int, default=0)
    args = ap.parse_args()

    train_ppo(total_timesteps=args.timesteps, n_envs=args.n_envs, maze_id=args.maze)
