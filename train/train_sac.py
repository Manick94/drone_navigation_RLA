"""Train a SAC agent on DroneMazeEnv using Stable-Baselines3."""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from env.drone_maze_env import DroneMazeEnv


def train_sac(
    total_timesteps: int = 500_000,
    maze_id: int = 0,
    save_path: str = 'models/sac_drone',
    log_path: str = 'logs/sac',
):
    os.makedirs('models',  exist_ok=True)
    os.makedirs(log_path, exist_ok=True)

    env      = Monitor(DroneMazeEnv(maze_id=maze_id))
    eval_env = Monitor(DroneMazeEnv(maze_id=maze_id))

    model = SAC(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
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
            name_prefix='sac_drone',
        ),
    ]

    print(f'Training SAC for {total_timesteps:,} timesteps on maze {maze_id}...')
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
    ap.add_argument('--maze',     type=int, default=0)
    args = ap.parse_args()

    train_sac(total_timesteps=args.timesteps, maze_id=args.maze)
