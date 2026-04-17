"""Evaluate and compare PPO vs SAC agents on DroneMazeEnv."""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, List, Optional

import numpy as np
from stable_baselines3 import PPO, SAC

from env.drone_maze_env import DroneMazeEnv


def evaluate_model(
    model,
    model_name: str,
    maze_ids: List[int] = [0, 1, 2],
    n_episodes: int = 10,
    render: bool = False,
) -> Dict[int, dict]:
    results: Dict[int, dict] = {}

    for maze_id in maze_ids:
        env = DroneMazeEnv(
            render_mode='human' if render else None,
            maze_id=maze_id,
        )
        successes, times, energies = 0, [], []

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            if info['reached_goal']:
                successes += 1
                times.append(info['steps'])
            energies.append(info['total_energy'])

        env.close()
        results[maze_id] = {
            'success_rate': successes / n_episodes,
            'avg_time':     float(np.mean(times)) if times else float('inf'),
            'avg_energy':   float(np.mean(energies)),
        }

    _print_table(model_name, results)
    return results


def compare_models(
    ppo_path: str  = 'models/ppo_drone',
    sac_path: str  = 'models/sac_drone',
    maze_ids: List[int] = [0, 1, 2],
    n_episodes: int = 10,
) -> Dict[str, Dict[int, dict]]:
    results: Dict[str, Dict[int, dict]] = {}

    for algo, path, cls in [('PPO', ppo_path, PPO), ('SAC', sac_path, SAC)]:
        if not os.path.exists(path + '.zip'):
            print(f'[SKIP] {algo} model not found at {path}.zip')
            continue
        print(f'Loading {algo} from {path}.zip ...')
        model = cls.load(path)
        results[algo] = evaluate_model(model, algo, maze_ids=maze_ids, n_episodes=n_episodes)

    if len(results) == 2:
        _print_comparison(results)

    return results


# ------------------------------------------------------------------ #
#  Pretty printing                                                     #
# ------------------------------------------------------------------ #

def _print_table(name: str, results: Dict[int, dict]):
    print(f'\n{"="*58}')
    print(f'  Evaluation: {name}')
    print(f'{"="*58}')
    print(f'{"Maze":<8} {"Success %":<13} {"Avg Steps":<13} {"Avg Energy":<12}')
    print(f'{"-"*58}')
    for mid, r in results.items():
        sr   = r['success_rate'] * 100
        time = r['avg_time']
        eng  = r['avg_energy']
        time_str = f'{time:.1f}' if time != float('inf') else 'N/A'
        print(f'{mid:<8} {sr:<13.1f} {time_str:<13} {eng:<12.2f}')
    print(f'{"="*58}\n')


def _print_comparison(results: Dict[str, Dict[int, dict]]):
    print('\n' + '='*62)
    print('  PPO vs SAC — Head-to-Head (Maze 0)')
    print('='*62)
    metrics = [
        ('success_rate', 'Success Rate',       'higher'),
        ('avg_time',     'Avg Steps to Goal',  'lower'),
        ('avg_energy',   'Avg Energy Used',    'lower'),
    ]
    for key, label, better in metrics:
        pv = results['PPO'][0][key]
        sv = results['SAC'][0][key]
        if better == 'higher':
            winner = 'PPO' if pv >= sv else 'SAC'
        else:
            winner = 'PPO' if pv <= sv else 'SAC'
        pv_s = f'{pv:.2f}' if pv != float('inf') else 'N/A'
        sv_s = f'{sv:.2f}' if sv != float('inf') else 'N/A'
        print(f'{label:<25}  PPO={pv_s:<8} SAC={sv_s:<8} Winner={winner}')
    print('='*62 + '\n')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--render',   action='store_true')
    args = ap.parse_args()

    compare_models(n_episodes=args.episodes)
