"""Visualization utilities: reward curves and PPO vs SAC comparison charts."""

import os
from typing import Dict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from stable_baselines3.common.results_plotter import load_results, ts2xy
    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False


def plot_rewards(
    log_dirs: Dict[str, str],
    title: str = 'Training Reward Curve',
    save_path: str = 'logs/rewards.png',
    smooth_window: int = 50,
):
    """Plot smoothed episodic rewards from SB3 Monitor logs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = False

    for label, log_dir in log_dirs.items():
        if not os.path.isdir(log_dir):
            print(f'[WARN] log dir not found: {log_dir}')
            continue
        if not _SB3_AVAILABLE:
            print('[WARN] stable-baselines3 not installed, skipping reward plot.')
            continue
        try:
            x, y = ts2xy(load_results(log_dir), 'timesteps')
            if len(y) == 0:
                continue
            y_smooth = _smooth(y, smooth_window)
            ax.plot(x, y_smooth, linewidth=2, label=label)
            ax.fill_between(x, y_smooth - np.std(y) * 0.3,
                               y_smooth + np.std(y) * 0.3, alpha=0.12)
            plotted = True
        except Exception as e:
            print(f'[WARN] Could not load {label}: {e}')

    if not plotted:
        ax.text(0.5, 0.5, 'No data yet — run training first.',
                ha='center', va='center', transform=ax.transAxes, fontsize=13)

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Episode Reward', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, save_path)


def plot_success_comparison(
    results: Dict[str, Dict[int, dict]],
    save_path: str = 'logs/comparison.png',
):
    """Bar chart comparing PPO vs SAC success rates per maze."""
    mazes  = sorted({mid for r in results.values() for mid in r})
    algos  = list(results.keys())
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    x     = np.arange(len(mazes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (algo, color) in enumerate(zip(algos, colors)):
        rates = [results[algo].get(m, {}).get('success_rate', 0) * 100 for m in mazes]
        bars  = ax.bar(x + i * width, rates, width, label=algo, color=color, alpha=0.85)
        for bar, rate in zip(bars, rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f'{rate:.0f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold',
            )

    ax.set_xlabel('Maze', fontsize=12)
    ax.set_ylabel('Success Rate (%)', fontsize=12)
    ax.set_title('PPO vs SAC — Success Rate by Maze', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([f'Maze {m}' for m in mazes])
    ax.set_ylim(0, 120)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save(fig, save_path)


def plot_energy_comparison(
    results: Dict[str, Dict[int, dict]],
    save_path: str = 'logs/energy.png',
):
    """Bar chart comparing energy usage per maze."""
    mazes  = sorted({mid for r in results.values() for mid in r})
    algos  = list(results.keys())
    colors = ['#2196F3', '#FF5722']

    x     = np.arange(len(mazes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (algo, color) in enumerate(zip(algos, colors)):
        energies = [results[algo].get(m, {}).get('avg_energy', 0) for m in mazes]
        ax.bar(x + i * width, energies, width, label=algo, color=color, alpha=0.85)

    ax.set_xlabel('Maze', fontsize=12)
    ax.set_ylabel('Average Energy', fontsize=12)
    ax.set_title('PPO vs SAC — Energy Consumption', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([f'Maze {m}' for m in mazes])
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save(fig, save_path)


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode='same')


def _save(fig, path: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Saved -> {path}')


if __name__ == '__main__':
    # Quick smoke-test with dummy data
    dummy = {
        'PPO': {0: {'success_rate': 0.8, 'avg_time': 320, 'avg_energy': 45.2},
                1: {'success_rate': 0.6, 'avg_time': 480, 'avg_energy': 62.0},
                2: {'success_rate': 0.4, 'avg_time': 700, 'avg_energy': 80.1}},
        'SAC': {0: {'success_rate': 0.9, 'avg_time': 290, 'avg_energy': 39.5},
                1: {'success_rate': 0.7, 'avg_time': 420, 'avg_energy': 55.3},
                2: {'success_rate': 0.5, 'avg_time': 620, 'avg_energy': 71.8}},
    }
    plot_success_comparison(dummy)
    plot_energy_comparison(dummy)
    plot_rewards({'PPO': 'logs/ppo', 'SAC': 'logs/sac'})
    print('All plots generated.')
