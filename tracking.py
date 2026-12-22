"""
tracking.py (v2 — Silent Offline W&B + Local Charts)
----------------------------------------------------
Configures W&B strictly in silent offline mode BEFORE importing wandb so no login prompt,
error, or offline-mode warning is triggered (works cleanly on Kaggle & locally).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List

os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_CONSOLE"] = "off"

import matplotlib.pyplot as plt
import numpy as np

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import wandb

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False


class OfflineRunLogger:
    """Silent offline W&B context manager + local metric history."""

    def __init__(self, project: str, run_name: str, config: Dict[str, Any], save_dir: str = "wandb"):
        self.project = project
        self.run_name = run_name
        self.config = config
        self.save_dir = save_dir
        self._run = None
        self.history: List[Dict[str, Any]] = []

    def __enter__(self) -> "OfflineRunLogger":
        if WANDB_AVAILABLE:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._run = wandb.init(
                    project=self.project,
                    name=self.run_name,
                    config=self.config,
                    dir=self.save_dir,
                    mode="offline",
                    reinit="finish_previous",
                    settings=wandb.Settings(silent=True, console="off"),
                )
        return self

    def log(self, metrics: Dict[str, Any], step: int | None = None) -> None:
        entry = dict(metrics)
        if step is not None:
            entry["step"] = step
        self.history.append(entry)
        if self._run is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._run.log(metrics, step=step)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._run is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._run.finish()
            self._run = None


MODEL_COLORS = {
    "A2C": "#E69F00",
    "PPO": "#0072B2",
    "SAC": "#009E73",
}


def _moving_average(values: List[float], window: int = 15) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def save_results_json(results: Dict[str, Any], path: str = "results/all_results.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def load_results_json(path: str = "results/all_results.json") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(
    best_runs: Dict[str, Dict[str, Any]],
    env_name: str,
    save_dir: str = "charts",
) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(f"{env_name} — Training Curves (Best Hyperparameters)", fontsize=13, fontweight="bold")

    for model_name, run in best_runs.items():
        color = MODEL_COLORS.get(model_name, None)
        label = f"{model_name} (γ={run['gamma']}, lr={run['lr']:.0e})"
        rewards = run["train_rewards"]
        durations = run["train_durations"]

        ma_r = _moving_average(rewards, window=15)
        axes[0].plot(rewards, alpha=0.18, color=color)
        axes[0].plot(np.arange(len(rewards) - len(ma_r), len(rewards)), ma_r, label=label, color=color, linewidth=2)

        ma_d = _moving_average(durations, window=15)
        axes[1].plot(durations, alpha=0.18, color=color)
        axes[1].plot(np.arange(len(durations) - len(ma_d), len(durations)), ma_d, label=label, color=color, linewidth=2)

    axes[0].set_title("Episode Return (15-ep Moving Avg)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Episode Duration (15-ep Moving Avg)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    out_path = str(Path(save_dir) / f"{env_name}_training_curves.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hyperparam_heatmaps(
    grid_runs: Dict[str, List[Dict[str, Any]]],
    env_name: str,
    gammas: List[float],
    lrs: List[float],
    save_dir: str = "charts",
) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    models = list(grid_runs.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 4.2))
    if len(models) == 1:
        axes = [axes]

    fig.suptitle(f"{env_name} — Hyperparameter Tuning (Mean Last-20 Episode Return)", fontsize=13, fontweight="bold")

    for ax, model_name in zip(axes, models):
        mat = np.full((len(gammas), len(lrs)), np.nan)
        for run in grid_runs[model_name]:
            gi = gammas.index(run["gamma"])
            li = lrs.index(run["lr"])
            mat[gi, li] = run["final_avg_reward"]

        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(lrs)))
        ax.set_xticklabels([f"{lr:.0e}" for lr in lrs])
        ax.set_yticks(range(len(gammas)))
        ax.set_yticklabels([str(g) for g in gammas])
        ax.set_xlabel("Learning Rate")
        ax.set_ylabel("Discount Factor (γ)")

        for i in range(len(gammas)):
            for j in range(len(lrs)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color="white", fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = str(Path(save_dir) / f"{env_name}_hyperparam_heatmap.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_test_stability(
    eval_runs: Dict[str, Dict[str, Any]],
    env_name: str,
    save_dir: str = "charts",
) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(f"{env_name} — 100-Episode Test Stability (Episode Duration)", fontsize=13, fontweight="bold")

    box_data, box_labels, box_colors = [], [], []
    for model_name, ev in eval_runs.items():
        durations = ev["test_durations"]
        mean_d = float(np.mean(durations))
        std_d = float(np.std(durations))
        color = MODEL_COLORS.get(model_name, None)

        axes[0].plot(
            range(1, len(durations) + 1),
            durations,
            label=f"{model_name} (mean={mean_d:.1f} ± {std_d:.1f})",
            color=color,
            alpha=0.85,
            linewidth=1.4,
        )
        box_data.append(durations)
        box_labels.append(model_name)
        box_colors.append(color)

    axes[0].set_title("Test Episode Duration Over 100 Episodes")
    axes[0].set_xlabel("Test Episode")
    axes[0].set_ylabel("Duration (Steps)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    bp = axes[1].boxplot(box_data, tick_labels=box_labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], box_colors):
        if color:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
    axes[1].set_title("Duration Distribution (Lower Spread = More Stable)")
    axes[1].set_ylabel("Duration (Steps)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = str(Path(save_dir) / f"{env_name}_test_stability.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_time_comparison(
    summary_rows: List[Dict[str, Any]],
    save_dir: str = "charts",
) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    envs = sorted(list({r["env"] for r in summary_rows}))
    models = sorted(list({r["model"] for r in summary_rows}))

    x = np.arange(len(envs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for idx, model_name in enumerate(models):
        times = []
        for env_name in envs:
            match = [r["train_time_sec"] for r in summary_rows if r["env"] == env_name and r["model"] == model_name]
            times.append(match[0] if match else 0.0)
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, times, width, label=model_name, color=MODEL_COLORS.get(model_name, None))

    ax.set_title("Best-Config Training Time Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(envs)
    ax.set_ylabel("Training Time (seconds)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_path = str(Path(save_dir) / "training_time_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
