"""
experiments.py (v2 — Improved & Kaggle-Ready)
---------------------------------------------
Training, hyperparameter grid search, 100-episode evaluation, and RecordVideo
pipeline for CMPS458 Assignment 4 (PPO, Discrete SAC, A2C).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

from models import A2CAgent, DiscreteSACAgent, PPOAgent, set_seed
from tracking import (
    OfflineRunLogger,
    plot_hyperparam_heatmaps,
    plot_test_stability,
    plot_training_curves,
    plot_training_time_comparison,
    save_results_json,
)

DEFAULT_ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
DEFAULT_MODELS = ["PPO", "SAC", "A2C"]
DEFAULT_GAMMAS = [0.5, 0.7, 0.9]
DEFAULT_LRS = [1e-3, 1e-4, 1e-5]

DEFAULT_EPISODES = {
    "CartPole-v1": 400,
    "Acrobot-v1": 350,
    "MountainCar-v0": 350,
}

# Early-stopping thresholds (20-episode moving average return)
SOLVED_THRESHOLDS = {
    "CartPole-v1": 490.0,
    "Acrobot-v1": -95.0,
    "MountainCar-v0": -115.0,
}


def make_agent(model_name: str, state_dim: int, action_dim: int, lr: float, gamma: float):
    name = model_name.upper()
    if name == "A2C":
        return A2CAgent(state_dim=state_dim, action_dim=action_dim, lr=lr, gamma=gamma)
    if name == "PPO":
        return PPOAgent(state_dim=state_dim, action_dim=action_dim, lr=lr, gamma=gamma)
    if name == "SAC":
        return DiscreteSACAgent(state_dim=state_dim, action_dim=action_dim, lr=lr, gamma=gamma)
    raise ValueError(f"Unknown model_name: {model_name}")


def train_single_run(
    env_name: str,
    model_name: str,
    gamma: float,
    lr: float,
    num_episodes: int = 400,
    seed: int = 42,
    project: str = "CMPS458_Assignment4_v2",
    ppo_rollout_steps: int = 256,
    a2c_rollout_steps: int = 32,
    sac_warmup_steps: int = 500,
    sac_update_every: int = 4,
) -> Tuple[Any, Dict[str, Any]]:
    """Train one (env, model, gamma, lr) configuration and log silently to offline W&B."""
    set_seed(seed)
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = make_agent(model_name, state_dim, action_dim, lr=lr, gamma=gamma)
    run_name = f"{env_name}_{model_name}_g{gamma}_lr{lr:.0e}"
    config = {
        "env": env_name,
        "model": model_name,
        "gamma": gamma,
        "lr": lr,
        "num_episodes": num_episodes,
        "seed": seed,
    }

    train_rewards: List[float] = []
    train_durations: List[int] = []
    rollout = []
    total_steps = 0
    solved_thresh = SOLVED_THRESHOLDS.get(env_name, None)

    t_start = time.perf_counter()

    with OfflineRunLogger(project=project, run_name=run_name, config=config) as logger:
        for ep in range(1, num_episodes + 1):
            state, _ = env.reset(seed=seed + ep)
            ep_reward = 0.0
            ep_steps = 0
            last_metrics: Dict[str, float] = {}

            while True:
                action, log_prob = agent.select_action(state, deterministic=False)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                ep_reward += float(reward)
                ep_steps += 1
                total_steps += 1

                if model_name.upper() == "A2C":
                    rollout.append((state, action, float(reward), next_state, terminated))
                    if len(rollout) >= a2c_rollout_steps or done:
                        last_metrics = agent.update(rollout)
                        rollout = []

                elif model_name.upper() == "PPO":
                    rollout.append((state, action, log_prob, float(reward), next_state, terminated))
                    if len(rollout) >= ppo_rollout_steps:
                        last_metrics = agent.update(rollout)
                        rollout = []

                elif model_name.upper() == "SAC":
                    agent.store_transition(state, action, float(reward), next_state, terminated)
                    if total_steps >= sac_warmup_steps and (total_steps % sac_update_every == 0):
                        m = agent.update()
                        if m is not None:
                            last_metrics = m

                state = next_state
                if done:
                    break

            train_rewards.append(ep_reward)
            train_durations.append(ep_steps)

            log_payload = {
                "episode": ep,
                "train/reward": ep_reward,
                "train/duration": ep_steps,
            }
            for k, v in last_metrics.items():
                log_payload[f"train/{k}"] = v
            logger.log(log_payload, step=ep)

            # Early stopping if solved over the last 20 episodes
            if solved_thresh is not None and len(train_rewards) >= 20:
                if float(np.mean(train_rewards[-20:])) >= solved_thresh:
                    break

        if model_name.upper() == "PPO" and len(rollout) > 0:
            agent.update(rollout)

    train_time_sec = time.perf_counter() - t_start
    env.close()

    tail = min(20, len(train_rewards))
    run_info = {
        "env": env_name,
        "model": model_name,
        "gamma": gamma,
        "lr": lr,
        "episodes_trained": len(train_rewards),
        "train_time_sec": round(train_time_sec, 2),
        "train_rewards": train_rewards,
        "train_durations": train_durations,
        "final_avg_reward": float(np.mean(train_rewards[-tail:])),
        "final_avg_duration": float(np.mean(train_durations[-tail:])),
    }
    return agent, run_info


def evaluate_agent(
    agent: Any,
    env_name: str,
    num_episodes: int = 100,
    seed: int = 1000,
) -> Dict[str, Any]:
    """Run 100 test episodes and track test episode durations and rewards."""
    env = gym.make(env_name)
    test_rewards: List[float] = []
    test_durations: List[int] = []

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_steps = 0
        while True:
            action, _ = agent.select_action(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            if terminated or truncated:
                break
        test_rewards.append(ep_reward)
        test_durations.append(ep_steps)

    env.close()
    return {
        "test_rewards": test_rewards,
        "test_durations": test_durations,
        "mean_reward": float(np.mean(test_rewards)),
        "std_reward": float(np.std(test_rewards)),
        "mean_duration": float(np.mean(test_durations)),
        "std_duration": float(np.std(test_durations)),
    }


def record_agent_video(
    agent: Any,
    env_name: str,
    video_dir: str = "videos",
    name_prefix: str = "agent",
    seed: int = 2026,
) -> str:
    """Record 1 evaluation episode using Gymnasium's RecordVideo wrapper (with imageio fallback for Kaggle)."""
    import os

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    Path(video_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(video_dir) / f"{name_prefix}-episode-0.mp4")

    base_env = gym.make(env_name, render_mode="rgb_array")
    env = RecordVideo(
        base_env,
        video_folder=video_dir,
        name_prefix=name_prefix,
        episode_trigger=lambda ep: ep == 0,
        fps=30,
        disable_logger=True,
    )

    frames = []
    state, _ = env.reset(seed=seed)
    while True:
        frame = base_env.render()
        if frame is not None:
            frames.append(frame)
        action, _ = agent.select_action(state, deterministic=True)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    try:
        env.close()
    except Exception:
        # Kaggle's moviepy/proglog can raise 'must be real number, not NoneType' on close();
        # fall back to imageio so the .mp4 is still saved cleanly.
        try:
            base_env.close()
        except Exception:
            pass
        import imageio.v2 as imageio

        if frames:
            imageio.mimsave(out_path, frames, fps=30)

    return out_path


def run_all_experiments(
    envs: List[str] = DEFAULT_ENVS,
    models: List[str] = DEFAULT_MODELS,
    gammas: List[float] = DEFAULT_GAMMAS,
    lrs: List[float] = DEFAULT_LRS,
    episodes_per_env: Dict[str, int] | None = None,
    test_episodes: int = 100,
    record_videos: bool = True,
    seed: int = 42,
    output_dir: str = ".",
) -> Dict[str, Any]:
    """Execute full hyperparameter tuning grid, 100-episode evaluation, videos, and charts."""
    episodes_per_env = episodes_per_env or DEFAULT_EPISODES
    base = Path(output_dir)
    ckpt_dir = base / "checkpoints"
    chart_dir = base / "charts"
    video_dir = base / "videos"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Any] = {
        "config": {"envs": envs, "models": models, "gammas": gammas, "lrs": lrs, "test_episodes": test_episodes},
        "environments": {},
        "summary": [],
    }

    for env_name in envs:
        n_eps = episodes_per_env.get(env_name, 350)
        print(f"\n{'='*70}\nEnvironment: {env_name} (up to {n_eps} episodes/run)\n{'='*70}")
        env_grid: Dict[str, List[Dict[str, Any]]] = {}
        env_best: Dict[str, Dict[str, Any]] = {}
        env_eval: Dict[str, Dict[str, Any]] = {}

        for model_name in models:
            env_grid[model_name] = []
            best_score = -float("inf")
            best_agent = None
            best_run = None

            for gamma in gammas:
                for lr in lrs:
                    agent, run_info = train_single_run(
                        env_name=env_name,
                        model_name=model_name,
                        gamma=gamma,
                        lr=lr,
                        num_episodes=n_eps,
                        seed=seed,
                    )
                    env_grid[model_name].append(run_info)
                    print(
                        f"  [{model_name}] γ={gamma:<3} lr={lr:.0e} | "
                        f"eps={run_info['episodes_trained']:3d} | "
                        f"avg_ret={run_info['final_avg_reward']:7.1f} | "
                        f"avg_dur={run_info['final_avg_duration']:6.1f} | "
                        f"time={run_info['train_time_sec']:5.1f}s"
                    )
                    if run_info["final_avg_reward"] > best_score:
                        best_score = run_info["final_avg_reward"]
                        best_agent = agent
                        best_run = run_info

            ckpt_path = str(ckpt_dir / f"{env_name}_{model_name}_best.pt")
            best_agent.save(ckpt_path)
            env_best[model_name] = best_run

            eval_info = evaluate_agent(best_agent, env_name, num_episodes=test_episodes, seed=seed + 1000)
            env_eval[model_name] = eval_info

            video_path = None
            if record_videos:
                try:
                    video_path = record_agent_video(
                        best_agent,
                        env_name,
                        video_dir=str(video_dir),
                        name_prefix=f"{env_name}_{model_name}_best",
                    )
                except Exception as exc:
                    print(f"  [Video skipped for {env_name}/{model_name}]: {exc}")

            summary_row = {
                "env": env_name,
                "model": model_name,
                "best_gamma": best_run["gamma"],
                "best_lr": best_run["lr"],
                "episodes_trained": best_run["episodes_trained"],
                "train_time_sec": best_run["train_time_sec"],
                "train_final_avg_reward": round(best_run["final_avg_reward"], 2),
                "test_mean_reward": round(eval_info["mean_reward"], 2),
                "test_std_reward": round(eval_info["std_reward"], 2),
                "test_mean_duration": round(eval_info["mean_duration"], 2),
                "test_std_duration": round(eval_info["std_duration"], 2),
                "checkpoint": ckpt_path,
                "video": video_path,
            }
            all_results["summary"].append(summary_row)
            print(
                f"  >>> BEST {model_name} on {env_name}: γ={best_run['gamma']}, lr={best_run['lr']:.0e} | "
                f"100-Test Duration = {eval_info['mean_duration']:.1f} ± {eval_info['std_duration']:.1f}"
            )

        all_results["environments"][env_name] = {
            "grid": env_grid,
            "best": env_best,
            "eval": env_eval,
        }

        plot_training_curves(env_best, env_name, save_dir=str(chart_dir))
        plot_hyperparam_heatmaps(env_grid, env_name, gammas, lrs, save_dir=str(chart_dir))
        plot_test_stability(env_eval, env_name, save_dir=str(chart_dir))

    plot_training_time_comparison(all_results["summary"], save_dir=str(chart_dir))
    save_results_json(all_results, path=str(base / "results" / "all_results.json"))
    print("\nAll experiments finished! Results saved to results/all_results.json and charts/.")
    return all_results


def record_videos_from_checkpoints(
    results_json: str = "results/all_results.json",
    ckpt_dir: str = "checkpoints",
    video_dir: str = "videos",
    seed: int = 2026,
) -> List[str]:
    """Load saved best checkpoints locally and record videos with Gymnasium's RecordVideo."""
    from tracking import load_results_json

    results = load_results_json(results_json)
    saved_videos: List[str] = []
    for row in results["summary"]:
        env_name = row["env"]
        model_name = row["model"]
        ckpt_path = Path(ckpt_dir) / f"{env_name}_{model_name}_best.pt"
        if not ckpt_path.exists():
            print(f"[Missing checkpoint] {ckpt_path}")
            continue

        env = gym.make(env_name)
        agent = make_agent(
            model_name,
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            lr=row["best_lr"],
            gamma=row["best_gamma"],
        )
        env.close()
        agent.load(str(ckpt_path))

        out_path = record_agent_video(
            agent,
            env_name,
            video_dir=video_dir,
            name_prefix=f"{env_name}_{model_name}_best",
            seed=seed,
        )
        saved_videos.append(out_path)
        print(f"Recorded: {out_path}")
    return saved_videos
