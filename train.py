from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from algorithms.ippo import IPPO
from algorithms.mappo import MAPPO
from algorithms.mappo_plus import MAPPOPlus
from envs.multiagent_env import MultiAgentEnv
from runners.eval_runner import EvalRunner
from runners.rollout_runner import RolloutRunner
from utils.checkpoint import save_checkpoint
from utils.config import load_config
from utils.logger import CSVLogger, format_metrics
from utils.paths import prepare_run_directories, resolve_run_name
from utils.plot import plot_training_metrics
from utils.seed import set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train IPPO or MAPPO")
    parser.add_argument("--config", type=str, default="configs/ippo.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser


def build_algorithm(env: MultiAgentEnv, config: dict[str, Any], device_override: str | None = None):
    algo_name = config["algorithm"]["name"].lower()
    device = device_override or config.get("device", "auto")
    if algo_name == "mappo_plus":
        return MAPPOPlus(env.obs_dim, env.state_dim, env.action_dim, config, device=device)
    if algo_name == "mappo":
        return MAPPO(env.obs_dim, env.state_dim, env.action_dim, config, device=device)
    return IPPO(env.obs_dim, env.state_dim, env.action_dim, config, device=device)


def print_env_summary(env: MultiAgentEnv) -> None:
    print("Environment summary:")
    for key, value in env.describe().items():
        print(f"  {key}: {value}")


def train_main(
    config_path: str = "configs/ippo.yaml",
    device_override: str | None = None,
    seed_override: int | None = None,
    total_updates_override: int | None = None,
    run_name_override: str | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if seed_override is not None:
        config["seed"] = seed_override
    if total_updates_override is not None:
        config["train"]["total_updates"] = total_updates_override

    set_seed(config["seed"])
    env = MultiAgentEnv(config)
    algo = build_algorithm(env, config, device_override=device_override)
    runner = RolloutRunner(env, algo, rollout_length=config["train"]["rollout_length"], seed=config["seed"])
    eval_env = MultiAgentEnv(config)
    eval_runner = EvalRunner(eval_env, algo)
    buffer = algo.build_buffer(config["train"]["rollout_length"], env.num_agents)

    run_name = resolve_run_name(config["algorithm"]["name"], config["seed"], run_name_override)
    run_paths = prepare_run_directories(config, config["algorithm"]["name"], config["seed"], run_name)
    train_log_path = run_paths["log_dir"] / "train_metrics.csv"
    eval_log_path = run_paths["log_dir"] / "eval_metrics.csv"
    train_logger = CSVLogger(train_log_path)
    eval_logger = CSVLogger(eval_log_path)

    print(f"Run directory: {run_paths['run_dir']}")
    print_env_summary(env)
    sample_actions, sample_log_probs, sample_values = algo.act(env.get_obs(), env.get_state())
    print("Shape check:")
    print(f"  obs: {env.get_obs().shape}")
    print(f"  state: {env.get_state().shape}")
    print(f"  actions: {sample_actions.shape}")
    print(f"  log_probs: {sample_log_probs.shape}")
    print(f"  values: {sample_values.shape}")

    total_updates = config["train"]["total_updates"]
    checkpoint_dir = run_paths["checkpoint_dir"]
    curve_dir = run_paths["curve_dir"]
    latest_checkpoint_path = checkpoint_dir / "latest.pt"
    final_eval_metrics: dict[str, Any] | None = None

    for update_idx in range(1, total_updates + 1):
        algo.set_training_progress(completed_updates=update_idx - 1, total_updates=total_updates)
        rollout_info = runner.collect(buffer)
        update_metrics = algo.update(buffer)
        lr_metrics = algo.current_lrs()

        episode_returns = rollout_info["episode_returns"]
        mean_episode_return = sum(episode_returns) / len(episode_returns) if episode_returns else runner.episode_return
        mean_episode_length = (
            sum(rollout_info["episode_lengths"]) / len(rollout_info["episode_lengths"])
            if rollout_info["episode_lengths"]
            else runner.episode_length
        )

        log_row = {
            "update": update_idx,
            "run_name": run_name,
            "algo": config["algorithm"]["name"],
            "seed": config["seed"],
            "env_steps": rollout_info["total_env_steps"],
            "episode_return": mean_episode_return,
            "episode_length": mean_episode_length,
            "actor_loss": update_metrics["actor_loss"],
            "critic_loss": update_metrics["critic_loss"],
            "entropy": update_metrics["entropy"],
            "approx_kl": update_metrics["approx_kl"],
            "clip_fraction": update_metrics["clip_fraction"],
            "advantage_mean": rollout_info["buffer_summary"]["advantage_mean"],
            "advantage_std": rollout_info["buffer_summary"]["advantage_std"],
            **lr_metrics,
        }
        train_logger.log(log_row)

        if update_idx % config["train"]["log_interval"] == 0:
            print(format_metrics(log_row))

        if update_idx % config["train"]["checkpoint_interval"] == 0 or update_idx == total_updates:
            state = algo.state_dict()
            save_checkpoint(
                path=latest_checkpoint_path,
                algo_name=config["algorithm"]["name"],
                actor_state=state["actor"],
                critic_state=state["critic"],
                actor_optimizer_state=state["actor_optimizer"],
                critic_optimizer_state=state["critic_optimizer"],
                config=config,
                metadata={
                    "update": update_idx,
                    "env_steps": rollout_info["total_env_steps"],
                    "run_name": run_name,
                    "run_dir": str(run_paths["run_dir"]),
                    "device": str(algo.device),
                },
                value_norm_state=state.get("value_norm"),
            )

        if update_idx % config["train"]["eval_interval"] == 0 or update_idx == total_updates:
            eval_metrics = eval_runner.run(
                num_episodes=config["train"]["eval_episodes"],
                seed=config["seed"],
                success_threshold=config["eval"].get("success_return_threshold"),
            )
            eval_row = {
                "update": update_idx,
                "checkpoint": latest_checkpoint_path.name,
                "run_name": run_name,
                "algo": config["algorithm"]["name"],
                "seed": config["seed"],
                **eval_metrics,
            }
            eval_logger.log(eval_row)
            final_eval_metrics = eval_row
            print(f"Eval: {format_metrics(eval_row)}")

    plot_training_metrics(train_log_path, curve_dir)
    env.close()
    eval_env.close()
    return {
        "run_name": run_name,
        "run_dir": str(run_paths["run_dir"]),
        "train_log_path": str(train_log_path),
        "eval_log_path": str(eval_log_path),
        "curve_dir": str(curve_dir),
        "checkpoint_path": str(latest_checkpoint_path),
        "final_eval_metrics": final_eval_metrics or {},
        "device": str(algo.device),
    }


if __name__ == "__main__":
    args = build_parser().parse_args()
    train_main(
        config_path=args.config,
        device_override=args.device,
        seed_override=args.seed,
        total_updates_override=args.total_updates,
        run_name_override=args.run_name,
    )
