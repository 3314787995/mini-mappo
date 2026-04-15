from __future__ import annotations

import argparse
from pathlib import Path

from train import build_algorithm
from envs.multiagent_env import MultiAgentEnv
from runners.eval_runner import EvalRunner
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.logger import CSVLogger, format_metrics
from utils.paths import prepare_run_directories, resolve_run_name
from utils.seed import set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained IPPO or MAPPO checkpoint")
    parser.add_argument("--config", type=str, default="configs/mappo.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser


def evaluate_main(
    config_path: str = "configs/mappo.yaml",
    checkpoint_path: str | None = None,
    device_override: str | None = None,
    seed_override: int | None = None,
    num_episodes_override: int | None = None,
    run_name_override: str | None = None,
) -> dict[str, float | str]:
    if checkpoint_path is None:
        raise ValueError("checkpoint_path must be provided for evaluation.")

    config = load_config(config_path)
    if seed_override is not None:
        config["seed"] = seed_override
    if num_episodes_override is not None:
        config["eval"]["episodes"] = num_episodes_override

    set_seed(config["seed"])
    env = MultiAgentEnv(config)
    algo = build_algorithm(env, config, device_override=device_override)

    checkpoint = load_checkpoint(checkpoint_path, map_location=algo.device)
    algo.load_state_dict(
        {
            "actor": checkpoint["actor_state_dict"],
            "critic": checkpoint["critic_state_dict"],
            "actor_optimizer": checkpoint["actor_optimizer_state_dict"],
            "critic_optimizer": checkpoint["critic_optimizer_state_dict"],
            "value_norm": checkpoint.get("value_norm_state"),
        },
        load_optimizers=False,
    )

    runner = EvalRunner(env, algo)
    metrics = runner.run(
        num_episodes=config["eval"]["episodes"],
        seed=config["seed"],
        success_threshold=config["eval"].get("success_return_threshold"),
    )

    metrics_row = {
        "checkpoint": Path(checkpoint_path).name,
        "run_name": resolve_run_name(config["algorithm"]["name"], config["seed"], run_name_override),
        "algo": config["algorithm"]["name"],
        "seed": config["seed"],
        **metrics,
    }
    print(format_metrics(metrics_row))
    run_paths = prepare_run_directories(
        config,
        config["algorithm"]["name"],
        config["seed"],
        run_name_override,
    )
    eval_logger = CSVLogger(run_paths["log_dir"] / "eval_metrics.csv")
    eval_logger.log(metrics_row)
    env.close()
    return metrics_row


if __name__ == "__main__":
    args = build_parser().parse_args()
    evaluate_main(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device_override=args.device,
        seed_override=args.seed,
        num_episodes_override=args.episodes,
        run_name_override=args.run_name,
    )
