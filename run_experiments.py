from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import evaluate_main
from train import train_main
from utils.config import load_config


CONFIG_BY_ALGO = {
    "ippo": "configs/ippo.yaml",
    "mappo": "configs/mappo.yaml",
    "mappo_plus": "configs/mappo_plus.yaml",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run IPPO vs MAPPO multi-seed experiments")
    parser.add_argument("--algorithms", nargs="+", default=["ippo", "mappo"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--total-updates", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default="ippo_vs_mappo")
    return parser


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_summary_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped_rows[str(row["algo"])].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for algo_name, algo_rows in grouped_rows.items():
        def collect(metric_name: str) -> list[float]:
            values: list[float] = []
            for row in algo_rows:
                value = _safe_float(str(row.get(metric_name, "")))
                if value is not None:
                    values.append(value)
            return values

        final_eval_values = collect("avg_episode_return")
        best_eval_values = collect("best_episode_return")
        train_return_values = collect("final_train_episode_return")
        actor_loss_values = collect("final_actor_loss")
        critic_loss_values = collect("final_critic_loss")

        if not final_eval_values:
            continue

        aggregate_rows.append(
            {
                "experiment_name": algo_rows[0]["experiment_name"],
                "algo": algo_name,
                "num_seeds": len(algo_rows),
                "mean_final_eval_return": float(np.mean(final_eval_values)),
                "std_final_eval_return": float(np.std(final_eval_values)),
                "min_final_eval_return": float(np.min(final_eval_values)),
                "max_final_eval_return": float(np.max(final_eval_values)),
                "mean_best_eval_return": float(np.mean(best_eval_values)) if best_eval_values else "",
                "mean_final_train_episode_return": float(np.mean(train_return_values)) if train_return_values else "",
                "mean_final_actor_loss": float(np.mean(actor_loss_values)) if actor_loss_values else "",
                "mean_final_critic_loss": float(np.mean(critic_loss_values)) if critic_loss_values else "",
            }
        )

    return aggregate_rows


def _plot_algorithm_mean_curves(
    train_log_paths: list[tuple[str, Path]],
    output_path: Path,
    metric_name: str = "episode_return",
) -> None:
    grouped_curves: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for algo_name, log_path in train_log_paths:
        for row in _read_csv_rows(log_path):
            update = _safe_float(row.get("update"))
            metric_value = _safe_float(row.get(metric_name))
            if update is None or metric_value is None:
                continue
            grouped_curves[algo_name][update].append(metric_value)

    if not grouped_curves:
        return

    plt.figure(figsize=(8, 4.5))
    for algo_name, values_by_update in grouped_curves.items():
        updates = sorted(values_by_update.keys())
        means = np.asarray([np.mean(values_by_update[update]) for update in updates], dtype=np.float32)
        stds = np.asarray([np.std(values_by_update[update]) for update in updates], dtype=np.float32)
        updates_array = np.asarray(updates, dtype=np.float32)
        plt.plot(updates_array, means, linewidth=2.0, label=f"{algo_name} mean")
        plt.fill_between(updates_array, means - stds, means + stds, alpha=0.2)

    plt.xlabel("Update")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_final_eval_bar(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    by_algo: dict[str, list[float]] = defaultdict(list)
    for row in summary_rows:
        by_algo[str(row["algo"])].append(float(row["avg_episode_return"]))

    if not by_algo:
        return

    algo_names = list(by_algo.keys())
    means = [float(np.mean(by_algo[algo])) for algo in algo_names]
    stds = [float(np.std(by_algo[algo])) for algo in algo_names]

    plt.figure(figsize=(7, 4.5))
    plt.bar(algo_names, means, yerr=stds, capsize=6)
    plt.ylabel("avg_episode_return")
    plt.title("Final evaluation comparison")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    args = build_parser().parse_args()
    base_config = load_config("configs/default.yaml")
    experiment_dir = Path(base_config["paths"]["experiment_dir"]) / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    train_log_paths: list[tuple[str, Path]] = []

    for algo_name in args.algorithms:
        normalized_algo = algo_name.lower()
        if normalized_algo not in CONFIG_BY_ALGO:
            raise ValueError(f"Unsupported algorithm '{algo_name}'.")

        config_path = CONFIG_BY_ALGO[normalized_algo]
        for seed in args.seeds:
            run_name = f"{args.experiment_name}_{normalized_algo}_seed{seed}"
            train_result = train_main(
                config_path=config_path,
                device_override=args.device,
                seed_override=seed,
                total_updates_override=args.total_updates,
                run_name_override=run_name,
            )
            eval_result = evaluate_main(
                config_path=config_path,
                checkpoint_path=train_result["checkpoint_path"],
                device_override=args.device,
                seed_override=seed,
                num_episodes_override=args.eval_episodes,
                run_name_override=run_name,
            )

            train_rows = _read_csv_rows(train_result["train_log_path"])
            final_train_row = train_rows[-1] if train_rows else {}
            summary_rows.append(
                {
                    "experiment_name": args.experiment_name,
                    "algo": normalized_algo,
                    "seed": seed,
                    "run_name": run_name,
                    "device": train_result["device"],
                    "run_dir": train_result["run_dir"],
                    "checkpoint_path": train_result["checkpoint_path"],
                    "final_train_episode_return": final_train_row.get("episode_return", ""),
                    "final_actor_loss": final_train_row.get("actor_loss", ""),
                    "final_critic_loss": final_train_row.get("critic_loss", ""),
                    "avg_episode_return": eval_result["avg_episode_return"],
                    "std_episode_return": eval_result["std_episode_return"],
                    "best_episode_return": eval_result["best_episode_return"],
                    "worst_episode_return": eval_result["worst_episode_return"],
                }
            )
            train_log_paths.append((normalized_algo, Path(train_result["train_log_path"])))

    _write_summary(experiment_dir / "summary.csv", summary_rows)
    _write_summary(experiment_dir / "aggregate_summary.csv", _aggregate_summary_rows(summary_rows))
    _plot_algorithm_mean_curves(train_log_paths, experiment_dir / "episode_return_compare.png")
    _plot_final_eval_bar(summary_rows, experiment_dir / "final_eval_compare.png")
    print(f"Experiment outputs saved to: {experiment_dir}")


if __name__ == "__main__":
    main()
