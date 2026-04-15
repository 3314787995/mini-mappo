from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_rows(log_file: str | Path) -> list[dict[str, str]]:
    path = Path(log_file)
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def _safe_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _plot_grouped(metric_rows: dict[str, list[tuple[float, float]]], title: str, ylabel: str, output_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    for label, points in metric_rows.items():
        sorted_points = sorted(points, key=lambda item: item[0])
        x_axis = [point[0] for point in sorted_points]
        y_axis = [point[1] for point in sorted_points]
        plt.plot(x_axis, y_axis, linewidth=2.0, label=label)
    plt.xlabel("Update")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    if len(metric_rows) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_training_metrics(log_file: str | Path, output_dir: str | Path) -> None:
    path = Path(log_file)
    if not path.exists():
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(path)
    if not rows:
        return

    for column, title in (
        ("episode_return", "Episode Return"),
        ("actor_loss", "Actor Loss"),
        ("critic_loss", "Critic Loss"),
        ("entropy", "Policy Entropy"),
    ):
        grouped_rows: dict[str, list[tuple[float, float]]] = {}
        for row in rows:
            x_value = _safe_float(row.get("update"))
            y_value = _safe_float(row.get(column))
            if x_value is None or y_value is None:
                continue
            algo_name = row.get("algo", "run")
            seed = row.get("seed", "?")
            label = f"{algo_name}-seed{seed}"
            grouped_rows.setdefault(label, []).append((x_value, y_value))

        if grouped_rows:
            _plot_grouped(grouped_rows, title, column, output_dir / f"{column}.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Mini-MAPPO training metrics")
    parser.add_argument("--log-file", type=str, default="outputs/logs/train_metrics.csv")
    parser.add_argument("--output-dir", type=str, default="outputs/curves")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    plot_training_metrics(args.log_file, args.output_dir)


if __name__ == "__main__":
    main()
