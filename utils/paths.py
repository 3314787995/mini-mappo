from __future__ import annotations

from pathlib import Path


def sanitize_run_name(run_name: str) -> str:
    sanitized = run_name.strip().replace(" ", "_")
    return "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in sanitized)


def resolve_run_name(algo_name: str, seed: int, run_name: str | None = None) -> str:
    if run_name:
        return sanitize_run_name(run_name)
    return sanitize_run_name(f"{algo_name}_seed{seed}")


def prepare_run_directories(config: dict, algo_name: str, seed: int, run_name: str | None = None) -> dict[str, Path]:
    resolved_run_name = resolve_run_name(algo_name, seed, run_name)
    run_root_dir = Path(config["paths"]["run_root_dir"])
    run_dir = run_root_dir / algo_name / f"seed_{seed}" / resolved_run_name

    directories = {
        "run_dir": run_dir,
        "log_dir": run_dir / "logs",
        "curve_dir": run_dir / "curves",
        "checkpoint_dir": run_dir / "checkpoints",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories
