from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class CSVLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames: list[str] | None = None

        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                self.fieldnames = next(reader, None)

    def log(self, row: dict[str, Any]) -> None:
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
            write_header = True
        else:
            write_header = not self.path.exists() or self.path.stat().st_size == 0
            for key in self.fieldnames:
                row.setdefault(key, "")

        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def format_metrics(metrics: dict[str, Any]) -> str:
    return " | ".join(f"{key}={value}" for key, value in metrics.items())
