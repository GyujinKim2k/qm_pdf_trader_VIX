from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any


class MetricLogger:
    """Accumulates scalars per step and writes to CSV."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self.log_dir / "metrics.csv"
        self._rows: list[dict[str, Any]] = []
        self._fieldnames: list[str] = ["step", "timestamp"]
        self._file = None
        self._writer = None

    def log(self, step: int, **kwargs: float) -> None:
        row = {"step": step, "timestamp": time.time()}
        row.update(kwargs)
        self._rows.append(row)
        for k in kwargs:
            if k not in self._fieldnames:
                self._fieldnames.append(k)

    def flush(self) -> None:
        if not self._rows:
            return
        write_header = not self._csv_path.exists()
        with open(self._csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(self._rows)
        self._rows.clear()

    def close(self) -> None:
        self.flush()
