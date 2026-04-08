"""Quick experiment wrapper for a compact smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig
from src.main import run_experiment


def main() -> None:
    config = ExperimentConfig(
        n_values=(12, 24),
        trials=3,
        train_instances=12,
        output_dir=Path("results"),
    )
    run_experiment(config)


if __name__ == "__main__":
    main()
