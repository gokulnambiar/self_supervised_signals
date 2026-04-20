from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    project_root = config_path.parents[1]
    resolved = deepcopy(config)
    resolved["project_root"] = str(project_root)
    resolved["dataset"]["data_dir"] = str((project_root / resolved["dataset"]["data_dir"]).resolve())
    resolved["outputs"]["base_dir"] = str((project_root / resolved["outputs"]["base_dir"]).resolve())
    return resolved


def create_run_directory(config: dict[str, Any]) -> tuple[Path, dict[str, Path]]:
    base_dir = Path(config["outputs"]["base_dir"])
    experiments_dir = base_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    run_name = config["outputs"].get("run_name")
    if not run_name:
        run_prefix = str(config["outputs"].get("run_name_prefix", "run"))
        run_name = next_run_name(experiments_dir, run_prefix)

    run_dir = base_dir / "experiments" / run_name
    subdirs = {
        "plots": run_dir / "plots",
        "metrics": run_dir / "metrics",
        "embeddings": run_dir / "embeddings",
        "predictions": run_dir / "predictions",
        "artifacts": run_dir / "artifacts",
    }
    for directory in [run_dir, *subdirs.values()]:
        directory.mkdir(parents=True, exist_ok=True)
    return run_dir, subdirs


def next_run_name(experiments_dir: Path, run_prefix: str) -> str:
    pattern = re.compile(rf"^{re.escape(run_prefix)}_(\d+)$")
    run_numbers: list[int] = []

    for path in experiments_dir.iterdir():
        if not path.is_dir():
            continue
        match = pattern.match(path.name)
        if match:
            run_numbers.append(int(match.group(1)))

    next_number = max(run_numbers, default=0) + 1
    return f"{run_prefix}_{next_number:02d}"


def save_config_snapshot(config: dict[str, Any], destination: Path) -> None:
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
