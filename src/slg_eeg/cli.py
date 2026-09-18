from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from .config import load_config
from .pipeline import (
    download_stage,
    evaluate_stage,
    figures_stage,
    geometry_stage,
    prepare_stage,
    run_all,
    statistics_stage,
    train_stage,
    validate_data_stage,
    verify_installation,
    verify_stage,
)
from .utils import configure_logging


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slg-eeg")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in (
        "verify-installation",
        "download",
        "validate-data",
        "prepare",
        "train",
        "evaluate",
        "geometry",
        "statistics",
        "figures",
        "verify",
        "all",
    ):
        child = subparsers.add_parser(command)
        _add_common(child)
        if command in {"prepare", "train", "all"}:
            child.add_argument("--force", action="store_true")
        if command in {"download", "validate-data"}:
            child.add_argument("--no-hash", action="store_true")
        if command == "all":
            child.add_argument("--skip-download", action="store_true")
    return parser


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return str(value) if not isinstance(value, str | int | float | bool | type(None)) else value


def dispatch(arguments: argparse.Namespace) -> Any:
    config = load_config(arguments.config, arguments.override)
    command = arguments.command
    actions: dict[str, Callable[[], Any]] = {
        "verify-installation": lambda: verify_installation(config),
        "download": lambda: download_stage(config, verify_hashes=not arguments.no_hash),
        "validate-data": lambda: validate_data_stage(config, verify_hashes=not arguments.no_hash),
        "prepare": lambda: prepare_stage(config, force=arguments.force),
        "train": lambda: train_stage(config, force=arguments.force),
        "evaluate": lambda: evaluate_stage(config),
        "geometry": lambda: geometry_stage(config),
        "statistics": lambda: statistics_stage(config),
        "figures": lambda: figures_stage(config),
        "verify": lambda: verify_stage(config),
        "all": lambda: run_all(config, force=arguments.force, skip_download=arguments.skip_download),
    }
    return actions[command]()


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()
    configure_logging(arguments.verbose)
    result = dispatch(arguments)
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
