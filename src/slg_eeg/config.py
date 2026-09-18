from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

PAPER_ACCESSION = "ds004306"
PAPER_SNAPSHOT = "1.0.1"
PAPER_RECORDINGS = (
    "3_3",
    "8_3",
    "10_1",
    "11_1",
    "12_1",
    "12_2",
    "13_1",
    "14_1",
    "14_2",
    "15_1",
    "15_2",
    "16_1",
    "17_1",
    "18_1",
    "19_1",
)


def _deep_update(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            base[key] = _deep_update(dict(base[key]), value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _parse_scalar(value: str) -> Any:
    parsed = yaml.safe_load(value)
    return parsed


def dotted_overrides(values: Iterable[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Configuration override must use key=value: {item}")
        dotted_key, raw_value = item.split("=", maxsplit=1)
        keys = [part.strip() for part in dotted_key.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Configuration override has an empty key: {item}")
        cursor = result
        for key in keys[:-1]:
            child = cursor.get(key)
            if not isinstance(child, dict):
                child = {}
                cursor[key] = child
            cursor = child
        cursor[keys[-1]] = _parse_scalar(raw_value)
    return result


def load_config(
    path: str | Path = "configs/paper.yaml",
    overrides: Mapping[str, Any] | Iterable[str] | None = None,
) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    config = copy.deepcopy(loaded)
    if overrides is not None:
        update = dotted_overrides(overrides) if not isinstance(overrides, Mapping) else overrides
        config = _deep_update(config, update)
    config["_runtime"] = {
        "config_path": str(config_path),
        "project_root": str(config_path.parent.parent),
    }
    validate_config(config)
    return config


def project_root(config: Mapping[str, Any]) -> Path:
    runtime = config.get("_runtime", {})
    value = runtime.get("project_root") if isinstance(runtime, Mapping) else None
    return Path(value).resolve() if value else Path.cwd().resolve()


def project_path(config: Mapping[str, Any], value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root(config) / path).resolve()


def path_for(config: Mapping[str, Any], key: str) -> Path:
    paths = config.get("paths")
    if not isinstance(paths, Mapping) or key not in paths:
        raise KeyError(f"Unknown configured path: {key}")
    return project_path(config, str(paths[key]))


def stage_root(config: Mapping[str, Any], stage: str, held_out_subject: int | None = None) -> Path:
    root = path_for(config, "runs") / stage
    if held_out_subject is not None:
        root = root / f"loso-sub-{held_out_subject:02d}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def selected_recordings(
    config: Mapping[str, Any], selectors: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    dataset = config.get("dataset")
    if not isinstance(dataset, Mapping):
        raise KeyError("dataset")
    recordings = [dict(item) for item in dataset.get("recordings", [])]
    if selectors is None:
        return recordings
    requested = {str(item) for item in selectors}
    known = {str(item["subject_session"]) for item in recordings}
    missing = sorted(requested - known)
    if missing:
        raise ValueError(f"Unknown subject-session selectors: {', '.join(missing)}")
    return [item for item in recordings if str(item["subject_session"]) in requested]


def participants(config: Mapping[str, Any]) -> list[int]:
    return sorted({int(item["subject"]) for item in selected_recordings(config)})


def config_digest(config: Mapping[str, Any]) -> str:
    stable = {key: value for key, value in config.items() if key != "_runtime"}
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_config(config: Mapping[str, Any]) -> None:
    required = {
        "project",
        "seed",
        "device",
        "paths",
        "dataset",
        "preprocessing",
        "encoder",
        "decoder",
        "geometry",
        "statistics",
        "pipeline",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Configuration is missing sections: {', '.join(missing)}")
    dataset = config["dataset"]
    source = str(dataset["source"])
    recordings = [dict(item) for item in dataset["recordings"]]
    keys = [str(item["subject_session"]) for item in recordings]
    if len(keys) != len(set(keys)):
        raise ValueError("dataset.recordings contains duplicate subject_session values")
    for item in recordings:
        expected = f"{int(item['subject'])}_{int(item['session'])}"
        if str(item["subject_session"]) != expected:
            raise ValueError(f"Invalid recording key: {item}")
    preprocessing = config["preprocessing"]
    rate = float(preprocessing["sampling_rate_hz"])
    lowpass = float(preprocessing["lowpass_hz"])
    window = float(preprocessing["window_seconds"])
    overlap = float(preprocessing["overlap_fraction"])
    if rate <= 0 or lowpass <= 0 or lowpass >= rate / 2:
        raise ValueError("The low-pass cutoff must lie between zero and Nyquist")
    if window <= 0 or not 0 <= overlap < 1:
        raise ValueError("Window duration must be positive and overlap must be in [0, 1)")
    phases = preprocessing["phases"]
    if set(phases) != {"perception", "imagination"}:
        raise ValueError("preprocessing.phases must contain perception and imagination")
    for phase in phases.values():
        for modality in ("pictorial", "orthographic", "audio"):
            duration = float(phase[f"{modality}_seconds"])
            if duration <= 0:
                raise ValueError("All phase durations must be positive")
    if source == "openneuro":
        if str(dataset["accession"]) != PAPER_ACCESSION:
            raise ValueError(f"Paper profile requires OpenNeuro {PAPER_ACCESSION}")
        if str(dataset["snapshot"]) != PAPER_SNAPSHOT:
            raise ValueError(f"Paper profile requires OpenNeuro snapshot {PAPER_SNAPSHOT}")
        if tuple(keys) != PAPER_RECORDINGS:
            raise ValueError("Paper profile recording list does not match the published cohort")
        if int(dataset["expected_eeg_channels"]) != 124:
            raise ValueError("Paper profile requires 124 EEG channels")
        if rate != 128 or lowpass != 45 or window != 1 or overlap != 0.5:
            raise ValueError("Paper profile preprocessing must use 128 Hz, 45 Hz, and 1 s windows with 50% overlap")
    elif source != "synthetic":
        raise ValueError(f"Unsupported dataset source: {source}")
    designated = int(config["figures"]["tsne_latent_space_fold_subject"])
    if designated not in {int(item["subject"]) for item in recordings}:
        raise ValueError("figures.tsne_latent_space_fold_subject must be a configured participant")


__all__ = [
    "PAPER_ACCESSION",
    "PAPER_RECORDINGS",
    "PAPER_SNAPSHOT",
    "config_digest",
    "dotted_overrides",
    "load_config",
    "participants",
    "path_for",
    "project_path",
    "project_root",
    "selected_recordings",
    "stage_root",
    "validate_config",
]
