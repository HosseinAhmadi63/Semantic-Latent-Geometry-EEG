from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .config import project_path, selected_recordings, stage_root
from .utils import sha256_file, write_json


def include_patterns(config: dict[str, Any]) -> list[str]:
    configured = config["dataset"]["include"]
    return (
        [str(item) for item in configured]
        if isinstance(configured, list | tuple)
        else [str(configured)]
    )


def expected_fif_name(subject: int, session: int) -> str:
    return f"sub{int(subject)}_sess{int(session)}_50_ica_eeg.fif"


def find_preprocessed_fif(data_root: str | Path, subject: int, session: int) -> Path:
    root = Path(data_root)
    filename = expected_fif_name(subject, session)
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} under {root}, found {len(matches)}")
    return matches[0]


def read_object_manifest(config: dict[str, Any]) -> pd.DataFrame:
    path = project_path(config, config["dataset"]["object_manifest"])
    frame = pd.read_csv(path)
    required = {"path", "size_bytes", "sha256", "version_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"OpenNeuro manifest is missing columns: {', '.join(missing)}")
    if frame["path"].duplicated().any():
        raise ValueError("OpenNeuro manifest contains duplicate paths")
    return frame


def validate_download(config: dict[str, Any], verify_hashes: bool = True) -> dict[str, Any]:
    data_root = project_path(config, config["paths"]["data_raw"])
    object_manifest = read_object_manifest(config)
    failures = []
    included = {}
    for pattern in include_patterns(config):
        matches = sorted(data_root.glob(pattern))
        included[pattern] = len(matches)
        if not matches:
            failures.append(f"OpenNeuro include pattern matched no objects: {pattern}")
    objects = []
    for row in object_manifest.itertuples(index=False):
        path = data_root / str(row.path)
        if not path.is_file():
            failures.append(f"Missing OpenNeuro object: {row.path}")
            continue
        actual_size = path.stat().st_size
        expected_size = int(row.size_bytes)
        if actual_size != expected_size:
            failures.append(
                f"Size mismatch for {row.path}: expected {expected_size}, found {actual_size}"
            )
            continue
        actual_hash = sha256_file(path) if verify_hashes else str(row.sha256)
        if verify_hashes and actual_hash.lower() != str(row.sha256).lower():
            failures.append(f"SHA-256 mismatch for {row.path}")
            continue
        objects.append(
            {
                "path": str(row.path),
                "size_bytes": actual_size,
                "sha256": actual_hash,
                "version_id": str(row.version_id),
            }
        )
    recordings = []
    for recording in selected_recordings(config):
        try:
            path = find_preprocessed_fif(
                data_root, int(recording["subject"]), int(recording["session"])
            )
        except FileNotFoundError as error:
            failures.append(str(error))
            continue
        recordings.append(
            {
                "subject": int(recording["subject"]),
                "session": int(recording["session"]),
                "subject_session": str(recording["subject_session"]),
                "base_fif": str(path.relative_to(data_root)),
            }
        )
    if failures:
        raise FileNotFoundError("\n".join(failures))
    return {
        "accession": str(config["dataset"]["accession"]),
        "snapshot": str(config["dataset"]["snapshot"]),
        "data_root": str(data_root),
        "recordings": recordings,
        "object_count": len(objects),
        "total_bytes": int(sum(item["size_bytes"] for item in objects)),
        "hashes_verified": bool(verify_hashes),
        "include_matches": included,
        "objects": objects,
    }


def download_dataset(
    config: dict[str, Any], verify_hashes: bool = True, max_concurrent_downloads: int = 5
) -> dict[str, Any]:
    if str(config["dataset"]["source"]) != "openneuro":
        raise ValueError("download_dataset requires an OpenNeuro configuration")
    from openneuro import download as openneuro_download

    dataset = config["dataset"]
    data_root = project_path(config, config["paths"]["data_raw"])
    data_root.mkdir(parents=True, exist_ok=True)
    logging.info(
        "Downloading OpenNeuro %s snapshot %s",
        dataset["accession"],
        dataset["snapshot"],
    )
    openneuro_download(
        dataset=str(dataset["accession"]),
        tag=str(dataset["snapshot"]),
        target_dir=data_root,
        include=include_patterns(config),
        verify_hash=True,
        verify_size=True,
        max_retries=5,
        max_concurrent_downloads=int(max_concurrent_downloads),
        metadata_timeout=60.0,
    )
    summary = validate_download(config, verify_hashes=verify_hashes)
    write_json(stage_root(config, "download") / "summary.json", summary)
    return summary


__all__ = [
    "download_dataset",
    "expected_fif_name",
    "find_preprocessed_fif",
    "include_patterns",
    "read_object_manifest",
    "validate_download",
]
