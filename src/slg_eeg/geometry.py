from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MODALITIES = ("audio", "orthographic", "pictorial")
PHASES = ("perception", "imagination")


def latent_vectors(latent_maps: np.ndarray) -> np.ndarray:
    values = np.asarray(latent_maps, dtype=np.float64)
    if values.ndim == 2:
        vectors = values
    elif values.ndim == 3:
        vectors = values.mean(axis=1)
    else:
        raise ValueError("Latents must have shape [windows, features] or [windows, time, features]")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float64).eps)


def feature_correlation(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Feature correlation expects a two-dimensional array")
    if values.shape[0] < 2:
        return np.eye(values.shape[1], dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=0))
    denominator = np.outer(scale, scale)
    correlation = centered.T @ centered
    correlation = np.divide(
        correlation,
        denominator,
        out=np.zeros_like(correlation),
        where=denominator > np.finfo(np.float64).eps,
    )
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def greedy_survivors(
    correlation: np.ndarray,
    threshold: float,
    order: np.ndarray | list[int] | None = None,
) -> np.ndarray:
    matrix = np.asarray(correlation, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Correlation matrix must be square")
    traversal = np.arange(matrix.shape[0], dtype=int) if order is None else np.asarray(order, dtype=int)
    if sorted(traversal.tolist()) != list(range(matrix.shape[0])):
        raise ValueError("Pruning order must contain every feature exactly once")
    kept: list[int] = []
    for candidate in traversal:
        if all(abs(matrix[candidate, previous]) <= threshold for previous in kept):
            kept.append(int(candidate))
    return np.asarray(kept, dtype=int)


def jaccard(left: np.ndarray | set[int], right: np.ndarray | set[int]) -> float:
    left_set = set(np.asarray(list(left), dtype=int).tolist())
    right_set = set(np.asarray(list(right), dtype=int).tolist())
    union = left_set | right_set
    return 1.0 if not union else len(left_set & right_set) / len(union)


def pruning_table(
    vectors: np.ndarray,
    metadata: pd.DataFrame,
    thresholds: list[float] | np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    required = {"subject", "subject_session", "phase", "modality"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Geometry metadata is missing {sorted(missing)}")
    values = latent_vectors(vectors)
    if len(values) != len(metadata):
        raise ValueError("Latent and metadata row counts differ")
    rows: list[dict[str, object]] = []
    matrices: dict[str, np.ndarray] = {}
    grouped = metadata.reset_index(drop=True).groupby(
        ["subject", "subject_session", "phase", "modality"], sort=True
    )
    for keys, frame in grouped:
        indices = frame.index.to_numpy(dtype=int)
        correlation = feature_correlation(values[indices])
        subject, subject_session, phase, modality = keys
        matrix_key = f"{subject_session}__{phase}__{modality}"
        matrices[matrix_key] = correlation.astype(np.float32)
        for threshold in np.asarray(thresholds, dtype=float):
            survivors = greedy_survivors(correlation, float(threshold))
            rows.append(
                {
                    "subject": int(subject),
                    "subject_session": str(subject_session),
                    "phase": str(phase),
                    "modality": str(modality),
                    "threshold": float(threshold),
                    "n_windows": int(len(indices)),
                    "n_features": int(values.shape[1]),
                    "n_retained": int(len(survivors)),
                    "K": float(len(survivors) / values.shape[1]),
                    "survivors": json.dumps(survivors.tolist(), separators=(",", ":")),
                }
            )
    return pd.DataFrame(rows), matrices


def summarize_geometry(pruning: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = {
        "subject",
        "subject_session",
        "phase",
        "modality",
        "threshold",
        "K",
        "survivors",
    }
    missing = required - set(pruning.columns)
    if missing:
        raise ValueError(f"Pruning table is missing {sorted(missing)}")
    ssi_rows: list[dict[str, object]] = []
    for keys, frame in pruning.groupby(["subject", "subject_session", "modality"], sort=True):
        pivot = frame.pivot(index="threshold", columns="phase", values="K").sort_index()
        if not set(PHASES).issubset(pivot.columns):
            continue
        delta = pivot["imagination"] - pivot["perception"]
        score = float(np.trapezoid(delta.to_numpy(), pivot.index.to_numpy(dtype=float)))
        ssi_rows.append(
            {
                "subject": int(keys[0]),
                "subject_session": str(keys[1]),
                "modality": str(keys[2]),
                "SSI": score,
            }
        )
    ssi = pd.DataFrame(ssi_rows)
    if len(ssi):
        overall = (
            ssi.groupby(["subject", "subject_session"], as_index=False)["SSI"]
            .mean()
            .assign(modality="overall")
        )
        ssi = pd.concat([ssi, overall], ignore_index=True).sort_values(
            ["subject", "subject_session", "modality"]
        )
    mean_kr = (
        pruning.groupby(["subject", "subject_session"], as_index=False)["K"]
        .mean()
        .rename(columns={"K": "meanKR"})
    )
    cmo_rows: list[dict[str, object]] = []
    for keys, frame in pruning.groupby(["subject", "subject_session", "threshold"], sort=True):
        stable: dict[str, set[int]] = {}
        for modality in MODALITIES:
            modality_frame = frame.loc[frame["modality"] == modality]
            phase_sets: dict[str, set[int]] = {}
            for phase in PHASES:
                match = modality_frame.loc[modality_frame["phase"] == phase, "survivors"]
                if len(match):
                    phase_sets[phase] = set(json.loads(match.iloc[0]))
            if set(PHASES).issubset(phase_sets):
                stable[modality] = phase_sets["perception"] & phase_sets["imagination"]
        for left, right in combinations(MODALITIES, 2):
            if left not in stable or right not in stable:
                continue
            cmo_rows.append(
                {
                    "subject": int(keys[0]),
                    "subject_session": str(keys[1]),
                    "threshold": float(keys[2]),
                    "modality_pair": f"{left}-{right}",
                    "CMO": jaccard(stable[left], stable[right]),
                    "left_size": len(stable[left]),
                    "right_size": len(stable[right]),
                }
            )
    cmo = pd.DataFrame(cmo_rows)
    return ssi.reset_index(drop=True), mean_kr.reset_index(drop=True), cmo


def analyze_geometry(
    latent_maps: np.ndarray,
    metadata: pd.DataFrame,
    thresholds: list[float] | np.ndarray,
    destination: str | Path,
) -> dict[str, Path]:
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    pruning, matrices = pruning_table(latent_maps, metadata, thresholds)
    ssi, mean_kr, cmo = summarize_geometry(pruning)
    paths = {
        "pruning": output / "pruning.csv",
        "ssi": output / "ssi.csv",
        "mean_kr": output / "mean_kr.csv",
        "cmo": output / "cmo.csv",
        "correlations": output / "correlation_matrices.npz",
    }
    pruning.to_csv(paths["pruning"], index=False)
    ssi.to_csv(paths["ssi"], index=False)
    mean_kr.to_csv(paths["mean_kr"], index=False)
    cmo.to_csv(paths["cmo"], index=False)
    np.savez_compressed(paths["correlations"], **matrices)
    return paths
