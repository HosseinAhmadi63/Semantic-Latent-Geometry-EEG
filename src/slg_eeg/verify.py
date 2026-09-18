from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def sha256(path: str | Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(root: str | Path, manifest_path: str | Path) -> pd.DataFrame:
    base = Path(root)
    manifest = pd.read_csv(manifest_path)
    rows = []
    for record in manifest.itertuples(index=False):
        path = base / record.path
        exists = path.is_file()
        size = path.stat().st_size if exists else -1
        checksum = sha256(path) if exists and size == int(record.size_bytes) else ""
        rows.append(
            {
                "path": record.path,
                "exists": exists,
                "expected_size": int(record.size_bytes),
                "actual_size": size,
                "size_matches": size == int(record.size_bytes),
                "sha256_matches": checksum == record.sha256,
            }
        )
    return pd.DataFrame(rows)


def environment_record() -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    packages = {}
    for package in (
        "joblib",
        "matplotlib",
        "mne",
        "numpy",
        "openneuro-py",
        "pandas",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "seaborn",
        "statsmodels",
        "torch",
        "tqdm",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "git_commit": commit,
    }


def verify_run(
    run_directory: str | Path,
    destination: str | Path,
    expected_subjects: list[int] | None = None,
    expected_subject_sessions: list[str] | None = None,
    expect_baselines: bool = False,
    expect_mixed_effects: bool = False,
    figures_directory: str | Path | None = None,
    figure_formats: list[str] | None = None,
    expected_configuration_digest: str | None = None,
) -> dict[str, object]:
    run = Path(run_directory)
    expected = [
        run / "configuration.yaml",
        run / "provenance.json",
        run / "training" / "summary.json",
        run / "training" / "phase_head_history.csv",
        run / "evaluation" / "window_predictions.csv",
        run / "evaluation" / "session_metrics.csv",
        run / "evaluation" / "phase_event_metrics.csv",
        run / "evaluation" / "concept_transfer.csv",
        run / "evaluation" / "reconstruction_examples.csv",
        run / "evaluation" / "summary.json",
        run / "geometry" / "correlation_matrices.npz",
        run / "geometry" / "pruning.csv",
        run / "geometry" / "ssi.csv",
        run / "geometry" / "mean_kr.csv",
        run / "geometry" / "cmo.csv",
        run / "geometry" / "heldout_vectors.npy",
        run / "geometry" / "heldout_metadata.csv",
        run / "training" / "encoder_history.csv",
        run / "statistics" / "analysis_input.csv",
        run / "statistics" / "trait_correlations_session_compatibility.csv",
        run / "statistics" / "trait_correlations_participant_level.csv",
        run / "statistics" / "trait_rank_regressions.csv",
    ]
    if expect_baselines:
        expected.extend(
            [
                run / "benchmarks" / "common_protocol_predictions.csv",
                run / "benchmarks" / "common_protocol_metrics.csv",
            ]
        )
    if expect_mixed_effects:
        expected.extend(
            [
                run / "statistics" / "mixed_effects_fixed.csv",
                run / "statistics" / "mixed_effects_random.csv",
                run / "statistics" / "mixed_effects_variance.csv",
                run / "statistics" / "mixed_effects_blup_trait_correlations.csv",
            ]
        )
    figure_names = (
        "figure_3_reconstruction",
        "figure_4_accuracy",
        "figure_5_pruned_correlations",
        "figure_6_ssi",
        "figure_7_cmo",
        "supplementary_figure_s1_training",
        "supplementary_figure_s2_tsne",
        "supplementary_figure_s3_raw_correlations",
        "supplementary_figure_s4_delta_k",
    )
    figure_checks = {}
    if figures_directory is not None:
        figure_root = Path(figures_directory)
        for name in figure_names:
            for extension in figure_formats or ["png"]:
                figure_checks[f"figures/{name}.{extension}"] = (
                    figure_root / f"{name}.{extension}"
                ).is_file()
    file_checks = {str(path.relative_to(run)): path.is_file() for path in expected}
    file_checks.update(figure_checks)
    checks: dict[str, object] = {
        "files": file_checks,
        "environment": environment_record(),
    }
    if all(checks["files"].values()):
        metrics = pd.read_csv(
            run / "evaluation" / "session_metrics.csv", dtype={"subject_session": str}
        )
        phase_events = pd.read_csv(
            run / "evaluation" / "phase_event_metrics.csv", dtype={"subject_session": str}
        )
        transfers = pd.read_csv(run / "evaluation" / "concept_transfer.csv")
        reconstructions = pd.read_csv(run / "evaluation" / "reconstruction_examples.csv")
        pruning = pd.read_csv(run / "geometry" / "pruning.csv", dtype={"subject_session": str})
        ssi = pd.read_csv(run / "geometry" / "ssi.csv", dtype={"subject_session": str})
        cmo = pd.read_csv(run / "geometry" / "cmo.csv", dtype={"subject_session": str})
        provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        expected_subject_set = set(expected_subjects or metrics["subject"].astype(int).unique())
        expected_session_set = set(
            expected_subject_sessions or metrics["subject_session"].astype(str).unique()
        )
        fold_root = run / "folds"
        fold_paths = sorted(path for path in fold_root.glob("loso-sub-*") if path.is_dir())
        actual_fold_names = {path.name for path in fold_paths}
        expected_fold_names = {f"loso-sub-{subject:02d}" for subject in expected_subject_set}
        fold_artifacts = (
            "autoencoder.pt",
            "autoencoder_history.csv",
            "channel_zscore.npz",
            "complete.json",
            "concept_transfer.csv",
            "phase_head_audio.pt",
            "phase_head_orthographic.pt",
            "phase_head_pictorial.pt",
            "phase_head_history.csv",
            "predictions.csv",
            "reconstruction_metrics.json",
            "split.csv",
            "test_metadata.csv",
            "test_vectors.npy",
        )
        fold_files_complete = all(
            all((path / name).is_file() for name in fold_artifacts) for path in fold_paths
        )
        fold_digests = []
        for path in fold_paths:
            complete = json.loads((path / "complete.json").read_text(encoding="utf-8"))
            fold_digests.append(complete.get("configuration_sha256"))
        visualization_metadata_paths = [
            path / "visualization_metadata.csv"
            for path in fold_paths
            if (path / "visualization_metadata.csv").is_file()
        ]
        visualization_vector_paths = [
            path / "visualization_vectors.npy"
            for path in fold_paths
            if (path / "visualization_vectors.npy").is_file()
        ]
        visualization_sessions = set()
        visualization_spaces = set()
        if len(visualization_metadata_paths) == 1:
            visualization_metadata = pd.read_csv(
                visualization_metadata_paths[0], dtype={"subject_session": str}
            )
            visualization_sessions = set(visualization_metadata["subject_session"].astype(str))
            visualization_spaces = set(visualization_metadata["latent_space_id"].astype(str))
        session_keys = metrics[
            ["subject_session", "modality"]
        ].drop_duplicates()
        grouped_pruning = pruning.groupby(
            ["subject_session", "phase", "modality"], sort=False
        )
        checks["scientific"] = {
            "balanced_accuracy_in_range": bool(metrics["balanced_accuracy"].between(0, 1).all()),
            "all_three_modalities": set(metrics["modality"]) == {"audio", "orthographic", "pictorial"},
            "configured_subjects_exact": set(metrics["subject"].astype(int)) == expected_subject_set,
            "configured_sessions_exact": set(metrics["subject_session"].astype(str)) == expected_session_set,
            "one_metric_per_session_modality": len(session_keys) == len(expected_session_set) * 3,
            "trial_and_phase_event_counts_consistent": bool(
                (metrics["n_trials"] <= metrics["n_phase_events"]).all()
                and (phase_events["n_phase_events"] > 0).all()
            ),
            "folds_exact": actual_fold_names == expected_fold_names,
            "fold_artifacts_complete": fold_files_complete,
            "fold_configuration_digests_match": bool(
                expected_configuration_digest is None
                or (
                    provenance.get("configuration_sha256") == expected_configuration_digest
                    and all(value == expected_configuration_digest for value in fold_digests)
                )
            ),
            "concept_transfer_complete": bool(
                len(transfers) == len(expected_subject_set) * 2
                and set(transfers["direction"])
                == {"perception_to_imagination", "imagination_to_perception"}
            ),
            "reconstruction_examples_complete": set(reconstructions["modality"])
            == {"audio", "orthographic", "pictorial"},
            "K_in_range": bool(pruning["K"].between(0, 1).all()),
            "K_nondecreasing_with_threshold": bool(
                grouped_pruning.apply(
                    lambda frame: np.all(
                        np.diff(frame.sort_values("threshold")["K"].to_numpy()) >= -1e-12
                    ),
                    include_groups=False,
                )
                .all()
            ),
            "geometry_sessions_exact": bool(
                set(pruning["subject_session"].astype(str)) == expected_session_set
                and set(ssi["subject_session"].astype(str)) == expected_session_set
                and set(cmo["subject_session"].astype(str)) == expected_session_set
            ),
            "ssi_modalities_complete": set(ssi["modality"])
            == {"audio", "orthographic", "pictorial", "overall"},
            "single_space_tsne_complete": bool(
                len(visualization_metadata_paths) == 1
                and len(visualization_vector_paths) == 1
                and visualization_sessions == expected_session_set
                and len(visualization_spaces) == 1
            ),
        }
    else:
        checks["scientific"] = {}
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "verification.json"
    path.write_text(json.dumps(checks, indent=2, sort_keys=True), encoding="utf-8")
    return checks
