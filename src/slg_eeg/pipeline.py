from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from .baselines import build_baseline
from .config import config_digest, participants, path_for
from .datasets import (
    EEGWindowDataset,
    fit_fold_zscore,
    load_corpus,
    participant_loso_splits,
    preprocess_dataset,
)
from .geometry import analyze_geometry
from .metrics import (
    aggregate_probabilities_by_group,
    binary_classification_metrics,
    classification_bootstrap,
    permutation_test,
    reconstruction_metrics,
)
from .models import build_autoencoder, build_phase_classifier
from .openneuro import download_dataset, validate_download
from .preprocessing import add_gaussian_noise
from .publication import generate_publication_figures, tsne_figure
from .training import (
    extract_latent,
    extract_latent_vectors,
    predict_probabilities,
    reconstruct,
    train_autoencoder,
    train_baseline,
    train_classifier,
)
from .traits import analyze_traits, correlation_table, mixed_effects
from .utils import resolve_device, seed_everything, write_csv, write_json
from .verify import environment_record, verify_run

MODALITIES = ("audio", "orthographic", "pictorial")


def run_root(config: dict[str, Any]) -> Path:
    path = path_for(config, "runs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def derived_seed(master: int, *parts: object) -> int:
    payload = "::".join([str(master), *[str(part) for part in parts]])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big")


def configured(config: dict[str, Any], seed: int) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result["seed"] = int(seed)
    result["encoder"]["seed"] = int(seed)
    result["decoder"]["seed"] = int(seed)
    result["baselines"]["seed"] = int(seed)
    result["device"] = resolve_device(str(config.get("device", "auto")))
    result["encoder"]["device"] = result["device"]
    result["decoder"]["device"] = result["device"]
    result["baselines"]["device"] = result["device"]
    return result


def initialize_run(config: dict[str, Any], force: bool = False) -> Path:
    root = path_for(config, "runs")
    current_digest = config_digest(config)
    provenance_path = root / "provenance.json"
    existing_digest = None
    if provenance_path.is_file():
        existing_digest = json.loads(provenance_path.read_text(encoding="utf-8")).get(
            "configuration_sha256"
        )
    if existing_digest is not None and existing_digest != current_digest:
        if not force:
            raise ValueError(
                "Run directory belongs to another configuration; choose another paths.runs value or use force"
            )
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    serializable = {key: value for key, value in config.items() if key != "_runtime"}
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, suffix=".yaml", delete=False
    ) as stream:
        stream.write(yaml.safe_dump(serializable, sort_keys=False, allow_unicode=True))
        temporary = Path(stream.name)
    temporary.replace(root / "configuration.yaml")
    provenance = environment_record()
    provenance.update(
        {
            "configuration_sha256": current_digest,
            "dataset_accession": config["dataset"]["accession"],
            "dataset_snapshot": config["dataset"]["snapshot"],
            "dataset_doi": config["dataset"]["doi"],
            "master_seed": int(config["seed"]),
            "device_requested": str(config["device"]),
            "deterministic": bool(config.get("deterministic", True)),
        }
    )
    write_json(root / "provenance.json", provenance)
    return root


def download_stage(config: dict[str, Any], verify_hashes: bool = True) -> dict[str, Any]:
    initialize_run(config)
    if str(config["dataset"]["source"]) == "synthetic":
        summary = {"source": "synthetic", "downloaded": False}
        write_json(run_root(config) / "download_summary.json", summary)
        return summary
    summary = download_dataset(config, verify_hashes=verify_hashes)
    write_json(run_root(config) / "download_summary.json", summary)
    return summary


def validate_data_stage(config: dict[str, Any], verify_hashes: bool = True) -> dict[str, Any]:
    if str(config["dataset"]["source"]) == "synthetic":
        return {"source": "synthetic", "validated": True}
    result = validate_download(config, verify_hashes=verify_hashes)
    write_json(run_root(config) / "data_validation.json", result)
    return result


def prepare_stage(config: dict[str, Any], force: bool = False) -> dict[str, Any]:
    initialize_run(config, force=force)
    if str(config["dataset"]["source"]) == "openneuro":
        validate_data_stage(config, verify_hashes=True)
    return preprocess_dataset(config, force=force)


def _fold_path(config: dict[str, Any], held_out_subject: int) -> Path:
    path = run_root(config) / "folds" / f"loso-sub-{held_out_subject:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validated_fold_paths(
    config: dict[str, Any],
    expected_subjects: list[int],
    required_files: tuple[str, ...],
) -> list[Path]:
    fold_root = run_root(config) / "folds"
    expected = [fold_root / f"loso-sub-{subject:02d}" for subject in expected_subjects]
    actual = sorted(path for path in fold_root.glob("loso-sub-*") if path.is_dir())
    if {path.name for path in actual} != {path.name for path in expected}:
        raise RuntimeError("LOSO fold directories do not exactly match the configured participants")
    current_digest = config_digest(config)
    for path in expected:
        complete_path = path / "complete.json"
        missing = [name for name in required_files if not (path / name).is_file()]
        if not complete_path.is_file() or missing:
            raise RuntimeError(f"LOSO fold {path.name} is incomplete")
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("configuration_sha256") != current_digest:
            raise RuntimeError(f"LOSO fold {path.name} belongs to another configuration")
    return expected


def _indices_for(metadata: pd.DataFrame, indices: np.ndarray, modality: str | None = None) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if modality is None:
        return values
    mask = metadata.iloc[values]["modality"].to_numpy() == modality
    return values[mask]


def _normalized_arrays(
    corpus: Any,
    indices: np.ndarray,
    statistics: Any,
    noise: float,
    seed: int,
) -> np.ndarray:
    values = statistics.transform(corpus.take(indices))
    if noise > 0:
        values = add_gaussian_noise(values, noise, np.random.default_rng(seed))
    return values


def _history_rows(history: dict[str, Any], fold: int, model: str, modality: str = "all") -> list[dict[str, Any]]:
    rows = []
    count = len(history.get("train_loss", []))
    for epoch in range(count):
        rows.append(
            {
                "fold": int(fold),
                "model": model,
                "modality": modality,
                "epoch": epoch + 1,
                "train_loss": float(history["train_loss"][epoch]),
                "validation_loss": float(history["validation_loss"][epoch]),
                "learning_rate": float(history["learning_rate"][epoch]),
                "best_epoch": int(history["best_epoch"]) + 1,
            }
        )
    return rows


def _split_frame(metadata: pd.DataFrame, fold: Any) -> pd.DataFrame:
    parts = []
    for split, indices in (
        ("train", fold.train_indices),
        ("validation", fold.validation_indices),
        ("test", fold.test_indices),
    ):
        frame = metadata.iloc[indices][["corpus_index", "subject", "session", "subject_session", "trial_id"]].copy()
        frame.insert(0, "split", split)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def _concept_transfer(
    training_vectors: np.ndarray,
    training_metadata: pd.DataFrame,
    test_vectors: np.ndarray,
    test_metadata: pd.DataFrame,
    seed: int,
    fold: int,
) -> pd.DataFrame:
    rows = []
    for source_phase, target_phase in (("perception", "imagination"), ("imagination", "perception")):
        train_mask = training_metadata["phase"].to_numpy() == source_phase
        test_mask = test_metadata["phase"].to_numpy() == target_phase
        model = LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )
        model.fit(
            training_vectors[train_mask],
            training_metadata.loc[train_mask, "concept_label"].to_numpy(dtype=int),
        )
        truth = test_metadata.loc[test_mask, "concept_label"].to_numpy(dtype=int)
        predicted = model.predict(test_vectors[test_mask])
        rows.append(
            {
                "fold": int(fold),
                "direction": f"{source_phase}_to_{target_phase}",
                "target": "concept",
                "accuracy": float(accuracy_score(truth, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
                "n_windows": int(len(truth)),
            }
        )
    return pd.DataFrame(rows)


def _reconstruction_example(
    config: dict[str, Any],
    fold_subject: int,
    modality: str,
    metadata: pd.DataFrame,
    values: np.ndarray,
    model: Any,
    device: str,
) -> pd.DataFrame | None:
    settings = config["figures"]
    session = str(settings["reconstruction_subject_session"])
    concept = str(settings["reconstruction_concept"])
    matches = np.flatnonzero(
        (metadata["subject_session"].astype(str).to_numpy() == session)
        & (metadata["concept"].to_numpy() == concept)
        & (metadata["modality"].to_numpy() == modality)
    )
    if not len(matches):
        return None
    selected = int(matches[0])
    reconstructed = reconstruct(
        model,
        values[selected : selected + 1],
        batch_size=1,
        device=device,
        num_workers=0,
    )[0]
    channel = derived_seed(int(config["seed"]), "reconstruction", fold_subject, modality) % values.shape[2]
    sampling_rate = float(config["preprocessing"]["sampling_rate_hz"])
    return pd.DataFrame(
        {
            "fold": fold_subject,
            "subject_session": session,
            "concept": concept,
            "modality": modality,
            "channel_index": channel,
            "sample": np.arange(values.shape[1]),
            "time_seconds": np.arange(values.shape[1]) / sampling_rate,
            "observed": values[selected, :, channel],
            "reconstructed": reconstructed[:, channel],
        }
    )


def _visualization_projection(
    config: dict[str, Any],
    fold_subject: int,
    corpus: Any,
    statistics: Any,
    model: Any,
    device: str,
    destination: Path,
) -> None:
    designated = int(config["figures"]["tsne_latent_space_fold_subject"])
    if fold_subject != designated:
        return
    limit = int(config["figures"]["tsne_per_subject_session"])
    selected: list[int] = []
    for subject_session, frame in corpus.metadata.groupby("subject_session", sort=True):
        indices = frame.index.to_numpy(dtype=np.int64)
        count = min(limit, len(indices))
        generator = np.random.default_rng(
            derived_seed(int(config["seed"]), "tsne", fold_subject, subject_session)
        )
        chosen = generator.choice(indices, size=count, replace=False)
        selected.extend(sorted(chosen.tolist()))
    selected_array = np.asarray(selected, dtype=np.int64)
    dataset = EEGWindowDataset(corpus, selected_array, statistics, 0.0)
    vectors = extract_latent_vectors(
        model,
        dataset,
        batch_size=int(config["encoder"]["batch_size"]),
        device=device,
        num_workers=int(config["encoder"]["num_workers"]),
    )
    metadata = corpus.metadata.iloc[selected_array].reset_index(drop=True).copy()
    metadata["latent_space_id"] = f"loso-sub-{fold_subject:02d}-all-subjects"
    np.save(destination / "visualization_vectors.npy", vectors, allow_pickle=False)
    write_csv(metadata, destination / "visualization_metadata.csv", index=False)


def _train_one_fold(config: dict[str, Any], corpus: Any, fold: Any, force: bool) -> None:
    root = _fold_path(config, fold.held_out_subject)
    complete = root / "complete.json"
    current_digest = config_digest(config)
    if complete.is_file() and not force:
        existing = json.loads(complete.read_text(encoding="utf-8"))
        if existing.get("configuration_sha256") == current_digest:
            return
        raise ValueError(f"Fold {fold.held_out_subject} belongs to another configuration; use force")
    if force and root.exists():
        shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
    fold_seed = derived_seed(int(config["seed"]), "fold", fold.held_out_subject)
    fold_config = configured(config, fold_seed)
    seed_everything(fold_seed, bool(config.get("deterministic", True)))
    split = _split_frame(corpus.metadata, fold)
    write_csv(split, root / "split.csv", index=False)
    statistics = fit_fold_zscore(corpus, fold.train_indices)
    np.savez_compressed(
        root / "channel_zscore.npz",
        mean=statistics.mean,
        scale=statistics.scale,
        sample_count=np.asarray([statistics.sample_count], dtype=np.int64),
    )
    noise = float(config["preprocessing"]["gaussian_noise_std"])
    train_dataset = EEGWindowDataset(corpus, fold.train_indices, statistics, noise)
    validation_dataset = EEGWindowDataset(corpus, fold.validation_indices, statistics, 0.0)
    autoencoder = build_autoencoder(fold_config, input_channels=len(corpus.channel_names))
    autoencoder_history = train_autoencoder(
        autoencoder,
        train_dataset,
        validation_dataset,
        config=fold_config,
        device=fold_config["device"],
        checkpoint_path=root / "autoencoder.pt",
        metadata={
            "held_out_subject": int(fold.held_out_subject),
            "validation_subject": int(fold.validation_subject),
            "configuration_sha256": current_digest,
        },
    )
    write_json(root / "autoencoder_history.json", autoencoder_history)
    write_csv(
        pd.DataFrame(_history_rows(autoencoder_history, fold.held_out_subject, "autoencoder")),
        root / "autoencoder_history.csv",
        index=False,
    )
    validation_values = _normalized_arrays(corpus, fold.validation_indices, statistics, 0.0, fold_seed)
    validation_reconstruction = reconstruct(
        autoencoder,
        validation_values,
        batch_size=int(config["encoder"]["batch_size"]),
        device=fold_config["device"],
        num_workers=int(config["encoder"]["num_workers"]),
    )
    reconstruction_summary = reconstruction_metrics(validation_values, validation_reconstruction)
    reconstruction_serializable = {
        key: value
        for key, value in reconstruction_summary.items()
        if not isinstance(value, np.ndarray)
    }
    reconstruction_serializable["gate"] = float(config["encoder"]["relative_mse_gate"])
    reconstruction_serializable["passed"] = bool(
        reconstruction_serializable["relative_mse"] < reconstruction_serializable["gate"]
    )
    write_json(root / "reconstruction_metrics.json", reconstruction_serializable)
    if not reconstruction_serializable["passed"]:
        raise RuntimeError(
            f"Fold {fold.held_out_subject} relative reconstruction error "
            f"{reconstruction_serializable['relative_mse']:.6f} exceeds gate "
            f"{reconstruction_serializable['gate']:.6f}"
        )
    _visualization_projection(
        config,
        fold.held_out_subject,
        corpus,
        statistics,
        autoencoder,
        fold_config["device"],
        root,
    )
    prediction_frames = []
    baseline_frames = []
    head_histories = []
    test_vector_parts = []
    test_metadata_parts = []
    train_vector_parts = []
    train_metadata_parts = []
    reconstruction_examples = []
    for modality in MODALITIES:
        modality_seed = derived_seed(fold_seed, "modality", modality)
        train_indices = _indices_for(corpus.metadata, fold.train_indices, modality)
        validation_indices = _indices_for(corpus.metadata, fold.validation_indices, modality)
        test_indices = _indices_for(corpus.metadata, fold.test_indices, modality)
        train_values = _normalized_arrays(corpus, train_indices, statistics, noise, modality_seed)
        validation_values_modality = _normalized_arrays(
            corpus, validation_indices, statistics, 0.0, modality_seed
        )
        test_values = _normalized_arrays(corpus, test_indices, statistics, 0.0, modality_seed)
        storage_dtype = str(config["encoder"]["latent_storage_dtype"])
        train_latent = extract_latent(
            autoencoder,
            train_values,
            batch_size=int(config["encoder"]["batch_size"]),
            device=fold_config["device"],
            num_workers=int(config["encoder"]["num_workers"]),
            storage_dtype=storage_dtype,
        )
        validation_latent = extract_latent(
            autoencoder,
            validation_values_modality,
            batch_size=int(config["encoder"]["batch_size"]),
            device=fold_config["device"],
            num_workers=int(config["encoder"]["num_workers"]),
            storage_dtype=storage_dtype,
        )
        test_latent = extract_latent(
            autoencoder,
            test_values,
            batch_size=int(config["encoder"]["batch_size"]),
            device=fold_config["device"],
            num_workers=int(config["encoder"]["num_workers"]),
            storage_dtype=storage_dtype,
        )
        train_metadata = corpus.metadata.iloc[train_indices].reset_index(drop=True).copy()
        validation_metadata = corpus.metadata.iloc[validation_indices].reset_index(drop=True).copy()
        test_metadata = corpus.metadata.iloc[test_indices].reset_index(drop=True).copy()
        train_targets = train_metadata["phase_label"].to_numpy(dtype=int)
        validation_targets = validation_metadata["phase_label"].to_numpy(dtype=int)
        test_targets = test_metadata["phase_label"].to_numpy(dtype=int)
        head_config = configured(fold_config, modality_seed)
        head = build_phase_classifier(head_config)
        head_history = train_classifier(
            head,
            train_latent["latent_maps"],
            train_targets,
            validation_latent["latent_maps"],
            validation_targets,
            config=head_config,
            device=head_config["device"],
            checkpoint_path=root / f"phase_head_{modality}.pt",
            metadata={"fold": int(fold.held_out_subject), "modality": modality},
        )
        write_json(root / f"phase_head_{modality}_history.json", head_history)
        head_histories.extend(_history_rows(head_history, fold.held_out_subject, "phase_head", modality))
        predicted = predict_probabilities(
            head,
            test_latent["latent_maps"],
            batch_size=int(config["decoder"]["batch_size"]),
            device=head_config["device"],
            num_workers=int(config["decoder"]["num_workers"]),
        )
        threshold = float(head_history["decision_threshold"])
        frame = test_metadata.copy()
        frame.insert(0, "fold", int(fold.held_out_subject))
        frame["target"] = test_targets
        frame["probability"] = predicted["probabilities"]
        frame["prediction"] = (predicted["probabilities"] >= threshold).astype(int)
        frame["threshold"] = threshold
        prediction_frames.append(frame)
        test_metadata["latent_space_id"] = f"loso-sub-{fold.held_out_subject:02d}"
        test_vector_parts.append(test_latent["semantic_vectors"])
        test_metadata_parts.append(test_metadata)
        train_vector_parts.append(train_latent["semantic_vectors"])
        train_metadata_parts.append(train_metadata)
        example = _reconstruction_example(
            config,
            fold.held_out_subject,
            modality,
            test_metadata,
            test_values,
            autoencoder,
            fold_config["device"],
        )
        if example is not None:
            reconstruction_examples.append(example)
        if bool(config["baselines"]["enabled"]):
            for baseline_name in config["baselines"]["models"]:
                baseline_seed = derived_seed(modality_seed, "baseline", baseline_name)
                baseline_config = configured(fold_config, baseline_seed)
                baseline = build_baseline(
                    str(baseline_name),
                    input_channels=len(corpus.channel_names),
                    samples=train_values.shape[1],
                    num_classes=2,
                    config=baseline_config,
                )
                baseline_history = train_baseline(
                    baseline,
                    train_values,
                    train_targets,
                    validation_values_modality,
                    validation_targets,
                    config=baseline_config,
                    device=baseline_config["device"],
                    checkpoint_path=root / f"baseline_{str(baseline_name).lower().replace('-', '_')}_{modality}.pt",
                    metadata={
                        "fold": int(fold.held_out_subject),
                        "modality": modality,
                        "model": str(baseline_name),
                    },
                )
                baseline_prediction = predict_probabilities(
                    baseline,
                    test_values,
                    batch_size=int(config["baselines"]["batch_size"]),
                    device=baseline_config["device"],
                    num_workers=int(config["decoder"]["num_workers"]),
                )
                baseline_frame = test_metadata.copy()
                baseline_frame.insert(0, "model", str(baseline_name))
                baseline_frame.insert(0, "fold", int(fold.held_out_subject))
                baseline_frame["target"] = test_targets
                baseline_frame["probability"] = baseline_prediction["probabilities"]
                baseline_frame["threshold"] = float(baseline_history["decision_threshold"])
                baseline_frames.append(baseline_frame)
    write_csv(pd.concat(prediction_frames, ignore_index=True), root / "predictions.csv", index=False)
    write_csv(pd.DataFrame(head_histories), root / "phase_head_history.csv", index=False)
    if baseline_frames:
        write_csv(pd.concat(baseline_frames, ignore_index=True), root / "baseline_predictions.csv", index=False)
    test_vectors = np.concatenate(test_vector_parts).astype(np.float32, copy=False)
    test_metadata = pd.concat(test_metadata_parts, ignore_index=True)
    np.save(root / "test_vectors.npy", test_vectors, allow_pickle=False)
    write_csv(test_metadata, root / "test_metadata.csv", index=False)
    training_vectors = np.concatenate(train_vector_parts).astype(np.float32, copy=False)
    training_metadata = pd.concat(train_metadata_parts, ignore_index=True)
    transfer = _concept_transfer(
        training_vectors,
        training_metadata,
        test_vectors,
        test_metadata,
        derived_seed(fold_seed, "concept-transfer"),
        fold.held_out_subject,
    )
    write_csv(transfer, root / "concept_transfer.csv", index=False)
    if reconstruction_examples:
        write_csv(
            pd.concat(reconstruction_examples, ignore_index=True),
            root / "reconstruction_examples.csv",
            index=False,
        )
    write_json(
        complete,
        {
            "held_out_subject": int(fold.held_out_subject),
            "validation_subject": int(fold.validation_subject),
            "configuration_sha256": current_digest,
            "seed": fold_seed,
        },
    )


def _aggregate_fold_files(config: dict[str, Any], expected_subjects: list[int]) -> None:
    root = run_root(config)
    folds = _validated_fold_paths(
        config,
        expected_subjects,
        (
            "autoencoder_history.csv",
            "phase_head_history.csv",
            "predictions.csv",
            "concept_transfer.csv",
            "test_vectors.npy",
            "test_metadata.csv",
        ),
    )
    training = root / "training"
    evaluation = root / "evaluation"
    benchmarks = root / "benchmarks"
    training.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    benchmarks.mkdir(parents=True, exist_ok=True)
    encoder_history = pd.concat([pd.read_csv(path / "autoencoder_history.csv") for path in folds], ignore_index=True)
    head_history = pd.concat([pd.read_csv(path / "phase_head_history.csv") for path in folds], ignore_index=True)
    predictions = pd.concat([pd.read_csv(path / "predictions.csv") for path in folds], ignore_index=True)
    transfers = pd.concat([pd.read_csv(path / "concept_transfer.csv") for path in folds], ignore_index=True)
    examples = [pd.read_csv(path / "reconstruction_examples.csv") for path in folds if (path / "reconstruction_examples.csv").is_file()]
    write_csv(encoder_history, training / "encoder_history.csv", index=False)
    write_csv(head_history, training / "phase_head_history.csv", index=False)
    write_csv(predictions, evaluation / "window_predictions.csv", index=False)
    write_csv(transfers, evaluation / "concept_transfer.csv", index=False)
    if examples:
        write_csv(pd.concat(examples, ignore_index=True), evaluation / "reconstruction_examples.csv", index=False)
    baseline_files = [path / "baseline_predictions.csv" for path in folds if (path / "baseline_predictions.csv").is_file()]
    if baseline_files:
        write_csv(
            pd.concat([pd.read_csv(path) for path in baseline_files], ignore_index=True),
            benchmarks / "common_protocol_predictions.csv",
            index=False,
        )


def train_stage(config: dict[str, Any], force: bool = False) -> dict[str, Any]:
    initialize_run(config, force=force)
    corpus = load_corpus(config, mmap_mode="r")
    folds = participant_loso_splits(corpus.metadata)
    if force:
        fold_root = run_root(config) / "folds"
        if fold_root.exists():
            shutil.rmtree(fold_root)
    for fold in folds:
        _train_one_fold(config, corpus, fold, force)
    expected_subjects = [int(fold.held_out_subject) for fold in folds]
    _aggregate_fold_files(config, expected_subjects)
    summary = {
        "folds": len(folds),
        "subjects": expected_subjects,
        "configuration_sha256": config_digest(config),
    }
    write_json(run_root(config) / "training" / "summary.json", summary)
    return summary


def _evaluate_predictions(config: dict[str, Any], predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    session_rows = []
    phase_event_rows = []
    settings = config["statistics"]
    for keys, frame in predictions.groupby(["fold", "subject", "session", "subject_session", "modality"], sort=True):
        truth = frame["target"].to_numpy(dtype=int)
        probabilities = frame["probability"].to_numpy(dtype=float)
        threshold = float(frame["threshold"].iloc[0])
        groups = (frame["trial_id"].astype(str) + "__" + frame["phase"].astype(str)).to_numpy()
        metrics = binary_classification_metrics(truth, probabilities, threshold)
        bootstrap = classification_bootstrap(
            truth,
            probabilities,
            threshold,
            n_resamples=int(settings["bootstrap_classification_resamples"]),
            confidence_level=float(settings["confidence_level"]),
            seed=derived_seed(int(config["seed"]), "bootstrap", *keys),
            groups=groups,
            method=str(settings["bootstrap_method"]),
        )["balanced_accuracy"]
        permutation = permutation_test(
            truth,
            probabilities,
            metric="balanced_accuracy",
            threshold=threshold,
            n_resamples=int(settings["permutation_classification_resamples"]),
            seed=derived_seed(int(config["seed"]), "permutation", *keys),
            groups=groups,
            alternative="greater",
        )
        session_rows.append(
            {
                "fold": int(keys[0]),
                "subject": int(keys[1]),
                "session": int(keys[2]),
                "subject_session": str(keys[3]),
                "modality": str(keys[4]),
                "balanced_accuracy": metrics["balanced_accuracy"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "f1": metrics["f1"],
                "threshold": threshold,
                "ci_low": bootstrap["lower"],
                "ci_high": bootstrap["upper"],
                "permutation_p": permutation["p_value"],
                "n_windows": len(frame),
                "n_trials": int(frame["trial_id"].nunique()),
                "n_phase_events": len(np.unique(groups)),
            }
        )
        phase_event_ids, phase_event_truth, phase_event_probabilities = aggregate_probabilities_by_group(
            probabilities, truth, groups
        )
        phase_event_metrics = binary_classification_metrics(
            phase_event_truth, phase_event_probabilities, threshold
        )
        phase_event_rows.append(
            {
                "fold": int(keys[0]),
                "subject": int(keys[1]),
                "session": int(keys[2]),
                "subject_session": str(keys[3]),
                "modality": str(keys[4]),
                "balanced_accuracy": phase_event_metrics["balanced_accuracy"],
                "accuracy": phase_event_metrics["accuracy"],
                "roc_auc": phase_event_metrics["roc_auc"],
                "threshold": threshold,
                "n_phase_events": len(phase_event_ids),
            }
        )
    return pd.DataFrame(session_rows), pd.DataFrame(phase_event_rows)


def _evaluate_baselines(config: dict[str, Any], predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, frame in predictions.groupby(
        ["model", "fold", "subject", "session", "subject_session", "modality"], sort=True
    ):
        metrics = binary_classification_metrics(
            frame["target"].to_numpy(dtype=int),
            frame["probability"].to_numpy(dtype=float),
            float(frame["threshold"].iloc[0]),
        )
        rows.append(
            {
                "model": str(keys[0]),
                "fold": int(keys[1]),
                "subject": int(keys[2]),
                "session": int(keys[3]),
                "subject_session": str(keys[4]),
                "modality": str(keys[5]),
                "balanced_accuracy": metrics["balanced_accuracy"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "threshold": float(frame["threshold"].iloc[0]),
                "n_windows": len(frame),
            }
        )
    return pd.DataFrame(rows)


def evaluate_stage(config: dict[str, Any]) -> dict[str, Any]:
    root = run_root(config)
    evaluation = root / "evaluation"
    predictions = pd.read_csv(
        evaluation / "window_predictions.csv", dtype={"subject_session": str, "trial_id": str}
    )
    session, phase_event = _evaluate_predictions(config, predictions)
    write_csv(session, evaluation / "session_metrics.csv", index=False)
    write_csv(phase_event, evaluation / "phase_event_metrics.csv", index=False)
    benchmarks = root / "benchmarks"
    baseline_path = benchmarks / "common_protocol_predictions.csv"
    if baseline_path.is_file():
        baseline = _evaluate_baselines(config, pd.read_csv(baseline_path, dtype={"subject_session": str}))
        write_csv(baseline, benchmarks / "common_protocol_metrics.csv", index=False)
    summary = {
        "subject_sessions": int(session["subject_session"].nunique()),
        "modalities": sorted(session["modality"].unique().tolist()),
        "mean_balanced_accuracy": {
            modality: float(frame["balanced_accuracy"].mean())
            for modality, frame in session.groupby("modality")
        },
    }
    write_json(evaluation / "summary.json", summary)
    return summary


def _heldout_latents(config: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    folds = _validated_fold_paths(
        config,
        participants(config),
        ("test_vectors.npy", "test_metadata.csv"),
    )
    vectors = [np.load(path / "test_vectors.npy", allow_pickle=False) for path in folds]
    metadata = [pd.read_csv(path / "test_metadata.csv", dtype={"subject_session": str}) for path in folds]
    return np.concatenate(vectors).astype(np.float32, copy=False), pd.concat(metadata, ignore_index=True)


def geometry_stage(config: dict[str, Any]) -> dict[str, str]:
    vectors, metadata = _heldout_latents(config)
    destination = run_root(config) / "geometry"
    paths = analyze_geometry(vectors, metadata, config["geometry"]["thresholds"], destination)
    np.save(destination / "heldout_vectors.npy", vectors, allow_pickle=False)
    write_csv(metadata, destination / "heldout_metadata.csv", index=False)
    return {key: str(value) for key, value in paths.items()}


def _session_analysis_data(config: dict[str, Any]) -> pd.DataFrame:
    root = run_root(config)
    metrics = pd.read_csv(root / "evaluation" / "session_metrics.csv", dtype={"subject_session": str})
    wide = metrics.pivot_table(
        index=["subject", "session", "subject_session"], columns="modality", values="balanced_accuracy"
    ).reset_index()
    wide["overall"] = wide[list(MODALITIES)].mean(axis=1)
    wide["visual_accuracy"] = wide[["pictorial", "orthographic"]].mean(axis=1)
    mean_kr = pd.read_csv(root / "geometry" / "mean_kr.csv", dtype={"subject_session": str})
    wide = wide.merge(mean_kr, on=["subject", "subject_session"], how="left")
    ssi = pd.read_csv(root / "geometry" / "ssi.csv", dtype={"subject_session": str})
    ssi_wide = ssi.pivot_table(
        index=["subject", "subject_session"], columns="modality", values="SSI"
    ).reset_index()
    ssi_wide = ssi_wide.rename(
        columns={
            "overall": "SSI",
            "audio": "SSI_audio",
            "orthographic": "SSI_orthographic",
            "pictorial": "SSI_pictorial",
        }
    )
    wide = wide.merge(ssi_wide, on=["subject", "subject_session"], how="left")
    wide["SSI_visual"] = wide[["SSI_pictorial", "SSI_orthographic"]].mean(axis=1)
    cmo = pd.read_csv(root / "geometry" / "cmo.csv", dtype={"subject_session": str})
    cmo_summary = (
        cmo.groupby(["subject", "subject_session"], as_index=False)["CMO"].mean()
    )
    wide = wide.merge(cmo_summary, on=["subject", "subject_session"], how="left")
    predictions = pd.read_csv(root / "evaluation" / "window_predictions.csv", dtype={"subject_session": str})
    usable = (
        predictions.groupby("subject_session", as_index=False)["trial_id"]
        .nunique()
        .rename(columns={"trial_id": "usable_trials"})
    )
    wide = wide.merge(usable, on="subject_session", how="left")
    ordered_sessions = wide.groupby("subject")["session"].rank(method="dense").astype(int)
    wide["second_session"] = (ordered_sessions > 1).astype(int)
    if str(config["dataset"]["source"]) == "synthetic":
        subjects = sorted(wide["subject"].astype(int).unique())
        questionnaires = pd.DataFrame(
            {
                "subject": subjects,
                "VVIQ": [3.0 + 0.25 * index for index in range(len(subjects))],
                "BAIS": [5.0 - 0.2 * index for index in range(len(subjects))],
            }
        )
    else:
        source = path_for(config, "publication_source")
        questionnaires = pd.read_csv(source / "questionnaires.csv")
    return wide.merge(questionnaires, on="subject", how="left")


def statistics_stage(config: dict[str, Any]) -> dict[str, str]:
    root = run_root(config)
    output = root / "statistics"
    output.mkdir(parents=True, exist_ok=True)
    data = _session_analysis_data(config)
    write_csv(data, output / "analysis_input.csv", index=False)
    paths = analyze_traits(
        data,
        [
            "pictorial",
            "orthographic",
            "audio",
            "overall",
            "visual_accuracy",
            "SSI",
            "SSI_audio",
            "SSI_orthographic",
            "SSI_pictorial",
            "SSI_visual",
            "CMO",
        ],
        output,
        resamples=int(config["statistics"]["bootstrap_trait_resamples"]),
        confidence=float(config["statistics"]["confidence_level"]),
        seed=int(config["seed"]),
        permutation_resamples=int(config["statistics"]["permutation_trait_resamples"]),
        bootstrap_method=str(config["statistics"]["bootstrap_method"]),
        winsor_limit=float(config["statistics"]["winsor_limits"][0]),
        skipped_projection_quantile=float(
            config["statistics"]["skipped_projection_quantile"]
        ),
        fdr_q=float(config["statistics"]["fdr_q"]),
        fdr_method=str(config["statistics"]["fdr_method"]),
    )
    complete_subjects = data.dropna(subset=["VVIQ", "BAIS"])["subject"].nunique()
    if complete_subjects >= 5:
        pruning = pd.read_csv(root / "geometry" / "pruning.csv", dtype={"subject_session": str})
        questionnaire = data[["subject", "VVIQ", "BAIS"]].drop_duplicates("subject")
        fixed, random, variance = mixed_effects(
            pruning,
            questionnaire,
            float(config["geometry"]["fixed_mixed_effects_threshold"]),
        )
        paths["mixed_fixed"] = output / "mixed_effects_fixed.csv"
        paths["mixed_random"] = output / "mixed_effects_random.csv"
        paths["mixed_variance"] = output / "mixed_effects_variance.csv"
        paths["mixed_blup_traits"] = output / "mixed_effects_blup_trait_correlations.csv"
        write_csv(fixed, paths["mixed_fixed"], index=False)
        write_csv(random, paths["mixed_random"], index=False)
        write_csv(variance, paths["mixed_variance"], index=False)
        participant_covariates = (
            data.groupby("subject", as_index=False)[["VVIQ", "BAIS", "meanKR"]]
            .mean(numeric_only=True)
        )
        blup_data = random.merge(participant_covariates, on="subject", how="left")
        blup_traits = correlation_table(
            blup_data,
            ["phase_slope_blup"],
            ["VVIQ", "BAIS"],
            {"VVIQ": ["meanKR", "BAIS"], "BAIS": ["meanKR", "VVIQ"]},
            int(config["statistics"]["bootstrap_trait_resamples"]),
            float(config["statistics"]["confidence_level"]),
            int(config["seed"]),
            int(config["statistics"]["permutation_trait_resamples"]),
            str(config["statistics"]["bootstrap_method"]),
            float(config["statistics"]["winsor_limits"][0]),
            float(config["statistics"]["skipped_projection_quantile"]),
            float(config["statistics"]["fdr_q"]),
            str(config["statistics"]["fdr_method"]),
        )
        write_csv(blup_traits, paths["mixed_blup_traits"], index=False)
    return {key: str(value) for key, value in paths.items()}


def figures_stage(config: dict[str, Any]) -> list[str]:
    root = run_root(config)
    destination = path_for(config, "publication_generated")
    generated = generate_publication_figures(
        root,
        path_for(config, "publication_source"),
        destination,
        config["figures"],
    )
    designated = int(config["figures"]["tsne_latent_space_fold_subject"])
    fold = root / "folds" / f"loso-sub-{designated:02d}"
    vectors = np.load(fold / "visualization_vectors.npy", allow_pickle=False)
    metadata = pd.read_csv(
        fold / "visualization_metadata.csv", dtype={"subject_session": str}
    )
    generated += tsne_figure(
        vectors,
        metadata,
        destination,
        list(config["figures"]["formats"]),
        int(config["figures"]["dpi"]),
        int(config["figures"]["tsne_perplexity"]),
        int(config["figures"]["tsne_iterations"]),
        int(config["seed"]),
    )
    return [str(path) for path in generated]


def verify_installation(config: dict[str, Any]) -> dict[str, Any]:
    import mne
    import scipy
    import sklearn
    import statsmodels
    import torch

    autoencoder = build_autoencoder(config, input_channels=int(config["dataset"]["expected_eeg_channels"]))
    head = build_phase_classifier(config)
    samples = int(round(float(config["preprocessing"]["sampling_rate_hz"]) * float(config["preprocessing"]["window_seconds"])))
    channels = int(config["dataset"]["expected_eeg_channels"])
    probe = torch.zeros(2, samples, channels)
    with torch.no_grad():
        reconstruction, latent = autoencoder(probe, return_latent=True)
        logits = head(latent)
    result = {
        "status": "ok",
        "python_environment": environment_record(),
        "mne": mne.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "input_shape": list(probe.shape),
        "reconstruction_shape": list(reconstruction.shape),
        "latent_shape": list(latent.shape),
        "classifier_shape": list(logits.shape),
    }
    return result


def verify_stage(config: dict[str, Any]) -> dict[str, Any]:
    root = run_root(config)
    expected_subjects = participants(config)
    result = verify_run(
        root,
        path_for(config, "verification"),
        expected_subjects=expected_subjects,
        expected_subject_sessions=[
            str(item["subject_session"]) for item in config["dataset"]["recordings"]
        ],
        expect_baselines=bool(config["baselines"]["enabled"]),
        expect_mixed_effects=len(expected_subjects) >= 5,
        figures_directory=path_for(config, "publication_generated"),
        figure_formats=list(config["figures"]["formats"]),
        expected_configuration_digest=config_digest(config),
    )
    if not all(result["files"].values()):
        raise RuntimeError("Run verification found missing artifacts")
    if result.get("scientific") and not all(result["scientific"].values()):
        raise RuntimeError("Run verification found a failed scientific invariant")
    return result


def run_all(
    config: dict[str, Any],
    force: bool = False,
    skip_download: bool = False,
) -> dict[str, Any]:
    initialize_run(config, force=force)
    if not skip_download:
        download_stage(config)
    elif str(config["dataset"]["source"]) == "openneuro":
        validate_data_stage(config)
    prepare_stage(config, force=force)
    train_stage(config, force=force)
    evaluate_stage(config)
    geometry_stage(config)
    statistics_stage(config)
    figures = figures_stage(config)
    verification = verify_stage(config)
    result = {
        "run_root": str(run_root(config)),
        "figures": figures,
        "verification": verification,
    }
    write_json(run_root(config) / "complete.json", result)
    return result
