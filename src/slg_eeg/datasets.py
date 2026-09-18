from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import config_digest, path_for, selected_recordings, stage_root
from .events import CONCEPTS, MODALITIES, PHASES
from .openneuro import find_preprocessed_fif
from .preprocessing import (
    ChannelZScore,
    ProcessedRecording,
    fit_channel_zscore,
    preprocess_fif,
    segment_epoch,
    window_parameters,
)
from .utils import read_json, seed_everything, write_csv, write_json, write_npy


@dataclass(frozen=True)
class LoadedRecording:
    key: str
    root: Path
    windows: np.ndarray
    metadata: pd.DataFrame
    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    manifest: dict[str, Any]


@dataclass(frozen=True)
class LOSOFold:
    held_out_subject: int
    validation_subject: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray


class ProcessedCorpus:
    def __init__(self, recordings: Sequence[LoadedRecording]):
        if not recordings:
            raise ValueError("Processed corpus contains no recordings")
        reference_channels = recordings[0].channel_names
        reference_samples = int(recordings[0].windows.shape[1])
        for recording in recordings:
            if recording.channel_names != reference_channels:
                raise ValueError("Processed recordings do not share an identical channel order")
            if int(recording.windows.shape[1]) != reference_samples:
                raise ValueError("Processed recordings do not share an identical window length")
        self.recordings = tuple(recordings)
        self.channel_names = reference_channels
        offsets = [0]
        frames = []
        for recording_index, recording in enumerate(recordings):
            count = len(recording.metadata)
            if len(recording.windows) != count:
                raise ValueError(f"Window count mismatch in {recording.key}")
            frame = recording.metadata.copy()
            frame["recording_index"] = recording_index
            frame["local_index"] = np.arange(count, dtype=np.int64)
            frames.append(frame)
            offsets.append(offsets[-1] + count)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.metadata = pd.concat(frames, ignore_index=True)
        self.metadata.insert(0, "corpus_index", np.arange(len(self.metadata), dtype=np.int64))

    def __len__(self) -> int:
        return int(self.offsets[-1])

    @property
    def window_shape(self) -> tuple[int, int]:
        return int(self.recordings[0].windows.shape[1]), len(self.channel_names)

    def window(self, index: int) -> np.ndarray:
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        if normalized < 0 or normalized >= len(self):
            raise IndexError(index)
        recording_index = int(np.searchsorted(self.offsets, normalized, side="right") - 1)
        local_index = normalized - int(self.offsets[recording_index])
        return np.asarray(self.recordings[recording_index].windows[local_index], dtype=np.float32)

    def take(self, indices: Sequence[int]) -> np.ndarray:
        values = [self.window(int(index)) for index in indices]
        if not values:
            return np.empty((0, *self.window_shape), dtype=np.float32)
        return np.stack(values).astype(np.float32, copy=False)

    def batches(self, indices: Sequence[int], batch_size: int = 2048) -> Iterable[np.ndarray]:
        selected = np.asarray(indices, dtype=np.int64)
        for start in range(0, len(selected), batch_size):
            yield self.take(selected[start : start + batch_size])


class EEGWindowDataset:
    def __init__(
        self,
        corpus: ProcessedCorpus,
        indices: Sequence[int] | None = None,
        statistics: ChannelZScore | None = None,
        noise_standard_deviation: float = 0.0,
        target_column: str = "phase_label",
    ):
        self.corpus = corpus
        self.indices = (
            np.arange(len(corpus), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.statistics = statistics
        self.noise_standard_deviation = float(noise_standard_deviation)
        self.target_column = str(target_column)
        if np.any(self.indices < 0) or np.any(self.indices >= len(corpus)):
            raise IndexError("Dataset indices lie outside the processed corpus")
        if self.target_column not in corpus.metadata.columns:
            raise ValueError(f"Unknown target column: {self.target_column}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        import torch

        corpus_index = int(self.indices[item])
        window = self.corpus.window(corpus_index)
        if self.statistics is not None:
            window = self.statistics.transform(window[None])[0]
        eeg = torch.from_numpy(np.array(window, dtype=np.float32, copy=True))
        if self.noise_standard_deviation > 0:
            eeg = eeg + torch.randn_like(eeg) * self.noise_standard_deviation
        row = self.corpus.metadata.iloc[corpus_index]
        return {
            "eeg": eeg,
            "target": torch.tensor(int(row[self.target_column]), dtype=torch.long),
            "phase_label": torch.tensor(int(row["phase_label"]), dtype=torch.long),
            "modality_label": torch.tensor(int(row["modality_label"]), dtype=torch.long),
            "concept_label": torch.tensor(int(row["concept_label"]), dtype=torch.long),
            "index": torch.tensor(corpus_index, dtype=torch.long),
        }


def recording_directory(processed_root: str | Path, key: str) -> Path:
    return Path(processed_root) / "recordings" / str(key)


def save_recording(
    processed_root: str | Path,
    recording: Mapping[str, Any],
    result: ProcessedRecording,
    configuration_hash: str,
) -> dict[str, Any]:
    key = str(recording["subject_session"])
    root = recording_directory(processed_root, key)
    root.mkdir(parents=True, exist_ok=True)
    windows_path = write_npy(root / "windows.npy", result.windows.astype(np.float32, copy=False))
    metadata_path = write_csv(result.metadata, root / "metadata.csv", index=False)
    manifest = {
        "subject": int(recording["subject"]),
        "session": int(recording["session"]),
        "subject_session": key,
        "source": result.source,
        "sampling_rate_hz": float(result.sampling_rate_hz),
        "channel_names": list(result.channel_names),
        "windows": int(len(result.windows)),
        "window_shape": [int(value) for value in result.windows.shape[1:]],
        "dtype": str(result.windows.dtype),
        "conditions": result.condition_trials,
        "configuration_sha256": configuration_hash,
        "files": {
            "windows": windows_path.name,
            "metadata": metadata_path.name,
        },
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def load_recording(
    processed_root: str | Path, key: str, mmap_mode: str | None = "r"
) -> LoadedRecording:
    root = recording_directory(processed_root, key)
    manifest = read_json(root / "manifest.json")
    windows = np.load(root / manifest["files"]["windows"], mmap_mode=mmap_mode, allow_pickle=False)
    metadata = pd.read_csv(
        root / manifest["files"]["metadata"],
        dtype={"subject_session": str, "trial_id": str, "source_event": str},
    )
    expected_shape = (int(manifest["windows"]), *[int(x) for x in manifest["window_shape"]])
    if tuple(windows.shape) != expected_shape:
        raise ValueError(f"Processed array shape mismatch for {key}")
    if len(metadata) != len(windows):
        raise ValueError(f"Processed metadata count mismatch for {key}")
    return LoadedRecording(
        key=str(key),
        root=root,
        windows=windows,
        metadata=metadata,
        channel_names=tuple(str(item) for item in manifest["channel_names"]),
        sampling_rate_hz=float(manifest["sampling_rate_hz"]),
        manifest=manifest,
    )


def load_corpus(
    config_or_root: Mapping[str, Any] | str | Path,
    selectors: Iterable[str] | None = None,
    mmap_mode: str | None = "r",
) -> ProcessedCorpus:
    if isinstance(config_or_root, Mapping):
        root = path_for(config_or_root, "data_processed")
        keys = [str(item["subject_session"]) for item in selected_recordings(config_or_root, selectors)]
    else:
        root = Path(config_or_root)
        index = pd.read_csv(root / "index.csv", dtype={"subject_session": str})
        keys = index["subject_session"].tolist()
        if selectors is not None:
            requested = {str(item) for item in selectors}
            keys = [key for key in keys if key in requested]
    return ProcessedCorpus([load_recording(root, key, mmap_mode=mmap_mode) for key in keys])


def participant_loso_splits(metadata: pd.DataFrame) -> list[LOSOFold]:
    if "subject" not in metadata:
        raise ValueError("Metadata must contain a subject column")
    subjects = metadata["subject"].to_numpy(dtype=np.int64)
    folds = []
    unique_subjects = sorted(np.unique(subjects).tolist())
    if len(unique_subjects) < 3:
        raise ValueError("Nested participant LOSO requires at least three participants")
    for fold_index, subject in enumerate(unique_subjects):
        validation_subject = unique_subjects[(fold_index + 1) % len(unique_subjects)]
        test_indices = np.flatnonzero(subjects == subject).astype(np.int64)
        validation_indices = np.flatnonzero(subjects == validation_subject).astype(np.int64)
        train_indices = np.flatnonzero(
            (subjects != subject) & (subjects != validation_subject)
        ).astype(np.int64)
        if not len(test_indices) or not len(validation_indices) or not len(train_indices):
            raise ValueError("Each LOSO fold requires nonempty train, validation, and test partitions")
        if set(metadata.iloc[test_indices]["subject"].unique()) != {subject}:
            raise RuntimeError("LOSO test partition contains another participant")
        if subject in set(metadata.iloc[train_indices]["subject"].unique()):
            raise RuntimeError("LOSO training partition contains the held-out participant")
        if validation_subject in set(metadata.iloc[train_indices]["subject"].unique()):
            raise RuntimeError("LOSO training partition contains the validation participant")
        if set(metadata.iloc[validation_indices]["subject"].unique()) != {validation_subject}:
            raise RuntimeError("LOSO validation partition contains another participant")
        folds.append(
            LOSOFold(
                int(subject),
                int(validation_subject),
                train_indices,
                validation_indices,
                test_indices,
            )
        )
    return folds


def nested_participant_loso_splits(metadata: pd.DataFrame) -> list[LOSOFold]:
    return participant_loso_splits(metadata)


def train_validation_split_by_trial(
    metadata: pd.DataFrame,
    train_indices: Sequence[int],
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(train_indices, dtype=np.int64)
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must lie between zero and one")
    groups = metadata.iloc[selected]["trial_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("Trial-grouped validation requires at least two training trials")
    generator = np.random.default_rng(seed)
    shuffled = generator.permutation(unique_groups)
    validation_count = min(
        len(unique_groups) - 1,
        max(1, int(round(len(unique_groups) * validation_fraction))),
    )
    validation_groups = set(shuffled[:validation_count].tolist())
    validation_mask = np.fromiter((group in validation_groups for group in groups), dtype=bool)
    validation_indices = selected[validation_mask]
    fit_indices = selected[~validation_mask]
    if set(metadata.iloc[fit_indices]["trial_id"]) & set(
        metadata.iloc[validation_indices]["trial_id"]
    ):
        raise RuntimeError("A trial appears in both fit and validation partitions")
    return fit_indices, validation_indices


def fit_fold_zscore(
    corpus: ProcessedCorpus, train_indices: Sequence[int], batch_size: int = 2048
) -> ChannelZScore:
    return fit_channel_zscore(corpus.batches(train_indices, batch_size=batch_size))


def _synthetic_event_name(phase: str, modality: str, concept: str, variant: str) -> str:
    phase_name = "Perception" if phase == "perception" else "Imagination"
    if modality == "pictorial":
        return f"{phase_name}_image_{concept}_{variant}"
    if modality == "orthographic":
        return f"{phase_name}_t_{concept}_{variant}"
    prefix = "Perceptiona" if phase == "perception" else "Imagination_a"
    return f"{prefix}_{concept}_{variant}"


def generate_synthetic_recording(
    config: Mapping[str, Any], recording: Mapping[str, Any]
) -> ProcessedRecording:
    seed = int(config["seed"]) + int(recording["subject"]) * 1009 + int(recording["session"]) * 9176
    generator = np.random.default_rng(seed)
    sampling_rate = float(config["preprocessing"]["sampling_rate_hz"])
    channels = int(config["dataset"]["expected_eeg_channels"])
    trials = int(config["dataset"]["synthetic_trials_per_condition"])
    window_samples, hop_samples = window_parameters(
        sampling_rate,
        float(config["preprocessing"]["window_seconds"]),
        float(config["preprocessing"]["overlap_fraction"]),
    )
    key = str(recording["subject_session"])
    all_windows = []
    rows = []
    condition_trials: dict[str, int] = {}
    event_cursor = 0
    for modality_index, modality in enumerate(MODALITIES):
        for concept_index, concept in enumerate(CONCEPTS):
            for trial in range(trials):
                trial_id = f"{key}-trial-{modality_index * len(CONCEPTS) * trials + concept_index * trials + trial + 1:04d}"
                for phase_index, phase in enumerate(PHASES):
                    duration = float(
                        config["preprocessing"]["phases"][phase][f"{modality}_seconds"]
                    )
                    samples = int(round(duration * sampling_rate))
                    time = np.arange(samples, dtype=np.float32) / sampling_rate
                    frequency = 1.5 + 0.65 * concept_index + 0.2 * modality_index
                    carrier = np.sin(2 * np.pi * frequency * time + 0.3 * phase_index)
                    harmonic = np.cos(2 * np.pi * (frequency + 0.5) * time + 0.2 * trial)
                    channel_axis = np.linspace(-1.0, 1.0, channels, dtype=np.float32)[:, None]
                    modality_profile = np.cos((modality_index + 1) * np.pi * channel_axis)
                    concept_profile = np.sin((concept_index + 1) * np.pi * (channel_axis + 1) / 2)
                    phase_profile = (1.0 + 0.25 * phase_index * channel_axis)
                    epoch = (
                        0.9 * modality_profile * carrier[None]
                        + 0.6 * concept_profile * harmonic[None]
                    ) * phase_profile
                    epoch += 0.12 * generator.standard_normal((channels, samples))
                    epoch += 0.03 * int(recording["subject"])
                    epoch = epoch.astype(np.float32)
                    windows, starts = segment_epoch(epoch, window_samples, hop_samples)
                    variant = f"synthetic{trial + 1}"
                    source_event = _synthetic_event_name(phase, modality, concept, variant)
                    condition = f"{phase}_{modality}_{concept}"
                    condition_trials[condition] = condition_trials.get(condition, 0) + 1
                    for window_index, start in enumerate(starts):
                        rows.append(
                            {
                                "subject": int(recording["subject"]),
                                "session": int(recording["session"]),
                                "subject_session": key,
                                "trial_id": trial_id,
                                "phase": phase,
                                "phase_label": phase_index,
                                "modality": modality,
                                "modality_label": modality_index,
                                "concept": concept,
                                "concept_label": concept_index,
                                "variant": variant,
                                "condition": condition,
                                "source_event": source_event,
                                "event_sample": event_cursor,
                                "event_onset_seconds": event_cursor / sampling_rate,
                                "duration_seconds": duration,
                                "window_index": int(window_index),
                                "window_start_sample": event_cursor + int(start),
                                "window_start_seconds": (event_cursor + int(start)) / sampling_rate,
                                "window_stop_seconds": (
                                    event_cursor + int(start) + window_samples
                                )
                                / sampling_rate,
                            }
                        )
                    all_windows.append(windows)
                    event_cursor += samples + int(round(0.25 * sampling_rate))
    return ProcessedRecording(
        windows=np.concatenate(all_windows, axis=0).astype(np.float32, copy=False),
        metadata=pd.DataFrame(rows),
        channel_names=tuple(f"EEG{index + 1:03d}" for index in range(channels)),
        sampling_rate_hz=sampling_rate,
        source="synthetic",
        condition_trials=dict(sorted(condition_trials.items())),
    )


def preprocess_dataset(
    config: dict[str, Any], selectors: Iterable[str] | None = None, force: bool = False
) -> dict[str, Any]:
    seed_everything(int(config["seed"]), bool(config.get("deterministic", True)))
    processed_root = path_for(config, "data_processed")
    processed_root.mkdir(parents=True, exist_ok=True)
    configuration_hash = config_digest(config)
    source_kind = str(config["dataset"]["source"])
    manifests = []
    for recording in selected_recordings(config, selectors):
        key = str(recording["subject_session"])
        manifest_path = recording_directory(processed_root, key) / "manifest.json"
        if manifest_path.exists() and not force:
            manifest = read_json(manifest_path)
            if manifest.get("configuration_sha256") != configuration_hash:
                raise ValueError(
                    f"Processed recording {key} was created with another configuration; use force=True"
                )
            load_recording(processed_root, key, mmap_mode="r")
        elif source_kind == "synthetic":
            result = generate_synthetic_recording(config, recording)
            manifest = save_recording(processed_root, recording, result, configuration_hash)
        else:
            source = find_preprocessed_fif(
                path_for(config, "data_raw"),
                int(recording["subject"]),
                int(recording["session"]),
            )
            result = preprocess_fif(source, config, recording)
            manifest = save_recording(processed_root, recording, result, configuration_hash)
        manifests.append(manifest)
    index = pd.DataFrame(
        [
            {
                "subject": item["subject"],
                "session": item["session"],
                "subject_session": item["subject_session"],
                "windows": item["windows"],
                "sampling_rate_hz": item["sampling_rate_hz"],
                "channels": len(item["channel_names"]),
                "path": f"recordings/{item['subject_session']}",
            }
            for item in manifests
        ]
    )
    write_csv(index, processed_root / "index.csv", index=False)
    summary = {
        "source": source_kind,
        "configuration_sha256": configuration_hash,
        "processed_root": str(processed_root),
        "recordings": len(manifests),
        "windows": int(sum(int(item["windows"]) for item in manifests)),
        "subjects": sorted({int(item["subject"]) for item in manifests}),
        "recording_manifests": manifests,
    }
    write_json(processed_root / "manifest.json", summary)
    write_json(stage_root(config, "preprocess") / "summary.json", summary)
    return summary


__all__ = [
    "EEGWindowDataset",
    "LOSOFold",
    "LoadedRecording",
    "ProcessedCorpus",
    "fit_fold_zscore",
    "generate_synthetic_recording",
    "load_corpus",
    "load_recording",
    "nested_participant_loso_splits",
    "participant_loso_splits",
    "preprocess_dataset",
    "recording_directory",
    "save_recording",
    "train_validation_split_by_trial",
]
