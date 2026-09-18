from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .events import SemanticEvent, condition_counts, events_from_raw


@dataclass(frozen=True)
class ChannelZScore:
    mean: np.ndarray
    scale: np.ndarray
    sample_count: int

    def transform(self, windows: np.ndarray) -> np.ndarray:
        values = np.asarray(windows, dtype=np.float32)
        if values.ndim != 3 or values.shape[-1] != len(self.mean):
            raise ValueError("Expected windows with shape N x time x channels")
        return ((values - self.mean) / self.scale).astype(np.float32, copy=False)

    def inverse_transform(self, windows: np.ndarray) -> np.ndarray:
        values = np.asarray(windows, dtype=np.float32)
        if values.ndim != 3 or values.shape[-1] != len(self.mean):
            raise ValueError("Expected windows with shape N x time x channels")
        return (values * self.scale + self.mean).astype(np.float32, copy=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "sample_count": int(self.sample_count),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChannelZScore:
        return cls(
            mean=np.asarray(value["mean"], dtype=np.float32),
            scale=np.asarray(value["scale"], dtype=np.float32),
            sample_count=int(value["sample_count"]),
        )


@dataclass(frozen=True)
class ProcessedRecording:
    windows: np.ndarray
    metadata: pd.DataFrame
    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    source: str
    condition_trials: dict[str, int]


def window_parameters(
    sampling_rate_hz: float, window_seconds: float, overlap_fraction: float
) -> tuple[int, int]:
    window_samples_float = float(sampling_rate_hz) * float(window_seconds)
    window_samples = int(round(window_samples_float))
    if not np.isclose(window_samples_float, window_samples):
        raise ValueError("Window duration does not resolve to an integer sample count")
    hop_float = window_samples * (1.0 - float(overlap_fraction))
    hop_samples = int(round(hop_float))
    if not np.isclose(hop_float, hop_samples):
        raise ValueError("Window overlap does not resolve to an integer hop count")
    if window_samples < 1 or hop_samples < 1:
        raise ValueError("Window and hop sizes must be positive")
    return window_samples, hop_samples


def segment_epoch(
    epoch: np.ndarray, window_samples: int, hop_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(epoch, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Epoch must have shape channels x samples")
    if window_samples < 1 or hop_samples < 1:
        raise ValueError("Window and hop sizes must be positive")
    if values.shape[1] < window_samples:
        return (
            np.empty((0, window_samples, values.shape[0]), dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )
    starts = np.arange(0, values.shape[1] - window_samples + 1, hop_samples, dtype=np.int64)
    windows = np.stack(
        [values[:, start : start + window_samples].T for start in starts], axis=0
    ).astype(np.float32, copy=False)
    return windows, starts


def _window_batches(windows: np.ndarray | Iterable[np.ndarray]) -> Iterable[np.ndarray]:
    if isinstance(windows, np.ndarray):
        yield windows
    else:
        yield from windows


def fit_channel_zscore(
    windows: np.ndarray | Iterable[np.ndarray], epsilon: float = 1e-8
) -> ChannelZScore:
    total: np.ndarray | None = None
    total_squared: np.ndarray | None = None
    count = 0
    for batch in _window_batches(windows):
        values = np.asarray(batch, dtype=np.float64)
        if values.ndim != 3:
            raise ValueError("Expected windows with shape N x time x channels")
        batch_total = values.sum(axis=(0, 1))
        batch_squared = np.square(values).sum(axis=(0, 1))
        if total is None:
            total = np.zeros_like(batch_total)
            total_squared = np.zeros_like(batch_squared)
        if len(batch_total) != len(total):
            raise ValueError("All window batches must have the same channel count")
        total += batch_total
        total_squared += batch_squared
        count += int(values.shape[0] * values.shape[1])
    if total is None or total_squared is None or count == 0:
        raise ValueError("Cannot fit channel statistics on an empty training fold")
    mean = total / count
    variance = np.maximum(total_squared / count - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale[scale < epsilon] = 1.0
    return ChannelZScore(mean.astype(np.float32), scale.astype(np.float32), count)


def apply_channel_zscore(windows: np.ndarray, statistics: ChannelZScore) -> np.ndarray:
    return statistics.transform(windows)


def add_gaussian_noise(
    windows: np.ndarray, standard_deviation: float, generator: np.random.Generator
) -> np.ndarray:
    values = np.asarray(windows, dtype=np.float32)
    if standard_deviation <= 0:
        return values.copy()
    noise = generator.normal(0.0, standard_deviation, size=values.shape).astype(np.float32)
    return values + noise


def phase_duration_seconds(config: Mapping[str, Any], event: SemanticEvent) -> float:
    phase = config["preprocessing"]["phases"][event.phase]
    return float(phase[f"{event.modality}_seconds"])


def prepare_continuous_raw(raw: Any, config: Mapping[str, Any]) -> Any:
    import mne

    picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False, exclude=[])
    expected_channels = int(config["dataset"]["expected_eeg_channels"])
    if len(picks) != expected_channels:
        raise ValueError(f"Recording has {len(picks)} EEG channels; expected {expected_channels}")
    raw.pick(picks)
    raw.load_data()
    sampling_rate = float(config["preprocessing"]["sampling_rate_hz"])
    raw.resample(sampling_rate, npad="auto", verbose="ERROR")
    raw.filter(
        l_freq=None,
        h_freq=float(config["preprocessing"]["lowpass_hz"]),
        method=str(config["preprocessing"]["filter_method"]),
        phase=str(config["preprocessing"]["filter_phase"]),
        fir_design="firwin",
        verbose="ERROR",
    )
    return raw


def recording_windows(
    raw: Any,
    config: Mapping[str, Any],
    recording: Mapping[str, Any],
    source: str | Path,
) -> ProcessedRecording:
    key = str(recording["subject_session"])
    semantic = events_from_raw(raw, key)
    if not semantic:
        raise ValueError(f"No semantic events were found in {key}")
    sampling_rate = float(raw.info["sfreq"])
    window_samples, hop_samples = window_parameters(
        sampling_rate,
        float(config["preprocessing"]["window_seconds"]),
        float(config["preprocessing"]["overlap_fraction"]),
    )
    all_windows = []
    rows = []
    for event in semantic:
        duration_seconds = phase_duration_seconds(config, event)
        duration_samples = int(round(duration_seconds * sampling_rate))
        start = int(event.sample)
        stop = start + duration_samples
        if start < 0 or stop > raw.n_times:
            raise ValueError(
                f"Event {event.description} in {key} requires samples [{start}, {stop}), recording has {raw.n_times}"
            )
        epoch = raw.get_data(start=start, stop=stop).astype(np.float32, copy=False)
        windows, starts = segment_epoch(epoch, window_samples, hop_samples)
        for window_index, relative_start in enumerate(starts):
            absolute_start = start + int(relative_start)
            rows.append(
                {
                    "subject": int(recording["subject"]),
                    "session": int(recording["session"]),
                    "subject_session": key,
                    "trial_id": event.trial_id,
                    "phase": event.phase,
                    "phase_label": event.phase_label,
                    "modality": event.modality,
                    "modality_label": event.modality_label,
                    "concept": event.concept,
                    "concept_label": event.concept_label,
                    "variant": event.variant,
                    "condition": event.condition,
                    "source_event": event.description,
                    "event_sample": start,
                    "event_onset_seconds": event.onset_seconds,
                    "duration_seconds": duration_seconds,
                    "window_index": int(window_index),
                    "window_start_sample": absolute_start,
                    "window_start_seconds": absolute_start / sampling_rate,
                    "window_stop_seconds": (absolute_start + window_samples) / sampling_rate,
                }
            )
        all_windows.append(windows)
    if not all_windows:
        raise ValueError(f"No full windows were generated for {key}")
    combined = np.concatenate(all_windows, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(rows)
    if len(combined) != len(metadata):
        raise RuntimeError("Window and metadata counts differ")
    return ProcessedRecording(
        windows=combined,
        metadata=metadata,
        channel_names=tuple(str(name) for name in raw.ch_names),
        sampling_rate_hz=sampling_rate,
        source=str(source),
        condition_trials=condition_counts(semantic),
    )


def preprocess_fif(
    path: str | Path, config: Mapping[str, Any], recording: Mapping[str, Any]
) -> ProcessedRecording:
    import mne

    source = Path(path)
    raw = mne.io.read_raw_fif(source, preload=False, verbose="ERROR")
    try:
        prepare_continuous_raw(raw, config)
        return recording_windows(raw, config, recording, source)
    finally:
        raw.close()


__all__ = [
    "ChannelZScore",
    "ProcessedRecording",
    "add_gaussian_noise",
    "apply_channel_zscore",
    "fit_channel_zscore",
    "phase_duration_seconds",
    "prepare_continuous_raw",
    "preprocess_fif",
    "recording_windows",
    "segment_epoch",
    "window_parameters",
]
