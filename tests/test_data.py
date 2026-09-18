import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slg_eeg.config import load_config
from slg_eeg.datasets import (
    EEGWindowDataset,
    fit_fold_zscore,
    load_corpus,
    participant_loso_splits,
    preprocess_dataset,
    train_validation_split_by_trial,
)
from slg_eeg.preprocessing import fit_channel_zscore, segment_epoch


def smoke_config(tmp_path: Path) -> dict:
    source = Path(__file__).parents[1] / "configs" / "smoke.yaml"
    config = copy.deepcopy(load_config(source))
    config["_runtime"]["project_root"] = str(tmp_path)
    return config


def test_exact_phase_window_counts() -> None:
    for seconds, expected in ((2, 3), (3, 5), (4, 7)):
        epoch = np.ones((124, seconds * 128), dtype=np.float32)
        windows, starts = segment_epoch(epoch, 128, 64)
        assert windows.shape == (expected, 128, 124)
        assert starts.tolist() == list(range(0, seconds * 128 - 127, 64))


def test_train_fold_channel_zscore_does_not_use_test_values() -> None:
    train = np.asarray([[[0.0, 10.0], [2.0, 14.0]]], dtype=np.float32)
    test = np.asarray([[[101.0, 112.0]]], dtype=np.float32)
    statistics = fit_channel_zscore(train)
    transformed = statistics.transform(test)
    np.testing.assert_allclose(statistics.mean, [1.0, 12.0])
    np.testing.assert_allclose(statistics.scale, [1.0, 2.0])
    np.testing.assert_allclose(transformed, [[[100.0, 50.0]]])


def test_loso_holds_out_every_session_of_a_participant() -> None:
    metadata = pd.DataFrame(
        {
            "subject": [3, 8, 12, 12, 14, 14],
            "session": [3, 3, 1, 2, 1, 2],
            "trial_id": [f"trial-{index}" for index in range(6)],
        }
    )
    folds = participant_loso_splits(metadata)
    fold = next(item for item in folds if item.held_out_subject == 12)
    assert metadata.iloc[fold.test_indices]["session"].tolist() == [1, 2]
    assert set(metadata.iloc[fold.test_indices]["subject"]) == {12}
    assert 12 not in set(metadata.iloc[fold.train_indices]["subject"])
    assert fold.validation_subject == 14
    assert set(metadata.iloc[fold.validation_indices]["subject"]) == {14}
    assert set(metadata.iloc[fold.validation_indices]["session"]) == {1, 2}
    assert 14 not in set(metadata.iloc[fold.train_indices]["subject"])


def test_synthetic_preprocessing_and_fold_datasets(tmp_path: Path) -> None:
    config = smoke_config(tmp_path)
    summary = preprocess_dataset(config)
    assert summary["recordings"] == 3
    assert summary["windows"] == 162
    corpus = load_corpus(config)
    assert len(corpus) == 162
    assert corpus.window_shape == (16, 8)
    assert set(corpus.metadata["phase"]) == {"perception", "imagination"}
    assert set(corpus.metadata["modality"]) == {"audio", "orthographic", "pictorial"}
    folds = participant_loso_splits(corpus.metadata)
    fold = folds[0]
    fit_indices, validation_indices = train_validation_split_by_trial(
        corpus.metadata,
        fold.train_indices,
        float(config["encoder"]["validation_fraction"]),
        int(config["seed"]),
    )
    assert set(corpus.metadata.iloc[fit_indices]["trial_id"]).isdisjoint(
        set(corpus.metadata.iloc[validation_indices]["trial_id"])
    )
    statistics = fit_fold_zscore(corpus, fit_indices, batch_size=11)
    assert statistics.sample_count == len(fit_indices) * 16


def test_torch_window_dataset(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    config = smoke_config(tmp_path)
    preprocess_dataset(config)
    corpus = load_corpus(config)
    fold = participant_loso_splits(corpus.metadata)[0]
    statistics = fit_fold_zscore(corpus, fold.train_indices, batch_size=11)
    dataset = EEGWindowDataset(corpus, fold.test_indices[:2], statistics=statistics)
    example = dataset[0]
    assert example["eeg"].shape == (16, 8)
    assert example["phase_label"].ndim == 0
    assert example["target"].item() == example["phase_label"].item()
