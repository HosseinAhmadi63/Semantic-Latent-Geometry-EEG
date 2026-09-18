import numpy as np

from slg_eeg.metrics import (
    aggregate_probabilities_by_group,
    binary_classification_metrics,
    bootstrap_metric,
    class_weights,
    classification_bootstrap,
    multiclass_classification_metrics,
    paired_permutation_test,
    permutation_test,
    reconstruction_metrics,
    summarize_fold_metrics,
    youden_threshold,
)


def test_youden_and_binary_metrics() -> None:
    targets = np.asarray([0, 0, 0, 1, 1, 1])
    probabilities = np.asarray([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    threshold = youden_threshold(targets, probabilities)
    metrics = binary_classification_metrics(targets, probabilities, threshold)
    assert 0.4 < threshold <= 0.6
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0


def test_multiclass_metrics() -> None:
    targets = np.asarray([0, 1, 2, 0, 1, 2])
    probabilities = np.eye(3)[targets] * 0.8 + 0.2 / 3
    metrics = multiclass_classification_metrics(targets, probabilities)
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_roc_auc_ovr"] == 1.0


def test_reconstruction_metrics_and_class_weights() -> None:
    observed = np.tile(np.asarray([[[-1.0, 0.0], [1.0, 2.0], [2.0, 2.0]]]), (4, 1, 1))
    reconstructed = observed + 0.5
    metrics = reconstruction_metrics(observed, reconstructed)
    weights = class_weights(np.asarray([0, 0, 0, 1]))
    assert metrics["mse"] == 0.25
    assert metrics["rmse"] == 0.5
    centered = observed - observed.mean(axis=(1, 2), keepdims=True)
    expected_relative = np.square(observed - reconstructed).sum() / np.square(centered).sum()
    assert np.isclose(metrics["relative_mse"], expected_relative)
    assert np.allclose(weights, [2 / 3, 2.0])


def test_group_aggregation() -> None:
    targets = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.1, 0.3, 0.7, 0.9])
    groups = np.asarray(["a", "a", "b", "b"])
    group_names, group_targets, group_scores = aggregate_probabilities_by_group(
        scores,
        targets,
        groups,
    )
    assert group_names.tolist() == ["a", "b"]
    assert group_targets.tolist() == [0, 1]
    assert np.allclose(group_scores, [0.2, 0.8])


def test_bootstrap_is_deterministic_and_group_aware() -> None:
    targets = np.asarray([0, 0, 1, 1, 0, 0, 1, 1])
    scores = np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.4, 0.6, 0.7])
    groups = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
    first = bootstrap_metric(
        targets,
        scores,
        n_resamples=50,
        seed=9,
        groups=groups,
        method="BCa",
    )
    second = bootstrap_metric(
        targets,
        scores,
        n_resamples=50,
        seed=9,
        groups=groups,
        method="BCa",
    )
    collection = classification_bootstrap(
        targets,
        scores,
        threshold=0.5,
        n_resamples=20,
        groups=groups,
    )
    assert first["estimate"] == 1.0
    assert first["stratified"] is True
    assert np.array_equal(first["distribution"], second["distribution"], equal_nan=True)
    assert set(collection) == {"accuracy", "balanced_accuracy", "roc_auc", "f1"}


def test_permutation_helpers() -> None:
    targets = np.asarray([0, 0, 0, 1, 1, 1])
    strong = np.asarray([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    weak = np.asarray([0.4, 0.6, 0.5, 0.5, 0.4, 0.6])
    one_model = permutation_test(
        targets,
        strong,
        metric="roc_auc",
        n_resamples=100,
        seed=3,
    )
    paired = paired_permutation_test(
        targets,
        strong,
        weak,
        n_resamples=100,
        seed=3,
    )
    assert one_model["estimate"] == 1.0
    assert 0.0 < one_model["p_value"] <= 1.0
    assert paired["difference"] > 0.0
    assert 0.0 < paired["p_value"] <= 1.0


def test_fold_summary() -> None:
    summary = summarize_fold_metrics(
        [
            {"accuracy": 0.7, "auc": 0.8},
            {"accuracy": 0.9, "auc": 1.0},
        ]
    )
    assert np.isclose(summary["accuracy"]["mean"], 0.8)
    assert summary["auc"]["count"] == 2
