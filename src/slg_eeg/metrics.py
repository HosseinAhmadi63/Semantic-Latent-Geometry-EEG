from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

MetricFunction = Callable[[np.ndarray, np.ndarray], float]


def as_numpy(values: Any, dtype: Any | None = None) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=dtype)


def _binary_arrays(y_true: Any, probabilities: Any) -> tuple[np.ndarray, np.ndarray]:
    targets = as_numpy(y_true, np.int64).reshape(-1)
    scores = as_numpy(probabilities, np.float64)
    if scores.ndim == 2:
        if scores.shape[1] == 1:
            scores = scores[:, 0]
        elif scores.shape[1] == 2:
            scores = scores[:, 1]
        else:
            raise ValueError("binary probability matrices need one or two columns")
    scores = scores.reshape(-1)
    if targets.shape != scores.shape or targets.size == 0:
        raise ValueError("targets and probabilities must be nonempty and aligned")
    if not np.all(np.isin(targets, (0, 1))):
        raise ValueError("binary targets must contain only zero and one")
    if not np.all(np.isfinite(scores)):
        raise ValueError("probabilities must be finite")
    return targets, scores


def youden_threshold(y_true: Any, probabilities: Any) -> float:
    targets, scores = _binary_arrays(y_true, probabilities)
    if np.unique(targets).size < 2:
        return 0.5
    false_positive_rate, true_positive_rate, thresholds = roc_curve(targets, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    candidates = np.flatnonzero(finite)
    objective = true_positive_rate[candidates] - false_positive_rate[candidates]
    maximum = objective.max()
    tied = candidates[np.isclose(objective, maximum)]
    selected = tied[np.argmin(np.abs(thresholds[tied] - 0.5))]
    return float(np.clip(thresholds[selected], 0.0, 1.0))


def binary_classification_metrics(
    y_true: Any,
    probabilities: Any,
    threshold: float | str = 0.5,
) -> dict[str, Any]:
    targets, scores = _binary_arrays(y_true, probabilities)
    resolved_threshold = (
        youden_threshold(targets, scores)
        if isinstance(threshold, str) and threshold.lower() in {"youden", "youden_j"}
        else float(threshold)
    )
    predictions = (scores >= resolved_threshold).astype(np.int64)
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    specificity_denominator = true_negative + false_positive
    specificity = (
        float(true_negative / specificity_denominator)
        if specificity_denominator
        else float("nan")
    )
    sensitivity = float(recall_score(targets, predictions, zero_division=0))
    balanced = (
        float((sensitivity + specificity) / 2.0)
        if np.unique(targets).size == 2
        else float("nan")
    )
    auc = (
        float(roc_auc_score(targets, scores))
        if np.unique(targets).size == 2
        else float("nan")
    )
    return {
        "threshold": resolved_threshold,
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": balanced,
        "roc_auc": auc,
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
        "predictions": predictions,
        "probabilities": scores,
    }


def multiclass_classification_metrics(
    y_true: Any,
    probabilities: Any,
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    targets = as_numpy(y_true, np.int64).reshape(-1)
    scores = as_numpy(probabilities, np.float64)
    if scores.ndim != 2 or scores.shape[0] != targets.size or targets.size == 0:
        raise ValueError("multiclass targets and probabilities must be nonempty and aligned")
    class_labels = np.asarray(
        list(labels) if labels is not None else list(range(scores.shape[1])),
        dtype=np.int64,
    )
    if class_labels.size != scores.shape[1]:
        raise ValueError("labels must match probability columns")
    predictions = class_labels[scores.argmax(axis=1)]
    try:
        auc = float(
            roc_auc_score(
                targets,
                scores,
                labels=class_labels,
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_roc_auc_ovr": auc,
        "macro_precision": float(
            precision_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "predictions": predictions,
        "probabilities": scores,
    }


def reconstruction_metrics(original: Any, reconstructed: Any) -> dict[str, Any]:
    observed = as_numpy(original, np.float64)
    predicted = as_numpy(reconstructed, np.float64)
    if observed.shape != predicted.shape or observed.ndim < 2 or observed.shape[0] == 0:
        raise ValueError("reconstruction arrays must be nonempty, aligned, and at least two-dimensional")
    axes = tuple(range(1, observed.ndim))
    squared_error = np.square(observed - predicted)
    per_window = np.mean(squared_error, axis=axes)
    window_sse = np.sum(squared_error, axis=axes)
    centered = observed - np.mean(observed, axis=axes, keepdims=True)
    window_sst = np.sum(np.square(centered), axis=axes)
    relative = window_sse / np.maximum(window_sst, np.finfo(np.float64).eps)
    aggregate_relative = float(
        window_sse.sum() / max(window_sst.sum(), np.finfo(np.float64).eps)
    )
    return {
        "mse": float(per_window.mean()),
        "rmse": float(np.sqrt(per_window.mean())),
        "relative_mse": aggregate_relative,
        "median_window_mse": float(np.median(per_window)),
        "standard_deviation_window_mse": float(per_window.std(ddof=0)),
        "per_window_mse": per_window,
        "per_window_relative_mse": relative,
    }


def class_weights(y_true: Any, num_classes: int | None = None) -> np.ndarray:
    targets = as_numpy(y_true, np.int64).reshape(-1)
    if targets.size == 0 or targets.min(initial=0) < 0:
        raise ValueError("class labels must be nonempty nonnegative integers")
    width = int(num_classes if num_classes is not None else targets.max() + 1)
    counts = np.bincount(targets, minlength=width).astype(np.float64)
    weights = np.zeros(width, dtype=np.float64)
    present = counts > 0
    weights[present] = targets.size / (width * counts[present])
    return weights


def aggregate_probabilities_by_group(
    probabilities: Any,
    y_true: Any,
    group_ids: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = as_numpy(probabilities, np.float64)
    targets = as_numpy(y_true, np.int64).reshape(-1)
    groups = as_numpy(group_ids).reshape(-1)
    if scores.shape[0] != targets.size or groups.size != targets.size:
        raise ValueError("probabilities, targets, and groups must be aligned")
    unique, first = np.unique(groups, return_index=True)
    unique = unique[np.argsort(first)]
    grouped_scores: list[np.ndarray] = []
    grouped_targets: list[int] = []
    for group in unique:
        selection = groups == group
        labels = np.unique(targets[selection])
        if labels.size != 1:
            raise ValueError("each group must contain one target label")
        grouped_scores.append(np.mean(scores[selection], axis=0))
        grouped_targets.append(int(labels[0]))
    return unique, np.asarray(grouped_targets), np.asarray(grouped_scores)


def _metric_function(metric: str | MetricFunction, threshold: float) -> MetricFunction:
    if callable(metric):
        return metric
    name = metric.lower()
    if name == "accuracy":
        return lambda y, p: float(accuracy_score(y, p >= threshold))
    if name in {"balanced_accuracy", "balanced-accuracy"}:
        return lambda y, p: (
            float(balanced_accuracy_score(y, p >= threshold))
            if np.unique(y).size == 2
            else float("nan")
        )
    if name in {"roc_auc", "auc"}:
        return lambda y, p: float(roc_auc_score(y, p)) if np.unique(y).size == 2 else float("nan")
    if name == "f1":
        return lambda y, p: float(f1_score(y, p >= threshold, zero_division=0))
    raise KeyError(f"unknown metric: {metric}")


def _sampling_units(sample_count: int, groups: Any | None) -> tuple[list[np.ndarray], np.ndarray]:
    if groups is None:
        units = [np.asarray([index], dtype=np.int64) for index in range(sample_count)]
        return units, np.arange(sample_count)
    group_array = as_numpy(groups).reshape(-1)
    if group_array.size != sample_count:
        raise ValueError("groups must align with targets")
    unique, first = np.unique(group_array, return_index=True)
    unique = unique[np.argsort(first)]
    return [np.flatnonzero(group_array == group) for group in unique], unique


def bootstrap_metric(
    y_true: Any,
    probabilities: Any,
    metric: str | MetricFunction = "balanced_accuracy",
    threshold: float = 0.5,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    groups: Any | None = None,
    method: str = "bca",
) -> dict[str, Any]:
    targets, scores = _binary_arrays(y_true, probabilities)
    if n_resamples < 1 or not 0.0 < confidence_level < 1.0:
        raise ValueError("n_resamples and confidence_level are invalid")
    statistic = _metric_function(metric, threshold)
    estimate = float(statistic(targets, scores))
    units, labels = _sampling_units(targets.size, groups)
    unit_targets = np.asarray(
        [
            np.unique(targets[unit])[0]
            if np.unique(targets[unit]).size == 1
            else -1
            for unit in units
        ],
        dtype=np.int64,
    )
    if np.any(unit_targets < 0):
        raise ValueError("Each bootstrap group must contain one target class")
    strata = {
        int(label): np.flatnonzero(unit_targets == label)
        for label in np.unique(unit_targets)
    }
    generator = np.random.default_rng(seed)
    distribution = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sampled_units = np.concatenate(
            [
                generator.choice(positions, size=len(positions), replace=True)
                for positions in strata.values()
            ]
        )
        sample_indices = np.concatenate([units[position] for position in sampled_units])
        distribution[index] = statistic(targets[sample_indices], scores[sample_indices])
    finite = distribution[np.isfinite(distribution)]
    if finite.size == 0:
        lower = upper = float("nan")
    else:
        alpha = (1.0 - confidence_level) / 2.0
        method_name = method.lower().replace("-", "")
        if method_name == "bca" and len(units) > 2 and np.isfinite(estimate):
            jackknife = np.empty(len(units), dtype=np.float64)
            all_indices = np.arange(targets.size)
            for unit_index, unit in enumerate(units):
                keep = np.setdiff1d(all_indices, unit, assume_unique=True)
                jackknife[unit_index] = statistic(targets[keep], scores[keep])
            jackknife = jackknife[np.isfinite(jackknife)]
            probability_less = np.clip(np.mean(finite < estimate), 1e-9, 1.0 - 1e-9)
            bias = norm.ppf(probability_less)
            if jackknife.size > 2:
                deviations = jackknife.mean() - jackknife
                denominator = 6.0 * np.power(np.sum(np.square(deviations)), 1.5)
                acceleration = float(np.sum(deviations**3) / denominator) if denominator else 0.0
            else:
                acceleration = 0.0
            normal_quantiles = norm.ppf([alpha, 1.0 - alpha])
            adjusted = norm.cdf(
                bias
                + (bias + normal_quantiles)
                / (1.0 - acceleration * (bias + normal_quantiles))
            )
            adjusted = np.clip(adjusted, 0.0, 1.0)
            lower, upper = np.quantile(finite, adjusted)
        elif method_name in {"percentile", "bca"}:
            lower, upper = np.quantile(finite, [alpha, 1.0 - alpha])
        else:
            raise ValueError("method must be BCa or percentile")
    return {
        "estimate": estimate,
        "confidence_level": float(confidence_level),
        "lower": float(lower),
        "upper": float(upper),
        "method": method,
        "n_resamples": int(n_resamples),
        "sampling_units": labels,
        "stratified": True,
        "distribution": distribution,
    }


def classification_bootstrap(
    y_true: Any,
    probabilities: Any,
    threshold: float,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    groups: Any | None = None,
    method: str = "BCa",
) -> dict[str, dict[str, Any]]:
    return {
        metric: bootstrap_metric(
            y_true,
            probabilities,
            metric=metric,
            threshold=threshold,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed + offset,
            groups=groups,
            method=method,
        )
        for offset, metric in enumerate(("accuracy", "balanced_accuracy", "roc_auc", "f1"))
    }


def permutation_test(
    y_true: Any,
    probabilities: Any,
    metric: str | MetricFunction = "balanced_accuracy",
    threshold: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 42,
    groups: Any | None = None,
    alternative: str = "greater",
) -> dict[str, Any]:
    targets, scores = _binary_arrays(y_true, probabilities)
    if n_resamples < 1 or alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("invalid permutation settings")
    statistic = _metric_function(metric, threshold)
    observed = float(statistic(targets, scores))
    generator = np.random.default_rng(seed)
    null = np.empty(n_resamples, dtype=np.float64)
    if groups is None:
        for index in range(n_resamples):
            null[index] = statistic(generator.permutation(targets), scores)
    else:
        group_array = as_numpy(groups).reshape(-1)
        if group_array.size != targets.size:
            raise ValueError("groups must align with targets")
        unique_groups = np.unique(group_array)
        group_targets = np.empty(unique_groups.size, dtype=np.int64)
        for index, group in enumerate(unique_groups):
            labels = np.unique(targets[group_array == group])
            if labels.size != 1:
                raise ValueError("each permutation group must contain one target label")
            group_targets[index] = labels[0]
        for index in range(n_resamples):
            shuffled = generator.permutation(group_targets)
            permuted = targets.copy()
            for group, label in zip(unique_groups, shuffled, strict=True):
                permuted[group_array == group] = label
            null[index] = statistic(permuted, scores)
    finite = null[np.isfinite(null)]
    if finite.size == 0 or not np.isfinite(observed):
        p_value = float("nan")
    elif alternative == "greater":
        p_value = float((1 + np.count_nonzero(finite >= observed)) / (finite.size + 1))
    elif alternative == "less":
        p_value = float((1 + np.count_nonzero(finite <= observed)) / (finite.size + 1))
    else:
        center = float(np.mean(finite))
        p_value = float(
            (1 + np.count_nonzero(np.abs(finite - center) >= abs(observed - center)))
            / (finite.size + 1)
        )
    return {
        "estimate": observed,
        "p_value": p_value,
        "alternative": alternative,
        "n_resamples": int(n_resamples),
        "null_distribution": null,
    }


def paired_permutation_test(
    y_true: Any,
    probabilities_a: Any,
    probabilities_b: Any,
    metric: str | MetricFunction = "balanced_accuracy",
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    targets, scores_a = _binary_arrays(y_true, probabilities_a)
    targets_b, scores_b = _binary_arrays(y_true, probabilities_b)
    if not np.array_equal(targets, targets_b) or n_resamples < 1:
        raise ValueError("paired model inputs are invalid")
    statistic_a = _metric_function(metric, threshold_a)
    statistic_b = _metric_function(metric, threshold_b)
    observed = float(statistic_a(targets, scores_a) - statistic_b(targets, scores_b))
    generator = np.random.default_rng(seed)
    null = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        swap = generator.random(targets.size) < 0.5
        permuted_a = np.where(swap, scores_b, scores_a)
        permuted_b = np.where(swap, scores_a, scores_b)
        null[index] = statistic_a(targets, permuted_a) - statistic_b(targets, permuted_b)
    p_value = float(
        (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (n_resamples + 1)
    )
    return {
        "difference": observed,
        "p_value": p_value,
        "n_resamples": int(n_resamples),
        "null_distribution": null,
    }


def summarize_fold_metrics(
    fold_metrics: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    if not fold_metrics:
        raise ValueError("fold_metrics cannot be empty")
    common = set.intersection(*(set(fold) for fold in fold_metrics))
    output: dict[str, dict[str, float]] = {}
    for key in sorted(common):
        values = np.asarray([fold[key] for fold in fold_metrics], dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size:
            output[key] = {
                "mean": float(finite.mean()),
                "standard_deviation": float(finite.std(ddof=0)),
                "minimum": float(finite.min()),
                "maximum": float(finite.max()),
                "count": int(finite.size),
            }
    return output
