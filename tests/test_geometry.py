import json

import numpy as np
import pandas as pd

from slg_eeg.geometry import greedy_survivors, jaccard, latent_vectors, summarize_geometry


def test_greedy_pruning_is_deterministic_and_order_explicit() -> None:
    correlation = np.asarray(
        [
            [1.0, 0.9, 0.2, 0.1],
            [0.9, 1.0, 0.8, 0.1],
            [0.2, 0.8, 1.0, 0.7],
            [0.1, 0.1, 0.7, 1.0],
        ]
    )
    first = greedy_survivors(correlation, 0.5)
    second = greedy_survivors(correlation, 0.5)
    reversed_order = greedy_survivors(correlation, 0.5, [3, 2, 1, 0])
    np.testing.assert_array_equal(first, [0, 2])
    np.testing.assert_array_equal(second, first)
    np.testing.assert_array_equal(reversed_order, [3, 1])


def test_retained_fraction_is_nondecreasing_with_threshold() -> None:
    correlation = np.asarray(
        [
            [1.0, 0.82, 0.61, 0.14, 0.08],
            [0.82, 1.0, 0.48, 0.31, 0.09],
            [0.61, 0.48, 1.0, 0.73, 0.27],
            [0.14, 0.31, 0.73, 1.0, 0.56],
            [0.08, 0.09, 0.27, 0.56, 1.0],
        ]
    )
    thresholds = np.arange(0.15, 0.86, 0.10)
    fractions = np.asarray(
        [len(greedy_survivors(correlation, threshold)) / correlation.shape[0] for threshold in thresholds]
    )
    assert np.all(np.diff(fractions) >= 0)
    assert np.all((fractions > 0) & (fractions <= 1))


def test_ssi_uses_imagination_minus_perception_and_trapezoidal_area() -> None:
    thresholds = [0.15, 0.25, 0.35]
    rows = []
    values = {
        "audio": {
            "perception": [0.25, 0.50, 0.75],
            "imagination": [0.50, 0.75, 1.00],
        },
        "pictorial": {
            "perception": [0.50, 0.75, 1.00],
            "imagination": [0.25, 0.50, 0.75],
        },
    }
    for modality, phases in values.items():
        for phase, fractions in phases.items():
            for threshold, fraction in zip(thresholds, fractions, strict=True):
                rows.append(
                    {
                        "subject": 3,
                        "subject_session": "3_3",
                        "phase": phase,
                        "modality": modality,
                        "threshold": threshold,
                        "K": fraction,
                        "survivors": "[]",
                    }
                )
    ssi, _, _ = summarize_geometry(pd.DataFrame(rows))
    scores = ssi.set_index("modality")["SSI"]
    np.testing.assert_allclose(scores["audio"], 0.05, atol=1e-12)
    np.testing.assert_allclose(scores["pictorial"], -0.05, atol=1e-12)
    np.testing.assert_allclose(scores["overall"], 0.0, atol=1e-12)


def test_stable_intersection_drives_cross_modal_jaccard() -> None:
    phase_sets = {
        "audio": {"perception": [0, 1, 2], "imagination": [1, 2, 3]},
        "orthographic": {"perception": [1, 2, 4], "imagination": [2, 4, 5]},
        "pictorial": {"perception": [2, 4, 6], "imagination": [2, 4, 7]},
    }
    rows = []
    for modality, phases in phase_sets.items():
        for phase, survivors in phases.items():
            rows.append(
                {
                    "subject": 3,
                    "subject_session": "3_3",
                    "phase": phase,
                    "modality": modality,
                    "threshold": 0.45,
                    "K": len(survivors) / 8,
                    "survivors": json.dumps(survivors),
                }
            )
    _, _, cmo = summarize_geometry(pd.DataFrame(rows))
    observed = cmo.set_index("modality_pair")["CMO"].to_dict()
    assert jaccard({1, 2}, {2, 4}) == 1 / 3
    assert observed == {
        "audio-orthographic": 1 / 3,
        "audio-pictorial": 1 / 3,
        "orthographic-pictorial": 1.0,
    }


def test_latent_vectors_are_temporally_averaged_and_l2_normalized() -> None:
    maps = np.asarray(
        [
            [[3.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 3.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ]
    )
    vectors = latent_vectors(maps)
    np.testing.assert_allclose(vectors, [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0, 0.0])
    direct = latent_vectors(np.asarray([[3.0, 4.0], [5.0, 12.0]]))
    np.testing.assert_allclose(np.linalg.norm(direct, axis=1), [1.0, 1.0])
