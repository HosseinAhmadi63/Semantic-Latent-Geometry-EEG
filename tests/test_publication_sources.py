from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).parents[1] / "results" / "publication" / "source"


SCHEMAS = {
    "baseline_provenance.csv": (
        ["method", "published_source", "implementation_source", "current_pipeline_status"],
        9,
    ),
    "published_baselines.csv": (
        ["method", "modality", "mean_percent", "sd_percent", "source", "protocol"],
        30,
    ),
    "published_pruning_counts.csv": (
        ["subject_session", "threshold", "phase", "modality", "n_features", "n_retained"],
        6,
    ),
    "published_reconstruction.csv": (
        ["subject_session", "concept", "modality", "mse"],
        3,
    ),
    "published_session_accuracy.csv": (
        ["subject", "session", "subject_session", "pictorial", "orthographic", "audio", "overall"],
        15,
    ),
    "questionnaires.csv": (["subject", "VVIQ", "BAIS"], 12),
}


def test_publication_source_schemas_are_exact() -> None:
    assert set(SCHEMAS).issubset({path.name for path in SOURCE.glob("*.csv")})
    for filename, (columns, rows) in SCHEMAS.items():
        frame = pd.read_csv(SOURCE / filename)
        assert frame.columns.tolist() == columns
        assert len(frame) == rows


def test_published_session_accuracy_reconstructs_population_statistics() -> None:
    accuracy = pd.read_csv(SOURCE / "published_session_accuracy.csv")
    baselines = pd.read_csv(SOURCE / "published_baselines.csv")
    expected = {
        "pictorial": (96.9, 0.9),
        "orthographic": (96.3, 1.1),
        "audio": (88.9, 2.2),
    }
    assert accuracy["subject_session"].is_unique
    np.testing.assert_allclose(
        accuracy["overall"],
        accuracy[["pictorial", "orthographic", "audio"]].mean(axis=1),
        atol=5e-11,
    )
    for modality, (expected_mean, expected_sd) in expected.items():
        mean = round(float(accuracy[modality].mean() * 100), 1)
        population_sd = round(float(accuracy[modality].std(ddof=0) * 100), 1)
        reference = baselines.loc[
            (baselines["method"] == "This study") & (baselines["modality"] == modality)
        ].iloc[0]
        assert (mean, population_sd) == (expected_mean, expected_sd)
        assert (reference["mean_percent"], reference["sd_percent"]) == (
            expected_mean,
            expected_sd,
        )


def test_publication_sources_have_consistent_keys_and_domains() -> None:
    accuracy = pd.read_csv(SOURCE / "published_session_accuracy.csv")
    baselines = pd.read_csv(SOURCE / "published_baselines.csv")
    provenance = pd.read_csv(SOURCE / "baseline_provenance.csv")
    pruning = pd.read_csv(SOURCE / "published_pruning_counts.csv")
    reconstruction = pd.read_csv(SOURCE / "published_reconstruction.csv")
    questionnaires = pd.read_csv(SOURCE / "questionnaires.csv")
    assert baselines[["method", "modality"]].duplicated().sum() == 0
    assert baselines.groupby("modality").size().to_dict() == {
        "audio": 10,
        "orthographic": 10,
        "pictorial": 10,
    }
    assert set(provenance["method"]) == set(baselines["method"]) - {"This study"}
    assert set(accuracy["subject"]) == set(questionnaires["subject"])
    assert accuracy[["pictorial", "orthographic", "audio", "overall"]].ge(0).all().all()
    assert accuracy[["pictorial", "orthographic", "audio", "overall"]].le(1).all().all()
    assert set(pruning["phase"]) == {"imagination", "perception"}
    assert set(pruning["modality"]) == {"audio", "orthographic", "pictorial"}
    assert pruning["n_features"].eq(128).all()
    assert pruning["n_retained"].between(1, 128).all()
    assert set(reconstruction["modality"]) == {"audio", "orthographic", "pictorial"}
    assert reconstruction["mse"].gt(0).all()
