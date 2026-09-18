from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from slg_eeg.traits import correlation, correlation_table, winsorized_correlation

SOURCE = Path(__file__).parents[1] / "results" / "publication" / "source"


EXPECTED_TABLE_S5 = {
    ("pictorial", "VVIQ"): (-0.239, 0.431, -0.217, 0.477),
    ("pictorial", "BAIS"): (-0.334, 0.264, -0.486, 0.093),
    ("orthographic", "VVIQ"): (-0.188, 0.537, -0.103, 0.737),
    ("orthographic", "BAIS"): (-0.091, 0.768, -0.095, 0.758),
    ("audio", "VVIQ"): (0.090, 0.770, 0.098, 0.751),
    ("audio", "BAIS"): (0.215, 0.481, 0.126, 0.681),
    ("overall", "VVIQ"): (-0.086, 0.781, -0.079, 0.797),
    ("overall", "BAIS"): (0.027, 0.931, -0.131, 0.669),
}


@pytest.mark.parametrize(
    ("outcome", "trait", "expected"),
    [(outcome, trait, expected) for (outcome, trait), expected in EXPECTED_TABLE_S5.items()],
)
def test_session_compatible_correlations_match_table_s5(
    outcome: str,
    trait: str,
    expected: tuple[float, float, float, float],
) -> None:
    accuracy = pd.read_csv(SOURCE / "published_session_accuracy.csv")
    questionnaires = pd.read_csv(SOURCE / "questionnaires.csv")
    data = accuracy.merge(questionnaires, on="subject", validate="many_to_one")
    finite = data[[outcome, trait]].dropna()
    pearson, pearson_p = correlation(finite[outcome].to_numpy(), finite[trait].to_numpy(), "pearson")
    spearman, spearman_p = correlation(finite[outcome].to_numpy(), finite[trait].to_numpy(), "spearman")
    assert len(finite) == 13
    assert pearson == pytest.approx(expected[0], abs=0.00051)
    assert pearson_p == pytest.approx(expected[1], abs=0.00051)
    assert spearman == pytest.approx(expected[2], abs=0.00051)
    assert spearman_p == pytest.approx(expected[3], abs=0.00051)


def test_questionnaire_join_preserves_published_session_replication() -> None:
    accuracy = pd.read_csv(SOURCE / "published_session_accuracy.csv")
    questionnaires = pd.read_csv(SOURCE / "questionnaires.csv")
    data = accuracy.merge(questionnaires, on="subject", validate="many_to_one")
    complete = data.dropna(subset=["VVIQ", "BAIS"])
    assert len(data) == 15
    assert len(complete) == 13
    assert complete.groupby("subject").size().to_dict()[12] == 2
    assert complete.groupby("subject").size().to_dict()[14] == 2
    assert complete.groupby("subject").size().to_dict()[15] == 2
    assert set(data.loc[data["VVIQ"].isna(), "subject"]) == {13, 16}


def test_primary_fdr_family_contains_only_four_paper_hypotheses() -> None:
    generator = np.random.default_rng(14)
    data = pd.DataFrame(
        {
            "visual_accuracy": generator.normal(size=20),
            "SSI_visual": generator.normal(size=20),
            "audio": generator.normal(size=20),
            "SSI_audio": generator.normal(size=20),
            "CMO": generator.normal(size=20),
            "VVIQ": generator.normal(size=20),
            "BAIS": generator.normal(size=20),
        }
    )
    table = correlation_table(
        data,
        ["visual_accuracy", "SSI_visual", "audio", "SSI_audio", "CMO"],
        ["VVIQ", "BAIS"],
        {},
        20,
        0.95,
        4,
        permutation_resamples=20,
        bootstrap_method="percentile",
    )
    adjusted = table.loc[table["fdr_p"].notna(), ["outcome", "trait"]]
    assert set(adjusted.itertuples(index=False, name=None)) == {
        ("visual_accuracy", "VVIQ"),
        ("SSI_visual", "VVIQ"),
        ("audio", "BAIS"),
        ("SSI_audio", "BAIS"),
    }


def test_winsorization_changes_performance_values_only() -> None:
    performance = np.asarray([0.1, 0.2, 0.3, 0.4, 9.0, 10.0])
    trait = np.asarray([1.0, 2.0, 3.0, 100.0, 4.0, 5.0])
    estimate, _ = winsorized_correlation(performance, trait, 0.2)
    winsorized = stats.mstats.winsorize(performance, limits=(0.2, 0.2)).filled(np.nan)
    expected, _ = correlation(winsorized, trait, "spearman")
    symmetric_trait = stats.mstats.winsorize(trait, limits=(0.2, 0.2)).filled(np.nan)
    symmetric, _ = correlation(winsorized, symmetric_trait, "spearman")
    assert estimate == expected
    assert estimate != symmetric
