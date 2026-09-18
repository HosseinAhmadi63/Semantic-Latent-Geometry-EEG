from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import ConvexHull
from statsmodels.formula.api import mixedlm, ols
from statsmodels.stats.multitest import multipletests


def _finite_pairs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(x, dtype=float)
    right = np.asarray(y, dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    return left[mask], right[mask]


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    left, right = _finite_pairs(x, y)
    if len(left) < 3 or np.all(left == left[0]) or np.all(right == right[0]):
        return np.nan, np.nan
    if method == "pearson":
        result = stats.pearsonr(left, right)
    elif method == "spearman":
        result = stats.spearmanr(left, right)
    elif method == "kendall":
        result = stats.kendalltau(left, right, variant="b")
    else:
        raise ValueError(f"Unknown correlation method {method}")
    return float(result.statistic), float(result.pvalue)


def permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    resamples: int,
    seed: int,
) -> float:
    left, right = _finite_pairs(x, y)
    observed, _ = correlation(left, right, method)
    if not np.isfinite(observed):
        return np.nan
    generator = np.random.default_rng(seed)
    extreme = 0
    for _ in range(int(resamples)):
        shuffled = generator.permutation(right)
        candidate, _ = correlation(left, shuffled, method)
        extreme += int(abs(candidate) >= abs(observed))
    return float((extreme + 1) / (resamples + 1))


def bca_interval(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    resamples: int,
    confidence: float,
    seed: int,
    bootstrap_method: str = "BCa",
) -> tuple[float, float]:
    left, right = _finite_pairs(x, y)
    if len(left) < 4:
        return np.nan, np.nan

    def statistic(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
        if method == "pearson":
            return stats.pearsonr(a, b, axis=axis).statistic
        if method == "spearman":
            ranked_a = stats.rankdata(a, axis=axis)
            ranked_b = stats.rankdata(b, axis=axis)
            return stats.pearsonr(ranked_a, ranked_b, axis=axis).statistic
        return np.asarray(stats.kendalltau(a, b, variant="b").statistic)

    try:
        interval = stats.bootstrap(
            (left, right),
            statistic,
            paired=True,
            vectorized=method != "kendall",
            n_resamples=int(resamples),
            confidence_level=float(confidence),
            method=bootstrap_method,
            random_state=np.random.default_rng(seed),
        ).confidence_interval
        return float(interval.low), float(interval.high)
    except (ValueError, RuntimeWarning):
        return np.nan, np.nan


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    target = np.asarray(values, dtype=float)
    matrix = np.asarray(controls, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    design = np.column_stack([np.ones(len(matrix)), matrix])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    return target - design @ coefficients


def partial_correlation(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
    method: str,
) -> tuple[float, float]:
    left = np.asarray(x, dtype=float)
    right = np.asarray(y, dtype=float)
    covariates = np.asarray(controls, dtype=float)
    if covariates.ndim == 1:
        covariates = covariates[:, None]
    mask = np.isfinite(left) & np.isfinite(right) & np.isfinite(covariates).all(axis=1)
    left = left[mask]
    right = right[mask]
    covariates = covariates[mask]
    if method == "spearman":
        left = stats.rankdata(left)
        right = stats.rankdata(right)
        covariates = np.column_stack([stats.rankdata(covariates[:, i]) for i in range(covariates.shape[1])])
        method = "pearson"
    statistic, _ = correlation(residualize(left, covariates), residualize(right, covariates), method)
    degrees = len(left) - covariates.shape[1] - 2
    if degrees <= 0 or not np.isfinite(statistic) or abs(statistic) >= 1:
        return statistic, np.nan
    test = statistic * np.sqrt(degrees / (1 - statistic * statistic))
    return statistic, float(2 * stats.t.sf(abs(test), degrees))


def winsorized_correlation(x: np.ndarray, y: np.ndarray, limit: float = 0.05) -> tuple[float, float]:
    left, right = _finite_pairs(x, y)
    left = stats.mstats.winsorize(left, limits=(limit, limit)).filled(np.nan)
    return correlation(left, right, "spearman")


def skipped_correlation(
    x: np.ndarray,
    y: np.ndarray,
    projection_quantile: float = 0.975,
) -> tuple[float, float, int]:
    left, right = _finite_pairs(x, y)
    if len(left) < 6:
        value, pvalue = correlation(left, right, "spearman")
        return value, pvalue, len(left)
    points = np.column_stack([stats.zscore(left), stats.zscore(right)])
    center = np.median(points, axis=0)
    try:
        hull = ConvexHull(points)
        directions = points[hull.vertices] - center
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), np.finfo(float).eps)
        projections = np.abs((points - center) @ directions.T)
        upper = np.quantile(projections, projection_quantile, axis=0)
        mask = (projections <= upper).all(axis=1)
    except Exception:
        distance = np.linalg.norm(points - center, axis=1)
        mask = distance <= np.quantile(distance, projection_quantile)
    value, pvalue = correlation(left[mask], right[mask], "spearman")
    return value, pvalue, int(mask.sum())


def correlation_table(
    data: pd.DataFrame,
    outcomes: list[str],
    traits: list[str],
    controls: dict[str, list[str]],
    resamples: int,
    confidence: float,
    seed: int,
    permutation_resamples: int | None = None,
    bootstrap_method: str = "BCa",
    winsor_limit: float = 0.05,
    skipped_projection_quantile: float = 0.975,
    fdr_q: float = 0.10,
    fdr_method: str = "benjamini_hochberg",
) -> pd.DataFrame:
    permutation_count = int(resamples if permutation_resamples is None else permutation_resamples)
    rows: list[dict[str, object]] = []
    for outcome in outcomes:
        for trait in traits:
            x = data[outcome].to_numpy(dtype=float)
            y = data[trait].to_numpy(dtype=float)
            for method in ("pearson", "spearman", "kendall"):
                estimate, analytic_p = correlation(x, y, method)
                low, high = bca_interval(
                    x,
                    y,
                    method,
                    resamples,
                    confidence,
                    seed,
                    bootstrap_method,
                )
                permutation = permutation_pvalue(x, y, method, permutation_count, seed)
                rows.append(
                    {
                        "outcome": outcome,
                        "trait": trait,
                        "analysis": "bivariate",
                        "method": method,
                        "estimate": estimate,
                        "analytic_p": analytic_p,
                        "permutation_p": permutation,
                        "ci_low": low,
                        "ci_high": high,
                        "n": int(np.sum(np.isfinite(x) & np.isfinite(y))),
                    }
                )
            control_names = controls.get(trait, [])
            available = [name for name in control_names if name in data]
            if available:
                control_values = data[available].to_numpy(dtype=float)
                for method in ("pearson", "spearman"):
                    estimate, pvalue = partial_correlation(x, y, control_values, method)
                    rows.append(
                        {
                            "outcome": outcome,
                            "trait": trait,
                            "analysis": "partial",
                            "method": method,
                            "estimate": estimate,
                            "analytic_p": pvalue,
                            "permutation_p": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "n": int(np.sum(np.isfinite(x) & np.isfinite(y) & np.isfinite(control_values).all(axis=1))),
                        }
                    )
            winsor, winsor_p = winsorized_correlation(x, y, winsor_limit)
            skipped, skipped_p, skipped_n = skipped_correlation(
                x, y, skipped_projection_quantile
            )
            rows.extend(
                [
                    {
                        "outcome": outcome,
                        "trait": trait,
                        "analysis": "winsorized",
                        "method": "spearman",
                        "estimate": winsor,
                        "analytic_p": winsor_p,
                        "permutation_p": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": int(np.sum(np.isfinite(x) & np.isfinite(y))),
                    },
                    {
                        "outcome": outcome,
                        "trait": trait,
                        "analysis": "skipped",
                        "method": "spearman",
                        "estimate": skipped,
                        "analytic_p": skipped_p,
                        "permutation_p": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": skipped_n,
                    },
                ]
            )
    table = pd.DataFrame(rows)
    primary_pairs = {
        ("visual_accuracy", "VVIQ"),
        ("SSI_visual", "VVIQ"),
        ("audio", "BAIS"),
        ("SSI_audio", "BAIS"),
    }
    primary = (
        (table["analysis"] == "bivariate")
        & (table["method"] == "spearman")
        & pd.Series(
            [pair in primary_pairs for pair in zip(table["outcome"], table["trait"], strict=True)],
            index=table.index,
        )
    )
    valid = primary & table["permutation_p"].notna()
    table["fdr_p"] = np.nan
    table["fdr_reject_q10"] = False
    if valid.any():
        method = {"benjamini_hochberg": "fdr_bh", "fdr_bh": "fdr_bh"}.get(fdr_method)
        if method is None:
            raise ValueError(f"Unsupported FDR method {fdr_method}")
        rejected, adjusted, _, _ = multipletests(
            table.loc[valid, "permutation_p"], alpha=fdr_q, method=method
        )
        table.loc[valid, "fdr_p"] = adjusted
        table.loc[valid, "fdr_reject_q10"] = rejected
    return table


def subject_level(data: pd.DataFrame, outcomes: list[str]) -> pd.DataFrame:
    numeric = list(dict.fromkeys(outcomes + ["VVIQ", "BAIS", "meanKR", "usable_trials", "second_session"]))
    available = [column for column in numeric if column in data]
    return data.groupby("subject", as_index=False)[available].mean(numeric_only=True)


def rank_regression(data: pd.DataFrame, outcome: str, trait: str) -> pd.DataFrame:
    columns = [outcome, trait, "usable_trials", "second_session"]
    frame = data.dropna(subset=[column for column in columns if column in data]).copy()
    for column in (outcome, trait, "usable_trials"):
        if column in frame:
            frame[f"rank_{column}"] = stats.rankdata(frame[column])
    predictors = [f"rank_{trait}"]
    if "usable_trials" in frame:
        predictors.append("rank_usable_trials")
    if "second_session" in frame:
        predictors.append("second_session")
    model = ols(f"rank_{outcome} ~ {' + '.join(predictors)}", data=frame).fit()
    return pd.DataFrame(
        {
            "term": model.params.index,
            "estimate": model.params.values,
            "standard_error": model.bse.values,
            "t": model.tvalues.values,
            "p": model.pvalues.values,
            "outcome": outcome,
            "trait": trait,
            "n": len(frame),
        }
    )


def mixed_effects(
    pruning: pd.DataFrame,
    questionnaires: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pruning.loc[np.isclose(pruning["threshold"], threshold)].merge(questionnaires, on="subject", how="left")
    frame = frame.dropna(subset=["K", "VVIQ", "BAIS"]).copy()
    for trait in ("VVIQ", "BAIS"):
        standard = frame[trait].std(ddof=0)
        frame[f"z_{trait}"] = (frame[trait] - frame[trait].mean()) / (standard if standard else 1.0)
    frame["phase_imagination"] = (frame["phase"] == "imagination").astype(float)
    specification = mixedlm(
        "K ~ C(modality) + C(phase) + z_VVIQ + z_BAIS",
        frame,
        groups=frame["subject"],
        re_formula="1 + phase_imagination",
    )
    model = None
    error: Exception | None = None
    for optimizer in ("lbfgs", "powell", "cg"):
        try:
            candidate = specification.fit(reml=True, method=optimizer, maxiter=2000, disp=False)
            model = candidate
            if bool(candidate.converged):
                break
        except Exception as exception:
            error = exception
    if model is None:
        raise RuntimeError("Mixed-effects model could not be fitted") from error
    fixed_names = model.fe_params.index
    fixed = pd.DataFrame(
        {
            "term": fixed_names,
            "estimate": model.fe_params.values,
            "standard_error": np.asarray(model.bse_fe, dtype=float),
            "p": model.pvalues.reindex(fixed_names).values,
            "converged": bool(model.converged),
        }
    )
    random_rows = []
    for subject, effects in model.random_effects.items():
        values = np.asarray(effects, dtype=float)
        random_rows.append(
            {
                "subject": int(subject),
                "random_intercept": float(values[0]),
                "phase_slope_blup": float(values[1]) if len(values) > 1 else np.nan,
            }
        )
    variance_rows = []
    covariance = pd.DataFrame(model.cov_re)
    for row_name in covariance.index:
        for column_name in covariance.columns:
            variance_rows.append(
                {
                    "metric": "random_effect_covariance",
                    "row": str(row_name),
                    "column": str(column_name),
                    "value": float(covariance.loc[row_name, column_name]),
                }
            )
    variance_rows.extend(
        [
            {"metric": "residual_variance", "row": "", "column": "", "value": float(model.scale)},
            {"metric": "log_likelihood", "row": "", "column": "", "value": float(model.llf)},
            {"metric": "aic", "row": "", "column": "", "value": float(model.aic)},
            {"metric": "bic", "row": "", "column": "", "value": float(model.bic)},
            {"metric": "n_observations", "row": "", "column": "", "value": float(model.nobs)},
            {"metric": "n_groups", "row": "", "column": "", "value": float(frame["subject"].nunique())},
            {"metric": "converged", "row": "", "column": "", "value": float(bool(model.converged))},
        ]
    )
    return fixed, pd.DataFrame(random_rows), pd.DataFrame(variance_rows)


def analyze_traits(
    session_data: pd.DataFrame,
    outcomes: list[str],
    destination: str | Path,
    resamples: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
    permutation_resamples: int | None = None,
    bootstrap_method: str = "BCa",
    winsor_limit: float = 0.05,
    skipped_projection_quantile: float = 0.975,
    fdr_q: float = 0.10,
    fdr_method: str = "benjamini_hochberg",
) -> dict[str, Path]:
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    controls = {"VVIQ": ["meanKR", "BAIS"], "BAIS": ["meanKR", "VVIQ"]}
    session = correlation_table(
        session_data,
        outcomes,
        ["VVIQ", "BAIS"],
        controls,
        resamples,
        confidence,
        seed,
        permutation_resamples,
        bootstrap_method,
        winsor_limit,
        skipped_projection_quantile,
        fdr_q,
        fdr_method,
    )
    session.insert(0, "unit", "subject_session")
    participants = subject_level(session_data, outcomes)
    participant = correlation_table(
        participants,
        outcomes,
        ["VVIQ", "BAIS"],
        controls,
        resamples,
        confidence,
        seed,
        permutation_resamples,
        bootstrap_method,
        winsor_limit,
        skipped_projection_quantile,
        fdr_q,
        fdr_method,
    )
    participant.insert(0, "unit", "participant")
    regression = pd.concat(
        [rank_regression(session_data, outcome, trait) for outcome in outcomes for trait in ("VVIQ", "BAIS")],
        ignore_index=True,
    )
    regression.insert(0, "unit", "subject_session")
    paths = {
        "session": output / "trait_correlations_session_compatibility.csv",
        "participant": output / "trait_correlations_participant_level.csv",
        "rank_regression": output / "trait_rank_regressions.csv",
    }
    session.to_csv(paths["session"], index=False)
    participant.to_csv(paths["participant"], index=False)
    regression.to_csv(paths["rank_regression"], index=False)
    return paths
