from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE

plt.switch_backend("Agg")


PALETTE = {
    "audio": "#4C78A8",
    "orthographic": "#F58518",
    "pictorial": "#54A24B",
    "perception": "#4C78A8",
    "imagination": "#E45756",
}


def _save(figure: plt.Figure, stem: Path, formats: list[str], dpi: int) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths


def reconstruction_figure(samples: pd.DataFrame, output: Path, formats: list[str], dpi: int) -> list[Path]:
    modalities = [name for name in ("audio", "pictorial", "orthographic") if name in set(samples["modality"])]
    figure, axes = plt.subplots(len(modalities), 1, figsize=(10, 2.8 * len(modalities)), sharex=True)
    axes = np.atleast_1d(axes)
    for axis, modality in zip(axes, modalities, strict=True):
        frame = samples.loc[samples["modality"] == modality].sort_values("time_seconds")
        mse = np.mean((frame["observed"] - frame["reconstructed"]) ** 2)
        axis.plot(frame["time_seconds"], frame["observed"], color="#222222", linewidth=1.3, label="Observed")
        axis.plot(frame["time_seconds"], frame["reconstructed"], color=PALETTE[modality], linewidth=1.1, label="Reconstructed")
        axis.set_ylabel("z score")
        axis.set_title(f"{modality.capitalize()}   MSE={mse:.4f}")
        axis.legend(frameon=False, ncol=2, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("Representative autoencoder reconstructions")
    figure.tight_layout()
    return _save(figure, output / "figure_3_reconstruction", formats, dpi)


def accuracy_figure(
    reproduced: pd.DataFrame,
    published: pd.DataFrame,
    output: Path,
    formats: list[str],
    dpi: int,
) -> list[Path]:
    reproduced_summary = reproduced.groupby("modality")["balanced_accuracy"].agg(
        mean="mean", std=lambda values: values.std(ddof=0)
    ).reset_index()
    reproduced_summary = reproduced_summary.assign(
        method="This study: reproduced", provenance="current LOSO run"
    )
    reproduced_summary[["mean", "std"]] *= 100
    literature = published.rename(columns={"mean_percent": "mean", "sd_percent": "std"}).copy()
    literature["provenance"] = "published reference"
    plot = pd.concat(
        [literature[["method", "modality", "mean", "std", "provenance"]], reproduced_summary],
        ignore_index=True,
    )
    modalities = ["pictorial", "orthographic", "audio"]
    methods = plot["method"].drop_duplicates().tolist()
    figure, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for axis, modality in zip(axes, modalities, strict=True):
        frame = plot.loc[plot["modality"] == modality].set_index("method").reindex(methods).reset_index()
        colors = ["#BAB0AC" if source == "published reference" else "#E45756" for source in frame["provenance"]]
        axis.barh(frame["method"], frame["mean"], xerr=frame["std"], color=colors, alpha=0.95)
        axis.set_title(modality.capitalize())
        axis.set_xlabel("Reported score / reproduced balanced accuracy (%)")
        axis.set_xlim(45, 103)
        axis.grid(axis="x", alpha=0.2)
    axes[0].set_ylabel("")
    figure.suptitle("Published reference values and current common-protocol reproduction")
    figure.tight_layout()
    return _save(figure, output / "figure_4_accuracy", formats, dpi)


def correlation_figure(
    matrices: dict[str, np.ndarray],
    pruning: pd.DataFrame,
    subject_session: str,
    threshold: float,
    output: Path,
    formats: list[str],
    dpi: int,
) -> list[Path]:
    figure, axes = plt.subplots(2, 3, figsize=(15, 10))
    for row_index, phase in enumerate(("imagination", "perception")):
        for column_index, modality in enumerate(("audio", "orthographic", "pictorial")):
            axis = axes[row_index, column_index]
            key = f"{subject_session}__{phase}__{modality}"
            matrix = matrices[key]
            match = pruning.loc[
                (pruning["subject_session"].astype(str) == str(subject_session))
                & (pruning["phase"] == phase)
                & (pruning["modality"] == modality)
                & np.isclose(pruning["threshold"], threshold)
            ]
            survivors = np.asarray(json.loads(match.iloc[0]["survivors"]), dtype=int)
            retained = matrix[np.ix_(survivors, survivors)]
            sns.heatmap(retained, vmin=-1, vmax=1, cmap="vlag", center=0, square=True, cbar=column_index == 2, ax=axis)
            total = int(match.iloc[0]["n_features"])
            axis.set_title(f"{phase.capitalize()} {modality.capitalize()}\n{total}→{len(survivors)}")
            axis.set_xlabel("Retained feature")
            axis.set_ylabel("Retained feature")
    figure.suptitle(f"Post-pruning latent correlations: {subject_session}, τ={threshold:.2f}")
    figure.tight_layout()
    return _save(figure, output / "figure_5_pruned_correlations", formats, dpi)


def ssi_figure(ssi: pd.DataFrame, output: Path, formats: list[str], dpi: int) -> list[Path]:
    frame = ssi.loc[ssi["modality"] == "overall"].sort_values("SSI", ascending=False)
    figure, axis = plt.subplots(figsize=(12, 5))
    colors = np.where(frame["SSI"] >= 0, "#E45756", "#4C78A8")
    axis.bar(frame["subject_session"].astype(str), frame["SSI"], color=colors)
    axis.axhline(0, color="#222222", linewidth=0.8)
    axis.set_xlabel("Subject-session")
    axis.set_ylabel("Overall SSI")
    axis.set_title("Semantic sparsity index by held-out recording")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    return _save(figure, output / "figure_6_ssi", formats, dpi)


def cmo_figure(cmo: pd.DataFrame, output: Path, formats: list[str], dpi: int) -> list[Path]:
    figure, axis = plt.subplots(figsize=(9, 6))
    order = ["audio-pictorial", "audio-orthographic", "orthographic-pictorial"]
    sns.violinplot(data=cmo, x="modality_pair", y="CMO", order=order, inner="quart", cut=0, color="#72B7B2", ax=axis)
    sns.stripplot(data=cmo, x="modality_pair", y="CMO", order=order, color="#222222", alpha=0.25, size=2, ax=axis)
    axis.set_xlabel("Modality pair")
    axis.set_ylabel("Jaccard overlap")
    axis.set_ylim(0, 1.03)
    axis.set_title("Cross-modal overlap across records and thresholds\nstable set = perception ∩ imagination")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    return _save(figure, output / "figure_7_cmo", formats, dpi)


def training_figure(history: pd.DataFrame, output: Path, formats: list[str], dpi: int) -> list[Path]:
    aggregate = history.groupby("epoch", as_index=False).agg(
        train_loss=("train_loss", "mean"), validation_loss=("validation_loss", "mean"), learning_rate=("learning_rate", "mean")
    )
    figure, left = plt.subplots(figsize=(10, 5))
    right = left.twinx()
    left.plot(aggregate["epoch"], aggregate["train_loss"], label="Train loss", color="#4C78A8")
    left.plot(aggregate["epoch"], aggregate["validation_loss"], label="Validation loss", color="#E45756")
    right.plot(aggregate["epoch"], aggregate["learning_rate"], label="Learning rate", color="#54A24B", alpha=0.7)
    right.set_yscale("log")
    left.set_xlabel("Epoch")
    left.set_ylabel("MSE")
    right.set_ylabel("Learning rate")
    left.legend(frameon=False, loc="upper right")
    right.legend(frameon=False, loc="center right")
    left.set_title("Autoencoder optimization history across LOSO folds")
    figure.tight_layout()
    return _save(figure, output / "supplementary_figure_s1_training", formats, dpi)


def tsne_figure(
    vectors: np.ndarray,
    metadata: pd.DataFrame,
    output: Path,
    formats: list[str],
    dpi: int,
    perplexity: int,
    iterations: int,
    seed: int,
) -> list[Path]:
    if "latent_space_id" not in metadata:
        raise ValueError("t-SNE requires latent_space_id so independently trained fold spaces are never pooled")
    spaces = metadata["latent_space_id"].drop_duplicates().tolist()
    columns = min(3, len(spaces))
    rows = int(np.ceil(len(spaces) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5 * rows), squeeze=False)
    for axis, space in zip(axes.ravel(), spaces, strict=False):
        mask = metadata["latent_space_id"].to_numpy() == space
        subset = vectors[mask]
        labels = metadata.loc[mask, "subject_session"].astype(str).to_numpy()
        local_perplexity = max(2, min(perplexity, len(subset) - 1))
        embedding = TSNE(
            n_components=2,
            perplexity=local_perplexity,
            max_iter=iterations,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(subset)
        for label in sorted(set(labels)):
            selected = labels == label
            axis.scatter(embedding[selected, 0], embedding[selected, 1], s=10, alpha=0.65, label=label)
        axis.set_title(f"Single-encoder latent space: {space}")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.legend(frameon=False, ncol=min(5, len(set(labels))), fontsize=8)
    for axis in axes.ravel()[len(spaces) :]:
        axis.set_visible(False)
    figure.suptitle("t-SNE of all subject-sessions in one encoder coordinate system")
    figure.tight_layout()
    return _save(figure, output / "supplementary_figure_s2_tsne", formats, dpi)


def raw_correlation_figure(
    matrices: dict[str, np.ndarray],
    subject_session: str,
    output: Path,
    formats: list[str],
    dpi: int,
) -> list[Path]:
    figure, axes = plt.subplots(2, 3, figsize=(15, 10))
    for row_index, phase in enumerate(("imagination", "perception")):
        for column_index, modality in enumerate(("audio", "orthographic", "pictorial")):
            axis = axes[row_index, column_index]
            key = f"{subject_session}__{phase}__{modality}"
            sns.heatmap(matrices[key], vmin=-1, vmax=1, center=0, cmap="vlag", square=True, cbar=column_index == 2, ax=axis)
            axis.set_title(f"{phase.capitalize()} {modality.capitalize()}")
            axis.set_xlabel("Latent feature")
            axis.set_ylabel("Latent feature")
    figure.suptitle(f"Raw latent correlations: {subject_session}")
    figure.tight_layout()
    return _save(figure, output / "supplementary_figure_s3_raw_correlations", formats, dpi)


def delta_k_figure(pruning: pd.DataFrame, output: Path, formats: list[str], dpi: int) -> list[Path]:
    pivot = pruning.pivot_table(
        index=["subject_session", "modality", "threshold"], columns="phase", values="K"
    ).reset_index()
    pivot["delta_K"] = pivot["imagination"] - pivot["perception"]
    sessions = sorted(pivot["subject_session"].astype(str).unique(), key=lambda value: tuple(int(part) for part in value.split("_")))
    columns = 3
    rows = int(np.ceil(len(sessions) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(15, 3.5 * rows), sharex=True, sharey=True)
    for axis, session in zip(axes.ravel(), sessions, strict=False):
        frame = pivot.loc[pivot["subject_session"].astype(str) == session]
        for modality in ("audio", "orthographic", "pictorial"):
            line = frame.loc[frame["modality"] == modality].sort_values("threshold")
            axis.plot(line["threshold"], line["delta_K"], marker="o", label=modality.capitalize(), color=PALETTE[modality])
        summary = frame.groupby("threshold")["delta_K"].agg(["mean", "sem"]).reset_index()
        axis.plot(summary["threshold"], summary["mean"], color="#222222", linewidth=1.2, label="Mean")
        axis.fill_between(
            summary["threshold"],
            summary["mean"] - summary["sem"].fillna(0),
            summary["mean"] + summary["sem"].fillna(0),
            color="#222222",
            alpha=0.12,
        )
        axis.axhline(0, color="#222222", linewidth=0.7)
        axis.set_title(session)
        axis.set_xlabel("τ")
        axis.set_ylabel("ΔK")
    for axis in axes.ravel()[len(sessions) :]:
        axis.set_visible(False)
    axes.ravel()[0].legend(frameon=False)
    figure.suptitle("Phase difference in retained latent fraction")
    figure.tight_layout()
    return _save(figure, output / "supplementary_figure_s4_delta_k", formats, dpi)


def generate_publication_figures(
    run_directory: str | Path,
    source_directory: str | Path,
    destination: str | Path,
    settings: dict,
) -> list[Path]:
    run = Path(run_directory)
    source = Path(source_directory)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    formats = list(settings.get("formats", ["png", "pdf", "svg"]))
    dpi = int(settings.get("dpi", 300))
    generated: list[Path] = []
    generated += reconstruction_figure(pd.read_csv(run / "evaluation" / "reconstruction_examples.csv"), output, formats, dpi)
    generated += accuracy_figure(
        pd.read_csv(run / "evaluation" / "session_metrics.csv"),
        pd.read_csv(source / "published_baselines.csv"),
        output,
        formats,
        dpi,
    )
    pruning = pd.read_csv(run / "geometry" / "pruning.csv")
    archive = np.load(run / "geometry" / "correlation_matrices.npz")
    matrices = {key: archive[key] for key in archive.files}
    generated += correlation_figure(
        matrices,
        pruning,
        str(settings["reference_subject_session"]),
        float(settings["reference_threshold"]),
        output,
        formats,
        dpi,
    )
    generated += ssi_figure(pd.read_csv(run / "geometry" / "ssi.csv"), output, formats, dpi)
    generated += cmo_figure(pd.read_csv(run / "geometry" / "cmo.csv"), output, formats, dpi)
    generated += training_figure(pd.read_csv(run / "training" / "encoder_history.csv"), output, formats, dpi)
    generated += raw_correlation_figure(matrices, str(settings["reference_subject_session"]), output, formats, dpi)
    generated += delta_k_figure(pruning, output, formats, dpi)
    return generated
