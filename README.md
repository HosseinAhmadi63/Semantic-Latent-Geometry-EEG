# Semantic Latent Geometry EEG

Complete PyCharm-ready reproduction pipeline for:

> Ahmadi, H., Impagnatiello, M., & Mesin, L. (2026). Semantic Latent Geometry Reveals Imagination–Perception Structure in EEG. *Applied Sciences, 16*(2), 661. https://doi.org/10.3390/app16020661

The repository downloads the cited OpenNeuro snapshot, prepares the 15 recordings, executes participant-level leave-one-subject-out evaluation, trains the fold-specific CNN–Transformer autoencoders and modality heads, runs nine common-protocol baselines, extracts latent geometry, performs the trait analyses, and generates the article figures and machine-readable tables.

If you use this repository, its code, or its results, cite the article above.

## What the pipeline runs

The paper profile performs these operations in one deterministic workflow:

1. Download OpenNeuro `ds004306`, snapshot `1.0.1`.
2. Verify the curated FIF files against their size and SHA-256 manifest.
3. Select the canonical 124 EEG channels, resample continuous recordings to 128 Hz, and apply a zero-phase 45 Hz FIR low-pass filter.
4. Parse pictorial, orthographic, and auditory perception/imagination annotations, including the malformed auditory labels present in the dataset.
5. Slice fixed-length phase epochs and create 1 s windows with 50% overlap.
6. Run 12 participant-level LOSO folds; every session of a held-out participant remains in the test set.
7. Fit channel normalization on optimizer-training participants only and add Gaussian noise only to optimizer-training windows.
8. Train and freeze a new CNN–Transformer autoencoder inside each fold.
9. Train three spatial-attention CNN heads on the full `time × 128` latent map.
10. Select each decision threshold by validation Youden J and report balanced accuracy for all 15 subject-session records.
11. Run EEGNet, ConvNet, CapsNet, S3T, ConvNeXt, MTCA-CapsNet, Conformer, LMDA-Net, and STCapsNet on the same folds and windows.
12. Compute feature-correlation matrices, deterministic greedy pruning, retained fraction `K`, SSI, meanKR, and cross-modal overlap.
13. Run paper-compatible session-row trait statistics and the participant-level sensitivity analysis.
14. Export figures, CSV tables, checkpoints, configuration, provenance, and verification reports.

## Installation

The full paper run requires about 35 GB for the curated dataset and additional space for processed arrays, checkpoints, and results. Python 3.11 is the reference interpreter.

```bash
git clone https://github.com/HosseinAhmadi63/Semantic-Latent-Geometry-EEG.git
cd Semantic-Latent-Geometry-EEG
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .[dev]
slg-eeg verify-installation
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## PyCharm

Open the repository root as a project, select `.venv/bin/python` or `.venv\Scripts\python.exe` as the interpreter, and allow PyCharm to load the run configurations in `.run`. The `SLGEEG Smoke Test` configuration is the installation check. The `SLGEEG Full Reproduction` configuration downloads the pinned data and runs the complete workflow.

Detailed IDE instructions are in [docs/PYCHARM.md](docs/PYCHARM.md).

## Fast verification

The smoke profile creates deterministic EEG-like data and exercises preprocessing, fold isolation, model training, decoding, geometry, statistics, figures, and verification on CPU:

```bash
slg-eeg all --config configs/smoke.yaml
pytest
```

Smoke outputs are written under `results/smoke`. They validate software behavior and are not scientific results.

## Full reproduction

Run the complete workflow:

```bash
slg-eeg all --config configs/paper.yaml
```

Or run and resume individual stages:

```bash
slg-eeg download --config configs/paper.yaml
slg-eeg validate-data --config configs/paper.yaml
slg-eeg prepare --config configs/paper.yaml
slg-eeg train --config configs/paper.yaml
slg-eeg evaluate --config configs/paper.yaml
slg-eeg geometry --config configs/paper.yaml
slg-eeg statistics --config configs/paper.yaml
slg-eeg figures --config configs/paper.yaml
slg-eeg verify --config configs/paper.yaml
```

Every stage is resumable. Completed fold artifacts are retained under `results/runs/paper/folds`.

## Outputs

The full run creates:

```text
results/runs/paper/
├── configuration.yaml
├── provenance.json
├── folds/
├── training/encoder_history.csv
├── evaluation/session_metrics.csv
├── evaluation/window_predictions.csv
├── evaluation/phase_event_metrics.csv
├── evaluation/concept_transfer.csv
├── evaluation/reconstruction_examples.csv
├── benchmarks/common_protocol_metrics.csv
├── geometry/pruning.csv
├── geometry/ssi.csv
├── geometry/mean_kr.csv
├── geometry/cmo.csv
├── geometry/correlation_matrices.npz
└── statistics/
```

Publication figures are written to `results/publication/generated`. Source values transcribed from the article and supplement remain immutable in `results/publication/source`.

## Reproduction contract

The article leaves several executable details unstated. This repository fixes them once in `configs/paper.yaml`:

- the inner validation participant is selected deterministically and never shares a participant or overlapping trial with optimizer training;
- the classifier consumes the full Transformer `128 × 128` map, while geometry uses its temporal mean followed by ℓ2 normalization;
- feature pruning follows natural latent-feature order;
- overall SSI is the arithmetic mean of modality SSI values;
- the CMO stable set is the intersection of perception and imagination survivors before modality-pair Jaccard overlap;
- the undefined binary cross-phase operation is implemented as three-class concept transfer across phase;
- trait statistics are exported both in the paper-compatible 13 session-row form and the independent 10-participant form.

The original source code, checkpoints, seeds, and several training choices were not released, so exact numerical identity with the reported learned values cannot be guaranteed. The repository preserves every reported value separately and makes the complete executable reconstruction deterministic.

The code follows the published pruning equation. Under that equation, larger `τ` retains at least as many features as smaller `τ`, and positive SSI means imagination retains more features than perception.

The published comparator values are retained as literature references. The repository also trains all named architectures under one common participant-level LOSO protocol; those new benchmark results are stored separately. See [docs/IMPLEMENTATION_CONTRACT.md](docs/IMPLEMENTATION_CONTRACT.md) for the full paper-to-code specification.

## Data

- Dataset: https://openneuro.org/datasets/ds004306/versions/1.0.1
- Dataset DOI: https://doi.org/10.18112/openneuro.ds004306.v1.0.1
- Dataset article: https://doi.org/10.1038/s41597-023-02287-9

The repository contains no EEG recordings. The downloader retrieves only the pinned inputs needed by the pipeline. See [data/README.md](data/README.md).

## Repository map

```text
configs/                 Paper and smoke profiles
data/                    Manifest and local data mount
docs/                    PyCharm, method, and output documentation
results/publication/     Published source values and generated figures
scripts/                 Direct Python entry points
src/slg_eeg/             Reproduction package
tests/                   Unit and CPU integration tests
```

## Citation

```bibtex
@article{ahmadi2026semantic,
  author = {Ahmadi, Hossein and Impagnatiello, Martina and Mesin, Luca},
  title = {Semantic Latent Geometry Reveals Imagination--Perception Structure in EEG},
  journal = {Applied Sciences},
  year = {2026},
  volume = {16},
  number = {2},
  pages = {661},
  doi = {10.3390/app16020661}
}
```

## License

The code is released under the MIT License. The EEG dataset and cited publications retain their original terms.
