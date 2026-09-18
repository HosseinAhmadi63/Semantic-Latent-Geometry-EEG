# Reproducibility

Every stage records the resolved YAML configuration, configuration digest, package versions, device details, dataset snapshot, file hashes, seed, and Git commit. Fold and model seeds are derived from stable SHA-256 digests. Python, NumPy, PyTorch, CUDA, worker, and sampler generators use those seeds.

Deterministic mode enables deterministic PyTorch algorithms, disables CuDNN benchmarking and TF32, fixes the CuBLAS workspace, and uses non-persistent workers. Numerical results can still vary across unsupported hardware, compiler, BLAS, and PyTorch combinations; the saved provenance makes those differences auditable.

The immutable OpenNeuro manifest pins the exact curated FIF objects in snapshot 1.0.1. `slg-eeg validate-data` checks all sizes and SHA-256 values before a paper run.

Source values transcribed from the publication are stored under `results/publication/source`. Generated measurements never write to that directory.
