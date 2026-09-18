# Paper-to-code map

| Article component | Configuration | Implementation | Output |
|---|---|---|---|
| Section 2.1 dataset | `dataset` | `openneuro.py`, `events.py` | data index and manifest verification |
| Section 2.2 preprocessing | `preprocessing` | `preprocessing.py` | window arrays and metadata |
| Section 2.3 encoder | `encoder` | `models.py`, `training.py` | fold checkpoints, histories, reconstructions |
| Section 2.4 classifier | `decoder` | `models.py`, `training.py` | predictions and session metrics |
| Section 2.5 evaluation | `statistics` | `metrics.py`, `pipeline.py` | bootstrap intervals and permutation tests |
| Section 2.6 geometry | `geometry` | `geometry.py` | pruning, SSI, meanKR, CMO |
| Sections 2.7–2.9 traits | `statistics` | `traits.py` | compatibility and participant-level tables |
| Figures 3–7 and S1–S4 | `figures` | `publication.py` | PNG, PDF, and SVG figures |
| Supplement Tables S1–S5 | source CSV files | `publication.py`, `verify.py` | reference and reproduced tables |
