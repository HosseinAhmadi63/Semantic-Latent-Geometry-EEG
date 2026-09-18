# Data

The pipeline retrieves OpenNeuro `ds004306` snapshot `1.0.1`, DOI `10.18112/openneuro.ds004306.v1.0.1`. The curated derivative contains 15 recording sessions from 12 participants. Its FIF subset is approximately 33.25 GB.

`openneuro_preprocessed_manifest.csv` records the expected size, SHA-256 digest, and OpenNeuro object version for all 26 main and split FIF objects. Downloaded and processed files are excluded from Git.

Run `slg-eeg download --config configs/paper.yaml` and then `slg-eeg validate-data --config configs/paper.yaml`.
