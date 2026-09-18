# PyCharm setup

## Create the interpreter

1. Open the repository root in PyCharm.
2. Open **Settings → Project → Python Interpreter**.
3. Add a local virtual environment with Python 3.11 and location `.venv`.
4. Open the PyCharm terminal and run `python -m pip install -r requirements.txt` followed by `python -m pip install -e .[dev]`.
5. Run `SLGEEG Verify Installation`.

## Run configurations

The repository provides:

- `SLGEEG Verify Installation`
- `SLGEEG Smoke Test`
- `SLGEEG Download Data`
- `SLGEEG Prepare Data`
- `SLGEEG Full Reproduction`
- `SLGEEG Generate Figures`
- `SLGEEG Tests`

Every configuration uses the repository root as the working directory and the selected project interpreter. Run configurations can be resumed because stage and fold outputs are stored on disk.

## GPU execution

The paper profile uses `device: auto`. PyTorch selects CUDA when available and otherwise uses CPU. A full CPU run is valid but substantially slower. Deterministic mode disables TF32 and nondeterministic CuDNN choices.

## Storage

Set `paths.data_raw`, `paths.data_processed`, and `paths.runs` in a copied YAML profile when the dataset or artifacts must live on another disk. All relative paths resolve from the repository root.
