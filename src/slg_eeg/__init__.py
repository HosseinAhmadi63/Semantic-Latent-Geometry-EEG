import os
from importlib.metadata import PackageNotFoundError, version

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    __version__ = version("semantic-latent-geometry-eeg")
except PackageNotFoundError:
    __version__ = "1.0.0"

__all__ = ["__version__"]
