"""NumPy `.npz` clips: one array of samples and one sample rate, stored under named keys."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from drosomark.readers.base import ClipReader


class NpzReader(ClipReader):
    """Reads `data_key` as the `(samples, channels)` array and `rate_key` as the sample rate."""

    extensions = (".npz",)

    def __init__(self, data_key: str = "data", rate_key: str = "samplerate") -> None:
        self.data_key = data_key
        self.rate_key = rate_key

    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        # allow_pickle stays off: a clip is plain numbers, and unpickling a file runs its code.
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in (self.data_key, self.rate_key) if k not in z.files]
            if missing:
                raise ValueError(f"{path}: no {missing} in the archive "
                                 f"(it holds {sorted(z.files)})")
            return np.asarray(z[self.data_key]), np.asarray(z[self.rate_key])
