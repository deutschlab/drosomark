"""HDF5 clips, through `h5py`, an optional dependency: run
`python -m pip install ".[app,hdf5]"` in the drosomark folder.

The samples are the dataset named `dataset`, shaped `(samples, channels)`. The sample rate is
`fs` when the reader is given one; otherwise `rate_key` is looked up as an attribute of the
dataset, an attribute of the file, and a scalar dataset of the file. Where it is found more than
once, every value must agree.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from drosomark.readers.base import ClipReader, whole_rate


def _h5py():
    try:
        import h5py
    except ImportError:
        raise ImportError('reading .h5/.hdf5 clips needs h5py: python -m pip install '
                          '".[app,hdf5]" in the drosomark folder') from None
    return h5py


class Hdf5Reader(ClipReader):
    """Reads `dataset` as the samples; the rate from `fs` or from `rate_key` in the file."""

    extensions = (".h5", ".hdf5")

    def __init__(self, dataset: str = "data", rate_key: str = "samplerate",
                 fs: int | None = None) -> None:
        self.dataset = dataset
        self.rate_key = rate_key
        self.fs = None if fs is None else whole_rate(fs, "Hdf5Reader(fs=...)")

    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            if self.dataset not in f or not isinstance(f[self.dataset], h5py.Dataset):
                names: list[str] = []
                f.visit(lambda n: names.append(n) if isinstance(f[n], h5py.Dataset) else None)
                raise ValueError(f"{path}: no dataset {self.dataset!r} (it holds {sorted(names)})")
            ds = f[self.dataset]
            data = ds[()]
            if self.fs is not None:
                return data, self.fs
            found: list[tuple[str, int]] = []
            if self.rate_key in ds.attrs:
                found.append(("dataset attribute", whole_rate(ds.attrs[self.rate_key], str(path))))
            if self.rate_key in f.attrs:
                found.append(("file attribute", whole_rate(f.attrs[self.rate_key], str(path))))
            if self.rate_key in f and isinstance(f[self.rate_key], h5py.Dataset):
                found.append(("dataset", whole_rate(f[self.rate_key][()], str(path))))
        if not found:
            raise ValueError(f"{path}: no sample rate {self.rate_key!r} as an attribute of "
                             f"{self.dataset!r}, of the file, or as a dataset; give the reader "
                             "fs=<Hz> or store one")
        if len({v for _, v in found}) > 1:
            raise ValueError(f"{path}: the sample rate disagrees with itself: {found}")
        return data, found[0][1]
