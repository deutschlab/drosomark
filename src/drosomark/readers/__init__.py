"""Clip readers, chosen by file extension.

`load_clip(path)` returns `(float64 [samples, channels], fs)` with each channel's mean removed.
Built in: `.npz`, `.npy` (rate from a JSON sidecar), `.wav`, `.h5` / `.hdf5` (needs h5py).
Samples keep their stored units; only WAV integers are scaled to full scale 1.0.

Add a format with `register_reader(".dat", fn)`, where `fn(path) -> (data, fs)` gets the same
checks as a built-in reader.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from drosomark.readers.base import Clip, ClipReader, FunctionReader, finish_clip, whole_rate
from drosomark.readers.hdf5 import Hdf5Reader
from drosomark.readers.npy import NpyReader
from drosomark.readers.npz import NpzReader
from drosomark.readers.wav import WavReader

__all__ = ["Clip", "ClipReader", "FunctionReader", "Hdf5Reader", "NpyReader", "NpzReader",
           "WavReader", "finish_clip", "load_clip", "reader_for", "register_reader",
           "registered_extensions", "reset_readers", "unregister_reader", "whole_rate"]

_REGISTRY: dict[str, ClipReader] = {}


def _suffix(ext: str) -> str:
    if not isinstance(ext, str) or not ext.strip(". "):
        raise ValueError(f"a file extension such as '.npz' is needed, got {ext!r}")
    ext = ext.strip().lower()
    return ext if ext.startswith(".") else "." + ext


def register_reader(ext: str, reader: ClipReader | Callable[[Path], tuple[np.ndarray, object]],
                    replace: bool = False) -> None:
    """Use `reader` for files ending in `ext` (case-insensitive, the dot optional).

    An extension that already has a reader is refused unless `replace=True`.
    """
    key = _suffix(ext)
    if key in _REGISTRY and not replace:
        raise ValueError(f"{key} already has a reader ({type(_REGISTRY[key]).__name__}); "
                         "pass replace=True to swap it")
    _REGISTRY[key] = reader if isinstance(reader, ClipReader) else FunctionReader(reader, (key,))


def unregister_reader(ext: str) -> None:
    """Forget the reader for `ext`."""
    key = _suffix(ext)
    if key not in _REGISTRY:
        raise KeyError(f"no reader is registered for {key}")
    del _REGISTRY[key]


def reset_readers() -> None:
    """Restore the built-in readers and drop every custom one."""
    _REGISTRY.clear()
    for reader in (NpzReader(), NpyReader(), WavReader(), Hdf5Reader()):
        for ext in reader.extensions:
            _REGISTRY[ext] = reader


def registered_extensions() -> tuple[str, ...]:
    """The suffixes that currently have a reader, sorted."""
    return tuple(sorted(_REGISTRY))


def reader_for(path: str | Path) -> ClipReader:
    """The reader registered for `path`'s suffix."""
    key = Path(path).suffix.lower()
    if key not in _REGISTRY:
        raise ValueError(f"{path}: no reader for {key or 'files without a suffix'!r}; "
                         f"known: {list(registered_extensions())}. Register one with "
                         "drosomark.readers.register_reader")
    return _REGISTRY[key]


def load_clip(path: str | Path, expected_channels: int | None = None) -> Clip:
    """`(data, fs)` from `path`, by its suffix. `expected_channels` refuses any other count."""
    return reader_for(path).read(path, expected_channels)


reset_readers()
