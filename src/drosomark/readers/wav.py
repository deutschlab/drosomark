"""WAV clips, through `scipy.io.wavfile`.

Integer samples are scaled to full scale = 1.0: a signed type divides by 2**(bits - 1), so int16
32767 reads as 32767 / 32768, and an unsigned type (8-bit WAV) is first centred on its midpoint.
Floating-point samples are kept as stored. scipy reads 24-bit files into the top bytes of int32, so
they scale correctly as int32.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from drosomark.readers.base import ClipReader


def to_unit_scale(x: np.ndarray) -> np.ndarray:
    """Integer samples as float64 with full scale 1.0; floating-point samples unchanged."""
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float64)
    if np.issubdtype(x.dtype, np.signedinteger):
        return x.astype(np.float64) / -float(np.iinfo(x.dtype).min)
    if np.issubdtype(x.dtype, np.unsignedinteger):
        mid = float(np.iinfo(x.dtype).max // 2 + 1)
        return (x.astype(np.float64) - mid) / mid
    raise ValueError(f"unsupported WAV sample type {x.dtype}")


class WavReader(ClipReader):
    """Reads a WAV file; channels are the file's channels, the rate is the file's rate."""

    extensions = (".wav",)

    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        fs, x = wavfile.read(path)
        return to_unit_scale(np.asarray(x)), fs
