"""NumPy `.npy` clips. The array holds no sample rate, so it comes from the reader or a sidecar.

The sidecar is a JSON file beside the clip with the same stem, `clip.npy` -> `clip.json`, holding
`{"samplerate": 10000}` (the key is configurable). A rate given to the reader is used for every
clip. When both exist they must agree; when neither does the clip is refused, because a guessed
rate would put every mark at the wrong time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drosomark.readers.base import ClipReader, whole_rate


class NpyReader(ClipReader):
    """Reads a `(samples, channels)` `.npy` array; the rate from `fs` or the JSON sidecar."""

    extensions = (".npy",)

    def __init__(self, fs: int | None = None, rate_key: str = "samplerate") -> None:
        self.fs = None if fs is None else whole_rate(fs, "NpyReader(fs=...)")
        self.rate_key = rate_key

    @staticmethod
    def sidecar_path(path: str | Path) -> Path:
        """The JSON file that carries a `.npy` clip's sample rate."""
        return Path(path).with_suffix(".json")

    def read_raw(self, path: Path) -> tuple[np.ndarray, object]:
        data = np.load(path, allow_pickle=False)
        side = self.sidecar_path(path)
        side_fs = None
        if side.is_file():
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ValueError(f"{side}: not valid JSON ({e})") from None
            if not isinstance(meta, dict) or self.rate_key not in meta:
                raise ValueError(f"{side}: expected a JSON object with a {self.rate_key!r} key")
            side_fs = whole_rate(meta[self.rate_key], str(side))
        if self.fs is not None and side_fs is not None and self.fs != side_fs:
            raise ValueError(f"{path}: the reader is set to {self.fs} Hz but {side.name} says "
                             f"{side_fs} Hz; remove one or make them agree")
        fs = self.fs if self.fs is not None else side_fs
        if fs is None:
            raise ValueError(f"{path}: a .npy file holds no sample rate. Write {side.name} "
                             f'beside it as {{"{self.rate_key}": <Hz>}}, or give the reader '
                             "fs=<Hz>")
        return data, fs
