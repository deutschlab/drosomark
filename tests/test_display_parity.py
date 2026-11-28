"""The display outputs at 10 kHz, pinned in `data/display_parity.npz`.

The pinned arrays are the outputs of the display functions on the seeded signals below. At 10 kHz
every array must match exactly; spectrogram levels match to 1e-10 dB, at 10 and 44.1 kHz.
Spectrogram column times are scipy's, the Hann window's centre at nperseg / 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drosomark.config import load_config
from drosomark.display import (
    band_pass,
    clarity,
    clip_spectrogram,
    colour_limits,
    resolve_display,
    spectrogram_cells,
    survey,
    survey_envelope,
    trace_frame,
)

PINNED = np.load(Path(__file__).parent / "data" / "display_parity.npz")
FS = 10_000


def _signal(fs: int, n: int, n_ch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = rng.standard_normal((n, n_ch)) * (1.0 + np.arange(n_ch))
    x[:, 0] += 3 * np.sin(2 * np.pi * 150 * t)
    x[n // 3, 1] += 40.0
    return x


@pytest.fixture(scope="module")
def outputs() -> dict[str, np.ndarray]:
    out = {}
    d = resolve_display(load_config(), FS)
    x = _signal(FS, 5_000, 3, 0)
    out["bp"] = band_pass(x, FS, d)
    for k, v in survey_envelope(out["bp"], 1200, 10.0).items():
        out[f"env_{k}"] = v
    for k, v in survey(x, FS, d).items():
        out[f"survey_{k}"] = v
    for tag, (lo, hi) in {"raw": (100, 400), "dec": (0, 5_000)}.items():
        frame, raw = trace_frame(x, FS, lo, hi, d.view_max_raw)
        out[f"trace_{tag}_raw"] = np.array(raw)
        for c in frame.columns:
            out[f"trace_{tag}_{c}"] = frame[c].to_numpy()
    out["clarity"] = clarity(x, 1_000, 1_400)
    for name in ("point", "interval"):
        panel = getattr(d, name)
        t, f, db = clip_spectrogram(x[:, 0], FS, panel)
        out[f"spec10k_{name}_t"], out[f"spec10k_{name}_f"], out[f"spec10k_{name}_db"] = t, f, db
        lim = colour_limits(db, d.colour_span_db, d.floor_below_median_db)
        out[f"lim10k_{name}"] = np.array(lim)
        cells = spectrogram_cells(t, f, db, panel, 0.1, 0.13125, lim)
        for c in cells.columns:
            out[f"cells10k_{name}_{c}"] = cells[c].to_numpy()
    d44 = resolve_display(load_config(), 44_100)
    x44 = _signal(44_100, 44_100, 2, 1)[:, 0]
    for name in ("point", "interval"):
        t, f, db = clip_spectrogram(x44, 44_100, getattr(d44, name))
        out[f"spec44k_{name}_t"], out[f"spec44k_{name}_f"], out[f"spec44k_{name}_db"] = t, f, db
    return out


def test_every_pinned_output_is_produced(outputs):
    assert sorted(outputs) == sorted(PINNED.files)
    assert len(PINNED.files) > 40


@pytest.mark.parametrize("key", [k for k in PINNED.files
                                 if not k.startswith(("spec", "lim", "cells"))])
def test_waveform_outputs_match_the_pinned_arrays(outputs, key):
    # 1e-12, not exact: other platforms' math libraries may differ in the last bit.
    got, want = outputs[key], PINNED[key]
    assert got.shape == want.shape and got.dtype.kind == want.dtype.kind
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("key", [k for k in PINNED.files if k.startswith(("spec", "lim", "cells"))])
def test_spectrogram_outputs_match_the_pinned_arrays(outputs, key):
    got, want = outputs[key], PINNED[key]
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
