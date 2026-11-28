"""Audio for listening to a clip: one gain per channel for the whole clip, written as WAV bytes.

One gain for the whole clip means a quiet stretch is heard as quiet, so a segment sounds as loud
as it is in the clip. The gain is set by a duration budget rather than a share of the clip, so the
same song plays at the same level in a short clip and a long one.
"""
from __future__ import annotations

import io
import math

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from drosomark.display.settings import Display, check_rate
from drosomark.readers.base import whole_rate

__all__ = ["audio_reference", "clip_audio", "wav_bytes"]


def audio_reference(x: np.ndarray, fs: int, budget_s: float) -> np.ndarray:
    """Per channel, the level that the channel's gain maps to the headroom level.

    It is the quantile `1 - budget_s * fs / n` of |x| over the whole clip, with the quantile
    clamped to [0, 1], so about `budget_s` seconds of the channel lie above it. Where that level
    is 0, the channel's peak is used instead.
    """
    fs = whole_rate(fs, "audio_reference")
    a = np.abs(np.asarray(x, dtype=np.float64))
    if a.ndim != 2:
        raise ValueError(f"audio_reference takes (samples, channels), got shape {a.shape}")
    if not (math.isfinite(budget_s) and budget_s >= 0):
        raise ValueError(f"audio_reference: budget_s must be a number >= 0, got {budget_s!r}")
    q = min(1.0, max(0.0, 1.0 - budget_s * fs / a.shape[0]))
    ref = np.quantile(a, q, axis=0)
    return np.where(ref > 0, ref, a.max(axis=0))


def wav_bytes(w: np.ndarray, fs: int, ref: float, headroom: float, fade_len: int = 0) -> bytes:
    """One channel as float32 WAV bytes at `fs`: |w| == `ref` plays at `headroom` of full scale.

    Louder samples clip at full scale. `fade_len` samples fade in and out at the two ends, at most
    half the segment each. A `ref` of 0 writes silence.
    """
    fs = whole_rate(fs, "wav_bytes")
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"wav_bytes takes one channel, got shape {w.shape}")
    if not (math.isfinite(ref) and ref >= 0):
        raise ValueError(f"wav_bytes: ref must be a finite number >= 0, got {ref!r}")
    if not 0 < headroom <= 1:
        raise ValueError(f"wav_bytes: headroom must lie in (0, 1], got {headroom!r}")
    if not fade_len >= 0:
        raise ValueError(f"wav_bytes: fade_len must be >= 0, got {fade_len!r}")
    out = np.clip(w * (headroom / ref), -1.0, 1.0) if ref > 0 else np.zeros_like(w)
    k = min(len(out) // 2, int(fade_len))
    if k:
        ramp = np.linspace(0.0, 1.0, k)
        out[:k] *= ramp
        out[-k:] *= ramp[::-1]
    buf = io.BytesIO()
    wavfile.write(buf, fs, out.astype(np.float32))
    return buf.getvalue()


def clip_audio(x: np.ndarray, fs: int, d: Display, channel: int, a: int, b: int,
               ref: float | None = None) -> bytes:
    """Samples [a, b) of one channel as WAV bytes at `d.audio_rate`, with that channel's
    whole-clip gain and the fades of `d`.

    `ref` is the channel's entry of `audio_reference(x, fs, d.audio_clip_budget_s)`. Compute it
    once per clip and pass it, or leave it None to compute it here. A clip faster than
    `d.audio_rate` is resampled to that rate, which keeps its pitch.
    """
    fs = check_rate(fs, d.fs, "clip_audio")
    if np.ndim(x) != 2:
        raise ValueError(f"clip_audio takes (samples, channels), got shape {np.shape(x)}")
    n, n_ch = x.shape
    if not 0 <= channel < n_ch:
        raise ValueError(f"clip_audio: channel {channel} is not one of the clip's {n_ch}")
    if not 0 <= a < b <= n:
        raise ValueError(f"clip_audio: [{a}, {b}) is not a non-empty range inside {n} samples")
    if ref is None:
        ref = float(audio_reference(x[:, channel:channel + 1], fs, d.audio_clip_budget_s)[0])
    w = np.asarray(x[a:b, channel], dtype=np.float64)
    if d.audio_rate != fs:
        up, down = d.audio_resample
        w = resample_poly(w, up, down)
    return wav_bytes(w, d.audio_rate, float(ref), d.audio_headroom, d.audio_fade_len)
