"""The display layer: settings resolved per sample rate, and the arrays the views draw.

Pure functions of numpy arrays; nothing here imports a user interface.
"""
from drosomark.display.audio import audio_reference, clip_audio, wav_bytes
from drosomark.display.settings import (
    MIN_BINS,
    Display,
    ReviewSettings,
    SpectrogramSettings,
    bin_range,
    check_rate,
    filter_settling_s,
    resolve_display,
    resolve_review,
)
from drosomark.display.spectrogram import (
    clip_spectrogram,
    colour_limits,
    frequency_edges,
    pool_columns,
    row_floor,
    spectrogram_cells,
)
from drosomark.display.view import (
    click_columns,
    context_bounds,
    coverage,
    step_centre,
    trace_frame,
    window_bounds,
)
from drosomark.display.waveform import (
    MAD_TO_SIGMA,
    CrestReading,
    band_envelope,
    band_filter,
    band_pass,
    clarity,
    clarity_null,
    clarity_tail,
    constant_runs,
    crest_factor,
    crest_null,
    crest_reading,
    crest_window,
    level_over_floor,
    own_clarity_null,
    prominence,
    robust_sigma,
    survey,
    survey_envelope,
    y_reference,
)

__all__ = [
    "MAD_TO_SIGMA", "MIN_BINS", "CrestReading", "Display", "ReviewSettings", "SpectrogramSettings",
    "audio_reference", "band_envelope", "band_filter", "band_pass", "bin_range", "check_rate",
    "clarity", "clarity_null", "clarity_tail", "click_columns", "clip_audio", "clip_spectrogram",
    "colour_limits", "constant_runs", "context_bounds", "coverage", "crest_factor", "crest_null",
    "crest_reading", "crest_window", "filter_settling_s",
    "frequency_edges", "level_over_floor", "own_clarity_null", "pool_columns", "prominence",
    "resolve_display", "resolve_review", "robust_sigma", "row_floor", "spectrogram_cells",
    "step_centre", "survey", "survey_envelope", "trace_frame", "wav_bytes", "window_bounds",
    "y_reference",
]
