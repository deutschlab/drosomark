"""Streamlit pieces shared by the apps: one message per event, cached clip data and chart layers.

Clip data is cached by path, modification time and size, so an edited file is read again. Large
arrays are cached as shared read-only objects rather than copied on every run.
"""
from __future__ import annotations

import html
import io
import os
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from drosomark.display import (
    Display,
    SpectrogramSettings,
    audio_reference,
    band_pass,
    clip_audio,
    clip_spectrogram,
    colour_limits,
    frequency_edges,
    robust_sigma,
    survey_envelope,
    y_reference,
)
from drosomark.readers import load_clip

GREY = "#b0b0b0"
SURVEY_GREY = "#8a8a8a"       # darker than the view's grey: a survey column is one pixel wide
VIEW_COLOUR = "#0072b2"       # where the view is; blue keeps clear of the usual mark colours
TRACE_COLOUR = "#222222"      # the selected channel; charts always sit on CHART_BACKGROUND
CHART_BACKGROUND = "white"    # fixed, so traces and marks read the same in a light or dark page
LABEL_COLOUR = "#333333"      # text drawn inside a chart
AXIS_FONT_PX = 12             # the smallest text in a chart
SPECTROGRAM_SCHEME = "magma"
PNG_AXIS_PX = 50              # room for a spectrogram image's own axis labels
# Compact, so the marking view starts high on a 1366 x 768 screen. Page text takes the theme's
# colour; only backgrounds are tinted, with a see-through grey that works on light and dark.
CSS = ("<style>[data-testid='stMainBlockContainer'], .block-container "
       "{padding: 1.2rem 1.5rem 2rem 1.5rem;}"
       " [data-testid='stMain'] [data-testid='stHorizontalBlock'] {gap: 0.4rem;}"
       " [data-testid='stMain'] button {padding: 0.2rem 0.45rem; min-height: 2.1rem;}"
       " button p {font-size: 0.875rem; white-space: normal; overflow-wrap: anywhere;"
       " text-overflow: clip;}"
       " [data-testid='stMain'] h3 {font-size: 1.25rem; padding: 0;}"
       " .clarity {text-align: center; font-size: 1.05rem; margin-top: -0.4rem;}"
       " .status {padding: 0.3rem 0.6rem; margin: 0.2rem 0; background: rgba(128, 128, 128, 0.12);"
       " font-size: 0.95rem;}</style>")


# --------------------------------------------------------------------------------- messages

_SEVERITY = {"success": 0, "info": 0, "warning": 1, "error": 2}


def flash(kind: str, text: str) -> None:
    """Post the one message shown after this event. A milder message never replaces a graver one
    posted by the same event, so a failed log line is not hidden by the save's own success."""
    old = st.session_state.get("flash")
    if old is not None and _SEVERITY[old[0]] > _SEVERITY[kind]:
        return
    st.session_state["flash"] = (kind, text)


def take_flash() -> tuple[str, str] | None:
    """Remove and return the pending message. Taken at the top of a run, so a run that stops early
    drops it rather than leaving it for a later run."""
    return st.session_state.pop("flash", None)


def show_flash(message: tuple[str, str] | None, toast: bool = True) -> None:
    """Toast a message; warnings and errors also stay on the page."""
    if not message:
        return
    if toast:
        st.toast(message[1])
    if message[0] in ("error", "warning"):
        getattr(st, message[0])(message[1])


def state(key: str, default):
    """`st.session_state[key]`, set to `default` first if absent."""
    return st.session_state.setdefault(key, default)


def set_state(key: str, value) -> None:
    """A button callback. Callbacks run before the page is drawn, so they may set a widget's
    state."""
    st.session_state[key] = value


def status_line(text: str, colour: str) -> None:
    """A one-line status box with a coloured left edge. The text carries the meaning; the colour
    only repeats it."""
    st.markdown(f"<div class='status' role='status' style='border-left: 6px solid "
                f"{html.escape(colour, quote=True)}'>{html.escape(text)}</div>",
                unsafe_allow_html=True)


def styled(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """The chart on a fixed white background with readable axis text, whatever the page theme."""
    return chart.configure(background=CHART_BACKGROUND).configure_axis(
        labelFontSize=AXIS_FONT_PX, titleFontSize=AXIS_FONT_PX, labelColor=LABEL_COLOUR,
        titleColor=LABEL_COLOUR)


def draw_chart(chart: alt.TopLevelMixin, *, key: str, on_select=None, **kw) -> None:
    """Draw an Altair chart, styled by `styled` and not by the page theme; `on_select` is called
    when a selection changes."""
    st.altair_chart(styled(chart), key=key, on_select=on_select or "ignore", theme=None, **kw)


def key_table(rows: list[tuple[str, str]]) -> str:
    """A two-column Markdown table of keys and what they do."""
    out = ["| key | does |", "|---|---|"]
    out += [f"| {k} | {html.escape(what)} |" for k, what in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------------- clip data

@dataclass(frozen=True)
class ClipRef:
    """A clip file as the caches see it: a new modification time or size is a new file."""

    path: str
    mtime_ns: int
    size: int
    expected_channels: int | None

    @classmethod
    def of(cls, path: str | Path, expected_channels: int | None = None) -> ClipRef:
        s = os.stat(path)
        return cls(str(path), s.st_mtime_ns, s.st_size, expected_channels)


def _display_key(d: Display) -> tuple:
    return (d.fs, d.point_band_hz, d.butter_n, d.padlen, d.survey_columns, d.survey_clip_sigma,
            d.survey_band_passed, d.view_y_percentile)


def _frozen(x: np.ndarray) -> np.ndarray:
    x.setflags(write=False)
    return x


@st.cache_resource(max_entries=4, show_spinner=False)
def clip_data(ref: ClipRef) -> tuple[np.ndarray, int]:
    """The clip's samples (read-only) and rate."""
    x, fs = load_clip(ref.path, ref.expected_channels)
    return _frozen(x), fs


@st.cache_resource(max_entries=2, show_spinner=False)
def _band_passed(ref: ClipRef, key: tuple, _d: Display) -> np.ndarray:
    x, fs = clip_data(ref)
    return _frozen(np.ascontiguousarray(band_pass(x, fs, _d)))


def trace(ref: ClipRef, d: Display, filtered: bool) -> np.ndarray:
    """The raw clip, or the whole clip through the point band-pass."""
    return _band_passed(ref, _display_key(d), d) if filtered else clip_data(ref)[0]


@st.cache_data(max_entries=16, show_spinner=False)
def _y_ref(ref: ClipRef, filtered: bool, key: tuple, _d: Display) -> np.ndarray:
    return y_reference(trace(ref, _d, filtered), _d.view_y_percentile)


def y_ref(ref: ClipRef, d: Display, filtered: bool) -> np.ndarray:
    """Per channel, the fixed view half-height of that trace."""
    return _y_ref(ref, filtered, _display_key(d), d)


@st.cache_data(max_entries=16, show_spinner=False)
def _noise(ref: ClipRef, filtered: bool, key: tuple, _d: Display) -> np.ndarray:
    return robust_sigma(trace(ref, _d, filtered))


def noise(ref: ClipRef, d: Display, filtered: bool) -> np.ndarray:
    """Per channel, the robust noise of that trace over the whole clip."""
    return _noise(ref, filtered, _display_key(d), d)


@st.cache_data(max_entries=8, show_spinner=False)
def _survey(ref: ClipRef, key: tuple, _d: Display) -> dict:
    return survey_envelope(trace(ref, _d, _d.survey_band_passed), _d.survey_columns,
                           _d.survey_clip_sigma)


def survey_env(ref: ClipRef, d: Display) -> dict:
    """The survey envelope of every channel, band-passed when the settings say so."""
    return _survey(ref, _display_key(d), d)


def _panel_key(p: SpectrogramSettings, span_db: float, below_db: float) -> tuple:
    return (p.fs, p.nperseg, p.noverlap, p.fmin_hz, p.fmax_hz, tuple(p.ticks_hz), span_db,
            below_db)


@st.cache_resource(max_entries=48, show_spinner=False)
def _spectrogram(ref: ClipRef, channel: int, key: tuple, _p: SpectrogramSettings,
                 span_db: float, below_db: float) -> tuple:
    x, fs = clip_data(ref)
    t, f, db = clip_spectrogram(x[:, channel], fs, _p)
    return _frozen(t), _frozen(f), _frozen(db), colour_limits(db, span_db, below_db)


def spectrogram(ref: ClipRef, channel: int, panel: SpectrogramSettings, d: Display,
                span_db: float | None = None,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """(times, freqs, dB, colour limits) of one channel's panel over the whole clip. `span_db`
    replaces the display's colour span for this panel."""
    span = d.colour_span_db if span_db is None else float(span_db)
    key = _panel_key(panel, span, d.floor_below_median_db)
    return _spectrogram(ref, channel, key, panel, span, d.floor_below_median_db)


@st.cache_data(max_entries=8, show_spinner=False)
def _audio_ref(ref: ClipRef, budget_s: float) -> np.ndarray:
    x, fs = clip_data(ref)
    return audio_reference(x, fs, budget_s)


@st.cache_resource(max_entries=16, show_spinner=False)
def _audio(ref: ClipRef, channel: int, a: int, b: int, key: tuple, _d: Display) -> bytes:
    x, fs = clip_data(ref)
    level = float(_audio_ref(ref, _d.audio_clip_budget_s)[channel])
    return clip_audio(x, fs, _d, channel, a, b, level)


def audio(ref: ClipRef, d: Display, channel: int, a: int, b: int) -> bytes:
    """Samples [a, b) of one channel as WAV bytes, at that channel's whole-clip gain."""
    key = (d.fs, d.audio_rate, d.audio_clip_budget_s, d.audio_headroom, d.audio_fade_len)
    return _audio(ref, channel, a, b, key, d)


@st.cache_resource(max_entries=16, show_spinner=False)
def _spectrogram_png(ref: ClipRef, channel: int, key: tuple, _p: SpectrogramSettings,
                     span_db: float, below_db: float, lo_s: float, hi_s: float, width_px: int,
                     height_px: int, title: str) -> bytes | None:
    t, f, db, (bottom, top) = _spectrogram(ref, channel, key, _p, span_db, below_db)
    keep = (t >= lo_s) & (t <= hi_s)
    if keep.sum() < 2:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width_px / 100, height_px / 100), dpi=100)
    ax.pcolormesh(t[keep], f, db[:, keep], shading="nearest", cmap=SPECTROGRAM_SCHEME,
                  vmin=bottom, vmax=top)
    ax.set_yticks(list(_p.ticks_hz))
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylabel(title, fontsize=AXIS_FONT_PX)
    ax.tick_params(labelsize=AXIS_FONT_PX)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def spectrogram_png(ref: ClipRef, channel: int, panel: SpectrogramSettings, d: Display,
                    lo_s: float, hi_s: float, width_px: int, height_px: int,
                    title: str, span_db: float | None = None) -> bytes | None:
    """A spectrogram panel as a PNG, for views too long to draw as chart cells, `height_px` tall
    plus room for its axis labels. None when the view holds fewer than two columns."""
    span = d.colour_span_db if span_db is None else float(span_db)
    key = _panel_key(panel, span, d.floor_below_median_db)
    return _spectrogram_png(ref, channel, key, panel, span, d.floor_below_median_db,
                            round(lo_s, 6), round(hi_s, 6), width_px, height_px + PNG_AXIS_PX,
                            title)


# --------------------------------------------------------------------------------- chart layers

def nav_layer(lo: int, hi: int, fs: int, xs: alt.Scale, yr: tuple[float, float],
              max_cols: int, name: str = "goto") -> alt.Chart:
    """Transparent full-height columns across [lo, hi) whose click reports a time. At most
    `max_cols` of them, so a long view stays light."""
    m = max(1, min(hi - lo, int(max_cols)))
    edges = np.linspace(lo, hi, m + 1)
    cols = pd.DataFrame({"t": (edges[:-1] + edges[1:]) / 2 / fs - 0.5 / fs,
                         "a": (edges[:-1] - 0.5) / fs, "b": (edges[1:] - 0.5) / fs})
    goto = alt.selection_point(name=name, fields=["t"], on="click", clear=False)
    return alt.Chart(cols).mark_rect(opacity=0.001, cursor="pointer", tooltip=False).encode(
        x=alt.X("a:Q", scale=xs), x2="b:Q", y=alt.datum(yr[0]),
        y2=alt.datum(yr[1])).add_params(goto)


def spectrogram_layer(cells: pd.DataFrame, panel: SpectrogramSettings, f: np.ndarray,
                      xs: alt.Scale, span_db: float, title: str, width: int,
                      height: int) -> alt.Chart:
    """One spectrogram panel as chart cells. The y-axis spans exactly the bins drawn; a hovered
    cell shows its frequency."""
    y0, y1 = frequency_edges(f, panel)
    return alt.Chart(cells).mark_rect(clip=True).encode(
        x=alt.X("t0:Q", scale=xs, title=None), x2="t1:Q",
        y=alt.Y("f0:Q", scale=alt.Scale(domain=[y0, y1], nice=False),
                axis=alt.Axis(values=list(panel.ticks_hz), title=title)), y2="f1:Q",
        color=alt.Color("db:Q", scale=alt.Scale(scheme=SPECTROGRAM_SCHEME, domain=[0, span_db]),
                        legend=None),
        tooltip=[alt.Tooltip("hz:Q", title="Hz", format=".1f")]).properties(width=width,
                                                                            height=height)
