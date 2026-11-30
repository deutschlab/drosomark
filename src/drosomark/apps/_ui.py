"""Streamlit pieces shared by the apps: one message per event, cached clip data and chart layers.

Clip data is cached by path, modification time and size, so an edited file is read again. Large
arrays are cached as shared read-only objects rather than copied on every run.
"""
from __future__ import annotations

import html
import json
import math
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
    band_filter,
    band_pass,
    clarity_tail,
    clip_audio,
    clip_spectrogram,
    colour_limits,
    frequency_edges,
    robust_sigma,
    row_floor,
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
FOCUS_COLOUR = "#0072b2"      # the focus ring: 5.2:1 on white and 3.6:1 on the dark theme
PLAYHEAD = "playhead"         # the chart param the playhead line reads
PLAYHEAD_COLOUR = "#d62728"   # the playhead line
Y_AXIS_PX = 44                # the y-axis labels of every chart, so stacked panels line up
# Compact, so the marking view and its status line fit a 1366 x 657 window. Page text takes the
# theme's colour; only backgrounds are tinted, with a see-through grey that works on light and
# dark. The key hint inside a button keeps full contrast.
CSS = ("<style>[data-testid='stMainBlockContainer'], .block-container "
       "{padding: 2.6rem 1.2rem 2rem 1.2rem;}"
       # The header is kept shorter than the top padding, so it never covers the clip heading.
       " [data-testid='stHeader'] {height: 2.25rem; min-height: 2.25rem;}"
       " [data-testid='stToolbar'] {top: 0.1rem;}"
       " [data-testid='stMain'] [data-testid='stVerticalBlock'] {gap: 0.35rem;}"
       " [data-testid='stMain'] [data-testid='stHorizontalBlock'] {gap: 0.4rem;}"
       " [data-testid='stMain'] button {padding: 0.15rem 0.45rem; min-height: 2rem;}"
       " button p {font-size: 0.875rem; white-space: normal; overflow-wrap: anywhere;"
       " text-overflow: clip;}"
       f" button:focus-visible {{outline: 2px solid {FOCUS_COLOUR} !important;"
       " outline-offset: 2px !important;}"
       # Streamlit hides the input of a tick or a choice, so its label carries the focus ring.
       # A white band behind the ring keeps it at 3:1 or more on the dark sidebar too.
       " label:has(input[type='checkbox']:focus-visible),"
       f" label:has(input[type='radio']:focus-visible) {{outline: 2px solid {FOCUS_COLOUR};"
       " outline-offset: 2px; box-shadow: 0 0 0 6px #ffffff;}"
       " button kbd {opacity: 1 !important;}"
       " [data-testid='stMain'] h3 {font-size: 1.1rem; padding: 0;}"
       # A heading or status box has no paragraph margin for the page's -1rem to cancel.
       " [data-testid='stHeading'] [data-testid='stMarkdownContainer'],"
       " [data-testid='stMarkdownContainer']:has(> .status) {margin-bottom: 0;}"
       " [data-testid='stSidebarUserContent'] {padding-top: 0.5rem;}"
       " [data-testid='stSidebar'] [data-testid='stVerticalBlock'] {gap: 0.45rem;}"
       " .clarity {text-align: center; font-size: 1rem; margin-top: -0.45rem; line-height: 1.2;}"
       " .status {padding: 0.25rem 0.6rem; margin: 0; background: rgba(128, 128, 128, 0.12);"
       " font-size: 0.95rem;}"
       # The playhead's number box is moved by the page script, never by hand.
       f" .vega-bindings:has(input[name='{PLAYHEAD}']) {{display: none;}}</style>")
# Keys pause while a box, tick or choice has focus. A tick or a choice gives the focus back to
# the page once it has changed, so the keys work again without a click; a number box keeps it.
# Streamlit lets a shortcut with Alt through while a text box has focus, so such a key is
# stopped before it reaches Streamlit: the typed text stays and the clip does not change. Chart
# toolbars are kept out of the Tab order; the mouse still reaches them.
FOCUS_SCRIPT = """<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  if (w.__drosomarkFocus) { return; }
  w.__drosomarkFocus = true;
  const d = w.document;
  const isChoice = (t) => t && t.tagName === "INPUT"
    && (t.type === "checkbox" || t.type === "radio");
  const isTyping = (t) => t && !isChoice(t) && (t.tagName === "INPUT"
    || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable);
  w.addEventListener("keydown", (e) => {
    if (e.altKey && isTyping(e.composedPath ? e.composedPath()[0]
        : e.target)) { e.stopPropagation(); }
  }, true);
  const untab = () => d.querySelectorAll(
    "[data-testid='stElementToolbar'] button:not([tabindex='-1'])").forEach(
    (b) => b.setAttribute("tabindex", "-1"));
  new MutationObserver(untab).observe(d.body, {childList: true, subtree: true});
  untab();
  const release = () => { if (isChoice(d.activeElement)) { d.activeElement.blur(); } };
  let until = 0;
  // A tick or a choice is changed by a click on its label or by Space on it. Once it has
  // changed, and again when the redrawn page focuses it, the focus goes back to the page.
  const changed = () => { until = Date.now() + 1500; setTimeout(release, 50); };
  d.addEventListener("click", (e) => {
    const label = e.target.closest && e.target.closest("label");
    if (label && isChoice(label.querySelector("input"))) { changed(); }
  }, true);
  d.addEventListener("change", (e) => { if (isChoice(e.target)) { changed(); } }, true);
  d.addEventListener("focusin", (e) => {
    if (Date.now() < until && isChoice(e.target)) { setTimeout(release, 50); }
  }, true);
})();
</script>"""

# The playhead. Streamlit does not report a player's position to Python, so the browser moves
# the line: each chart that draws it holds a `playhead` param bound to a hidden number box, and
# this script writes the clip time of the last player started into every such box. The chart
# places the line on its own x scale, so it lines up with the trace at any width.
PLAYHEAD_SCRIPT = """<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  w.__drosomarkPlayers = __PLAYERS__;
  if (w.__drosomarkPlayhead) { return; }
  w.__drosomarkPlayhead = true;
  const d = w.document;
  let active = null;
  const pick = (e) => { if (e.target && e.target.tagName === "AUDIO") { active = e.target; } };
  d.addEventListener("play", pick, true);
  d.addEventListener("seeking", pick, true);
  const offset = (au) => {
    for (const [key, s] of Object.entries(w.__drosomarkPlayers)) {
      const box = d.querySelector(".st-key-" + key);
      if (box && box.contains(au)) { return s; }
    }
    return null;
  };
  const tick = () => {
    let t = -1;
    if (active && active.isConnected && !active.ended
        && (!active.paused || active.currentTime > 0)) {
      const s = offset(active);
      if (s !== null) { t = s + active.currentTime; }
    }
    const v = String(t);
    d.querySelectorAll(".vega-bindings input[name='__NAME__']").forEach((box) => {
      if (box.value !== v) {
        box.value = v;
        box.dispatchEvent(new Event("input", {bubbles: true}));
      }
    });
    w.requestAnimationFrame(tick);
  };
  w.requestAnimationFrame(tick);
})();
</script>""".replace("__NAME__", PLAYHEAD)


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
    """Set `st.session_state[key]` from a button callback. Callbacks run before the page is drawn,
    so they may set a widget's state."""
    st.session_state[key] = value


def sentence(text: object) -> str:
    """`text` ending in a full stop, so the next sentence can follow it."""
    out = str(text).rstrip()
    return out if out.endswith((".", "!", "?")) else out + "."


TOP_SCRIPT = """<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  const key = %s;
  if (w.__drosomarkClip === key) { return; }
  const first = w.__drosomarkClip === undefined;
  w.__drosomarkClip = key;
  if (first) { return; }
  const d = w.document;
  for (const s of ["[data-testid='stMain']", "[data-testid='stAppViewContainer']",
                   "section.main"]) {
    const el = d.querySelector(s);
    if (el) { el.scrollTop = 0; }
  }
  w.scrollTo(0, 0);
})();
</script>"""


def scroll_to_top_on(key: str) -> None:
    """Scroll the main pane to the top when `key` (the clip shown) differs from the last run's,
    so a new clip opens at its heading, not at the old scroll position."""
    st.html(TOP_SCRIPT % json.dumps(str(key)), unsafe_allow_javascript=True, width="content")


def page_setup(title: str) -> None:
    """The page title, the compact style and the script that hands focus back to the page."""
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.html(FOCUS_SCRIPT, unsafe_allow_javascript=True, width="content")


def chart_width(cfg) -> int | None:
    """`display.chart_width_px`: None makes the charts fill the page's width."""
    w = cfg["display"]["chart_width_px"]
    return None if w is None else int(w)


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


def y_axis(title: str | None, **kw) -> alt.Axis:
    """A y-axis whose labels take `Y_AXIS_PX`, so stacked panels start at the same x."""
    return alt.Axis(title=title, minExtent=Y_AXIS_PX, maxExtent=Y_AXIS_PX, **kw)


def audio_player(data: bytes, label: str) -> None:
    """An audio player; `label` names it for a screen reader."""
    st.audio(data, format="audio/wav", alt=label)


def tracked_player(data: bytes, label: str, key: str, start_s: float) -> None:
    """An audio player whose position the playhead follows. `start_s` is the clip time of the
    audio's first sample. Call `playhead_script` once per run with every such player."""
    with st.container(key=key):
        audio_player(data, label)


def playhead_script(players: dict[str, float]) -> None:
    """The script that moves the playhead, given each tracked player's key and `start_s`."""
    st.html(PLAYHEAD_SCRIPT.replace("__PLAYERS__", json.dumps(players)),
            unsafe_allow_javascript=True, width="content")


def playhead_layer(xs: alt.Scale, yr: tuple[float, float]) -> alt.Chart:
    """A vertical line at the playhead's clip time, hidden while no player has a position."""
    p = alt.param(name=PLAYHEAD, value=-1.0, bind=alt.binding(input="number", name=PLAYHEAD))
    return (alt.Chart(alt.Data(values=[{}]))
            .transform_calculate(t=PLAYHEAD)
            .transform_filter(f"{PLAYHEAD} >= 0")
            .mark_rule(color=PLAYHEAD_COLOUR, strokeWidth=2, clip=True, tooltip=False)
            .encode(x=alt.X("t:Q", scale=xs), y=alt.datum(yr[0]), y2=alt.datum(yr[1]))
            .add_params(p))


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


@st.cache_resource(max_entries=2, show_spinner=False)
def _band_filtered(ref: ClipRef, band_hz: tuple[float, float], order: int) -> np.ndarray:
    x, fs = clip_data(ref)
    return _frozen(np.ascontiguousarray(band_filter(x, fs, band_hz, order)))


def band_trace(ref: ClipRef, band_hz: tuple[float, float], order: int) -> np.ndarray:
    """The whole clip through a zero-phase band-pass of `band_hz` (read-only, cached)."""
    return _band_filtered(ref, (float(band_hz[0]), float(band_hz[1])), int(order))


@st.cache_data(max_entries=16, show_spinner=False)
def band_y_ref(ref: ClipRef, band_hz: tuple[float, float], order: int,
               percentile: float) -> np.ndarray:
    """Per channel, the fixed view half-height of `band_trace`."""
    return y_reference(band_trace(ref, band_hz, order), percentile)


@st.cache_data(max_entries=16, show_spinner=False)
def band_noise(ref: ClipRef, band_hz: tuple[float, float], order: int) -> np.ndarray:
    """Per channel, the robust noise of `band_trace` over the whole clip."""
    return robust_sigma(band_trace(ref, band_hz, order))


@st.cache_resource(max_entries=8, show_spinner=False)
def _tail(ref: ClipRef, key: tuple, frac: float, _x: np.ndarray, _noise: np.ndarray) -> tuple:
    return tuple(_frozen(t) for t in clarity_tail(_x, _noise, frac))


def own_tail(ref: ClipRef, key: tuple, x: np.ndarray, noise: np.ndarray, frac: float) -> tuple:
    """Per channel, the top `frac` (marking.clarity_tail_frac) of |x| / noise, sorted (cached by
    `key`, which names the trace). A view so short that its point lies below that share is read
    against Gaussian noise instead."""
    return _tail(ref, key, float(frac), x, noise)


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


def _panel_key(p: SpectrogramSettings, span_db: float, below_db: float, reference: str,
               row_pct: float) -> tuple:
    return (p.fs, p.nperseg, p.noverlap, p.fmin_hz, p.fmax_hz, tuple(p.ticks_hz), span_db,
            below_db, reference, row_pct)


@st.cache_resource(max_entries=48, show_spinner=False)
def _spectrogram(ref: ClipRef, channel: int, key: tuple, _p: SpectrogramSettings,
                 span_db: float, below_db: float, reference: str, row_pct: float) -> tuple:
    x, fs = clip_data(ref)
    t, f, db = clip_spectrogram(x[:, channel], fs, _p)
    if reference == "row_floor":
        db = row_floor(db, row_pct)
    return _frozen(t), _frozen(f), _frozen(db), colour_limits(db, span_db, below_db)


def spectrogram(ref: ClipRef, channel: int, panel: SpectrogramSettings, d: Display,
                span_db: float | None = None,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """(times, freqs, dB, colour limits) of one channel's panel over the whole clip, each row
    taken against its own floor when `d.colour_reference` is `row_floor`. `span_db` replaces the
    display's colour span for this panel."""
    span = d.colour_span_db if span_db is None else float(span_db)
    args = (span, d.floor_below_median_db, d.colour_reference, d.row_floor_percentile)
    return _spectrogram(ref, channel, _panel_key(panel, *args), panel, *args)


def colour_note(d: Display) -> str:
    """What spectrogram black means under the display's colour reference."""
    if d.colour_reference == "row_floor":
        return (f"Spectrogram rows are each read against their own {d.row_floor_percentile:g}th "
                f"percentile; black is {d.floor_below_median_db:g} dB or more below the median "
                "of that.")
    return (f"Spectrogram black is {d.floor_below_median_db:g} dB or more below this clip's "
            "median; in a narrow view plain noise has scattered black cells too.")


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
                      xs: alt.Scale, span_db: float, title: str, width: int | None,
                      height: int) -> alt.Chart:
    """One spectrogram panel as chart cells. The y-axis spans exactly the bins drawn; a hovered
    cell shows its frequency."""
    y0, y1 = frequency_edges(f, panel)
    # Times stay float64 to line up with the trace; the rest is sent at float32 to halve it.
    cells = cells.astype({k: np.float32 for k in ("f0", "f1", "hz", "db")})
    return alt.Chart(cells).mark_rect(clip=True).encode(
        # The waveform above carries the time labels; a panel keeps only the grid.
        x=alt.X("t0:Q", scale=xs, title=None, axis=alt.Axis(labels=False, ticks=False)),
        x2="t1:Q",
        y=alt.Y("f0:Q", scale=alt.Scale(domain=[y0, y1], nice=False),
                axis=y_axis(title, values=list(panel.ticks_hz))), y2="f1:Q",
        color=alt.Color("db:Q", scale=alt.Scale(scheme=SPECTROGRAM_SCHEME, domain=[0, span_db]),
                        legend=None),
        tooltip=[alt.Tooltip("hz:Q", title="Hz", format=".1f")]).properties(
        height=height, **({} if width is None else {"width": width}))


def edge_layers(lo: int, hi: int, n: int, edge: int, xs: alt.Scale,
                yr: tuple[float, float]) -> list[alt.Chart]:
    """Grey shading over the first and last `edge` samples of the clip where the view [lo, hi)
    reaches them: the band-passed trace there rests on the filter's padding."""
    spans = [(a, b) for a, b in ((0, edge), (n - edge, n)) if edge > 0 and b > lo and a < hi]
    if not spans:
        return []
    frame = pd.DataFrame([(max(a, lo) - 0.5, min(b, hi) - 0.5) for a, b in spans],
                         columns=["a", "b"])
    return [alt.Chart(frame).mark_rect(color=GREY, opacity=0.25, tooltip=False).encode(
        x=alt.X("a:Q", scale=xs), x2="b:Q", y=alt.datum(yr[0]), y2=alt.datum(yr[1]))]


def spectrogram_blank(n: int, panel: SpectrogramSettings) -> tuple[int, int]:
    """(samples at the start, samples at the end) of a clip of `n` samples that no cell of the
    panel covers: the first column sits at nperseg / 2 and the last where the last whole window
    ends, each cell reaching half a hop either side."""
    step = panel.nperseg - panel.noverlap
    if n < panel.nperseg:
        return n, n
    last = (n - panel.nperseg) // step * step + panel.nperseg / 2
    return (max(0, math.floor(panel.nperseg / 2 - step / 2)),
            max(0, math.ceil(n - (last + step / 2))))


def edge_note(lo: int, hi: int, n: int, fs: int, settle: int | None,
              panels: list[SpectrogramSettings]) -> str:
    """What the view shows near the clip's ends, or "" when it is clear of them."""
    out = []
    if settle and (lo < settle or hi > n - settle):
        out.append(f"Shaded grey: the first and last {1000 * settle / fs:.0f} ms of the clip, "
                   "where the band-passed trace still holds some of the filter's start-up: "
                   "the padding at each end shortens it but does not remove it.")
    if panels:
        blanks = [spectrogram_blank(n, p) for p in panels]
        head, tail = max(b[0] for b in blanks), max(b[1] for b in blanks)
        if lo < head or hi > n - tail:
            out.append(f"The spectrogram is blank for the first {1000 * head / fs:.1f} ms and "
                       f"the last {1000 * tail / fs:.1f} ms of the clip, where no whole window "
                       "fits.")
    return " ".join(out)


def pool_note(lo: int, hi: int, panels: list[SpectrogramSettings], max_cells: int) -> str:
    """How many transform columns each drawn spectrogram column holds when the view is pooled
    (`spectrogram_cells` with `max_cells`), or "" when none is."""
    out = []
    for p in panels:
        step = p.nperseg - p.noverlap
        cols = -(-(hi - lo) // step) + 1
        if cols * p.n_bins > max_cells:
            out.append(-(-cols // max(1, max_cells // p.n_bins)))
    if not out:
        return ""
    return (f"Each spectrogram column drawn is the loudest of about {max(out)} columns, so a "
            "short event keeps its level.")


# Around every view chart; set, so the page does not add its own 20 px under each panel.
CHART_PADDING = {"left": 4, "right": 4, "top": 4, "bottom": 2}


def sized(cfg, height: int) -> dict:
    """Chart properties: `height`, tight padding, and the fixed width when
    `display.chart_width_px` sets one."""
    out = {"height": int(height), "padding": CHART_PADDING}
    w = chart_width(cfg)
    return out if w is None else {**out, "width": w}


def draw_width(cfg) -> str:
    """How `st.altair_chart` sizes a chart: the page's width, or the chart's own."""
    return "stretch" if chart_width(cfg) is None else "content"


def columns_budget(cfg, d: Display) -> int:
    """About how many columns a chart is across: its fixed width, or `survey.columns`."""
    return chart_width(cfg) or int(d.survey_columns)


def click_layer(name: str, lo: int, hi: int, fs: int, xs: alt.Scale,
                yr: tuple[float, float]) -> alt.Chart:
    """Transparent click columns over a panel, one per sample of [lo, hi).

    Each holds its sample index `n` and spans (n - 0.5) / fs to (n + 0.5) / fs, as
    `click_columns` lays them out, so a click lands on the sample under it. The browser makes the
    columns, so none is sent. The selection toggles, so two clicks merged into one event both
    arrive."""
    pick = alt.selection_point(name=name, fields=["n"], on="click", clear=False, toggle="true")
    return alt.Chart(alt.sequence(int(lo), int(hi), as_="n")).transform_calculate(
        t=f"(datum.n - 0.5) / {int(fs)}", t2=f"(datum.n + 0.5) / {int(fs)}").mark_rect(
        opacity=0.001, cursor="crosshair", tooltip=False).encode(
        x=alt.X("t:Q", scale=xs), x2="t2:Q", y=alt.datum(yr[0]),
        y2=alt.datum(yr[1])).add_params(pick)
