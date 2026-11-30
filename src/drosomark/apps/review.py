"""The proposal-review app: decide each candidate clip from a detector's proposals, then
spot-check the decisions.

Start it with Streamlit::

    streamlit run <path of this file> -- --dir <folder> --reviewer <id> [--config <file.yaml>]

Without --config, `<folder>/config.yaml` is used when it exists, else the packaged defaults.
From Python, `main(argv)` draws the page inside a Streamlit script run.

The folder holds `clips/`, `candidates.csv` and `proposals/<key>_proposals.csv` (see
`drosomark.protocol.review.candidates`). Decisions, verdicts and the marks they write go to
`review/` (see `drosomark.protocol.review.ledger`), saved as you go.

Two modes:

- Review pile: every candidate in one seeded order, the proposals drawn. Fix the marks, then
  Accept (the marks on screen are written; a class with none is recorded as checked and
  absent), Reject (no song; the clip trains as a negative example) or Uncertain (left out).
- Spot-check: decided clips again, in rounds, each with a fixed seeded random order. A group's
  clips are shown once every clip of it is decided, and each group is judged at fixed
  checkpoints (see `drosomark.protocol.review.audit`). A verdict that finds the clip wrong keeps
  it out of training until its marks change, or a later round finds it good. A skip leaves the
  clip training as it was decided.

The screen shows each clip by a short seeded key, never its name, and never a column listed in
`audit.blind_columns`.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

import drosomark
from drosomark.apps import _ui
from drosomark.apps._ui import ClipRef, flash, set_state, state
from drosomark.apps.keys import ALT_NOTE, REVIEW_KEYS, hotkey_problem, letters
from drosomark.apps.mark import (
    DASHES,
    TOOLBAR_ROW_MAX,
    channel_names,
    clarity_in_view,
    clarity_text,
    neighbour_mark,
    resolve_path,
    when,
)
from drosomark.cli import (
    ANSWERS_FILE,
    CLIPS_DIR,
    PRACTICE_MARKER,
    Refused,
    clip_files,
    config_path,
    unknown_id,
)
from drosomark.config import Config, load_config
from drosomark.display import (
    MIN_BINS,
    Display,
    ReviewSettings,
    SpectrogramSettings,
    band_envelope,
    constant_runs,
    context_bounds,
    coverage,
    crest_reading,
    crest_window,
    frequency_edges,
    prominence,
    resolve_display,
    resolve_review,
    spectrogram_cells,
    step_centre,
    trace_frame,
    window_bounds,
)
from drosomark.protocol import marks as mk
from drosomark.protocol.convention import NO_CONVENTION, ConventionError, stamp_from_config
from drosomark.protocol.names import check_annotator_id
from drosomark.protocol.provenance import (
    DEFAULT_LIBRARIES,
    ToolMismatch,
    check_pinned_tool,
    combined_sha256,
    format_line,
    resolved_config_sha256,
    session_fields,
    tool_hashes,
)
from drosomark.protocol.review import editing as ed
from drosomark.protocol.review.audit import (
    Stratum,
    open_group_lines,
    report_lines,
    wrong_clip_seconds,
)
from drosomark.protocol.review.candidates import (
    CANDIDATES_FILE,
    PROPOSALS_DIR,
    keys_matching,
    read_proposals,
    screen_key,
    seeded_order,
)
from drosomark.protocol.review.ledger import (
    DecisionConflict,
    file_stamp,
    last_own_id,
    last_row_id,
    read_decisions,
    read_verdicts,
    record_decision,
    reopen,
    undo_last_decision,
)
from drosomark.protocol.review.pointer import floor_trace, pointer_settings, unmarked_stretches
from drosomark.protocol.review.project import ReviewProject, ReviewState
from drosomark.protocol.review.training import STATUS_WORDS
from drosomark.protocol.review.vocabulary import (
    ACCEPT,
    GOOD,
    REJECT,
    SKIP,
    UNCERTAIN,
    Decision,
    decision_from,
    join,
    verdict_help,
    verdict_vocabulary,
    verdicts_for,
)
from drosomark.readers import import_readers, load_clip, registered_extensions
from drosomark.schema import LabelClass, LabelSchema

SCRIPT = Path(__file__).resolve()
APP_LIBRARIES = ("streamlit", "altair")
PILE, SPOT = "pile", "spot"
MODE_LABELS = {PILE: "Review pile", SPOT: "Spot-check"}
MOVE = ":move"          # the view mode that only moves the view; no class name holds a colon
URL_MOVE = "move"

KEYS = REVIEW_KEYS
# Verdict buttons take these keys in order; any beyond them have no key.
VERDICT_KEYS = "1234567890"
EDITS_NOTE = ("Edits stay in this tab until you decide: nothing is saved before Accept, and "
              "closing the tab or reloading loses them.")
KEYS_PAUSE = ("Keys pause while you type in a box. Click an empty part of the page (not the view) "
              "to use them again; a tick or a choice gives them back by itself.")
PENDING_DASH = [3, 3]
ASK_COLOUR = "#e69f00"    # the status line's edge while a press waits for a second one
ENVELOPE_HEIGHT_PX = 70   # the envelope and pointer panels under the view
ADDED_GLYPH, DROPPED_GLYPH = "+", "×"


class LaunchRefused(Exception):
    """The tool cannot start on this setup. The message says what to fix."""


# --------------------------------------------------------------------------------- setup

@dataclass(frozen=True)
class Setup:
    """Everything a run needs that does not depend on the clip on screen."""

    cfg: Config
    root: Path
    reviewer: str
    project: ReviewProject
    order: list[str]
    stamp_version: str
    stamp_sha: str
    convention_problem: str
    practice: bool

    @property
    def schema(self) -> LabelSchema:
        return self.cfg.schema

    @property
    def paths(self):
        return self.project.paths

    @property
    def review_seed(self) -> int:
        return int(self.cfg["audit"]["review_seed"])

    @property
    def audit_seed(self) -> int:
        return int(self.cfg["audit"]["seed"])

    def key(self, clip_key: str) -> str:
        """The key the review pile shows."""
        return screen_key(clip_key, self.review_seed)


@dataclass(frozen=True)
class Clip:
    """The clip on screen."""

    key: str
    sk: str
    ref: ClipRef
    x: np.ndarray
    fs: int
    d: Display
    r: ReviewSettings
    names: tuple[str, ...]

    @property
    def n(self) -> int:
        return self.x.shape[0]

    @property
    def n_ch(self) -> int:
        return self.x.shape[1]

    @property
    def dur(self) -> float:
        return self.n / self.fs


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise LaunchRefused(f"{message}. Start it as: streamlit run {SCRIPT.name} -- --dir "
                            "<folder> --reviewer <id> [--config <settings.yaml>]")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """`--dir`, `--reviewer` and the optional `--config`, refused as LaunchRefused."""
    ap = _Parser(prog="drosomark review", description="Review a detector's proposals.")
    ap.add_argument("--dir", type=Path, required=True,
                    help="the folder holding clips/, candidates.csv and proposals/")
    ap.add_argument("--reviewer", required=True, help="your id, one of assignment.annotators")
    ap.add_argument("--config", type=Path, default=None, help="the project settings file")
    return ap.parse_args(sys.argv[1:] if argv is None else argv)


def app_letters() -> dict[str, str]:
    """The single letters the app binds, and what each does."""
    return letters(KEYS)


def check_hotkeys(schema: LabelSchema) -> None:
    """Refuse a class hotkey that this app or Streamlit already uses."""
    problem = hotkey_problem(schema, ("review",))
    if problem is not None:
        raise LaunchRefused(problem)


def launch(argv: list[str] | None) -> Setup:
    """Every check made before a clip is shown, or LaunchRefused saying what to fix."""
    args = parse_args(argv)
    root = Path(args.dir).expanduser()
    if not root.is_dir():
        raise LaunchRefused(f"{root} is not a folder. --dir is the folder holding {CLIPS_DIR}/, "
                            f"{CANDIDATES_FILE} and {PROPOSALS_DIR}/.")
    source = config_path(None if args.config is None else str(args.config), root)
    try:
        cfg = load_config(source)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        where = source if source is not None else "the packaged defaults"
        raise LaunchRefused(f"the settings in {where} cannot be used: {exc}") from None
    check_hotkeys(cfg.schema)
    try:
        import_readers(cfg["readers"], None if cfg.source is None else cfg.source.parent)
    except ValueError as exc:
        raise LaunchRefused(str(exc)) from None
    try:
        verdict_vocabulary(cfg.schema)
    except ValueError as exc:
        raise LaunchRefused(str(exc)) from None
    try:
        clips = clip_files(root)
    except Refused as exc:
        raise LaunchRefused(f"{_ui.sentence(scrub_clip_names(str(exc), root))} Run `drosomark "
                            "audit-report --dir` on this folder to see the file named.") from None
    if not clips:
        raise LaunchRefused(f"{root / CLIPS_DIR} holds no clip file. Clips are files ending in "
                            f"{', '.join(registered_extensions())}.")
    try:
        reviewer = check_annotator_id(args.reviewer)
    except ValueError as exc:
        raise LaunchRefused(f"{_ui.sentence(exc)} Check --reviewer.") from None
    roster = cfg["assignment"]["annotators"]
    if not roster:
        raise LaunchRefused("the settings list no reviewers. List the ids allowed to review "
                            "under assignment.annotators.")
    if reviewer not in roster:
        raise LaunchRefused(unknown_id("reviewer", reviewer, roster))
    try:
        project = ReviewProject.open(cfg, root, clips)
    except (OSError, ValueError) as exc:
        raise LaunchRefused(scrub_clip_names(str(exc), root)) from None
    if not project.cands.keys:
        raise LaunchRefused(f"{root / CANDIDATES_FILE} lists no clip, so there is nothing to "
                            "review.")
    problem = ""
    try:
        stamp = stamp_from_config(cfg)
    except ConventionError as exc:
        # Recorded, not fatal: a decision is still worth saving, with an empty convention stamp
        # and the reason in the tool log and on screen.
        stamp, problem = NO_CONVENTION, str(exc)
    manifest = cfg["marking"]["tool_manifest"]
    if manifest is not None:
        try:
            check_pinned_tool(resolve_path(cfg, manifest, root))
        except (ToolMismatch, ValueError, OSError) as exc:
            raise LaunchRefused(str(exc)) from None
    try:
        project.paths.make()
    except OSError as exc:
        raise LaunchRefused(f"cannot make {project.paths.folder} for the decisions: {exc}. Check "
                            "that --dir is a folder you can write to.") from None
    return Setup(cfg=cfg, root=root, reviewer=reviewer, project=project,
                 order=seeded_order(project.cands.keys, int(cfg["audit"]["review_seed"])),
                 stamp_version=stamp.version, stamp_sha=stamp.sha256, convention_problem=problem,
                 practice=(root / PRACTICE_MARKER).is_file())


def _refusal_page(exc: Exception) -> None:
    st.subheader("drosomark: review")
    st.error(f"This tool will not start: {exc}")
    st.caption(f"The folder given with --dir holds {CLIPS_DIR}/ (one file per clip), "
               f"{CANDIDATES_FILE} (a clip_key column) and {PROPOSALS_DIR}/ (one "
               "<clip_key>_proposals.csv per clip). If the fix is in a file, reload this page. If "
               "it is --dir or --reviewer, stop the tool (Ctrl+C) and start it again.")


def _quoted(text: str) -> str:
    return quote(text, safe="/\\:") or "none"


def _log_session(setup: Setup) -> None:
    """Write a session line to the tool log whenever the code, settings or convention differ
    from the last line this session wrote. A convention that cannot be used is named, with why."""
    cfg_sha = resolved_config_sha256(setup.cfg.raw)
    tool_sha = combined_sha256(tool_hashes())
    key = (tool_sha, setup.stamp_sha, cfg_sha, setup.reviewer, setup.convention_problem)
    if st.session_state.get("_logged") == key:
        return
    stamp = replace(NO_CONVENTION, version=setup.stamp_version, sha256=setup.stamp_sha)
    try:
        fields = session_fields("review", setup.reviewer, stamp,
                                libraries=DEFAULT_LIBRARIES + APP_LIBRARIES)
        fields["config_sha256"] = cfg_sha or "none"
        fields["project"] = _quoted(str(setup.root.resolve()))
        fields["convention_problem"] = _quoted(setup.convention_problem)
        with setup.paths.log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(format_line(fields))
    except OSError as exc:
        st.error(f"Cannot write in {setup.paths.folder}: {exc}. The folder must be writable "
                 "before any decision is saved.")
        st.stop()
    st.session_state["_logged"] = key
    st.session_state["_tool_sha"] = tool_sha
    st.session_state["_config_sha"] = cfg_sha or ""


def _stamp_fields(setup: Setup, seed: int) -> dict[str, object]:
    """The provenance every decision and verdict row carries."""
    return {"reviewer": setup.reviewer, "seed": seed,
            "config_sha256": st.session_state.get("_config_sha", ""),
            "convention_version": setup.stamp_version, "convention_sha256": setup.stamp_sha,
            "tool_version": drosomark.__version__,
            "tool_sha256": st.session_state.get("_tool_sha", ""), "ui_session": _ui_session()}


def _ui_session() -> str:
    """One id per browser session, so drift within a sitting can be measured."""
    return st.session_state.setdefault("_ui_session",
                                       datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))


def scrub_clip_names(text: str, root: Path) -> str:
    """`text` with the name and path of every file in the clips folder, and every clip key in
    `candidates.csv`, replaced by words, for a refusal shown before the clips are known."""
    try:
        files = sorted((root / CLIPS_DIR).iterdir(), key=lambda p: len(str(p)), reverse=True)
    except OSError:
        files = []
    try:
        listed = pd.read_csv(root / CANDIDATES_FILE, dtype=str, keep_default_na=False,
                             usecols=["clip_key"])["clip_key"].tolist()
    except (OSError, ValueError):
        listed = []
    for p in files:
        text = text.replace(str(p), "a clip file")
    for p in sorted(files, key=lambda p: len(p.name), reverse=True):
        text = _replace_name(text, p.name, "a clip file")
    for name in sorted({p.stem for p in files} | set(listed), key=len, reverse=True):
        if name.strip():
            text = _replace_name(text, name, "a clip")
    return text


def _replace_name(text: str, name: str, by: str) -> str:
    """`text` with `name` replaced wherever no letter or digit touches it, so a name inside a
    file name such as `<key>_annotations.csv` goes too. Callers replace longer names first."""
    return re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", by, text)


def safe(setup: Setup, text: object) -> str:
    """`text` with every clip's name replaced by its on-screen key, and clip paths by words, so
    an error message never shows what the key hides."""
    out = str(text)
    for p in setup.project.clip_paths.values():
        if str(p) in out:
            out = out.replace(str(p), "the clip file")
    if any(k in out for k in setup.project.cands.keys):
        for k in sorted(setup.project.cands.keys, key=len, reverse=True):
            out = _replace_name(out, k, f"clip {setup.key(k)}")
    return out


# --------------------------------------------------------------------------------- clips

def _load_clip(setup: Setup, clip_key: str) -> Clip | str:
    """The clip, or why it cannot be shown (in words that do not name it)."""
    path = setup.project.clip_paths[clip_key]
    sk = setup.key(clip_key)
    try:
        ref = ClipRef.of(path, setup.cfg.n_channels)
        x, fs = _ui.clip_data(ref)
        d = resolve_display(setup.cfg, fs)
        r = resolve_review(setup.cfg, fs)
    except (OSError, ValueError, ImportError) as exc:
        return f"Clip {sk} cannot be shown: {safe(setup, exc)}"
    names = channel_names(setup.cfg, x.shape[1])
    if len(names) != x.shape[1]:
        return (f"Clip {sk} has {x.shape[1]} channels but the settings name {len(names)}. Set "
                "channels.count and channels.names to match the recordings.")
    ch = setup.project.cands.channel_of(clip_key)
    if ch is not None and ch >= x.shape[1]:
        return (f"Clip {sk}: {CANDIDATES_FILE} gives channel {ch}, but the clip has "
                f"{x.shape[1]} channels (0 to {x.shape[1] - 1}). Fix the channel column.")
    return Clip(key=clip_key, sk=sk, ref=ref, x=x, fs=fs, d=d, r=r, names=names)


def _proposals(setup: Setup, c: Clip) -> mk.Marks | str:
    ch = setup.project.cands.channel_of(c.key)
    try:
        return read_proposals(setup.paths.proposals(c.key), setup.schema, c.fs, c.n, c.n_ch,
                              default_channel=ch or 0, where=f"the proposals of clip {c.sk}")
    except (OSError, ValueError) as exc:
        return safe(setup, exc)


def marks_from_frame(df: pd.DataFrame, fs: int, schema: LabelSchema, n_channels: int) -> mk.Marks:
    """Marks from rows `name,start_seconds,stop_seconds,channel`, as a marks file holds them."""
    out = mk.Marks(fs=fs, schema=schema, n_channels=n_channels)
    for row in df.itertuples(index=False):
        name = str(row.name)
        a = mk.seconds_to_sample(row.start_seconds, fs)
        if schema.get(name).kind == "point":
            out.add_point(name, a, int(row.channel))
        else:
            out.add_interval(name, a, mk.seconds_to_sample(row.stop_seconds, fs), int(row.channel))
    return out


def _saved_marks(setup: Setup, c: Clip) -> mk.Marks:
    path = setup.paths.annotation(c.key)
    if not path.is_file():
        return ed.empty_like(setup.schema, c.fs, c.n_ch)
    return mk.read_marks(path, c.fs, setup.schema, c.n_ch, n_samples=c.n)


def _editor(setup: Setup, c: Clip, props: mk.Marks, live: pd.Series | None) -> dict:
    """The clip's editor: the working marks, the proposals, the undo stack and any pending click.

    Rebuilt whenever the clip's live decision changes. A decided clip shows the marks it was saved
    with; an undecided one the proposals, or the saved marks when it was just reopened.
    """
    basis = "" if live is None else str(live["decision_id"])
    store = state("editors", {})
    cur = store.get(c.key)
    if cur is not None and cur["basis"] == basis:
        return cur
    restore = state("restore", {}).pop(c.key, None)
    if live is not None and str(live["decision"]) != UNCERTAIN:
        work = _saved_marks(setup, c)
    elif restore is not None:
        try:
            work = marks_from_frame(restore, c.fs, setup.schema, c.n_ch)
        except (ValueError, KeyError):
            work = ed.copy_marks(props)
    else:
        work = ed.copy_marks(props)
    # Stamped now, so a decision records the proposals this editor was built from, not a file
    # rewritten since.
    cur = {"work": work, "props": props, "undo": [], "pending": None, "basis": basis,
           "restored": restore is not None, "stamps": setup.project.decision_stamps(c.key)}
    store[c.key] = cur
    return cur


def _drop_editor(clip_key: str) -> None:
    state("editors", {}).pop(clip_key, None)
    state("ask_reject", {}).pop(clip_key, None)
    state("ask_accept", {}).pop(clip_key, None)
    state("ask_change", {}).pop(clip_key, None)


# --------------------------------------------------------------------------------- small helpers

def _digits(fs: int) -> int:
    return max(4, math.ceil(math.log10(fs)))


def _t(n: float, fs: int) -> str:
    return f"{n / fs:.{_digits(fs)}f}"


def _span_label(s: float) -> str:
    return f"{s * 1000:g} ms" if s < 1 else f"{s:g} s"


def _dash(schema: LabelSchema, cls: LabelClass) -> tuple[list[int], str]:
    same = schema.points if cls.kind == "point" else schema.intervals
    return DASHES[same.index(cls) % len(DASHES)]


def _mode_label(mode: str) -> str:
    return "Move view" if mode == MOVE else f"Edit {mode}"


def _mode_key(schema: LabelSchema, mode: str) -> str:
    return KEYS["mode_move"][0] if mode == MOVE else schema.get(mode).hotkey.upper()


def _too_soon(stamp_key: str, gap_s: float) -> bool:
    """Whether the last action of this kind came under `gap_s` ago: a double press."""
    last = st.session_state.get(stamp_key)
    return last is not None and (datetime.now(UTC) - last).total_seconds() < gap_s


def _gap(setup: Setup) -> float:
    return float(setup.cfg["review"]["min_decision_gap_s"])


def _dup_window(setup: Setup, fs: int) -> int:
    """`marking.duplicate_warn_ms` in samples: a point moved less than this is the same mark."""
    return round(float(setup.cfg["marking"]["duplicate_warn_ms"]) / 1000 * fs)


def _tol(setup: Setup, fs: int) -> int:
    return max(1, round(float(setup.cfg["review"]["click_tolerance_s"]) * fs))


def _spans(setup: Setup) -> list[float]:
    return [float(s) for s in setup.cfg["marking"]["spans_s"]]


def clip_spans(setup: Setup, dur: float) -> list[float]:
    """The view widths offered on a clip, widest first: each width in `marking.spans_s`, with
    any wider than the clip cut to its length."""
    return sorted({min(s, dur) for s in _spans(setup)}, reverse=True)


def _edit_span(setup: Setup) -> float:
    """The widest view width in which marks can be edited: the widest `marking.spans_s` within
    `review.click_max_view_s`, which the settings check guarantees exists."""
    cap = float(setup.cfg["review"]["click_max_view_s"])
    narrow = [s for s in _spans(setup) if s <= cap]
    fs = st.session_state.get("_fs")
    fits = [s for s in narrow if fs is None or round(s * fs) <= _max_click_samples(setup)]
    return max(fits) if fits else min(narrow)


def _max_click_samples(setup: Setup) -> int:
    return int(setup.cfg["review"]["click_max_samples"])


def key_rows(setup: Setup) -> list[tuple[str, str]]:
    """Every key binding, for the help panel: the class keys and `KEYS`."""
    rows = [(KEYS["mode_move"][0], KEYS["mode_move"][1])]
    for c in setup.schema.classes:
        rows.append((c.hotkey.upper(), f"Edit {c.name}: clicks change {c.name} marks"))
        rows.append((f"Shift+{c.hotkey.upper()}", f"remove every {c.name} mark, or put the "
                     f"proposed ones back when none is left (in the spot-check's first look: "
                     f"you heard {c.name})"))
    rows += [(k, what) for name, (k, what) in KEYS.items() if name != "mode_move"]
    vocab = verdict_vocabulary(setup.schema)
    for v, k in verdict_keys(setup.schema).items():
        rows.append((k, f"in the spot-check: {vocab[v]} ({verdict_help(v, setup.schema)}); any "
                        "but Good asks for a second press"))
    return rows


# --------------------------------------------------------------------------------- navigation

def _set_clip(i: int, n: int) -> None:
    st.session_state["clip_i"] = int(min(max(i, 1), n))


def _next_open(order: list[str], done: set[str], i: int) -> int | None:
    """The next clip after position `i` (1-based) not in `done`, wrapping to the top."""
    seq = list(range(i + 1, len(order) + 1)) + list(range(1, i + 1))
    return next((j for j in seq if order[j - 1] not in done), None)


def _moved(clip_key: str) -> None:
    state("moved", {})[clip_key] = True


def _step(ck: str, clip_key: str, lo: int, hi: int, n: int, fs: int, direction: int) -> None:
    st.session_state[ck] = step_centre(lo, hi, n, fs, direction)
    _moved(clip_key)


def _zoom(setup: Setup, clip_key: str, dur: float, by: int, editing: bool) -> None:
    spans = clip_spans(setup, dur)
    cur = st.session_state.get("span", spans[0])
    i = spans.index(cur) if cur in spans else 0
    new = spans[min(max(i + by, 0), len(spans) - 1)]
    if editing and new > _edit_span(setup):
        flash("info", f"Marks are edited in views of {_span_label(_edit_span(setup))} or "
                      "narrower, so the view stays as it is. Press N for Move view to widen it.")
        return
    st.session_state["span"] = new
    _moved(clip_key)


def _go_to(ck: str, clip_key: str, t_s: float) -> None:
    st.session_state[ck] = float(t_s)
    _moved(clip_key)


def _go_mark(ck: str, clip_key: str, times: list[int], centre: int, fs: int,
             direction: int) -> None:
    t = neighbour_mark(times, centre, direction)
    if t is None:
        flash("info", "No more marks that way.")
        return
    _go_to(ck, clip_key, t / fs)


def mark_times(schema: LabelSchema, work: mk.Marks, mode: str) -> list[int]:
    """The samples the mark keys step through: the class being edited, or every class."""
    classes = schema.classes if mode == MOVE else (schema.get(mode),)
    out = []
    for k in classes:
        out += ([q for q, _ in work.points[k.name]] if k.kind == "point"
                else [a for a, _, _ in work.intervals[k.name]])
    return sorted(set(out))


def _set_mode(setup: Setup, clip_key: str, mode: str) -> None:
    """Switch the click mode. An edit mode narrows a view too wide to edit in."""
    st.session_state["mode"] = mode
    ed_ = state("editors", {}).get(clip_key)
    if ed_ is not None:
        ed_["pending"] = None
    if mode != MOVE and st.session_state.get("span", _spans(setup)[0]) > _edit_span(setup):
        st.session_state["span"] = _edit_span(setup)
        flash("info", f"The view narrowed to {_span_label(_edit_span(setup))} to edit {mode}.")
    _fresh()


def _fresh() -> None:
    """Hand the next click a new chart, so a sample still selected sends nothing new."""
    st.session_state["epoch"] = st.session_state.get("epoch", 0) + 1


def _on_clip_change(setup: Setup, clip_key: str) -> None:
    """A new clip opens in Move view at the widest width with nothing pending."""
    if st.session_state.get("clip_key") == clip_key:
        return
    if st.session_state.get("clip_key") is not None:
        st.session_state["mode"] = MOVE
        st.session_state["span"] = _spans(setup)[0]
    for e in state("editors", {}).values():
        e["pending"] = None
    state("ask_verdict", {}).clear()
    st.session_state["clip_key"] = clip_key
    _fresh()


# --------------------------------------------------------------------------------- edits

def _apply(work: mk.Marks, edits: list[mk.Edit]) -> None:
    """Apply a list of edits all or nothing."""
    done = []
    try:
        for e in edits:
            mk.apply_edit(work, e)
            done.append(e)
    except ValueError:
        for e in reversed(done):
            mk.apply_edit(work, mk.invert_edit(e))
        raise


def _edit(editor: dict, edits: list[mk.Edit], message: str) -> bool:
    try:
        _apply(editor["work"], edits)
    except ValueError as exc:
        flash("warning", f"{str(exc)[:1].upper()}{str(exc)[1:]}. Nothing was changed.")
        return False
    editor["undo"].append(edits)
    flash("success", message)
    return True


def _undo_edit(clip_key: str) -> None:
    editor = state("editors", {}).get(clip_key)
    _fresh()
    if not editor or not editor["undo"]:
        return
    edits = editor["undo"].pop()
    _apply(editor["work"], [mk.invert_edit(e) for e in reversed(edits)])
    editor["pending"] = None
    flash("success", "Undone.")


def _cancel(clip_key: str) -> None:
    editor = state("editors", {}).get(clip_key)
    if editor is not None:
        editor["pending"] = None
    _fresh()


def _toggle_class(clip_key: str, cls: str) -> None:
    """Remove every mark of `cls`, or put the proposed ones back when none is left."""
    editor = state("editors", {}).get(clip_key)
    if editor is None:
        return
    work, props = editor["work"], editor["props"]
    if cls in work.marked_classes():
        edits = ed.drop_class(work, cls)
        _edit(editor, edits, f"Removed all {len(edits)} {cls} mark(s). Shift+key again puts the "
                             "proposed ones back.")
    else:
        edits = ed.restore_class(work, props, cls)
        if not edits:
            flash("info", f"No {cls} was proposed on this clip, so there is nothing to put back.")
            return
        _edit(editor, edits, f"Put back {len(edits)} proposed {cls} mark(s).")
    _fresh()


def _new_clicks(chart_key: str, params: tuple[str, ...]) -> list[int]:
    """Samples clicked on chart `chart_key` in this event. A chart is redrawn under a new key
    after every click, so its selection holds only new clicks."""
    sel = (st.session_state.get(chart_key) or {}).get("selection") or {}
    out = []
    for p in params:
        out += [int(v["n"]) for v in (sel.get(p) or [])
                if isinstance(v, dict) and v.get("n") is not None]
    return out


def _snapper(setup: Setup, c: Clip, channel: int):
    half = round(float(setup.cfg["review"]["snap_point_s"]) * c.fs)
    if half < 1 or c.r.envelope_point_band_hz is None:
        return None
    env = _envelopes(c.ref, channel, c.r)[0]
    return lambda n: ed.snap_to_peak(env, n, half)


def _on_edit_click(chart_key: str, setup: Setup, c: Clip, mode: str, channel: int) -> None:
    clicks = _new_clicks(chart_key, ("pick_w", "pick_s"))
    _fresh()
    editor = state("editors", {}).get(c.key)
    if not clicks or editor is None:
        return
    if mode != st.session_state.get("mode") or channel != _channel(c):
        flash("warning", "The mode or channel changed as you clicked, so nothing changed. Click "
                         "again.")
        return
    cls = setup.schema.get(mode)
    if cls.kind == "interval" and len(clicks) > 1:
        flash("error", "Two clicks arrived together, so neither was used. Click again, one at a "
                       "time.")
        return
    tol = _tol(setup, c.fs)
    for n in clicks:
        if cls.kind == "point":
            out = ed.point_click(editor["work"], editor["props"], cls.name, n, channel, tol,
                                 _snapper(setup, c, channel))
        else:
            lo, hi = _view_bounds(setup, c)
            grab = max(tol, round(float(setup.cfg["review"]["edge_grab_frac"]) * (hi - lo)))
            out = ed.interval_click(editor["work"], cls.name, n, channel, grab,
                                    editor["pending"])
            editor["pending"] = out.pending if out.edit is None else None
        if out.edit is None:
            flash("info", out.message)
        else:
            _edit(editor, [out.edit], out.message)


# --------------------------------------------------------------------------------- decisions

def _stamp_counts(work: mk.Marks, props: mk.Marks) -> dict[str, str]:
    return {k: ed.count_cell(v) for k, v in ed.counts(work, props).items()}


def _decide(setup: Setup, c: Clip, kind: str, drawn: str, seen_id: str, swept: float) -> None:
    """Save one decision, from a button.

    `drawn` is the signature of the marks the page was drawn with: an edit that lands in the
    same instant as the press changes them, and the press is then refused. A press within
    `review.min_decision_gap_s` of the last decision is a double press, and is refused too.
    """
    if _too_soon("_last_decided_at", _gap(setup)):
        flash("warning", "Ignored a second decision pressed straight after the first.")
        return
    editor = state("editors", {}).get(c.key)
    if editor is None:
        return
    work, props = editor["work"], editor["props"]
    if ed.signature(work) != drawn:
        flash("warning", "The marks changed as you pressed, so nothing was saved. Press again.")
        return
    schema = setup.schema
    if kind == ACCEPT:
        if _accept_refused(setup, c, editor):
            return
        decision = decision_from(ACCEPT, work.marked_classes(),
                                 ed.hand_classes(work, props, _tol(setup, c.fs)), schema,
                                 unexamined=unexamined_of(setup, c.key, work))
        marks = work
    else:
        decision, marks = Decision(kind), None
    fields = {**_stamp_fields(setup, setup.review_seed), **_stamp_counts(work, props),
              "swept": f"{swept:.3f}"}
    try:
        record_decision(setup.paths, schema, c.key, decision, marks, seen_id=seen_id,
                        stamps=editor["stamps"], fields=fields, proposals=props,
                        tol=_tol(setup, c.fs), point_window=_dup_window(setup, c.fs))
    except DecisionConflict as exc:
        _drop_editor(c.key)
        flash("warning", str(exc))
        return
    except (OSError, ValueError) as exc:
        flash("error", f"Not saved, and nothing was written: {safe(setup, exc)}")
        return
    st.session_state["_last_decided_at"] = datetime.now(UTC)
    _drop_editor(c.key)
    order = setup.order
    i = order.index(c.key) + 1
    done = _decided_keys(setup) | {c.key}
    nxt = _next_open(order, done, i)
    if nxt is not None:
        _set_clip(nxt, len(order))
    flash("success", f"Clip {c.sk}: {decision.label()} saved. {KEYS['undo'][0]} undoes it.")


def _accept_refused(setup: Setup, c: Clip, editor: dict) -> bool:
    """Say why an accept cannot be saved as the marks stand, and return whether it cannot."""
    work = editor["work"]
    if editor["pending"] is not None:
        flash("warning", f"An interval or an edge is still picked up. Finish it with a click, "
                         f"or cancel it ({KEYS['cancel'][0]}), then accept.")
        return True
    if work.is_empty():
        flash("warning", f"Nothing is marked, so Accept would save no marks. Press Reject "
                         f"({KEYS['reject'][0]}) if the clip holds no song.")
        return True
    probs = ed.problems(work, bool(setup.cfg["review"]["exclusive_classes"]), _tol(setup, c.fs))
    if probs:
        flash("error", "Not saved: Accept is refused until the problem shown above the plot is "
                       "fixed.")
        return True
    return False


def _decided_keys(setup: Setup) -> set[str]:
    try:
        return set(setup.project.state().decisions)
    except (OSError, ValueError):
        return set()


def _request_reject(setup: Setup, c: Clip, drawn: str, seen_id: str, swept: float) -> None:
    """Reject at once when the whole clip has been looked over; otherwise ask first."""
    if swept >= 1.0:
        _decide(setup, c, REJECT, drawn, seen_id, swept)
    else:
        state("ask_reject", {})[c.key] = True
        st.session_state["_toast"] = ask_text(setup, REJECT, swept, [])
        # A held or repeated key must not reach "Reject anyway" with no pause.
        st.session_state["_last_decided_at"] = datetime.now(UTC)


def unexamined_of(setup: Setup, clip_key: str, work: mk.Marks) -> list[str]:
    """The classes ticked 'not checked' for this clip that carry no marks, in schema order."""
    present = work.marked_classes()
    sk = setup.key(clip_key)
    return [k for k in setup.schema.names if k not in present
            and st.session_state.get(f"unexamined_{sk}_{k}")]


def absent_if_accepted(setup: Setup, work: mk.Marks, clip_key: str | None = None) -> list[str]:
    """The classes an accept of these marks would record as checked and absent: those with no
    marks, less those ticked 'not checked' for `clip_key`."""
    present = work.marked_classes()
    if not present:
        return []
    skip = set(unexamined_of(setup, clip_key, work)) if clip_key is not None else set()
    return [k for k in setup.schema.names if k not in present and k not in skip]


def _request_accept(setup: Setup, c: Clip, drawn: str, seen_id: str, swept: float) -> None:
    """Accept at once when the whole clip has been looked over or no class would be recorded
    absent; otherwise ask first. A press that Accept would refuse goes straight to it, so the
    refusal is shown."""
    editor = state("editors", {}).get(c.key)
    if editor is None:
        return
    if swept >= 1.0 or not absent_if_accepted(setup, editor["work"], c.key):
        _decide(setup, c, ACCEPT, drawn, seen_id, swept)
        return
    if _too_soon("_last_decided_at", _gap(setup)):
        flash("warning", "Ignored a second decision pressed straight after the first.")
        return
    if ed.signature(editor["work"]) != drawn:
        flash("warning", "The marks changed as you pressed, so nothing was saved. Press again.")
        return
    if _accept_refused(setup, c, editor):
        return
    state("ask_accept", {})[c.key] = True
    st.session_state["_toast"] = ask_text(setup, ACCEPT, swept,
                                          absent_if_accepted(setup, editor["work"], c.key))
    # A held or repeated key must not reach "Accept anyway" with no pause.
    st.session_state["_last_decided_at"] = datetime.now(UTC)


def _remember(setup: Setup, clip_key: str) -> None:
    """Keep a decided clip's saved marks, so it reopens with them, not with the proposals. A
    reject's or an uncertain clip's file says nothing about the marks, so it reopens with the
    proposals."""
    df = read_decisions(setup.paths)
    rows = None if df is None else df[df["clip_key"] == clip_key]
    if rows is None or rows.empty or str(rows.iloc[-1]["decision"]) != ACCEPT:
        return
    path = setup.paths.annotation(clip_key)
    try:
        frame = mk.read_annotation(path, setup.schema)
    except (OSError, ValueError):
        return
    state("restore", {})[clip_key] = frame


def _reopen(setup: Setup, clip_key: str, seen_id: str) -> None:
    try:
        _remember(setup, clip_key)
        done = reopen(setup.paths, clip_key, seen_id)
    except DecisionConflict as exc:
        flash("warning", str(exc))
        return
    except (OSError, ValueError) as exc:
        flash("error", f"Not reopened: {safe(setup, exc)}")
        return
    _drop_editor(clip_key)
    _set_clip(setup.order.index(clip_key) + 1, len(setup.order))
    if done:
        flash("success", f"Clip {setup.key(clip_key)} is open again"
              + (", with the marks it was saved with." if clip_key in state("restore", {})
                 else "."))


def _request_change(clip_key: str) -> None:
    """Ask before Change decision removes another reviewer's decision."""
    state("ask_change", {})[clip_key] = True


def _undo_decision(setup: Setup, seen_id: str) -> None:
    """Take back this reviewer's last decision, as the screen saw it."""
    if _too_soon("_last_undo_at", _gap(setup)):
        flash("warning", "Ignored a second undo pressed straight after the first.")
        return
    st.session_state["_last_undo_at"] = datetime.now(UTC)
    try:
        key = undo_last_decision(setup.paths, setup.reviewer, seen_id,
                                 before=lambda k: _remember(setup, k))
    except DecisionConflict as exc:
        flash("warning", f"Not undone: {safe(setup, exc)}")
        return
    except (OSError, ValueError) as exc:
        flash("error", f"Not undone: {safe(setup, exc)}")
        return
    if key is None:
        flash("info", "You have no decision to undo.")
        return
    _drop_editor(key)
    if key in setup.order:
        _set_clip(setup.order.index(key) + 1, len(setup.order))
    flash("success", f"Reopened clip {setup.key(key)}; it is the clip shown.")


def _go_key(setup: Setup, state_: ReviewState) -> None:
    typed = str(st.session_state.get("go_key", "")).strip()
    if not typed:
        return
    hits = keys_matching(typed, setup.project.cands.keys, (setup.review_seed, setup.audit_seed))
    if not hits:
        flash("warning", f"No clip has the key {typed!r}.")
        return
    if len(hits) > 1:
        flash("warning", f"The key {typed!r} matches {len(hits)} clips, so none was opened.")
        return
    st.session_state["mode_select"] = PILE
    _set_clip(setup.order.index(hits[0]) + 1, len(setup.order))
    flash("info", f"Opened clip {setup.key(hits[0])}"
          + (" in the review pile." if hits[0] in state_.decisions else "."))


# --------------------------------------------------------------------------------- drawing

@st.cache_data(max_entries=16, show_spinner=False)
def _envelopes_cached(ref: ClipRef, channel: int, key: tuple, _r: ReviewSettings) -> tuple:
    x, fs = _ui.clip_data(ref)
    xc = x[:, channel:channel + 1]
    out = []
    for band in (_r.envelope_point_band_hz, _r.envelope_interval_band_hz):
        out.append(None if band is None else band_envelope(
            xc, fs, band, _r.envelope_butter_n, _r.envelope_smooth_len)[:, 0])
    return tuple(out)


def _envelopes(ref: ClipRef, channel: int, r: ReviewSettings) -> tuple:
    """(point-band, interval-band) envelopes of one channel over the whole clip; None for a band
    the project does not use."""
    key = (r.fs, r.envelope_point_band_hz, r.envelope_interval_band_hz, r.envelope_butter_n,
           r.envelope_smooth_len)
    return _envelopes_cached(ref, channel, key, r)


@st.cache_resource(max_entries=16, show_spinner=False)
def _live(ref: ClipRef, channel: int, min_len: int) -> np.ndarray:
    """Samples of one channel outside its dropouts: runs of one value `min_len` or longer."""
    x, _ = _ui.clip_data(ref)
    out = ~constant_runs(x[:, channel], int(min_len))
    out.setflags(write=False)
    return out


@st.cache_data(max_entries=4096, show_spinner=False)
def _seconds(ref: ClipRef) -> float:
    x, fs = load_clip(ref.path, ref.expected_channels)
    return x.shape[0] / fs


def review_panels(c: Clip, schema: LabelSchema,
                  mains_hz: float) -> list[tuple[SpectrogramSettings, float, str]]:
    """The view's spectrogram panels as (settings, colour span dB, title): a wide one up to
    `review.spectrogram_ceiling_hz`, and a narrow one over `review.interval_panel_hz` when the
    project has an interval class."""
    d, r = c.d, c.r
    out = []
    base = d.point or d.interval
    if base is not None:
        top = r.spectrogram_ceiling_hz
        step = mains_hz * max(1, math.ceil(top / mains_hz / 6))
        wide = replace(base, fmin_hz=base.bin_hz, fmax_hz=top,
                       ticks_hz=tuple(k * step for k in range(1, int(top // step) + 1)))
        out.append((wide, d.colour_span_db, "Hz"))
    if d.interval is not None and r.interval_panel_hz is not None:
        lo, hi = r.interval_panel_hz
        ticks = tuple(k * mains_hz for k in range(math.ceil(lo / mains_hz),
                                                  math.floor(hi / mains_hz) + 1))
        narrow = replace(d.interval, fmin_hz=lo, fmax_hz=hi, ticks_hz=ticks)
        if narrow.n_bins >= MIN_BINS:
            names = "/".join(k.name for k in schema.intervals)
            out.append((narrow, r.interval_panel_span_db, f"{names} Hz"))
    return out


def _status(setup: Setup, c: Clip, mode: str, channel: int, editor: dict,
            decided: Decision | None, editable: bool) -> tuple[str, str, str]:
    """(status line, its colour, advice). The line says what the next click on the view does."""
    if decided is not None:
        return (f"Decided: {decided.label()}. Nothing here can change; 'Change decision' reopens "
                "the clip.", _ui.VIEW_COLOUR, "")
    ch = c.names[channel]
    if mode == MOVE:
        return ("Move view: a click moves the view. Nothing changes.", _ui.VIEW_COLOUR,
                f"Press a class key ({', '.join(k.hotkey.upper() for k in setup.schema.classes)}) "
                "to edit its marks. Accept (1) saves the marks on screen; a class with none is "
                "recorded as checked and absent.")
    cls = setup.schema.get(mode)
    if not editable:
        return (f"Edit {cls.name}: the view is wider than "
                f"{_span_label(_edit_span(setup))}, so a click does nothing. Narrow it (Down).",
                cls.colour, "")
    pend = editor["pending"]
    if cls.kind == "point":
        snap = float(setup.cfg["review"]["snap_point_s"]) > 0
        text = (f"Edit {cls.name}: a click on a {cls.name} removes it, on a removed proposal puts "
                f"it back, and elsewhere adds a {cls.name} on {ch}"
                + (" at the nearest envelope peak." if snap else " at the sample clicked."))
    elif pend is None:
        text = (f"Edit {cls.name}: a click near an edge picks it up; elsewhere it starts a "
                f"{cls.name} on {ch}.")
    elif "item" in pend:
        text = (f"Edit {cls.name}: a click puts the picked-up {('start', 'end')[pend['side']]} "
                f"down. {KEYS['cancel'][0]} cancels.")
    else:
        text = (f"Edit {cls.name}: a click ends the {cls.name} started at "
                f"{_t(pend['start'], c.fs)} s. {KEYS['cancel'][0]} cancels.")
    return text, cls.colour, ""


def _layers(schema: LabelSchema, work: mk.Marks, props: mk.Marks, lo: int, hi: int, fs: int,
            pending: dict | None, top: float, on_spectrogram: bool = False) -> list[alt.Chart]:
    """The marks as chart layers. A class has its colour and its dash pattern. A mark you added
    or moved carries a `+` at its top; a proposal you removed is dimmed and carries a `×`. On a
    spectrogram only interval edges are drawn, white over black."""
    out = []

    def in_view(n: int) -> bool:
        return lo <= n < hi

    def glyphs(ts: list[float], glyph: str, colour: str) -> alt.Chart:
        return alt.Chart(pd.DataFrame({"t": ts, "y": [top] * len(ts), "g": [glyph] * len(ts)})) \
            .mark_text(color=colour, fontSize=14, fontWeight="bold", baseline="top") \
            .encode(x="t:Q", y=alt.Y("y:Q"), text="g:N")

    for cls in schema.points:
        if on_spectrogram:
            continue
        dash = _dash(schema, cls)[0]
        w = {s for s, _ in work.points[cls.name]}
        p = {s for s, _ in props.points[cls.name]}
        kept = sorted(n / fs for n in w & p if in_view(n))
        added = sorted(n / fs for n in w - p if in_view(n))
        dropped = sorted(n / fs for n in p - w if in_view(n))
        if kept:
            out.append(alt.Chart(pd.DataFrame({"t": kept})).mark_rule(
                color=cls.colour, strokeDash=dash, strokeWidth=1.5).encode(x="t:Q"))
        if added:
            out.append(alt.Chart(pd.DataFrame({"t": added})).mark_rule(
                color=cls.colour, strokeDash=dash, strokeWidth=2.5).encode(x="t:Q"))
            out.append(glyphs(added, ADDED_GLYPH, cls.colour))
        if dropped:
            out.append(alt.Chart(pd.DataFrame({"t": dropped})).mark_rule(
                color=cls.colour, strokeDash=[2, 3], opacity=0.4).encode(x="t:Q"))
            out.append(glyphs(dropped, DROPPED_GLYPH, cls.colour))
    for cls in schema.intervals:
        dash = _dash(schema, cls)[0]
        w = [(a, b) for a, b, _ in work.intervals[cls.name] if b > lo and a < hi]
        p = {(a, b) for a, b, _ in props.intervals[cls.name]}
        dropped = [(a, b) for a, b in p if b > lo and a < hi and (a, b) not in set(w)]
        if w:
            edges = alt.Chart(pd.DataFrame({"t": [v / fs for ab in w for v in ab]}))
            if on_spectrogram:
                out += [edges.mark_rule(color="black", strokeWidth=4, clip=True).encode(x="t:Q"),
                        edges.mark_rule(color="white", strokeWidth=2, strokeDash=dash,
                                        clip=True).encode(x="t:Q")]
            else:
                out.append(alt.Chart(pd.DataFrame([(a / fs, b / fs) for a, b in w],
                                                  columns=["a", "b"])).mark_rect(
                    color=cls.colour, opacity=0.12, clip=True).encode(x="a:Q", x2="b:Q"))
                out.append(edges.mark_rule(color=cls.colour, strokeWidth=2, strokeDash=dash,
                                           clip=True).encode(x="t:Q"))
                mine = [max(a, lo) / fs for a, b in w if (a, b) not in p]
                if mine:
                    out.append(glyphs(mine, ADDED_GLYPH, cls.colour))
        if dropped and not on_spectrogram:
            out.append(alt.Chart(pd.DataFrame({"t": [v / fs for ab in dropped for v in ab]}))
                       .mark_rule(color=cls.colour, strokeDash=[2, 3], opacity=0.4, clip=True)
                       .encode(x="t:Q"))
            out.append(glyphs([max(a, lo) / fs for a, _ in dropped], DROPPED_GLYPH, cls.colour))
    if pending is not None and "start" in pending and in_view(pending["start"]):
        colour = schema.get(st.session_state.get("mode", MOVE)).colour \
            if st.session_state.get("mode", MOVE) != MOVE else _ui.VIEW_COLOUR
        start = alt.Chart(pd.DataFrame({"t": [pending["start"] / fs]}))
        if on_spectrogram:
            out.append(start.mark_rule(color="black", strokeWidth=4).encode(x="t:Q"))
        out.append(start.mark_rule(color="white" if on_spectrogram else colour, strokeWidth=2,
                                   strokeDash=PENDING_DASH).encode(x="t:Q"))
    return out


def legend(schema: LabelSchema) -> str:
    """What the drawn marks mean, said without relying on colour."""
    parts = [f"{c.name}: {_dash(schema, c)[1]} line" if c.kind == "point"
             else f"{c.name}: shaded band with {_dash(schema, c)[1]} edges"
             for c in schema.classes]
    return ("Marks: " + " · ".join(parts) + f". {ADDED_GLYPH} marks one you added or moved; "
            f"{DROPPED_GLYPH} and a dimmed dotted line a proposal you removed; short dashes a "
            "started interval.")


def _click_layer(name: str, lo: int, hi: int, fs: int, xs: alt.Scale,
                 yr: tuple[float, float]) -> alt.Chart:
    """`_ui.click_layer`: one click column per sample of the view."""
    return _ui.click_layer(name, lo, hi, fs, xs, yr)


def _on_goto(chart_key: str, clip_key: str) -> None:
    """Move the view to a clicked time. Set aside and applied before the centre box is drawn, so
    it works whenever the event arrives."""
    sel = (st.session_state.get(chart_key) or {}).get("selection") or {}
    pts = sel.get("goto") or []
    if pts and pts[0].get("t") is not None:
        st.session_state["_goto"] = (clip_key, float(pts[0]["t"]))
        _moved(clip_key)
    _fresh()


def _channel(c: Clip) -> int:
    ch = int(st.session_state.get(f"channel_{c.sk}", 0))
    return ch if 0 <= ch < c.n_ch else 0


def _view_bounds(setup: Setup, c: Clip) -> tuple[int, int]:
    span = float(st.session_state.get("span", _spans(setup)[0]))
    centre = float(st.session_state.get(f"centre_{c.sk}", c.dur / 2))
    return window_bounds(centre, span, c.n, c.fs)


def _view(setup: Setup, c: Clip, editor: dict, lo: int, hi: int, channel: int, mode: str,
          editable: bool, show_marks: bool, chart_tag: str) -> None:
    """The waveform of the chosen channel with the marks, and the spectrogram panels under it."""
    cfg_d = setup.cfg["display"]
    filtered = c.d.point_band_hz is not None and bool(st.session_state.get("band_passed", True))
    shown = _ui.trace(c.ref, c.d, filtered)
    sel, raw = trace_frame(shown[:, channel:channel + 1], c.fs, lo, hi, c.d.view_max_raw)
    others = None
    if st.session_state.get("show_others", True) and c.n_ch > 1:
        rest = [k for k in range(c.n_ch) if k != channel]
        others, others_raw = trace_frame(shown[lo:hi][:, rest], c.fs, 0, hi - lo,
                                         min(c.d.view_max_raw,
                                             2 * _ui.columns_budget(setup.cfg, c.d)))
        others["t"] += lo / c.fs
        others["ch"] = np.asarray(rest)[others["ch"].to_numpy()]
    y_ref = float(_ui.y_ref(c.ref, c.d, filtered)[channel])
    drawn = sel if others is None else pd.concat([sel, others])
    ymax = max(y_ref, float(np.abs(drawn[["lo", "hi"]].to_numpy()).max())) * 1.1 or 1.0
    xs = alt.Scale(domain=[(lo - 0.5) / c.fs, (hi - 0.5) / c.fs], nice=False)
    ys = alt.Scale(domain=[-ymax, ymax])
    settle = math.ceil(c.d.settling_s * c.fs) if filtered and c.d.settling_s else 0
    wave = _ui.edge_layers(lo, hi, c.n, settle, xs, (-ymax, ymax))
    if others is not None:
        o = alt.Chart(others)
        wave.append(o.mark_line(color=_ui.GREY, opacity=0.35, strokeWidth=1, clip=True).encode(
            x=alt.X("t:Q", scale=xs), y=alt.Y("lo:Q", scale=ys), detail="ch:N") if others_raw
            else o.mark_rule(color=_ui.GREY, opacity=0.35, clip=True).encode(
                x=alt.X("t:Q", scale=xs), y=alt.Y("lo:Q", scale=ys), y2="hi:Q", detail="ch:N"))
    enc = {"x": alt.X("t:Q", scale=xs, title="seconds"),
           "y": alt.Y("lo:Q", scale=ys, axis=_ui.y_axis(c.names[channel]))}
    wave.append(alt.Chart(sel).mark_line(color=_ui.TRACE_COLOUR, strokeWidth=1).encode(**enc)
                if raw else
                alt.Chart(sel).mark_rule(color=_ui.TRACE_COLOUR).encode(**enc, y2="hi:Q"))
    if show_marks:
        wave += _layers(setup.schema, editor["work"], editor["props"], lo, hi, c.fs,
                        editor["pending"], ymax * 0.98)
    clicking = editable and mode != MOVE
    if cfg_d["playhead"]:
        wave.append(_ui.playhead_layer(xs, (-ymax, ymax)))
    wave.append(_click_layer("pick_w", lo, hi, c.fs, xs, (-ymax, ymax)) if clicking
                else _ui.nav_layer(lo, hi, c.fs, xs, (-ymax, ymax), c.d.survey_columns))
    panels = [("wave", alt.layer(*wave).properties(
        **_ui.sized(setup.cfg, cfg_d["view_height_px"])))]
    height = int(cfg_d["spectrogram_height_px"])
    interval_mode = clicking and setup.schema.get(mode).kind == "interval"
    shown_panels = review_panels(c, setup.schema, setup.cfg["mains_fundamental_hz"])
    for i, (panel, span_db, title) in enumerate(shown_panels):
        t, f, db, limits = _ui.spectrogram(c.ref, channel, panel, c.d, span_db)
        lo_s, hi_s = (lo - 0.5) / c.fs, (hi - 0.5) / c.fs
        cells = spectrogram_cells(t, f, db, panel, lo_s, hi_s, limits,
                                  int(cfg_d["max_chart_cells"]))
        layers = [_ui.spectrogram_layer(cells, panel, f, xs, span_db, title,
                                        _ui.chart_width(setup.cfg), height)]
        if show_marks:
            layers += _layers(setup.schema, editor["work"], editor["props"], lo, hi, c.fs,
                              editor["pending"], 0.0, on_spectrogram=True)
        fr = frequency_edges(f, panel)
        if interval_mode and i == 0:
            layers.append(_click_layer("pick_s", lo, hi, c.fs, xs, fr))
        panels.append((f"s{i}", alt.layer(*layers).properties(**_ui.sized(setup.cfg, height))))
    epoch = st.session_state.get("epoch", 0)
    # One chart per panel, each as wide as the page: a stacked chart would be wider than it by
    # its axis labels. Every y-axis takes the same width, so the panels line up.
    with st.container(gap=None):
        for tag, chart in panels:
            kw = {"width": _ui.draw_width(setup.cfg),
                  "alt": (f"The view: {c.names[channel]}, {_t(lo, c.fs)} to {_t(hi, c.fs)} s"
                          if tag == "wave" else "A spectrogram panel of the view")}
            if clicking and (tag == "wave" or (tag == "s0" and interval_mode)):
                key = f"edit_{chart_tag}_{_mode_key(setup.schema, mode)}_{epoch}" \
                    + ("" if tag == "wave" else f"_{tag}")
                _ui.draw_chart(chart, key=key, on_select=lambda k=key: _on_edit_click(
                    k, setup, c, mode, channel), **kw)
            elif tag == "wave":
                key = f"nav_{chart_tag}_{epoch}"
                _ui.draw_chart(chart, key=key, on_select=lambda k=key: _on_goto(k, c.key), **kw)
            else:
                _ui.draw_chart(chart, key=f"spec_{tag}_{chart_tag}", **kw)
    drawn = [p for p, _, _ in shown_panels]
    note = " ".join(x for x in (_ui.edge_note(lo, hi, c.n, c.fs, settle, drawn),
                                _ui.pool_note(lo, hi, drawn, int(cfg_d["max_chart_cells"])))
                    if x)
    text = (legend(setup.schema) + " " if show_marks else "") + note
    if filtered:
        a, b = c.d.point_band_hz
        text += (f" The waveform is band-passed {a:g}-{b:g} Hz (zero phase); untick it under "
                 "'View settings' for the raw trace.")
    if text.strip():
        st.caption(text.strip())


def crest_span(schema: LabelSchema, work: mk.Marks, lo: int, hi: int,
               fs: int) -> tuple[float, float] | None:
    """(start s, stop s) of the earliest interval mark that reaches into the view [lo, hi), or
    None."""
    spans = sorted((a, b) for k in schema.intervals for a, b, _ in work.intervals[k.name]
                   if b >= lo and a < hi)
    return (spans[0][0] / fs, spans[0][1] / fs) if spans else None


def _envelope_panel(setup: Setup, c: Clip, editor: dict, lo: int, hi: int, channel: int,
                    show_marks: bool = True) -> None:
    """The two band-energy envelopes over the view, and the crest factor of the point band.

    Transients spike and fall back; a sustained tone lifts and stays up. The crest is read over
    the first interval mark in view, or around the view when none is in view or the marks are
    hidden (`crest_window`), and only where the point band stands clear of noise
    (`crest_reading`). The ends of the clip are shaded for the slower band's settling time."""
    pe, ie = _envelopes(c.ref, channel, c.r)
    if pe is None and ie is None:
        return
    m = max(1, (hi - lo) // (2 * _ui.columns_budget(setup.cfg, c.d)))
    starts = np.arange(lo, hi, m)
    # Each bucket of m samples, the last perhaps shorter, is drawn at its centre.
    t = (starts + (np.minimum(starts + m, hi) - 1 - starts) / 2) / c.fs

    def thin(env):
        seg = env[lo:hi]
        k = len(seg) // m * m
        return np.r_[seg[:k].reshape(-1, m).max(axis=1), seg[k:].max(initial=0)][:len(t)]

    rows = []
    points, intervals = setup.schema.points, setup.schema.intervals
    if pe is not None:
        rows.append(pd.DataFrame({"t": t, "e": thin(pe), "band": "point band"}))
    if ie is not None:
        rows.append(pd.DataFrame({"t": t, "e": thin(ie), "band": "interval band"}))
    frame = pd.concat(rows)
    colours = {"point band": points[0].colour if points else _ui.GREY,
               "interval band": intervals[0].colour if intervals else _ui.GREY}
    xs = alt.Scale(domain=[(lo - 0.5) / c.fs, (hi - 0.5) / c.fs], nice=False)
    ymax = float(frame["e"].max()) if len(frame) else 1.0
    layers = [alt.Chart(frame).mark_line(strokeWidth=1.2).encode(
        x=alt.X("t:Q", scale=xs, title=None), y=alt.Y("e:Q", title="band energy"),
        color=alt.Color("band:N", scale=alt.Scale(domain=list(colours),
                                                  range=list(colours.values())), legend=None),
        strokeDash=alt.StrokeDash("band:N", scale=alt.Scale(
            domain=list(colours), range=[[1, 0], [6, 3]]), legend=None))]
    settle = c.r.envelope_settling_len
    layers += _ui.edge_layers(lo, hi, c.n, settle, xs, (0.0, ymax if ymax > 0 else 1.0))
    text = ""
    if pe is not None:
        span = crest_span(setup.schema, editor["work"], lo, hi, c.fs) if show_marks else None
        a, b = crest_window(c.n, c.fs, (lo / c.fs, hi / c.fs), c.r.crest_context_s, span,
                            c.r.crest_min_s, c.r.crest_edge_trim_s)
        live = _live(c.ref, channel, c.r.dropout_min_len)
        res = crest_reading(pe, c.fs, a, b, c.r, live)
        layers.append(alt.Chart(pd.DataFrame({"a": [a], "b": [b]})).mark_rect(
            opacity=0.12, color=_ui.VIEW_COLOUR).encode(x="a:Q", x2="b:Q"))
        where = (f"the shaded {b - a:.2f} s ({a:.2f}-{b:.2f} s"
                 + (", the first interval mark in view)" if span else ", around the view)"))
        if res.label == "not read":
            text = (f"Crest factor: not read over {where}: the point band peaks at "
                    f"{res.peak_over_floor:.1f} times its floor, under {res.gate_cut:.1f}, "
                    "which noise alone reaches there. ")
        else:
            text = (f"Crest factor of the point band {res.crest:.1f} over {where}: reads as "
                    f"{res.label} (over {res.crest_cut:.1f} reads as transients, under "
                    f"{c.r.crest_interval_max:g} as none). A hint, not a verdict: the waveform "
                    "and your ear decide. ")
    if settle and (lo < settle or hi > c.n - settle):
        text += (f"Shaded grey: the first and last {1000 * settle / c.fs:.0f} ms, where the "
                 "envelopes hold the filters' start-up. ")
    _ui.draw_chart(alt.layer(*layers).properties(**_ui.sized(setup.cfg, ENVELOPE_HEIGHT_PX)),
                   key=f"envelope_{c.sk}", width=_ui.draw_width(setup.cfg),
                   alt="Band-energy envelopes of the view")
    bands = []
    if c.r.envelope_point_band_hz:
        a_, b_ = c.r.envelope_point_band_hz
        bands.append(f"point band {a_:g}-{b_:g} Hz (solid)")
    if c.r.envelope_interval_band_hz:
        a_, b_ = c.r.envelope_interval_band_hz
        bands.append(f"interval band {a_:g}-{b_:g} Hz (dashed)")
    st.caption(text + "Envelopes: " + " · ".join(bands) + ".")


def _pointer_panel(setup: Setup, c: Clip, editor: dict, channel: int) -> None:
    """Interval-band stretches no mark covers, shaded, with the trace they come from."""
    if not setup.cfg["review"]["unmarked_pointer"]["enabled"] or not setup.schema.intervals:
        return
    s = pointer_settings(setup.cfg)
    x = c.x[:, channel]
    t, ratio = floor_trace(x, c.fs, s)
    if not len(t):
        st.caption("The unmarked-band pointer is not drawn: the clip is too short.")
        return
    work = editor["work"]
    intervals = [(a / c.fs, b / c.fs) for k in setup.schema.intervals
                 for a, b, _ in work.intervals[k.name]]
    points = [q / c.fs for k in setup.schema.points for q, _ in work.points[k.name]]
    stretches = unmarked_stretches(x, c.fs, intervals, points, s)
    m = max(1, len(t) // int(setup.cfg["survey"]["columns"]))
    frame = pd.DataFrame({"t": t[::m], "r": ratio[::m]})
    layers = [alt.Chart(frame).mark_line(color=_ui.TRACE_COLOUR, strokeWidth=1).encode(
        x=alt.X("t:Q", title="seconds"), y=alt.Y("r:Q", title="band / floor")),
        alt.Chart(pd.DataFrame({"y": [s["floor_mult"]]})).mark_rule(
            color=_ui.GREY, strokeDash=[4, 3]).encode(y="y:Q")]
    if stretches:
        layers.append(alt.Chart(pd.DataFrame(stretches, columns=["a", "b"])).mark_rect(
            opacity=0.25, color="#cc79a7").encode(x="a:Q", x2="b:Q"))
    _ui.draw_chart(alt.layer(*layers).properties(height=ENVELOPE_HEIGHT_PX), key=f"pointer_{c.sk}",
                   width="stretch")
    if stretches:
        st.warning("Interval-band energy with no mark at "
                   + ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in stretches)
                   + ". Look and listen there before deciding: a steady buzz or clicks can raise "
                   "it too, so this says where to look, not what is there.")
    else:
        st.caption("Interval band over the clip's own floor; the dashed line is where a stretch "
                   "would be shaded. Nothing unmarked stands out.")


def _survey(setup: Setup, c: Clip, editor: dict, lo: int, hi: int, channel: int,
            show_marks: bool) -> None:
    """Every channel over the whole clip, each scaled to its own noise; the marks as ticks along
    the top. A click moves the view there."""
    d, fs, n = c.d, c.fs, c.n
    env = _ui.survey_env(c.ref, d)
    gap = 2.4 * d.survey_clip_sigma
    centres = (env["t_start"] + env["t_stop"] - 1) / 2 / fs
    rows = pd.concat([pd.DataFrame({"t": centres, "lo": env["lo"][:, k] - gap * k,
                                    "hi": env["hi"][:, k] - gap * k, "ch": k})
                      for k in range(c.n_ch)])
    xs = alt.Scale(domain=[-0.5 / fs, (n - 0.5) / fs], nice=False)
    top = float(np.max(env["hi"]))
    band = 0.5 * gap
    classes = setup.schema.classes
    yr = (float(np.min(env["lo"])) - gap * (c.n_ch - 1), top + band * len(classes))
    ys = alt.Scale(domain=list(yr), nice=False, zero=False)
    axis = alt.Axis(labels=False, title=None, grid=False, ticks=False, domain=False)
    layers = [alt.Chart(rows).mark_rule(strokeWidth=1).encode(
        x=alt.X("t:Q", title="seconds", scale=xs), y=alt.Y("lo:Q", axis=axis, scale=ys),
        y2="hi:Q", detail="ch:N",
        color=alt.condition(alt.datum.ch == channel, alt.value(_ui.TRACE_COLOUR),
                            alt.value(_ui.SURVEY_GREY)))]
    view = alt.Chart(pd.DataFrame({"a": [(lo - 0.5) / fs], "b": [(hi - 0.5) / fs]}))
    layers += [view.mark_rect(opacity=0.15, color=_ui.VIEW_COLOUR).encode(x="a:Q", x2="b:Q"),
               view.mark_rule(color=_ui.VIEW_COLOUR, strokeWidth=2).encode(x="a:Q")]
    layers.append(alt.Chart(pd.DataFrame({"t": [-0.5 / fs] * c.n_ch,
                                          "y": [-gap * k for k in range(c.n_ch)],
                                          "name": list(c.names)}))
                  .mark_text(align="left", baseline="bottom", dx=2, dy=-4,
                             fontSize=_ui.AXIS_FONT_PX, color=_ui.LABEL_COLOUR)
                  .encode(x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="name:N"))
    work = editor["work"]
    for i, cls in enumerate(classes):
        y_hi = top + band * (len(classes) - i)
        tick = {"y": alt.datum(y_hi), "y2": alt.datum(y_hi - 0.8 * band)}
        layers.append(alt.Chart(pd.DataFrame({"t": [(n - 0.5) / fs], "y": [y_hi],
                                              "name": [cls.name]}))
                      .mark_text(align="right", baseline="top", fontSize=_ui.AXIS_FONT_PX,
                                 color=_ui.LABEL_COLOUR)
                      .encode(x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="name:N"))
        if not show_marks:
            continue
        if cls.kind == "point" and work.points[cls.name]:
            layers.append(alt.Chart(pd.DataFrame({"t": [q / fs for q, _ in work.points[cls.name]]}))
                          .mark_rule(color=cls.colour, strokeWidth=1)
                          .encode(x=alt.X("t:Q", scale=xs), **tick))
        elif cls.kind == "interval" and work.intervals[cls.name]:
            layers.append(alt.Chart(pd.DataFrame([(a / fs, b / fs) for a, b, _ in
                                                  work.intervals[cls.name]], columns=["a", "b"]))
                          .mark_rect(color=cls.colour, opacity=0.6)
                          .encode(x=alt.X("a:Q", scale=xs), x2="b:Q", **tick))
    if setup.cfg["display"]["playhead"]:
        layers.append(_ui.playhead_layer(xs, yr))
    layers.append(_ui.nav_layer(0, n, fs, xs, yr, d.survey_columns))
    key = f"survey_{c.sk}_{st.session_state.get('epoch', 0)}"
    _ui.draw_chart(alt.layer(*layers).properties(height=int(setup.cfg["display"]["survey_height_px"])),
                   key=key, width="stretch",
                   on_select=lambda: _on_goto(key, c.key))
    st.caption("Every channel over the whole clip" + (", band-passed" if d.survey_band_passed
                                                       else "")
               + ", each scaled to its own noise. "
               + ("The marks are the ticks along the top, one row per class; the blue line "
                  if show_marks else "The blue line ")
               + "is where the view is. Click anywhere to move the view there.")


def _audio(setup: Setup, c: Clip, lo: int, hi: int, channel: int) -> None:
    a0, a1 = context_bounds(lo, hi, c.n, c.d.audio_context_len)
    au = st.columns(2)
    around = f"around this view ({(a1 - a0) / c.fs:.2f} s), {c.names[channel]}"
    au[0].caption(f"Listen: {around}")
    with au[0]:
        _ui.tracked_player(_ui.audio(c.ref, c.d, channel, a0, a1), f"Audio {around}",
                           "audio_view", a0 / c.fs)
    au[1].caption(f"Listen: the whole clip, {c.names[channel]}")
    with au[1]:
        _ui.tracked_player(_ui.audio(c.ref, c.d, channel, 0, c.n),
                           f"Audio of the whole clip, {c.names[channel]}", "audio_clip", 0.0)
    if setup.cfg["display"]["playhead"]:
        _ui.playhead_script({"audio_view": a0 / c.fs, "audio_clip": 0.0})


def _channel_picker(setup: Setup, c: Clip, lo: int, hi: int, default: int, mode: str) -> int:
    """Which channel is drawn in black. Labels stay fixed whatever the view, so the browser keeps
    the choice; the clarity of each channel in view sits on a caption beside it."""
    key = f"channel_{c.sk}"
    st.session_state.setdefault(key, default if 0 <= default < c.n_ch else 0)
    shown = int(st.radio("channel shown", list(range(c.n_ch)), key=key, horizontal=True,
                         format_func=lambda k: c.names[k], label_visibility="collapsed"))
    clar, note = clarity_in_view(setup, c, mode, lo, hi)
    st.caption(f"{note} · " + " · ".join(f"{c.names[k]} {clarity_text(clar[k])}"
                                          for k in range(c.n_ch)))
    return shown


def _marks_list(setup: Setup, c: Clip, editor: dict, ck: str, editable: bool) -> None:
    """The marks list, `marking.marks_list_max` to a page, with go to, remove and put back, and
    each proposed point's prominence. The marks in the view come first, marked `· in view`, then
    the rest in time order."""
    work, props, fs = editor["work"], editor["props"], c.fs
    cap = int(setup.cfg["marking"]["marks_list_max"])
    r = setup.cfg["review"]
    with st.expander("Marks list: go to, remove or put back", key=f"marks_list_{c.sk}"):
        st.caption(" · ".join(f"{k.name}: {_count(work, k.name)} marked"
                              for k in setup.schema.classes))
        channel = _channel(c)
        pe = _envelopes(c.ref, channel, c.r)[0]
        for cls in setup.schema.classes:
            if cls.kind == "point":
                items = sorted(set(work.points[cls.name]) | set(props.points[cls.name]))
            else:
                items = sorted(set(work.intervals[cls.name]) | set(props.intervals[cls.name]))
            if not items:
                continue
            lo, hi = _view_bounds(setup, c)

            def inside(item, lo=lo, hi=hi):
                return item[-2] > lo and item[0] < hi if len(item) == 3 else lo <= item[0] < hi
            here = [it for it in items if inside(it)]
            items = here + [it for it in items if not inside(it)]
            first, pages = 0, -(-len(items) // cap)
            if pages > 1:
                pk = f"rpage_{c.sk}_{cls.name}"
                if st.session_state.get(f"{pk}_lo") != lo:
                    st.session_state[pk] = 1        # the view moved: its marks are on page 1
                    st.session_state[f"{pk}_lo"] = lo
                st.session_state[pk] = min(int(st.session_state.get(pk, 1)), pages)
                first = (int(st.number_input(f"{cls.name} marks: page (of {pages})", 1, pages,
                                             step=1, key=pk)) - 1) * cap
            page = items[first:first + cap]
            st.caption(f"{cls.name} marks {first + 1}-{first + len(page)} of {len(items)}, "
                       f"the {len(here)} in view first")
            prom = None
            if cls.kind == "point" and pe is not None:
                prom = prominence(pe, np.array([p[0] for p in page]),
                                  round(float(r["prominence_window_s"]) * fs),
                                  float(r["prominence_floor_percentile"]))
            for j, item in enumerate(page):
                marked = item in (work.points[cls.name] if cls.kind == "point"
                                  else work.intervals[cls.name])
                proposed = item in (props.points[cls.name] if cls.kind == "point"
                                    else props.intervals[cls.name])
                when_ = (f"{_t(item[0], fs)} s" if cls.kind == "point"
                         else f"{_t(item[0], fs)}-{_t(item[1], fs)} s")
                what = ("proposed" if marked and proposed else "added or moved" if marked
                        else "removed")
                extra = f" · {prom[j]:.0f}x floor" if prom is not None else ""
                a, g, b = st.columns([3, 2, 2])
                a.write(f"{cls.name} {when_} · {c.names[item[-1]]} · {what}{extra}"
                        + (" · in view" if inside(item) else ""))
                tag = f"{c.sk}_{cls.name}_{'_'.join(map(str, item))}"
                # Each button names its mark, so a screen reader or a glance tells them apart.
                g.button(f"go to {when_}", key=f"go_{tag}", on_click=_go_to,
                         args=(ck, c.key, item[0] / fs))
                if marked:
                    b.button(f"remove {when_}", key=f"rm_{tag}", disabled=not editable,
                             on_click=_list_edit, args=(c.key, (cls.name, item, None),
                                                         f"Removed the {cls.name} at {when_}."))
                else:
                    b.button(f"put back {when_}", key=f"pb_{tag}", disabled=not editable,
                             on_click=_list_edit, args=(c.key, (cls.name, None, item),
                                                         f"Put back the {cls.name} at {when_}."))
        if any(cls.kind == "point" for cls in setup.schema.classes):
            st.caption("Prominence: the point-band envelope at the mark over the clip's quiet "
                       "floor. High means a transient, not necessarily song.")


def _list_edit(clip_key: str, edit: mk.Edit, message: str) -> None:
    editor = state("editors", {}).get(clip_key)
    if editor is not None:
        _edit(editor, [edit], message)
    _fresh()


# --------------------------------------------------------------------------------- the pile

def decision_row_labels() -> dict[str, str]:
    """The decision buttons' labels. Undo sits in a column three buttons wide."""
    return {"accept": "✓ Accept", "reject": "✗ Reject", "uncertain": "? Uncertain",
            "undo": "↶ Undo last decision (any clip)"}


def toolbar_rows(schema: LabelSchema) -> list[list[tuple[str, str]]]:
    """The toolbar as rows of (key in `KEYS`, `mode_<hotkey>` or `drop_<hotkey>`, label): moving
    the view, then the edit modes, then the class switches. At most `TOOLBAR_ROW_MAX` a row."""
    nav = [("step_back", "◀ step"), ("step_fwd", "step ▶"), ("prev_mark", "◀ mark"),
           ("next_mark", "mark ▶"), ("wider", "wider"), ("narrower", "narrower")]
    edit = [(f"mode_{KEYS['mode_move'][0]}", "Move view")]
    edit += [(f"mode_{c.hotkey.upper()}", f"Edit {c.name}") for c in schema.classes]
    edit += [("undo_edit", "Undo edit"), ("cancel", "Cancel")]
    rows = [nav]
    for i in range(0, len(edit), TOOLBAR_ROW_MAX):
        rows.append(edit[i:i + TOOLBAR_ROW_MAX])
    switches = [(f"drop_{c.hotkey.upper()}", f"Clear {c.name}") for c in schema.classes]
    for i in range(0, len(switches), TOOLBAR_ROW_MAX):
        rows.append(switches[i:i + TOOLBAR_ROW_MAX])
    return rows


def _toolbar(setup: Setup, c: Clip, editor: dict, mode: str, lo: int, hi: int,
             editable: bool) -> None:
    schema, n, fs = setup.schema, c.n, c.fs
    ck = f"centre_{c.sk}"
    centre = round(float(st.session_state.get(ck, (lo + hi) / 2 / fs)) * fs)
    times = mark_times(schema, editor["work"], mode)
    by_mode = {f"mode_{_mode_key(schema, m)}": m for m in (MOVE, *schema.names)}
    by_drop = {f"drop_{k.hotkey.upper()}": k for k in schema.classes}
    editing = mode != MOVE
    actions = {
        "step_back": dict(on_click=_step, args=(ck, c.key, lo, hi, n, fs, -1)),
        "step_fwd": dict(on_click=_step, args=(ck, c.key, lo, hi, n, fs, +1)),
        "prev_mark": dict(on_click=_go_mark, args=(ck, c.key, times, centre, fs, -1),
                          disabled=neighbour_mark(times, centre, -1) is None),
        "next_mark": dict(on_click=_go_mark, args=(ck, c.key, times, centre, fs, +1),
                          disabled=neighbour_mark(times, centre, +1) is None),
        "wider": dict(on_click=_zoom, args=(setup, c.key, c.dur, -1, editing)),
        "narrower": dict(on_click=_zoom, args=(setup, c.key, c.dur, +1, editing)),
        "undo_edit": dict(on_click=_undo_edit, args=(c.key,),
                          disabled=not editable or not editor["undo"]),
        "cancel": dict(on_click=_cancel, args=(c.key,), disabled=editor["pending"] is None),
    }
    for row in toolbar_rows(schema):
        cols = st.columns(TOOLBAR_ROW_MAX)[:len(row)]
        for slot, (name, label) in zip(cols, row, strict=True):
            if name in by_mode:
                m = by_mode[name]
                slot.button(label, key=name, on_click=_set_mode, args=(setup, c.key, m),
                            shortcut=_mode_key(schema, m), width="stretch",
                            type="primary" if mode == m else "secondary",
                            disabled=not editable and m != MOVE)
            elif name in by_drop:
                k = by_drop[name]
                has = k.name in editor["work"].marked_classes()
                proposed = k.name in editor["props"].marked_classes()
                slot.button(f"Clear {k.name}" if has else f"Re-add {k.name}", key=name,
                            on_click=_toggle_class, args=(c.key, k.name),
                            shortcut=f"Shift+{k.hotkey.upper()}", width="stretch", wrap=True,
                            disabled=not editable or (not has and not proposed),
                            help=(f"Remove every {k.name} mark" if has else
                                  f"Put the proposed {k.name} marks back" if proposed else
                                  f"No {k.name} was proposed on this clip"))
            else:
                slot.button(label, key=name, shortcut=KEYS[name][0], width="stretch",
                            **actions[name])


def _decision_row(setup: Setup, c: Clip, editor: dict, live: pd.Series | None,
                  decided: Decision | None, swept: float, seen_id: str, own_id: str) -> None:
    """Accept, Reject, Uncertain and Undo, with why a press would be refused said beside them.
    `own_id` is the id of this reviewer's last decision as the screen read it."""
    labels = decision_row_labels()
    b = st.columns([1, 1, 1, 3])
    undo_kw = dict(key=f"undo_{c.sk}", shortcut=KEYS["undo"][0], width="stretch",
                   on_click=_undo_decision, args=(setup, own_id), disabled=not own_id)
    if decided is not None:
        owner = str(live["reviewer"])
        other = owner != setup.reviewer
        asking_change = other and bool(state("ask_change", {}).get(c.key))
        if other and not asking_change:
            b[0].button("Change decision", key=f"change_{c.sk}", width="stretch", type="primary",
                        on_click=_request_change, args=(c.key,),
                        help="Asks first: this clip holds another reviewer's decision")
        else:
            b[0].button("Replace their decision" if other else "Change decision",
                        key=f"change_{c.sk}", width="stretch", type="primary",
                        on_click=_reopen, args=(setup, c.key, seen_id),
                        help="Reopens the clip: its decision is removed and it opens with the "
                             "marks it was saved with")
        b[3].button(labels["undo"], **undo_kw)
        at = when(str(live["decided_utc"]))
        if asking_change:
            st.warning(f"This clip holds another reviewer's decision ({owner}). Changing it "
                       "removes that decision and reopens the clip for you. Press Replace their "
                       "decision to go ahead.")
        st.caption(f"Decided {at} by {owner}. Change decision reopens it; "
                   f"{KEYS['undo'][0]} undoes your last decision, on whichever clip it was.")
        return
    work = editor["work"]
    drawn = ed.signature(work)
    asking_accept, asking, absent = _asking(setup, c, editor, swept)
    if asking_accept:
        b[0].button("Accept anyway", key=f"accept_anyway_{c.sk}", shortcut=KEYS["accept"][0],
                    width="stretch", on_click=_decide,
                    args=(setup, c, ACCEPT, drawn, seen_id, swept))
    else:
        b[0].button(labels["accept"], key=f"accept_{c.sk}", shortcut=KEYS["accept"][0],
                    width="stretch", on_click=_request_accept,
                    args=(setup, c, drawn, seen_id, swept))
    if asking:
        b[1].button("Reject anyway", key=f"reject_anyway_{c.sk}", shortcut=KEYS["reject"][0],
                    width="stretch", on_click=_decide,
                    args=(setup, c, REJECT, drawn, seen_id, swept))
    else:
        b[1].button(labels["reject"], key=f"reject_{c.sk}", shortcut=KEYS["reject"][0],
                    width="stretch", on_click=_request_reject,
                    args=(setup, c, drawn, seen_id, swept))
    b[2].button(labels["uncertain"], key=f"uncertain_{c.sk}", shortcut=KEYS["uncertain"][0],
                width="stretch", on_click=_decide,
                args=(setup, c, UNCERTAIN, drawn, seen_id, swept))
    b[3].button(labels["undo"], **undo_kw)
    probs = ed.problems(work, bool(setup.cfg["review"]["exclusive_classes"]), _tol(setup, c.fs))
    for p in probs:
        st.error(f"Accept is refused until this is fixed: {p}.")
    present = sorted(work.marked_classes(), key=setup.schema.names.index)
    if present:
        free = [k for k in setup.schema.names if k not in present]
        if free:
            row = st.columns(len(free) + 1)
            row[0].caption("Not checked on this clip (recorded neither present nor absent):")
            for slot, k in zip(row[1:], free, strict=True):
                slot.checkbox(f"{k} not checked", key=f"unexamined_{c.sk}_{k}")
    unexamined = unexamined_of(setup, c.key, work)
    st.caption("Accept saves " + (", ".join(f"{_count(work, k)} {k}" for k in present)
                                   if present else "nothing (nothing is marked)")
               + (f" and records {', '.join(absent)} as checked and absent" if absent else "")
               + (f"; {', '.join(unexamined)} not checked" if unexamined else "")
               + ". Reject saves no marks. Uncertain leaves the clip out."
               + (" Nothing was proposed here: if you see or hear song, mark it, or set the clip "
                  "aside, since a reject teaches that this audio is background."
                  if editor["props"].is_empty() else ""))


def _asking(setup: Setup, c: Clip, editor: dict, swept: float) -> tuple[bool, bool, list[str]]:
    """(Accept asks first, Reject asks first, the classes an accept records absent) for a clip
    not yet looked over."""
    absent = absent_if_accepted(setup, editor["work"], c.key)
    accept = bool(state("ask_accept", {}).get(c.key)) and swept < 1.0 and bool(absent)
    reject = bool(state("ask_reject", {}).get(c.key)) and swept < 1.0
    return accept, reject, absent


def ask_text(setup: Setup, kind: str, swept: float, absent: list[str]) -> str:
    """What the status line says while Accept or Reject waits for a second press."""
    width = _span_label(float(setup.cfg["review"]["sweep_max_view_s"]))
    seen = f"the views of {width} or narrower have shown {swept:.0%} of this clip"
    if kind == ACCEPT:
        return (f"Before you accept: {seen}. Accept records {', '.join(absent)} as checked and "
                f"absent, so any {' or '.join(absent)} in the rest is taught as background. "
                f"Step through the rest ({KEYS['step_fwd'][0]}), or press {KEYS['accept'][0]} "
                "again to accept anyway.")
    return (f"Before you reject: {seen}. A reject trains the whole clip as silence, so song "
            f"anywhere in it is taught as background. Step through the rest "
            f"({KEYS['step_fwd'][0]}), or press {KEYS['reject'][0]} again to reject anyway.")


def _count(work: mk.Marks, name: str) -> int:
    return len(work.points[name]) if name in work.points else len(work.intervals[name])


def _checklist(setup: Setup, c: Clip, editor: dict, swept: float,
               decided: Decision | None) -> str:
    """The steps for this clip, on one line."""
    width = _span_label(float(setup.cfg["review"]["sweep_max_view_s"]))
    counts = ed.counts(editor["work"], editor["props"])
    marks = ", ".join(f"{counts['written'][k]} {k}"
                      + (f" ({counts['added'][k]} added, {counts['dropped'][k]} removed)"
                         if counts["added"][k] or counts["dropped"][k] else "")
                      for k in setup.schema.names)
    steps = [(swept >= 1.0, f"look over the whole clip at {width} or narrower ({swept:.0%})"),
             (decided is not None, "decide: Accept (1), Reject (2) or Uncertain (3)")]
    return ("**Steps:** " + f"{'✓' if steps[0][0] else '○'} {steps[0][1]} · marks now: {marks} · "
            + f"{'✓' if steps[1][0] else '○'} {steps[1][1]}")


def _swept(setup: Setup, c: Clip, lo: int, hi: int) -> float:
    """The share of the clip shown in views of `review.sweep_max_view_s` or narrower since the
    view was first moved on it; opening the clip counts for nothing."""
    store = state("seen", {})
    seen = store.get(c.key)
    if seen is None or seen.size != c.n:
        seen = store[c.key] = np.zeros(c.n, dtype=bool)
    if state("moved", {}).get(c.key) and (hi - lo) / c.fs <= \
            float(setup.cfg["review"]["sweep_max_view_s"]) + 1e-12:
        coverage(seen, lo, hi)
    return float(seen.mean())


def _pile(setup: Setup, rs: ReviewState) -> None:
    order, n_all = setup.order, len(setup.order)
    sb = st.sidebar
    decided_keys = {k for k in order if k in rs.decisions}
    i = int(sb.number_input("clip (review order)", 1, n_all, step=1, key="clip_i"))
    sb.button("◀ previous clip", on_click=_set_clip, args=(i - 1, n_all), disabled=i <= 1,
              shortcut=KEYS["prev_clip"][0], width="stretch", key="prev_clip")
    sb.button("next clip ▶", on_click=_set_clip, args=(i + 1, n_all), disabled=i >= n_all,
              shortcut=KEYS["next_clip"][0], width="stretch", key="next_clip")
    nxt = _next_open(order, decided_keys, i)
    sb.button("next clip not decided", on_click=_set_clip, args=(nxt or i, n_all),
              disabled=nxt is None, shortcut=KEYS["next_open"][0], width="stretch",
              key="next_open")
    key = order[i - 1]
    _on_clip_change(setup, key)
    _ui.scroll_to_top_on(f"{PILE}:{key}")
    c = _load_clip(setup, key)
    sk = setup.key(key)
    live = rs.rows.get(key)
    decided = rs.decisions.get(key)
    st.subheader(f"{MODE_LABELS[PILE]} · clip {i} of {n_all} · key {sk}")
    if isinstance(c, str):
        _messages()
        _unshowable(setup, key, sk, c, live)
        return
    props = _proposals(setup, c)
    if isinstance(props, str):
        _messages()
        _unshowable(setup, key, sk, props, live)
        return
    try:
        editor = _editor(setup, c, props, live)
    except (OSError, ValueError) as exc:
        _messages()
        st.error(f"The marks saved for clip {sk} cannot be read: {_ui.sentence(safe(setup, exc))} "
                 "Do not edit them by hand; 'Change decision' is refused until this is fixed.")
        return
    _views_sidebar(setup, c)
    _help(setup, c)
    state("mode", MOVE)
    mode = st.session_state["mode"]
    if mode != MOVE and (mode not in setup.schema.names or decided is not None):
        mode = st.session_state["mode"] = MOVE
    lo, hi = _view_bounds(setup, c)
    st.session_state["_fs"] = c.fs
    editable = decided is None and (mode == MOVE or (
        (hi - lo) / c.fs <= _edit_span(setup) + 1e-9 and hi - lo <= _max_click_samples(setup)))
    swept = _swept(setup, c, lo, hi)
    note = setup.project.cands.note_of(key)
    st.sidebar.markdown(_checklist(setup, c, editor, swept, decided)
                        + f"  \ndecided {len(decided_keys)} of {n_all} · view "
                        + _span_label((hi - lo) / c.fs)
                        + (" · practice set" if setup.practice else "")
                        + (f"  \n{note}" if note else ""))
    if decided is None:
        st.sidebar.caption(EDITS_NOTE)
    text, colour, advice = _status(setup, c, mode, _channel(c), editor, decided, editable)
    if decided is None:
        asking_accept, asking_reject, absent = _asking(setup, c, editor, swept)
        if asking_accept or asking_reject:
            text = ask_text(setup, ACCEPT if asking_accept else REJECT, swept, absent)
            colour, advice = ASK_COLOUR, ""
    _ui.status_line(f"{text} {advice}" if advice else text, colour)
    if editor.get("restored") and decided is None:
        st.info("This clip opened with the marks it was saved with, not the proposals.")
    _messages()
    seen_id = last_row_id(read_decisions(setup.paths), key)
    own_id = last_own_id(read_decisions(setup.paths), setup.reviewer)
    _toolbar(setup, c, editor, mode, lo, hi, decided is None)
    channel = _channel_picker(setup, c, lo, hi, setup.project.cands.channel_of(key) or 0, mode)
    _view(setup, c, editor, lo, hi, channel, mode, editable, True, sk)
    # Under the view, so the view and its status line fit the window; the keys work anywhere.
    _decision_row(setup, c, editor, live, decided, swept, seen_id, own_id)
    _envelope_panel(setup, c, editor, lo, hi, channel)
    _pointer_panel(setup, c, editor, channel)
    _audio(setup, c, lo, hi, channel)
    _survey(setup, c, editor, lo, hi, channel, True)
    _marks_list(setup, c, editor, f"centre_{c.sk}", decided is None)
    _write_url(PILE, i, c, setup)


def _messages() -> None:
    """Show this run's message beside the controls, where the person is looking, and any message
    posted while drawing. A question the status line asks is also toasted."""
    toast = st.session_state.pop("_toast", None)
    if toast:
        st.toast(toast)
    _ui.show_flash(st.session_state.pop("_message", None), toast=False)
    _ui.show_flash(_ui.take_flash())


def _unshowable(setup: Setup, key: str, sk: str, why: str, live: pd.Series | None) -> None:
    """A clip that cannot be shown: say why, and offer to set it aside."""
    st.error(f"{_ui.sentence(why)} Set it aside and tell whoever runs the project.")
    if live is None:
        st.button("Set this clip aside (Uncertain)", key="set_aside", on_click=_set_aside,
                  args=(setup, key))


def _set_aside(setup: Setup, key: str) -> None:
    try:
        record_decision(setup.paths, setup.schema, key, Decision(UNCERTAIN), None, seen_id=None,
                        stamps=setup.project.decision_stamps(key),
                        fields=_stamp_fields(setup, setup.review_seed))
    except (OSError, ValueError) as exc:
        flash("error", f"Not saved: {safe(setup, exc)}")
        return
    flash("success", f"Clip {setup.key(key)} set aside as uncertain.")


# --------------------------------------------------------------------------------- sidebar

def _views_sidebar(setup: Setup, c: Clip) -> None:
    spans = clip_spans(setup, c.dur)
    cur = st.session_state.get("span")
    if cur not in spans:
        fits = [s for s in spans if cur is not None and s <= cur]
        st.session_state["span"] = fits[0] if fits else spans[0]
    views = st.sidebar.expander("View settings", key="view_settings")
    views.checkbox("show the other channels in grey", value=True, key="show_others")
    if c.d.point_band_hz is not None:
        views.checkbox("band-pass the waveform", value=True, key="band_passed")
    views.radio("view width", spans, key="span", horizontal=True, format_func=_span_label,
                on_change=_moved, args=(c.key,))
    ck = f"centre_{c.sk}"
    goto = st.session_state.pop("_goto", None)
    if goto is not None and goto[0] == c.key:
        st.session_state[ck] = goto[1]
    st.session_state[ck] = float(min(max(st.session_state.get(ck, c.dur / 2), 0.0), c.dur))
    views.number_input("centre (s)", 0.0, c.dur, step=float(st.session_state["span"]) / 2,
                       format="%.4f", key=ck, on_change=_moved, args=(c.key,))


def _help(setup: Setup, c: Clip | None) -> None:
    with st.sidebar.expander("Keys and help", key="help"):
        st.markdown(_ui.key_table(key_rows(setup)))
        st.caption(f"Each button also shows its key. {ALT_NOTE} " + KEYS_PAUSE
                   + " The status line above the view always says what the next click does.")
        if c is not None:
            st.caption(_ui.colour_note(c.d))


def _write_url(mode: str, i: int, c: Clip | None, setup: Setup) -> None:
    q = st.query_params
    q["mode"] = mode
    q["clip"] = str(i)
    if c is not None:
        q["t"] = f"{float(st.session_state.get(f'centre_{c.sk}', c.dur / 2)):.4f}"
        q["span"] = f"{float(st.session_state.get('span', _spans(setup)[0])):g}"
        m = st.session_state.get("mode", MOVE)
        q["edit"] = URL_MOVE if m == MOVE else m
    if mode == SPOT:
        q["stratum"] = str(st.session_state.get("stratum", ""))


def _restore_from_url(setup: Setup) -> None:
    """On a fresh session, open the mode, clip, view and stratum in the address bar. A value that
    does not fit this project is ignored."""
    q = st.query_params
    mode = q.get("mode")
    if mode in MODE_LABELS:
        st.session_state["mode_select"] = mode
    try:
        i = int(q.get("clip", 1))
    except ValueError:
        i = 1
    if mode == SPOT:
        st.session_state["spot_i"] = max(1, i)
    else:
        _set_clip(i, len(setup.order))
    try:
        span = float(q.get("span", "nan"))
    except ValueError:
        span = float("nan")
    if span in _spans(setup):
        st.session_state["span"] = span
    try:
        t = float(q.get("t", "nan"))
    except ValueError:
        t = float("nan")
    if math.isfinite(t) and mode != SPOT:
        k = setup.order[st.session_state["clip_i"] - 1]
        st.session_state[f"centre_{setup.key(k)}"] = t
    edit = q.get("edit")
    if edit == URL_MOVE:
        st.session_state["mode"] = MOVE
    elif edit in setup.schema.names:
        st.session_state["mode"] = edit
    if q.get("stratum"):
        st.session_state["stratum"] = st.session_state["_spot_stratum"] = q.get("stratum")


# --------------------------------------------------------------------------------- spot-check

SPOT_WHY = ("Accepting a detector's marks takes one click, so some accepted clips are wrong. This"
            " pass re-checks decided clips in a fixed random order and judges, for each group, "
            "the share of its clips in this stratum that would teach something wrong, at fixed "
            "checkpoints. A group's order is fixed once all its clips are decided, before any of "
            "them is shown, even when the round has already failed for another group. The result "
            "covers the clips in the round's order, not clips that enter the stratum later; a new"
            " round covers those. A group whose order is checked in full, every clip judged and "
            "none skipped, is a census: the exact share for those clips, with no bound, and it "
            "settles the round for the group. Each round is judged by the whole audit settings it"
            " started with, its grouping included. Only clips checked in order count, from the "
            "start of the order, and a skip counts as wrong. A verdict that finds the clip wrong "
            "keeps it out of training until its marks change, or a later round finds them good; "
            "a skip leaves it training as decided. Only a Good can be undone, and only before "
            "its group has a result; every other verdict asks for a second press. You re-check "
            "your own decisions, so the result covers slips, not a habit of misreading.")


def _why_spot() -> None:
    """The reason for the spot-check, folded to one line."""
    with st.expander("Why a spot-check: accepted clips can be wrong, and this estimates how "
                     "many", expanded=False):
        st.markdown(SPOT_WHY)


def _checked_in(setup: Setup, rs: ReviewState, stratum: Stratum) -> set[str]:
    """The clips counted as checked in a stratum's current round: a live verdict, a slip or a
    skip from it, or a clip decided again after it entered the round's order."""
    k = stratum.key
    return (set(rs.by_stratum.get(k, {})) | rs.slips.get(k, set()) | rs.skips.get(k, set())
            | setup.project.redecided(stratum, rs))


def _record_verdict(setup: Setup, key: str, verdict: str, decision: Decision,
                    stratum: Stratum, first_look: str, order: list[str], decision_id: str,
                    round_no: int) -> None:
    """Save one verdict on the decision the page was drawn with, in the round it showed; refused
    when the clip was decided again since, or a new round started."""
    if _too_soon("_last_verdict_at", _gap(setup)):
        flash("warning", "Ignored a verdict pressed straight after the last one.")
        return
    try:
        setup.project.record_verdict(key, verdict, stratum, decision_id=decision_id,
                                     round_no=round_no,
                                     fields={**_stamp_fields(setup, setup.audit_seed),
                                             "audited_decision": decision.kind,
                                             "audited_accepted": join(decision.accepted),
                                             "first_look": first_look})
    except DecisionConflict as exc:
        flash("warning", f"Not saved: {safe(setup, exc)}")
        return
    except (OSError, ValueError) as exc:
        flash("error", f"Not saved: {safe(setup, exc)}")
        return
    st.session_state["_last_verdict_at"] = datetime.now(UTC)
    i = order.index(key) + 1
    try:
        done = _checked_in(setup, setup.project.state(), stratum) | {key}
    except (OSError, ValueError):
        done = {key}
    nxt = _next_open(order, done, i)
    st.session_state["spot_i"] = nxt if nxt is not None else i
    label = "Correct" if verdict == "good" and decision.kind == REJECT else \
        verdict_vocabulary(setup.schema).get(verdict, verdict)
    undo = (f"{KEYS['undo'][0]} undoes it until its group has a result." if verdict == GOOD
            else "A verdict that counts as wrong stays on record.")
    flash("success", f"Clip {screen_key(key, setup.audit_seed)}: {label} saved. {undo}")


def verdict_keys(schema: LabelSchema) -> dict[str, str]:
    """Each verdict's key: its place in `verdict_vocabulary`, the same on every clip, whichever
    verdicts that clip is offered."""
    return dict(zip(verdict_vocabulary(schema), VERDICT_KEYS, strict=False))


def _press_verdict(verdict: str, setup: Setup, key: str, decision: Decision, stratum: Stratum,
                   first_look: str, order: list[str], decision_id: str, round_no: int) -> None:
    """Save a verdict press. Good is saved at once. Any other verdict cannot be undone, so its
    first press only asks, and a second press, after `review.min_decision_gap_s`, saves it."""
    asked = state("ask_verdict", {})
    tag = (key, decision_id, round_no)
    if verdict != GOOD and asked.get(tag) != verdict:
        asked.clear()
        asked[tag] = verdict
        st.session_state["_last_verdict_at"] = datetime.now(UTC)
        st.session_state["_toast"] = sure_text(setup.schema, verdict)
        return
    if _too_soon("_last_verdict_at", _gap(setup)):
        # Checked before the question is cleared, so a double press leaves it asking and the
        # next press after the gap records the verdict.
        flash("warning", "Ignored a verdict pressed straight after the last one.")
        return
    asked.pop(tag, None)
    _record_verdict(setup, key, verdict, decision, stratum, first_look, order, decision_id,
                    round_no)


def _undo_verdict(setup: Setup, seen_id: str) -> None:
    """Take back this reviewer's last verdict, as the screen saw it."""
    if _too_soon("_last_vundo_at", _gap(setup)):
        flash("warning", "Ignored a second undo pressed straight after the first.")
        return
    st.session_state["_last_vundo_at"] = datetime.now(UTC)
    try:
        key = setup.project.undo_last_verdict(setup.reviewer, seen_id)
    except DecisionConflict as exc:
        flash("warning", f"Not undone: {safe(setup, exc)}")
        return
    except (OSError, ValueError) as exc:
        flash("error", f"Not undone: {safe(setup, exc)}")
        return
    if key is None:
        flash("info", "You have no verdict to undo.")
        return
    flash("success", f"Removed your verdict on clip {screen_key(key, setup.audit_seed)}.")


def _toggle_heard(key: str, cls: str) -> None:
    heard = state("heard", {}).setdefault(key, set())
    heard.symmetric_difference_update({cls})


def _reveal(setup: Setup, key: str) -> None:
    """Record the first look and show the marks. The verdict guard starts here, so a verdict
    pressed in the same instant cannot judge marks nobody has seen."""
    heard = state("heard", {}).get(key, set())
    state("first_look", {})[key] = join(k for k in setup.schema.names if k in heard) or "none"
    st.session_state["_last_verdict_at"] = datetime.now(UTC)


def _start_round(setup: Setup, stratum: Stratum) -> None:
    try:
        r = setup.project.start_round(stratum, setup.reviewer)
    except DecisionConflict as exc:
        flash("warning", f"No new round: {safe(setup, exc)}")
        return
    except (OSError, ValueError) as exc:
        flash("error", f"No new round: {safe(setup, exc)}")
        return
    st.session_state["spot_i"] = 1
    flash("success", f"Round {r} of {stratum.label} started, in a new order.")


def _round_controls(setup: Setup, rs: ReviewState, stratum: Stratum, failed: bool) -> None:
    """The button that starts a new round, shown only when one may start, and what a failed round
    still waits for."""
    if not failed:
        if setup.project.new_round_allowed(stratum, rs):
            r = rs.round_of(stratum.key)
            st.button("Start a new spot-check round", key="new_round", type="primary",
                      on_click=_start_round, args=(setup, stratum))
            st.caption(f"Offered because round {r} is clean but does not cover the clips decided "
                       f"after its order was fixed. Round {r + 1} checks every decided clip of the "
                       "groups whose pile is closed, in a new order, with its own share of the "
                       f"error. The clips round {r} covered keep training while it runs. Starting "
                       "a round cannot be undone.")
        return
    r = rs.round_of(stratum.key)
    waiting = setup.project.waiting_for_new_round(stratum, rs)
    if not waiting:
        st.button("Start a new spot-check round", key="new_round", type="primary",
                  on_click=_start_round, args=(setup, stratum))
        st.caption(f"Offered because a group is not clean in round {r} and every clip in its "
                   f"order has been reopened or decided again since, so round {r + 1} checks the "
                   f"current decisions in a new order while round {r} stays on record. A clip "
                   "decided again with the marks found wrong stays out of training until a later "
                   "round finds it good. Starting a round cannot be undone.")
        return
    st.caption(f"Round {r} cannot pass. A new round can start once every clip in its order has "
               f"been reopened or decided again in the review pile; {len(waiting)} still stand "
               "as this round saw them.")
    with st.expander("Clips to decide again (review pile keys)"):
        st.write(", ".join(sorted(setup.key(k) for k in waiting)))


def _report(setup: Setup, rs: ReviewState, stratum: Stratum, order: list[str]) -> None:
    rep = setup.project.report(stratum, rs)
    lines = report_lines(rep, setup.project.group_name(cands=setup.project.view(stratum, rs)),
                         explain=False)
    body, verdict = (lines[1:-1], lines[-1]) if rep.closed else (lines[1:], None)
    with st.container(border=True):
        st.markdown(f"**Result so far · {stratum.label} · round {rep.round_no}**")
        for ln in body:
            st.write(ln)
        if verdict is not None:
            box = st.success if rep.passed else st.warning if rep.failed else st.info
            box(verdict)
        if stratum.kind == REJECT and rep.counted:
            got = wrong_clip_seconds(rep.counted, lambda k: _seconds_of(setup, k))
            st.caption(wrong_seconds_text(got))
        _round_controls(setup, rs, stratum, rep.failed)


def wrong_seconds_text(got) -> str:
    """The reject stratum's seconds line: how much of the counted audio lies in wrong clips."""
    out = (f"{got.wrong_s:.1f} of {got.counted_s:.1f} s in {got.n_wrong} of {got.n_counted} "
           "counted clips lie in a clip counted as wrong")
    if got.n_unread:
        out += f"; {got.n_unread} counted clip(s) could not be read and are left out"
    return out + "."


def _seconds_of(setup: Setup, key: str) -> float | None:
    try:
        return _seconds(ClipRef.of(setup.project.clip_paths[key], setup.cfg.n_channels))
    except (OSError, ValueError):
        return None


def _spot(setup: Setup, rs: ReviewState) -> None:
    sb = st.sidebar
    strata = setup.project.strata()
    by_key = {s.key: s for s in strata}
    if st.session_state.get("stratum") not in by_key:
        st.session_state["stratum"] = strata[0].key
    skey = sb.radio("stratum", list(by_key), key="stratum", format_func=lambda k: by_key[k].label)
    stratum = by_key[skey]
    try:
        if setup.project.needs_fix(stratum, rs):
            setup.project.fix_order(stratum, setup.reviewer)
            rs = setup.project.state()
    except (OSError, ValueError) as exc:
        st.error(f"The spot-check order cannot be saved, so no clip is shown: {safe(setup, exc)}")
        return
    order = setup.project.order(stratum, rs)
    checked = _checked_in(setup, rs, stratum) & set(order)
    round_no = rs.round_of(stratum.key)
    if not order:
        _why_spot()
        st.subheader(f"{MODE_LABELS[SPOT]} · {stratum.label}")
        cov = setup.project.coverage(stratum, rs)
        if cov.undecided:
            st.write(f"{cov.undecided} clip(s) are still undecided in the review pile. Checking "
                     "starts for a group when all its clips are decided, so the clips checked "
                     "are a random sample of all of them. Uncertain counts as decided.")
        else:
            st.write("Nothing decided falls in this stratum yet, so there is nothing to check "
                     "here. Decide clips in the review pile first.")
        names = setup.project.group_name(cands=setup.project.view(stratum, rs))
        for line in open_group_lines(setup.project.report(stratum, rs), names):
            st.write(line)
        _help(setup, None)
        _write_url(SPOT, 1, None, setup)
        return
    n = len(order)
    if "spot_i" not in st.session_state or st.session_state.get("_spot_stratum") != skey:
        first = _next_open(order, checked, 0)
        st.session_state["spot_i"] = first or 1
        st.session_state["_spot_stratum"] = skey
    st.session_state["spot_i"] = int(min(max(int(st.session_state["spot_i"]), 1), n))
    i = int(sb.number_input("clip (spot-check order)", 1, n, step=1, key="spot_i"))
    sb.caption("A clip checked out of order counts once every clip before it is checked.")
    sb.button("◀ previous clip", on_click=set_state, args=("spot_i", max(1, i - 1)),
              disabled=i <= 1, shortcut=KEYS["prev_clip"][0], width="stretch", key="sprev")
    sb.button("next clip ▶", on_click=set_state, args=("spot_i", min(n, i + 1)),
              disabled=i >= n, shortcut=KEYS["next_clip"][0], width="stretch", key="snext")
    nxt = _next_open(order, checked, i)
    sb.button("next clip not checked", on_click=set_state, args=("spot_i", nxt or i),
              disabled=nxt is None, shortcut=KEYS["next_open"][0], width="stretch",
              key="snext_open")
    key = order[i - 1]
    sk = screen_key(key, setup.audit_seed)
    own = last_own_id(read_verdicts(setup.paths), setup.reviewer, "verdict_id")
    sb.button("↶ Undo last verdict", key="vundo", shortcut=KEYS["undo"][0], width="stretch",
              on_click=_undo_verdict, args=(setup, own), disabled=not own)
    sb.caption(f"checked {len(checked)} of {n} in this stratum · {stratum.label}")
    _ui.scroll_to_top_on(f"{SPOT}:{skey}:{key}")
    st.subheader(f"{MODE_LABELS[SPOT]} · clip {i} of {n} · key {sk}")
    _messages()

    def below() -> None:
        # The result and the why sit under the clip, so the verdict and the view come first.
        _report(setup, rs, stratum, order)
        _why_spot()

    decision = rs.decisions.get(key)
    if key in setup.project.redecided(stratum, rs):
        st.info(f"Clip {sk} was decided again after it entered this round's order. This check "
                f"counts as wrong for round {round_no}, so there is nothing to judge here.")
        below()
        _write_url(SPOT, i, None, setup)
        return
    if decision is None or not stratum.holds(decision,
                                             setup.project.view(stratum, rs).bucket_of(key),
                                             setup.schema):
        now = decision.label() if decision is not None else "not decided"
        st.info(f"A verdict found clip {sk} wrong here on an earlier decision, so that slip "
                f"stays counted in this stratum. The clip now stands as {now}, outside this "
                "stratum, so there is nothing more to check here.")
        below()
        _write_url(SPOT, i, None, setup)
        return
    c = _load_clip(setup, key)
    _on_clip_change(setup, key)
    common = (setup, key, SKIP, decision, stratum, "", order, str(rs.rows[key]["decision_id"]),
              round_no)
    if isinstance(c, str):
        st.error(f"{_ui.sentence(c)} It cannot be judged, so record a skip. A skip counts as wrong "
                 "in this round.")
        st.button("Skip this clip", key="vskip", on_click=_record_verdict, args=common)
        below()
        return
    c = replace(c, sk=sk)
    path = setup.paths.annotation(key)
    try:
        saved = (_saved_marks(setup, c) if decision.kind != UNCERTAIN else None)
    except (OSError, ValueError):
        saved = None
    if saved is None or not path.is_file() or \
            file_stamp(path) != str(rs.rows[key]["annotation_stamp"]):
        st.error("The marks this decision wrote are missing or changed since it was saved, so "
                 "nothing on screen could be judged. Decide the clip again in the review pile; "
                 "record a skip here.")
        st.button("Skip this clip", key="vskip", on_click=_record_verdict, args=common)
        below()
        return
    editor = {"work": saved, "props": saved, "undo": [], "pending": None}
    st.session_state["mode"] = MOVE
    _views_sidebar(setup, c)
    _help(setup, c)
    lo, hi = _view_bounds(setup, c)
    look = state("first_look", {}).get(key)
    blind_first = stratum.first_look and look is None and key not in checked
    if blind_first:
        _ui.status_line("First look: the marks are hidden. Press each class you see or hear "
                        f"(none is a valid answer), then Show the marks ({KEYS['reveal'][0]}).",
                        _ui.VIEW_COLOUR)
        heard = state("heard", {}).get(key, set())
        cols = st.columns(TOOLBAR_ROW_MAX)
        for j, cls in enumerate(setup.schema.classes):
            on = cls.name in heard
            cols[j % TOOLBAR_ROW_MAX].button(f"{'✓ ' if on else ''}{cls.name}",
                                             key=f"heard_{cls.hotkey.upper()}",
                                             shortcut=f"Shift+{cls.hotkey.upper()}",
                                             width="stretch",
                                             type="primary" if on else "secondary",
                                             on_click=_toggle_heard, args=(key, cls.name))
        st.button("Show the marks", key="reveal", shortcut=KEYS["reveal"][0], type="primary",
                  on_click=_reveal, args=(setup, key))
        st.caption("With the marks drawn, a check tends to confirm what is on screen; a look "
                   "without them first can find song they left out. Your answer is saved with "
                   "the verdict.")
    else:
        _verdict_row(setup, key, decision, stratum, look or "", order, checked, rs, round_no)
    channel = _channel_picker(setup, c, lo, hi, setup.project.cands.channel_of(key) or 0, MOVE)
    _view(setup, c, editor, lo, hi, channel, MOVE, False, not blind_first, f"spot_{sk}")
    if not blind_first and key not in checked:
        _verdict_notes(setup, key, look or "")
    _envelope_panel(setup, c, editor, lo, hi, channel, not blind_first)
    _audio(setup, c, lo, hi, channel)
    _survey(setup, c, editor, lo, hi, channel, not blind_first)
    below()
    _write_url(SPOT, i, c, setup)


VERDICT_CAPTION = ("Good means every mark is right and nothing is missing, including the classes "
                   "recorded as absent.")


def _verdict_row(setup: Setup, key: str, decision: Decision, stratum: Stratum, look: str,
                 order: list[str], checked: set[str], rs: ReviewState, round_no: int) -> None:
    sk = screen_key(key, setup.audit_seed)
    labels = verdict_vocabulary(setup.schema)
    if key in checked:
        row = rs.by_stratum_rows.get(stratum.key, {}).get(key)
        if row is None:
            what = ("skipped in this round, and the skip counts as wrong"
                    if key in rs.skips.get(stratum.key, set())
                    else "a verdict found this clip wrong here on an earlier decision, and that "
                         "slip stays counted")
            _ui.status_line(f"Checked: {what}. Its current decision is not checked in this "
                            "round.", _ui.VIEW_COLOUR)
            return
        v = str(row["verdict"])
        shown = "Correct" if v == "good" and decision.kind == REJECT else labels.get(v, v)
        _ui.status_line(f"Checked: {shown} ({verdict_help(v, setup.schema)}), "
                        f"{when(str(row['audited_utc']))}. {KEYS['undo'][0]} removes your last "
                        "verdict only, and only a Good before its group has a result.",
                        _ui.VIEW_COLOUR)
        return
    offered = set(verdicts_for(decision, setup.schema))
    keys = verdict_keys(setup.schema)
    decision_id = str(rs.rows[key]["decision_id"])
    asked = state("ask_verdict", {}).get((key, decision_id, round_no))
    if asked in offered:
        _ui.status_line(sure_text(setup.schema, asked), ASK_COLOUR)
    elif decision.kind == REJECT:
        _ui.status_line("Rejected: no marks. Look and listen for any song the reject would teach "
                        "as background, then give a verdict.", _ui.VIEW_COLOUR)
    else:
        _ui.status_line(f"{decision.label()}. Are the marks right, and is nothing missed? Give a "
                        "verdict.", _ui.VIEW_COLOUR)
    args = (setup, key, decision, stratum, look, order, decision_id, round_no)
    vs = list(labels)
    for start in range(0, len(vs), TOOLBAR_ROW_MAX):
        cols = st.columns(TOOLBAR_ROW_MAX)
        for j, v in enumerate(vs[start:start + TOOLBAR_ROW_MAX]):
            label = "✓ Correct" if v == GOOD and decision.kind == REJECT else labels[v]
            sure = v == asked and v in offered
            kw = {"shortcut": keys[v]} if v in keys else {}
            cols[j].button(f"Sure? {label}" if sure else label, key=f"v_{v}_{sk}",
                           width="stretch", disabled=v not in offered,
                           type="primary" if sure else "secondary",
                           help=verdict_help(v, setup.schema), on_click=_press_verdict,
                           args=(v, *args), **kw)


def sure_text(schema: LabelSchema, verdict: str) -> str:
    """What the status line says while a verdict waits for its second press."""
    what = verdict_vocabulary(schema)[verdict]
    return (f"Sure? Press {verdict_keys(schema).get(verdict, 'it')} again to record {what!r}. It "
            "counts this clip as wrong and cannot be undone.")


def _verdict_notes(setup: Setup, key: str, look: str) -> None:
    """What the verdicts mean, under the view."""
    if look:
        st.caption(f"Your first look: {look.replace('|', ', ')}.")
    st.caption(VERDICT_CAPTION)
    review_key = setup.key(key)
    st.caption("A verdict that finds this clip wrong keeps it out of training; a skip does not. "
               "Only a Good can be undone; any other verdict cannot, so it asks for a second "
               "press. A verdict does not change "
               f"the decision; to change the marks, open key {review_key} in the review pile (the "
               "sidebar's 'go to key'). Once its place in the order is fixed, deciding it again "
               "counts it as wrong in this round, so give the verdict first.")


# --------------------------------------------------------------------------------- the page

def _welcome(setup: Setup) -> None:
    if not setup.practice or st.session_state.get("welcome_dismissed"):
        return
    st.info(f"**This is a practice set.** Its proposals carry deliberate errors. Review it as you "
            f"would real clips, then compare what you saved with {ANSWERS_FILE} in the folder: "
            "your saves are in review/accepted/, one file per clip named by its clip_key (the "
            "name in answers.csv), not by the key on screen. Open 'Keys and help' in the "
            "sidebar for every key.")
    st.button("Got it", key="dismiss_welcome", on_click=set_state,
              args=("welcome_dismissed", True))


def _training_summary(setup: Setup, rs: ReviewState) -> None:
    """What trains now, and the state of each training gate, in a sidebar expander."""
    try:
        table = setup.project.training_table(rs)
        gates = setup.project.gate_lines(rs)
    except (OSError, ValueError) as exc:
        st.sidebar.caption(f"Training summary unavailable: {safe(setup, exc)}")
        return
    counts = table["status"].value_counts()
    with st.sidebar.expander("Training", key="training_summary"):
        st.caption(f"{int(table['trains'].sum())} clip(s) train. "
                   + ", ".join(f"{int(counts.get(s, 0))} {w}" for s, w in STATUS_WORDS.items())
                   + ".")
        for line in gates:
            st.caption(line)


def _break_reminder(setup: Setup) -> None:
    minutes = float(setup.cfg["review"]["break_reminder_min"])
    started = st.session_state.setdefault("_started", datetime.now(UTC))
    if minutes and not st.session_state.get("_break_said") and \
            (datetime.now(UTC) - started).total_seconds() > minutes * 60:
        st.session_state["_break_said"] = True
        st.toast(f"You have been reviewing for over {minutes:g} minutes. A short break keeps "
                 "missed song down.")


def main(argv: list[str] | None = None) -> None:
    """Draw the review page. Runs inside a Streamlit script run."""
    _ui.page_setup("drosomark: review")
    message = _ui.take_flash()
    if message:
        st.toast(message[1])      # at once: a click that starts the next run cannot lose it
    st.session_state["_message"] = message
    try:
        setup = launch(argv)
    except LaunchRefused as exc:
        _refusal_page(exc)
        st.stop()
    _log_session(setup)
    if "mode_select" not in st.session_state:
        _restore_from_url(setup)
    try:
        rs = setup.project.state()
    except (OSError, ValueError) as exc:
        st.error(f"The review records cannot be read, so nothing can be saved: "
                 f"{_ui.sentence(safe(setup, exc))} Do not edit them by hand; ask whoever runs "
                 "the project.")
        st.stop()
    sb = st.sidebar
    n_dec = sum(k in rs.decisions for k in setup.order)
    sb.markdown(f"**reviewer {setup.reviewer}** · decided {n_dec} of {len(setup.order)}"
                + (" · **practice set**" if setup.practice else ""))
    mode = sb.radio("mode", list(MODE_LABELS), key="mode_select", format_func=MODE_LABELS.get,
                    horizontal=True)
    sb.caption("Review pile: decide each clip. Spot-check: re-check decided clips to measure how "
               "many are wrong." if mode == PILE else
               "Spot-check: verdicts on decided clips. The review pile is where clips are "
               "decided.")
    sb.text_input("go to key (from either screen)", key="go_key")
    sb.button("Open this key", key="go_key_button", width="stretch", on_click=_go_key,
              args=(setup, rs))
    if setup.convention_problem:
        sb.warning("The marking convention cannot be read, so decisions carry no convention "
                   f"stamp: {setup.convention_problem}")
    if rs.stale_decisions:
        sb.warning(f"{rs.stale_decisions} decision(s) were made on an earlier version of their "
                   "clip or proposals. They are ignored, not deleted; those clips are back in "
                   "the pile.")
    if rs.stale_verdicts:
        sb.caption(f"{rs.stale_verdicts} verdict(s) were made on marks since changed, and are "
                   "ignored.")
    _training_summary(setup, rs)
    _welcome(setup)
    _break_reminder(setup)
    if mode == PILE:
        if n_dec == len(setup.order) and setup.order:
            st.success(f"All {len(setup.order)} clips are decided. Spot-check them next "
                       "(mode, in the sidebar).")
        _pile(setup, rs)
    else:
        _spot(setup, rs)


if __name__ == "__main__":
    main()
