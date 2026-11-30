"""The hand-marking app: mark every class of the label schema by hand, on any number of channels.

Start it with Streamlit::

    streamlit run <path of this file> -- --dir <folder> --annotator <id> [--config <file.yaml>]

Without --config, `<folder>/config.yaml` is used when it exists, else the packaged defaults.
`SCRIPT` holds this file's path. From Python, `main(argv)` draws the page and must run inside a
Streamlit script run; `argv` is the list after `--`, and None reads `sys.argv[1:]`.

The folder holds `clips/<key>.<ext>` (any format with a reader), `annotation_queue.csv` and
`annotations/<id>/`. Marks are saved after every change to `annotations/<id>/<key>_annotations.csv`,
notes to `annotations/<id>/notes.md`, and the tool's fingerprint and each save to
`annotations/<id>/marking_tool.log`. That folder is made for an annotator on the roster.
Sign-offs go to `annotations/reviewed.csv`. A folder holding `PRACTICE.txt` is a practice set: its
work is never packaged to be sent back.

With no marking convention configured, a sign-off records an empty convention stamp, as
`drosomark sign-off` does.

A click stores the sample under the cursor and nothing else. No detector output is shown, and
nothing drawn ever decides where a mark goes.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from drosomark.apps import _ui
from drosomark.apps._ui import ClipRef, flash, set_state, state
from drosomark.apps.keys import ALT_NOTE, MARK_KEYS, hotkey_problem
from drosomark.cli import (
    ANNOTATIONS_DIR,
    ANSWERS_FILE,
    CLIPS_DIR,
    PRACTICE_MARKER,
    RETURNS_DIR,
    Refused,
    check_not_practice,
    clip_files,
    config_path,
)
from drosomark.config import Config, load_config
from drosomark.display import (
    Display,
    clarity,
    clarity_null,
    context_bounds,
    coverage,
    filter_settling_s,
    frequency_edges,
    own_clarity_null,
    resolve_display,
    spectrogram_cells,
    step_centre,
    trace_frame,
    window_bounds,
)
from drosomark.protocol import marks as mk
from drosomark.protocol.convention import ConventionError, ConventionStamp, stamp_from_config
from drosomark.protocol.ledger import (
    CHANGED,
    CLASS_SEPARATOR,
    REVIEW_LEDGER,
    UNVERIFIED,
    SignOffRefused,
    read_ledger_from_config,
    sign_off_from_config,
    signed_state,
)
from drosomark.protocol.names import check_annotator_id
from drosomark.protocol.provenance import (
    DEFAULT_LIBRARIES,
    TOOL_LOG,
    ToolMismatch,
    check_pinned_tool,
    combined_sha256,
    file_sha256,
    format_line,
    log_save,
    session_fields,
    tool_hashes,
)
from drosomark.protocol.queue import QUEUE_FILE, assigned_from_config
from drosomark.protocol.returns import new_pack_stamp, package_return
from drosomark.protocol.review.ledger import DECISIONS_FILE, REVIEW_DIR
from drosomark.readers import import_readers, registered_extensions
from drosomark.schema import LabelClass, LabelSchema

SCRIPT = Path(__file__).resolve()
NOTES_FILE = "notes.md"
APP_LIBRARIES = ("streamlit", "altair")
MOVE = ":move"          # the mode that only moves the view; no class name can hold a colon
URL_MOVE = "move"       # Move view in the address bar

KEYS = MARK_KEYS
DIGIT_CHANNELS = 10
# Buttons per toolbar row, and the longest label, so every label reads in full on a 1150 px
# window with the sidebar open.
TOOLBAR_ROW_MAX = 6
LABEL_MAX = 12
# Dash patterns that tell the classes of one kind apart without colour.
DASHES: tuple[tuple[list[int], str], ...] = (([], "solid"), ([8, 4], "long dashes"),
                                             ([2, 3], "dots"), ([8, 3, 2, 3], "dash-dot"))
PENDING_DASH = [3, 3]


class LaunchRefused(Exception):
    """The tool cannot start on this setup. The message says what to fix."""


# --------------------------------------------------------------------------------- setup

@dataclass(frozen=True)
class Setup:
    """Everything a run needs that does not depend on the clip on screen."""

    cfg: Config
    root: Path
    annotator: str
    ann_dir: Path
    ledger: Path
    queue_path: Path
    clip_paths: dict[str, Path]
    keys: list[str]
    stamp: ConventionStamp
    practice: bool

    @property
    def schema(self) -> LabelSchema:
        return self.cfg.schema

    @property
    def log(self) -> Path:
        return self.ann_dir / TOOL_LOG


@dataclass(frozen=True)
class Clip:
    """The clip on screen: its samples, rate, resolved display settings and channel names."""

    key: str
    ref: ClipRef
    x: np.ndarray
    fs: int
    d: Display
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
                            "<folder> --annotator <id> [--config <settings.yaml>]")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """`--dir`, `--annotator` and the optional `--config`, refused as LaunchRefused."""
    ap = _Parser(prog="drosomark mark", description="Mark clips by hand.")
    ap.add_argument("--dir", type=Path, required=True,
                    help="the folder holding clips/ and annotation_queue.csv")
    ap.add_argument("--annotator", required=True, help="your annotator id")
    ap.add_argument("--config", type=Path, default=None, help="the project settings file")
    return ap.parse_args(sys.argv[1:] if argv is None else argv)


def check_hotkeys(schema: LabelSchema) -> None:
    """Refuse a class hotkey that this app or Streamlit already uses."""
    problem = hotkey_problem(schema, ("marking",))
    if problem is not None:
        raise LaunchRefused(problem)


def find_clips(root: Path) -> dict[str, Path]:
    """Clip files by key, found as the command line finds them; none at all is refused."""
    try:
        out = clip_files(root)
    except Refused as exc:
        raise LaunchRefused(f"{_ui.sentence(exc)} Check --dir: it is the folder that holds "
                            f"{CLIPS_DIR}/ and {QUEUE_FILE}.") from None
    if not out:
        raise LaunchRefused(f"{root / CLIPS_DIR} holds no clip file. Clips are files ending in "
                            f"{', '.join(registered_extensions())}.")
    return out


def resolve_path(cfg: Config, value: str, root: Path) -> Path:
    """A path from the settings: relative to the settings file's folder, or to the project
    folder `root` when the packaged defaults are used."""
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (cfg.source.parent if cfg.source is not None else root) / p
    return p


def _check_ledger(cfg: Config, ledger: Path, annotator: str, keys: list[str],
                  stamp: ConventionStamp) -> None:
    """Refuse a sign-off record that holds this annotator's sign-offs from another pass: made
    under another convention, or for clips not assigned to them."""
    try:
        led = read_ledger_from_config(cfg, ledger)
    except (ValueError, OSError) as exc:
        raise LaunchRefused(f"the sign-off record {ledger} cannot be read, so no clip can be "
                            f"signed off: {_ui.sentence(exc)} Do not delete it; ask whoever runs "
                            "the project.") from None
    if led is None or not len(led):
        return
    mine = led[led["annotator"] == annotator]
    other = mine[mine["convention_sha256"] != stamp.sha256]
    stray = mine[~mine["clip_key"].isin(set(keys))]
    if len(other) or len(stray):
        r = (other if len(other) else stray).iloc[0]
        raise LaunchRefused(
            f"{ledger} holds sign-offs by {annotator} that do not belong to this pass: "
            f"{len(other)} made under another convention and {len(stray)} for clips not "
            f"assigned to you (e.g. {r['clip_key']}, version {r['convention_version'] or 'none'})."
            " That is a folder left from an earlier pass. Nothing was changed. Keep that file as "
            "it is and start in a fresh folder, or ask whoever runs the project.")


def launch(argv: list[str] | None) -> Setup:
    """Every check made before a mark can be made, or LaunchRefused saying what to fix."""
    args = parse_args(argv)
    root = Path(args.dir).expanduser()
    if not root.is_dir():
        raise LaunchRefused(f"there is no folder {root}. Check --dir: it is the folder that "
                            f"holds {CLIPS_DIR}/ and {QUEUE_FILE}.")
    if (root / REVIEW_DIR / DECISIONS_FILE).is_file():
        raise LaunchRefused(f"{root} is a review project: it holds {REVIEW_DIR}/{DECISIONS_FILE}. "
                            "A marking project is a separate folder, so hand marks and reviewed "
                            "proposals never share a folder. Start one with `drosomark init`.")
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
    clip_paths = find_clips(root)
    try:
        annotator = check_annotator_id(args.annotator)
    except ValueError as exc:
        raise LaunchRefused(f"{_ui.sentence(exc)} Check --annotator.") from None
    roster = cfg["assignment"]["annotators"]
    if not roster:
        raise LaunchRefused("the settings list no annotators, so no sign-off can be recorded. "
                            "List the ids allowed to mark under assignment.annotators.")
    if annotator not in roster:
        raise LaunchRefused(f"annotator {annotator!r} is not in assignment.annotators "
                            f"({', '.join(roster)}). Check --annotator for a typo, or add the "
                            "id to the settings.")
    ann_dir = root / ANNOTATIONS_DIR / annotator
    queue_path = root / QUEUE_FILE
    try:
        keys = assigned_from_config(cfg, queue_path, annotator, clip_paths)
    except (OSError, ValueError) as exc:
        raise LaunchRefused(str(exc)) from None
    try:
        stamp = stamp_from_config(cfg)
    except ConventionError as exc:
        raise LaunchRefused(f"sign-off would refuse every clip: {exc}") from None
    manifest = cfg["marking"]["tool_manifest"]
    if manifest is not None:
        try:
            check_pinned_tool(resolve_path(cfg, manifest, root))
        except (ToolMismatch, ValueError, OSError) as exc:
            raise LaunchRefused(str(exc)) from None
    ledger = root / ANNOTATIONS_DIR / REVIEW_LEDGER
    _check_ledger(cfg, ledger, annotator, keys, stamp)
    if not keys:
        raise LaunchRefused(f"no clips are assigned to {annotator} in {queue_path}. Check --dir "
                            "and --annotator, or ask whoever runs the project.")
    # Made only once every check has passed, so a refused start leaves the folder as it was.
    try:
        ann_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LaunchRefused(f"cannot make the folder {ann_dir} for your marks: {exc}. Check that "
                            "--dir is a folder you can write to.") from None
    return Setup(cfg=cfg, root=root, annotator=annotator, ann_dir=ann_dir, ledger=ledger,
                 queue_path=queue_path, clip_paths=clip_paths, keys=keys, stamp=stamp,
                 practice=(root / PRACTICE_MARKER).is_file())


def _refusal_page(exc: LaunchRefused) -> None:
    st.subheader("drosomark: mark")
    st.error(f"This tool will not start: {exc}")
    st.caption(f"The folder given with --dir holds {CLIPS_DIR}/ (one file per clip), "
               f"{QUEUE_FILE} (columns order, clip_key) and {ANNOTATIONS_DIR}/<annotator id>/. "
               "If the fix is in the settings file, reload this page. If it is --dir or "
               "--annotator, stop the tool (Ctrl+C) and start it again.")


def _log_path(p: Path | None) -> str:
    return "none" if p is None else quote(str(p.resolve()), safe="/\\:")


def _log_session(setup: Setup) -> None:
    """Write a session line whenever the tool's files, the convention or the settings differ
    from the last line this session wrote. Streamlit reloads edited code without a restart, so
    this is checked on every run. The line names the project, settings and convention files,
    with spaces written as %20."""
    cfg_sha = file_sha256(setup.cfg.source) if setup.cfg.source is not None else None
    key = (combined_sha256(tool_hashes()), setup.stamp.sha256, cfg_sha, setup.annotator)
    if st.session_state.get("_logged") == key:
        return
    try:
        fields = session_fields("mark", setup.annotator, setup.stamp,
                                libraries=DEFAULT_LIBRARIES + APP_LIBRARIES)
        fields["config_sha256"] = cfg_sha or "none"
        fields["project"] = _log_path(setup.root)
        fields["config_file"] = _log_path(setup.cfg.source)
        fields["convention_file"] = _log_path(setup.stamp.path)
        with setup.log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(format_line(fields))
    except OSError as exc:
        st.error(f"Cannot write in {setup.ann_dir}: {exc}. The folder must be writable before any "
                 "mark is made.")
        st.stop()
    st.session_state["_logged"] = key


# --------------------------------------------------------------------------------- small helpers

def channel_names(cfg: Config, n: int) -> tuple[str, ...]:
    """The configured channel names, or `channel 0`, `channel 1`, ..."""
    names = cfg["channels"]["names"]
    return tuple(names) if names else tuple(f"channel {i}" for i in range(n))


def _digits(fs: int) -> int:
    return max(4, math.ceil(math.log10(fs)))


def _t(n: int | float, fs: int) -> str:
    """A sample index as seconds, to the clip's sample resolution."""
    return f"{n / fs:.{_digits(fs)}f}"


def _span_label(s: float) -> str:
    return f"{s * 1000:g} ms" if s < 1 else f"{s:g} s"


def _duration(s: float) -> str:
    return f"{s:.1f} s" if s >= 0.1 else f"{1000 * s:.0f} ms"


def _mode_label(mode: str) -> str:
    return "Move view" if mode == MOVE else f"Mark {mode}"


def _mode_key(schema: LabelSchema, mode: str) -> str:
    return KEYS["mode_move"][0] if mode == MOVE else schema.get(mode).hotkey.upper()


def _dash(schema: LabelSchema, cls: LabelClass) -> tuple[list[int], str]:
    same = schema.points if cls.kind == "point" else schema.intervals
    return DASHES[same.index(cls) % len(DASHES)]


def _pending_key(clip_key: str) -> str:
    return f"pending_{clip_key}"


def key_rows(schema: LabelSchema, n_channels: int) -> list[tuple[str, str]]:
    """Every key binding, for the help panel: the class hotkeys, the channel digits and `KEYS`."""
    rows = [(KEYS["mode_move"][0], KEYS["mode_move"][1])]
    rows += [(c.hotkey.upper(), f"Mark {c.name}: " + ("a click marks one at the sample clicked"
                                                      if c.kind == "point" else
                                                      "one click starts it, the next ends it"))
             for c in schema.classes]
    if n_channels <= DIGIT_CHANNELS:
        rows.append((f"0-{n_channels - 1}" if n_channels > 1 else "0", "choose the channel"))
    rows += [(k, what) for name, (k, what) in KEYS.items() if name != "mode_move"]
    return rows


# --------------------------------------------------------------------------------- marks state

def _marks(setup: Setup, c: Clip) -> tuple[mk.Marks, bool]:
    """This clip's marks, and whether its file changed since the screen read it (a second tab, a
    synced copy). Checked on every run, so a stale screen is never judged finished."""
    store = state("marks", {})
    path = mk.annotation_path(setup.ann_dir, c.key)
    if c.key not in store:
        try:
            fp = mk.fingerprint(path)
            m = mk.read_marks(path, c.fs, setup.schema, c.n_ch, n_samples=c.n)
        except (ValueError, OSError) as exc:
            st.error(f"This clip's marks file cannot be opened safely, so nothing was changed: "
                     f"{_ui.sentence(exc)} Report the clip key rather than editing the file by "
                     "hand.")
            st.stop()
        store[c.key] = m
        state("fingerprint", {})[c.key] = fp
        return m, False
    try:
        now = mk.fingerprint(path)
    except OSError:
        now = "unreadable"
    return store[c.key], now != st.session_state["fingerprint"].get(c.key)


def _fresh_selection() -> None:
    """Hand the next click a new marking chart: a sample still selected on a chart sends nothing
    when clicked again."""
    st.session_state["mark_epoch"] = st.session_state.get("mark_epoch", 0) + 1


def _reload(clip_key: str) -> None:
    _fresh_selection()
    for k in ("marks", "fingerprint", "undo"):
        state(k, {}).pop(clip_key, None)
    st.session_state[_pending_key(clip_key)] = None
    flash("info", "Read the marks again from the file. Undo history for this clip is cleared.")


def _cancel_pending(clip_key: str) -> None:
    st.session_state[_pending_key(clip_key)] = None
    _fresh_selection()


UNLOCK_HINT = "Tick 'allow changes to this signed-off clip' first."


def lock_reason(setup: Setup, clip_key: str) -> str | None:
    """Why no change may be made to this clip now, or None.

    Read from the sign-off record at the moment of the change, so a sign-off made in another tab
    locks the very next change, and an unreadable record locks every clip. A clip this annotator
    signed off is locked until unlocked, unless its file changed since the sign-off (it then
    waits for a new sign-off)."""
    try:
        led = read_ledger_from_config(setup.cfg, setup.ledger)
    except (ValueError, OSError):
        return ("The sign-off record cannot be read, so nothing was changed. Do not edit it by "
                "hand; ask whoever runs the project.")
    if st.session_state.get(f"unlock_{clip_key}") or led is None or not len(led):
        return None
    state_ = signed_state(led, setup.ann_dir, clip_key, setup.annotator)
    if state_ is not None and state_ != CHANGED:
        return f"This clip is signed off, so nothing was changed. {UNLOCK_HINT}"
    return None


def sign_off_state(setup: Setup, clip_key: str) -> str | None:
    """This annotator's sign-off of the clip: `ledger.CURRENT`, `CHANGED` (the marks file differs
    from the one signed off), `UNVERIFIED` (the record holds no hash of it), or None."""
    try:
        led = read_ledger_from_config(setup.cfg, setup.ledger)
    except (ValueError, OSError):
        return None
    return signed_state(led, setup.ann_dir, clip_key, setup.annotator)


def _commit(setup: Setup, clip_key: str, marks: mk.Marks, edit: mk.Edit,
            undo: bool = True) -> bool:
    """Apply one edit, write the file and record it for Undo, all or nothing. A refused change,
    a file changed elsewhere or a failed write leaves the screen and the file as they were."""
    path = mk.annotation_path(setup.ann_dir, clip_key)
    reason = lock_reason(setup, clip_key)
    if reason is not None:
        flash("warning", reason)
        return False
    if st.session_state.get("marks", {}).get(clip_key) is not marks:
        # A click from a chart drawn before 'Reload' carries the marks the reload replaced.
        flash("error", "The clip was reloaded, so this change was not saved. Make it again.")
        return False
    try:
        now = mk.fingerprint(path)
    except OSError as exc:
        flash("error", f"Could not read the marks file, so nothing was saved: {exc}.")
        return False
    if now != st.session_state["fingerprint"].get(clip_key):
        flash("error", "This clip's marks file was changed elsewhere (another tab or a synced "
                       "copy). Nothing was saved. Press 'Reload this clip from its file' first.")
        return False
    try:
        # Checks the file again under its lock, so another tab's save in between is not lost.
        st.session_state["fingerprint"][clip_key] = mk.commit_edit(marks, edit, path, now)
    except mk.StaleFileError:
        flash("error", "This clip's marks file was changed elsewhere (another tab or a synced "
                       "copy). Nothing was saved. Press 'Reload this clip from its file' first.")
        return False
    except ValueError as exc:
        flash("warning", f"{str(exc)[:1].upper()}{str(exc)[1:]}. Nothing was changed.")
        return False
    except OSError as exc:
        flash("error", f"Could not save, so the change was undone: {exc}. Close the file in any "
                       "other program and try again.")
        return False
    try:
        log_save(setup.log, clip_key, st.session_state["fingerprint"][clip_key])
    except OSError as exc:
        flash("warning", f"The change was saved, but the log line could not be written: {exc}.")
    if undo:
        state("undo", {}).setdefault(clip_key, []).append(edit)
    return True


def _refused(ok: bool) -> bool:
    if not ok:
        _fresh_selection()
    return ok


def _undo(setup: Setup, clip_key: str, marks: mk.Marks) -> None:
    """Undo the last change on this clip only."""
    _fresh_selection()
    stack = state("undo", {}).get(clip_key, [])
    if stack and _commit(setup, clip_key, marks, mk.invert_edit(stack[-1]), undo=False):
        stack.pop()
        flash("success", "Undone.")


def nearest_mark(schema: LabelSchema, marks: mk.Marks, mode: str, n: int, lo: int,
                 hi: int) -> tuple[str, tuple] | None:
    """(class, mark) of the mark in view [lo, hi) nearest sample `n`: of the class being marked,
    or of any class in Move view. An interval is at distance 0 from a sample inside it."""
    classes = schema.classes if mode == MOVE else (schema.get(mode),)
    best = None
    for k in classes:
        if k.kind == "point":
            items = [(abs(q - n), p) for p in marks.points[k.name] for q in (p[0],)
                     if lo <= q < hi]
        else:
            items = [(max(a - n, n - b, 0), p) for p in marks.intervals[k.name]
                     for a, b in (p[:2],) if b > lo and a < hi]
        for dist, item in items:
            if best is None or dist < best[0]:
                best = (dist, k.name, item)
    return None if best is None else (best[1], best[2])


def _last_click(clip_key: str) -> int | None:
    last = st.session_state.get("last_click")
    return last[1] if last is not None and last[0] == clip_key else None


def _delete_near(setup: Setup, c: Clip, marks: mk.Marks, mode: str, lo: int, hi: int) -> None:
    """Delete the mark nearest the last click on this clip, within the view."""
    n = _last_click(c.key)
    if n is None:
        flash("info", f"Nothing deleted: {KEYS['delete_near'][0]} deletes the mark nearest your "
                      "last click on this clip, and there has been no click yet.")
        return
    hit = nearest_mark(setup.schema, marks, mode, n, lo, hi)
    if hit is None:
        flash("info", "Nothing deleted: no mark is in the view.")
        _fresh_selection()
        return
    _delete(setup, c.key, marks, (hit[0], hit[1], None))


def _delete(setup: Setup, clip_key: str, marks: mk.Marks, edit: mk.Edit) -> None:
    cls, item, _ = edit
    if _commit(setup, clip_key, marks, edit):
        flash("success", f"Deleted {cls} at {_t(item[0], marks.fs)} s. "
                         f"{KEYS['undo'][0]} undoes it.")
    _fresh_selection()


# --------------------------------------------------------------------------------- navigation

def _moved() -> None:
    """Record that the person moved the view on this clip: the whole-clip look counts only then."""
    st.session_state["moved"] = True


def _step(ck: str, lo: int, hi: int, n: int, fs: int, direction: int) -> None:
    st.session_state[ck] = step_centre(lo, hi, n, fs, direction)
    _moved()


def _jump(ck: str, lo: int, hi: int, n: int, fs: int, by: int) -> None:
    st.session_state[ck] = min(max(((lo + hi) // 2 + by) / fs, 0.0), n / fs)
    _moved()


def mark_times(schema: LabelSchema, marks: mk.Marks, mode: str) -> list[int]:
    """The samples the mark keys step through, sorted: the marks of the class being marked, or
    of every class in Move view. An interval counts at its start."""
    classes = schema.classes if mode == MOVE else (schema.get(mode),)
    out = []
    for k in classes:
        out += ([q for q, _ in marks.points[k.name]] if k.kind == "point"
                else [a for a, _, _ in marks.intervals[k.name]])
    return sorted(set(out))


def neighbour_mark(times: list[int], centre: int, direction: int) -> int | None:
    """The first mark after (`direction` +1) or before (-1) the sample `centre`, or None."""
    if direction > 0:
        return next((t for t in times if t > centre), None)
    return next((t for t in reversed(times) if t < centre), None)


def _go_mark(ck: str, schema: LabelSchema, marks: mk.Marks, mode: str, centre: int, fs: int,
             direction: int) -> None:
    t = neighbour_mark(mark_times(schema, marks, mode), centre, direction)
    if t is None:
        flash("info", "No more marks that way.")
        return
    st.session_state[ck] = t / fs
    _moved()


def _go_to(ck: str, t_s: float) -> None:
    st.session_state[ck] = t_s
    _moved()


def _strip_len(schema: LabelSchema, mode: str, d: Display) -> int:
    if mode != MOVE and schema.get(mode).kind == "interval":
        return d.interval_context_strip_len
    return d.context_strip_len


def _set_clip(i: int, n_keys: int) -> None:
    st.session_state["clip_i"] = int(min(max(i, 1), n_keys))


def _next_unsigned(keys: list[str], signed: dict, i: int) -> int | None:
    """The next clip in queue order that is not signed off, after this one, then from the top."""
    order = list(range(i + 1, len(keys) + 1)) + list(range(1, i))
    return next((j for j in order if keys[j - 1] not in signed), None)


def _zoom(spans: list[float], by: int) -> None:
    cur = st.session_state.get("span", spans[0])
    i = spans.index(cur) if cur in spans else 0
    st.session_state["span"] = spans[min(max(i + by, 0), len(spans) - 1)]
    _moved()


def _set_mode(mode: str) -> None:
    st.session_state["mode"] = mode


def _on_channel_select() -> None:
    st.session_state["channel"] = int(st.session_state["channel_select"])


def _on_clip_change(setup: Setup, clip_key: str) -> None:
    """A new clip opens in Move view at the widest span with nothing started, so its first click
    is never a mark and a start made on another clip cannot be ended here."""
    prev = st.session_state.get("clip_key")
    if prev == clip_key:
        return
    st.session_state["seen"] = {}
    st.session_state["moved"] = False
    st.session_state.pop("confirm_sign_off", None)
    st.session_state.pop("just_signed", None)
    if prev is not None:
        st.session_state["mode"] = MOVE
        st.session_state["span"] = st.session_state["span_keep"] = \
            float(setup.cfg["marking"]["spans_s"][0])
        if st.session_state.get(_pending_key(prev)) is not None:
            flash("warning", "The interval started on the previous clip was not ended, so it was "
                             "cancelled.")
    for k in [k for k in st.session_state if str(k).startswith("pending_")]:
        st.session_state[k] = None
    st.session_state["clip_key"] = clip_key


# --------------------------------------------------------------------------------- clicks

def _picked(key: str, names: tuple[str, ...], field: str):
    """The value newly selected on navigation chart `key`: of its selection parameters, the one
    that differs from the last event on this chart."""
    sel = (st.session_state.get(key) or {}).get("selection") or {}
    now = {nm: ((sel.get(nm) or [{}])[0]).get(field) for nm in names}
    seen = state("_picked", {})
    before = seen.get(key, {})
    seen[key] = now
    changed = [now[nm] for nm in names if now[nm] is not None and now[nm] != before.get(nm)]
    if len(changed) > 1:
        flash("error", "Two clicks arrived together, so neither was used. Click again, one at a "
                       "time.")
        _fresh_selection()
        return None
    if changed:
        return changed[0]
    present = [v for v in now.values() if v is not None]
    return present[0] if len(present) == 1 else None


def _on_goto(key: str, counter: str) -> None:
    """Re-centre the view on a clicked time. It moves the view, never a mark."""
    t = _picked(key, ("goto", "goto_s"), "t")
    if t is not None:
        st.session_state["_goto_t"] = float(t)
        ck = st.session_state.get("clip_key")
        if ck is not None:
            fs = st.session_state.get("_fs")
            if fs:
                st.session_state["last_click"] = (ck, round(float(t) * fs))
        st.session_state[counter] = st.session_state.get(counter, 0) + 1
        _moved()


def _nav_chart(chart, counter: str, **kw) -> None:
    key = f"{counter}_{state(counter, 0)}"
    _ui.draw_chart(chart, key=key, on_select=lambda: _on_goto(key, counter), **kw)


def _new_clicks(key: str, names: tuple[str, ...]) -> tuple[list[tuple[str, int]], bool]:
    """Every sample newly clicked on marking chart `key` since its last event, as (panel, sample),
    and whether the event only took a sample out of the selection. The click layers toggle, so two
    clicks merged into one event both arrive. A sample clicked twice leaves the selection, and that
    is reported, never read as a click."""
    sel = (st.session_state.get(key) or {}).get("selection") or {}
    now = {nm: [int(v["n"]) for v in (sel.get(nm) or [])
                if isinstance(v, dict) and v.get("n") is not None] for nm in names}
    seen = state("_picked", {})
    before = seen.get(key, {})
    seen[key] = now
    added = [(nm, v) for nm in names for v in now[nm] if v not in before.get(nm, [])]
    if not added and all(now[nm] == before.get(nm, []) for nm in names):
        present = [(nm, v) for nm in names for v in now[nm]]
        return (present if len(present) == 1 else []), False
    return added, not added


def _on_pick(key: str, setup: Setup, c: Clip, marks: mk.Marks, channel: int, mode: str) -> None:
    clicks, undone = _new_clicks(key, ("pick_w", "pick_p"))
    if undone:
        _fresh_selection()
        flash("warning", "That click landed on a sample you had already clicked, so nothing was "
                         "marked. Click again if you meant it.")
        return
    if not clicks:
        return
    # The chart was drawn for `mode` and `channel`; a key pressed just before the click changes
    # them before the page is redrawn.
    if mode != st.session_state.get("mode", mode) or \
            channel != int(st.session_state.get("channel", channel)):
        _fresh_selection()
        flash("warning", "The channel or mode changed as you clicked, so nothing was marked. "
                         "Click again.")
        return
    if len(clicks) > 1 and setup.schema.get(mode).kind != "point":
        _fresh_selection()
        flash("error", "Two clicks arrived together, so neither was marked. Click again, one at "
                       "a time.")
        return
    for _, n in clicks:
        _on_click(setup, c, marks, n, channel, mode)


def _on_click(setup: Setup, c: Clip, marks: mk.Marks, n: int, channel: int, mode: str) -> None:
    """What a marking click does. `n` is the clicked column's sample index and nothing else."""
    st.session_state["last_click"] = (c.key, int(n))
    pk = _pending_key(c.key)
    pending = st.session_state.get(pk)
    reason = lock_reason(setup, c.key)
    if reason is not None:
        # A started interval is dropped too: its end could only be saved after an unlock.
        st.session_state[pk] = None
        _fresh_selection()
        flash("warning", reason)
        return
    cls = setup.schema.get(mode)
    where = f"{_t(n, c.fs)} s on {c.names[channel]}"
    if cls.kind == "point":
        if _refused(_commit(setup, c.key, marks, (cls.name, None, (n, channel)))):
            flash("success", f"Saved: {cls.name} at {where}.")
        return
    if pending is not None and pending["cls"] != cls.name:
        other = setup.schema.get(pending["cls"])
        _fresh_selection()
        flash("warning", f"A {other.name} is started and not ended, so nothing was marked. Press "
                         f"{other.hotkey.upper()} to end it, or X to cancel it.")
        return
    if pending is None:
        st.session_state[pk] = {"n": n, "channel": channel, "cls": cls.name}
        flash("success", f"{cls.name} started at {where}. Now click where it ends.")
        return
    if n == pending["n"]:
        _fresh_selection()
        flash("warning", f"Both clicks landed on the same sample, so no {cls.name} was made. "
                         f"Click where the {cls.name} ends.")
        return
    a, b = sorted((pending["n"], n))
    # The interval belongs to the channel its start was marked on; the end may be found on any.
    if _refused(_commit(setup, c.key, marks, (cls.name, None, (a, b, pending["channel"])))):
        st.session_state[pk] = None
        _fresh_selection()
        flash("success", f"Saved: {cls.name} {_t(a, c.fs)}-{_t(b, c.fs)} s on "
                         f"{c.names[pending['channel']]}.")


# --------------------------------------------------------------------------------- chart layers

def _own_marks(schema: LabelSchema, marks: mk.Marks, lo: int, hi: int, fs: int,
               pending: dict | None, on_spectrogram: bool = False,
               upto: int | None = None) -> list[alt.Chart]:
    """The annotator's own marks as layers. Points are lines and intervals shaded bands with edge
    lines, each class in its colour and dash pattern. On a spectrogram only interval edges are
    drawn, white over a wider black so they show on any shade. `upto` shades a started interval
    from its start to that sample."""
    out = []
    for cls in schema.points:
        if on_spectrogram:
            continue
        p = [q / fs for q, _ in marks.points[cls.name] if lo <= q < hi]
        if p:
            out.append(alt.Chart(pd.DataFrame({"t": p})).mark_rule(
                color=cls.colour, strokeDash=_dash(schema, cls)[0]).encode(x="t:Q"))
    for cls in schema.intervals:
        s = [(a / fs, b / fs) for a, b, _ in marks.intervals[cls.name]
             if b > lo - 0.5 and a < hi - 0.5]
        if not s:
            continue
        dash = _dash(schema, cls)[0]
        edges = alt.Chart(pd.DataFrame({"t": [v for ab in s for v in ab]}))
        if on_spectrogram:
            out += [edges.mark_rule(color="black", strokeWidth=4, clip=True).encode(x="t:Q"),
                    edges.mark_rule(color="white", strokeWidth=2, strokeDash=dash,
                                    clip=True).encode(x="t:Q")]
        else:
            out.append(alt.Chart(pd.DataFrame(s, columns=["a", "b"])).mark_rect(
                color=cls.colour, opacity=0.08, clip=True).encode(x="a:Q", x2="b:Q"))
            out.append(edges.mark_rule(color=cls.colour, strokeWidth=2, strokeDash=dash,
                                       clip=True).encode(x="t:Q"))
    if pending is not None:
        colour = schema.get(pending["cls"]).colour
        if upto is not None:
            a, b = sorted((pending["n"], upto))
            if b > lo and a < hi:
                out.append(alt.Chart(pd.DataFrame({"a": [(max(a, lo) - 0.5) / fs],
                                                   "b": [(min(b, hi) - 0.5) / fs]}))
                           .mark_rect(color=colour, opacity=0.15).encode(x="a:Q", x2="b:Q"))
        if lo <= pending["n"] < hi:
            start = alt.Chart(pd.DataFrame({"t": [pending["n"] / fs]}))
            if on_spectrogram:
                out.append(start.mark_rule(color="black", strokeWidth=4).encode(x="t:Q"))
            out.append(start.mark_rule(color="white" if on_spectrogram else colour,
                                       strokeWidth=2, strokeDash=PENDING_DASH).encode(x="t:Q"))
    return out


def _click_layer(name: str, lo: int, hi: int, fs: int, xs: alt.Scale,
                 yr: tuple[float, float]) -> alt.Chart:
    """`_ui.click_layer`: one click column per sample of the view."""
    return _ui.click_layer(name, lo, hi, fs, xs, yr)


def _panel_title(schema: LabelSchema, kind: str) -> str:
    return "/".join(c.name for c in (schema.points if kind == "point" else schema.intervals)) \
        + " Hz"


def _spec(setup: Setup, c: Clip, channel: int, kind: str, lo: int, hi: int, xs: alt.Scale,
          height: int) -> tuple[alt.Chart, tuple[float, float]]:
    """One spectrogram panel over [lo, hi). A view holding more than `display.max_chart_cells`
    cells has its columns max-pooled, so a short loud event keeps its level in a long view."""
    panel = getattr(c.d, kind)
    t, f, db, limits = _ui.spectrogram(c.ref, channel, panel, c.d)
    cells = spectrogram_cells(t, f, db, panel, (lo - 0.5) / c.fs, (hi - 0.5) / c.fs, limits,
                              int(setup.cfg["display"]["max_chart_cells"]))
    chart = _ui.spectrogram_layer(cells, panel, f, xs, c.d.colour_span_db,
                                  _panel_title(setup.schema, kind),
                                  _ui.chart_width(setup.cfg), height)
    return chart, frequency_edges(f, panel)


# --------------------------------------------------------------------------------- panels

def _survey(setup: Setup, c: Clip, lo: int, hi: int, marks: mk.Marks, channel: int) -> None:
    """Every channel over the whole clip, each in units of its own noise, the selected one dark;
    the marks are ticks in a band per class above the top row."""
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
    trace = alt.Chart(rows).mark_rule(strokeWidth=1).encode(
        x=alt.X("t:Q", title="seconds", scale=xs), y=alt.Y("lo:Q", axis=axis, scale=ys),
        y2="hi:Q", detail="ch:N",
        color=alt.condition(alt.datum.ch == channel, alt.value(_ui.TRACE_COLOUR),
                            alt.value(_ui.SURVEY_GREY)))
    view = alt.Chart(pd.DataFrame({"a": [(lo - 0.5) / fs], "b": [(hi - 0.5) / fs]}))
    layers = [trace, view.mark_rect(opacity=0.15, color=_ui.VIEW_COLOUR).encode(x="a:Q", x2="b:Q"),
              view.mark_rule(color=_ui.VIEW_COLOUR, strokeWidth=2).encode(x="a:Q")]
    layers.append(alt.Chart(pd.DataFrame({"t": [-0.5 / fs] * c.n_ch,
                                          "y": [-gap * k for k in range(c.n_ch)],
                                          "name": list(c.names)}))
                  .mark_text(align="left", baseline="bottom", dx=2, dy=-4,
                             fontSize=_ui.AXIS_FONT_PX, color=_ui.LABEL_COLOUR)
                  .encode(x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="name:N"))
    for i, cls in enumerate(classes):
        y_hi = top + band * (len(classes) - i)
        tick = {"y": alt.datum(y_hi), "y2": alt.datum(y_hi - 0.8 * band)}
        label = alt.Chart(pd.DataFrame({"t": [(n - 0.5) / fs], "y": [y_hi], "name": [cls.name]}))
        layers.append(label.mark_text(align="right", baseline="top", fontSize=_ui.AXIS_FONT_PX,
                                      color=_ui.LABEL_COLOUR)
                      .encode(x=alt.X("t:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="name:N"))
        if cls.kind == "point" and marks.points[cls.name]:
            layers.append(alt.Chart(pd.DataFrame({"t": [q / fs for q, _ in
                                                        marks.points[cls.name]]}))
                          .mark_rule(color=cls.colour, strokeWidth=1)
                          .encode(x=alt.X("t:Q", scale=xs), **tick))
        elif cls.kind == "interval" and marks.intervals[cls.name]:
            layers.append(alt.Chart(pd.DataFrame([(a / fs, b / fs) for a, b, _ in
                                                  marks.intervals[cls.name]], columns=["a", "b"]))
                          .mark_rect(color=cls.colour, opacity=0.6)
                          .encode(x=alt.X("a:Q", scale=xs), x2="b:Q", **tick))
    if setup.cfg["display"]["playhead"]:
        layers.append(_ui.playhead_layer(xs, yr))
    layers.append(_ui.nav_layer(0, n, fs, xs, yr, d.survey_columns))
    _nav_chart(alt.layer(*layers).properties(height=int(setup.cfg["display"]["survey_height_px"])),
               "survey_key", width="stretch")
    st.caption("Every channel over the whole clip" + (", band-passed" if d.survey_band_passed
                                                       else "")
               + ", each scaled to its own noise. Your marks are the ticks along the top, one row "
               "per class; the blue line is where the view is. Click anywhere to move the view "
               "there.")
    if env["dead"].any():
        st.caption("Flat channel(s), drawn at zero: "
                   + ", ".join(c.names[k] for k in np.flatnonzero(env["dead"])))


def _strip(setup: Setup, c: Clip, shown: np.ndarray, lo: int, hi: int, channel: int,
           marks: mk.Marks, pending: dict | None, y_ref: float, mode: str) -> None:
    """The selected channel over the strip length around the view, with the view outlined and
    the marks on it. A click moves the view. While marking an interval class it is longer and
    has the interval spectrogram under it; a started interval is shaded up to the view."""
    d, fs, n = c.d, c.fs, c.n
    interval = mode != MOVE and setup.schema.get(mode).kind == "interval"
    a, b = context_bounds(lo, hi, n, _strip_len(setup.schema, mode, d))
    frame, raw = trace_frame(shown[:, channel:channel + 1], fs, a, b, d.view_max_raw)
    ymax = max(float(y_ref), float(np.abs(frame[["lo", "hi"]].to_numpy()).max())) * 1.1 or 1.0
    xs = alt.Scale(domain=[(a - 0.5) / fs, (b - 0.5) / fs], nice=False)
    ys = alt.Scale(domain=[-ymax, ymax])
    base = alt.Chart(frame)
    trace = (base.mark_line(color=_ui.TRACE_COLOUR, strokeWidth=1) if raw
             else base.mark_rule(color=_ui.TRACE_COLOUR)).encode(
        x=alt.X("t:Q", scale=xs, title=None),
        y=alt.Y("lo:Q", scale=ys, axis=_ui.y_axis("strip", labels=False, ticks=False)),
        **({} if raw else {"y2": "hi:Q"}))
    box = alt.Chart(pd.DataFrame({"a": [(lo - 0.5) / fs], "b": [(hi - 0.5) / fs]})).mark_rect(
        color=_ui.VIEW_COLOUR, opacity=0.15, stroke=_ui.VIEW_COLOUR, strokeWidth=2).encode(
        x="a:Q", x2="b:Q")
    centre = (lo + hi) // 2
    h = int(setup.cfg["display"]["context_strip_height_px"])
    if interval and d.interval is not None:
        h = h * 2 // 3       # two panels in the height of one, so the view stays on screen
    layers = [trace, box, *_own_marks(setup.schema, marks, a, b, fs, pending, upto=centre)]
    if setup.cfg["display"]["playhead"]:
        layers.append(_ui.playhead_layer(xs, (-ymax, ymax)))
    layers.append(_ui.nav_layer(a, b, fs, xs, (-ymax, ymax), d.survey_columns))
    chart = alt.layer(*layers).properties(**_ui.sized(setup.cfg, h))
    with st.container(gap=None):
        _nav_chart(chart, "strip_key", width=_ui.draw_width(setup.cfg),
                   alt=f"The strip: {c.names[channel]} over {(b - a) / fs:g} s around the view")
        if interval and d.interval is not None:
            spec, fr = _spec(setup, c, channel, "interval", a, b, xs, h)
            lower = [spec, box,
                     *_own_marks(setup.schema, marks, a, b, fs, pending, on_spectrogram=True,
                                 upto=centre),
                     _ui.nav_layer(a, b, fs, xs, fr, d.survey_columns, name="goto_s")]
            _nav_chart(alt.layer(*lower).properties(**_ui.sized(setup.cfg, h)),
                       "strip_spec_key", width=_ui.draw_width(setup.cfg),
                       alt="The strip's interval spectrogram")



def _view(setup: Setup, c: Clip, shown: np.ndarray, lo: int, hi: int, channel: int, mode: str,
          marks: mk.Marks, show_others: bool, y_ref: float) -> None:
    """The marking view. `shown` is only drawn here; nothing read from it sets where a mark goes.

    Point marks are clicked on the waveform. An interval edge may be clicked on the waveform or
    the point spectrogram, never the interval panel: its long windows smear an edge in time. On
    any panel a click lands on a one-sample column, so it stores a sample.
    """
    d, fs = c.d, c.fs
    cfg_d = setup.cfg["display"]
    sel, raw = trace_frame(shown[:, channel:channel + 1], fs, lo, hi, d.view_max_raw)
    sel = sel.assign(ch=channel)
    others, others_raw = None, False
    if show_others and c.n_ch > 1:
        # The other channels are context only: min/max at one column per pixel is enough.
        rest = [k for k in range(c.n_ch) if k != channel]
        # Only the view is copied, never the whole clip.
        others, others_raw = trace_frame(shown[lo:hi][:, rest], fs, 0, hi - lo,
                                         min(d.view_max_raw,
                                             2 * _ui.columns_budget(setup.cfg, d)))
        others["t"] += lo / fs
        others["ch"] = np.asarray(rest)[others["ch"].to_numpy()]
    drawn = sel if others is None else pd.concat([sel, others])
    ymax = max(float(y_ref), float(np.abs(drawn[["lo", "hi"]].to_numpy()).max())) * 1.1 or 1.0
    xs = alt.Scale(domain=[(lo - 0.5) / fs, (hi - 0.5) / fs], nice=False)
    ys = alt.Scale(domain=[-ymax, ymax])
    marking = mode != MOVE
    point_mode = marking and setup.schema.get(mode).kind == "point"
    settle = math.ceil(d.settling_s * fs) if point_mode and d.settling_s else 0
    band = interval_trace_band(setup, c, mode)
    if band is not None:
        settle = math.ceil(filter_settling_s(*band, fs) * fs)
    wave = _ui.edge_layers(lo, hi, c.n, settle, xs, (-ymax, ymax))
    if others is not None:
        chart_o = alt.Chart(others)
        wave.append(chart_o.mark_line(color=_ui.GREY, opacity=0.35, strokeWidth=1,
                                      clip=True).encode(
            x=alt.X("t:Q", scale=xs), y=alt.Y("lo:Q", scale=ys), detail="ch:N") if others_raw
            else chart_o.mark_rule(color=_ui.GREY, opacity=0.35, clip=True).encode(
                x=alt.X("t:Q", scale=xs), y=alt.Y("lo:Q", scale=ys), y2="hi:Q", detail="ch:N"))
    enc = {"x": alt.X("t:Q", scale=xs, title="seconds"),
           "y": alt.Y("lo:Q", scale=ys, axis=_ui.y_axis(c.names[channel]))}
    wave.append(alt.Chart(sel).mark_line(color=_ui.TRACE_COLOUR, strokeWidth=1).encode(**enc)
                if raw else
                alt.Chart(sel).mark_rule(color=_ui.TRACE_COLOUR).encode(**enc, y2="hi:Q"))
    pending = st.session_state.get(_pending_key(c.key))
    wave += _own_marks(setup.schema, marks, lo, hi, fs, pending)
    if cfg_d["playhead"]:
        wave.append(_ui.playhead_layer(xs, (-ymax, ymax)))
    wave.append(_click_layer("pick_w", lo, hi, fs, xs, (-ymax, ymax)) if marking
                else _ui.nav_layer(lo, hi, fs, xs, (-ymax, ymax), d.survey_columns))
    panels = [("wave", alt.layer(*wave).properties(
        **_ui.sized(setup.cfg, cfg_d["view_height_px"])))]
    interval_mode = marking and setup.schema.get(mode).kind == "interval"
    kinds = [k for k in ("point", "interval") if getattr(d, k) is not None]
    for kind in kinds:
        spec, fr = _spec(setup, c, channel, kind, lo, hi, xs, int(cfg_d["spectrogram_height_px"]))
        layers = [spec, *_own_marks(setup.schema, marks, lo, hi, fs, pending,
                                    on_spectrogram=True)]
        if kind == "point" and interval_mode:
            layers.append(_click_layer("pick_p", lo, hi, fs, xs, fr))
        panels.append((kind, alt.layer(*layers).properties(
            **_ui.sized(setup.cfg, cfg_d["spectrogram_height_px"]))))
    alt_text = (f"The view: {c.names[channel]}, {_t(lo, fs)} to {_t(hi, fs)} s, with "
                + " and ".join(f"the {_panel_title(setup.schema, k)} spectrogram" for k in kinds)
                + " under it")
    # One chart per panel, each as wide as the page: a stacked chart would be wider than it by
    # its axis labels. Every y-axis takes the same width, so the panels line up.
    epoch = st.session_state.get("mark_epoch", 0)
    with st.container(gap=None):
        for tag, chart in panels:
            kw = {"width": _ui.draw_width(setup.cfg),
                  "alt": alt_text if tag == "wave" else f"The {tag} spectrogram of the view"}
            if marking and (tag == "wave" or (tag == "point" and interval_mode)):
                # One chart per clip and mode, kept across marks; a new epoch clears it.
                key = f"mark_{c.key}_{_mode_key(setup.schema, mode)}_{epoch}" \
                    + ("" if tag == "wave" else f"_{tag}")
                _ui.draw_chart(chart, key=key, on_select=lambda k=key: _on_pick(
                    k, setup, c, marks, channel, mode), **kw)
            elif tag == "wave":
                _nav_chart(chart, "chart_key", **kw)
            else:
                _ui.draw_chart(chart, key=f"spec_{tag}_{c.key}", **kw)
    note = " ".join(x for x in (
        _ui.edge_note(lo, hi, c.n, fs, settle, [getattr(d, k) for k in kinds]),
        _ui.pool_note(lo, hi, [getattr(d, k) for k in kinds], int(cfg_d["max_chart_cells"])))
        if x)
    strip = (f" The strip above the view shows {c.names[channel]} around it (blue box); click it "
             f"to move the view, {KEYS['jump_fwd'][0]} and {KEYS['jump_back'][0]} page through "
             "it." if hi - lo < _strip_len(setup.schema, mode, d) else "")
    st.caption(_legend(setup.schema) + strip + (f" {note}" if note else ""))


def _legend(schema: LabelSchema) -> str:
    parts = []
    for cls in schema.classes:
        style = _dash(schema, cls)[1]
        parts.append(f"{cls.name}: {style} line" if cls.kind == "point" else
                     f"{cls.name}: shaded band with {style} edges")
    return "Marks: " + " · ".join(parts) + "; a started interval: short dashes."


def status_text(schema: LabelSchema, c: Clip, mode: str, channel: int, pending: dict | None,
                n_warn: int, locked: bool) -> tuple[str, str, str]:
    """(status line, its colour, advice). The status line says what the next click on the view
    does; the advice, shown under it, says how to do the step well."""
    ch = c.names[channel]
    cancel = KEYS["cancel"][0]
    advice = ""
    if mode == MOVE:
        text, colour = "A click moves the view. Nothing is marked.", _ui.VIEW_COLOUR
    else:
        cls = schema.get(mode)
        colour = cls.colour
        if cls.kind == "point":
            text = f"A click marks a {cls.name} on {ch}, at the sample clicked."
            advice = (f"Wrong mark? {KEYS['undo'][0]} undoes the last; the Marks list deletes "
                      "any. On the strip, check before the first and after the last of each run.")
        elif pending is not None and pending["cls"] != cls.name:
            other = schema.get(pending["cls"])
            text = (f"A click marks nothing: a {other.name} is started. Press "
                    f"{other.hotkey.upper()} to end it, or {cancel} to cancel it.")
        elif pending is None:
            text = f"A click starts a {cls.name} on {ch}" + (
                " (on the waveform or the point spectrogram)." if c.d.point is not None else ".")
        else:
            text = (f"A click ends the {cls.name} started at {_t(pending['n'], c.fs)} s on "
                    f"{c.names[pending['channel']]}.")
            advice = ("The start is drawn in short dashes. You may step, change channel or "
                      "switch to Move view before you click its end.")
    if pending is not None and mode == MOVE:
        text += f" A {pending['cls']} is started; {cancel} cancels it."
    if locked:
        text += " This clip is signed off, so marking is off."
    if n_warn:
        text += f" {n_warn} warning(s) under the marks list."
    return f"{_mode_label(mode)}: {text}", colour, advice


def _banner(setup: Setup, c: Clip, mode: str, channel: int, pending: dict | None, n_warn: int,
            stale: bool, locked: bool) -> None:
    """The status line, right above the view, and its advice."""
    text, colour, advice = status_text(setup.schema, c, mode, channel, pending, n_warn, locked)
    _ui.status_line(text, colour)
    if advice:
        st.caption(advice)
    if stale:
        st.warning("This clip's marks file changed since this screen read it (another tab, or a "
                   "synced copy). What is drawn may not be what is saved. Press 'Reload this clip "
                   "from its file' before marking or signing off.")


KEYS_PAUSE = ("Keys pause while you type in a box. Click an empty part of the page (not the "
              "view) to use them again; a tick or a choice gives them back by itself.")
CLARITY_CAPTION = "clarity (higher is clearer)"


def toolbar_rows(schema: LabelSchema, jump_s: float | None) -> list[list[tuple[str, str]]]:
    """The toolbar's buttons as rows of (key in `KEYS` or `mode_<hotkey>`, label): moving the
    view first, then marking. At most `TOOLBAR_ROW_MAX` buttons a row, so every label fits."""
    jump = f"{jump_s:g} s" if jump_s else "strip"
    nav = [("step_back", "◀ step"), ("step_fwd", "step ▶"), ("jump_back", f"◀ {jump}"),
           ("jump_fwd", f"{jump} ▶"), ("prev_mark", "◀ mark"), ("next_mark", "mark ▶")]
    edit = [(f"mode_{_mode_key(schema, m)}", _mode_label(m)) for m in (MOVE, *schema.names)]
    edit += [("undo", "Undo"), ("delete_near", "✕ nearest"), ("cancel", "Cancel start")]
    rows = [nav]
    for i in range(0, len(edit), TOOLBAR_ROW_MAX):
        rows.append(edit[i:i + TOOLBAR_ROW_MAX])
    return rows


def clarity_text(v: float) -> str:
    """A clarity as shown: one decimal under 10, whole numbers above, `flat` for no noise."""
    if not np.isfinite(v):
        return "flat"
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def clarity_caption(band_hz: tuple[float, float] | None, null: float, null95: float,
                    lowered: list[tuple[str, float]] = ()) -> str:
    """What the clarity numbers are read on, what Gaussian noise alone reads (its median and the
    value it stays under in 95 % of views), and the channels whose own noise reads lower."""
    on = "raw trace" if band_hz is None else f"{band_hz[0]:g}-{band_hz[1]:g} Hz"
    out = (f"{CLARITY_CAPTION}, {on}; Gaussian noise alone ≈ {null:.1f}, under {null95:.1f} in "
           "95% of views")
    if lowered:
        out += ("; a steady line lowers what noise alone reads on "
                + ", ".join(f"{name} (≈ {v:.1f})" for name, v in lowered))
    return out


def _toolbar(setup: Setup, c: Clip, marks: mk.Marks, mode: str, channel: int, ck: str, lo: int,
             hi: int, locked: bool, strip_len: int | None, clar: np.ndarray,
             clar_note: str) -> None:
    """The controls used on every mark, above the view, each with a key."""
    schema, n, fs = setup.schema, c.n, c.fs
    pending = st.session_state.get(_pending_key(c.key))
    jump = strip_len or 0
    # The centre asked for, not the view's: at a clip end the view slides back inside, and the
    # mark keys must still move past a mark there.
    centre = round(float(st.session_state.get(ck, (lo + hi) / 2 / fs)) * fs)
    times = mark_times(schema, marks, mode)
    by_mode = {f"mode_{_mode_key(schema, m)}": m for m in (MOVE, *schema.names)}
    actions = {
        "step_back": dict(on_click=_step, args=(ck, lo, hi, n, fs, -1)),
        "step_fwd": dict(on_click=_step, args=(ck, lo, hi, n, fs, +1)),
        "jump_back": dict(on_click=_jump, args=(ck, lo, hi, n, fs, -jump), disabled=not jump),
        "jump_fwd": dict(on_click=_jump, args=(ck, lo, hi, n, fs, +jump), disabled=not jump),
        "prev_mark": dict(on_click=_go_mark, args=(ck, schema, marks, mode, centre, fs, -1),
                          disabled=neighbour_mark(times, centre, -1) is None),
        "next_mark": dict(on_click=_go_mark, args=(ck, schema, marks, mode, centre, fs, +1),
                          disabled=neighbour_mark(times, centre, +1) is None),
        "undo": dict(key="undo_button", on_click=_undo, args=(setup, c.key, marks),
                     disabled=locked or not state("undo", {}).get(c.key)),
        "delete_near": dict(key="delete_near", on_click=_delete_near,
                            args=(setup, c, marks, mode, lo, hi),
                            disabled=locked,
                            help="Delete the mark nearest your last click, in the view. A "
                                 "click itself only ever adds a mark."),
        # X, not Esc: Streamlit passes Esc through while a text box has focus.
        "cancel": dict(key="cancel_pending", on_click=_cancel_pending, args=(c.key,),
                       disabled=pending is None),
    }
    for row in toolbar_rows(schema, jump / fs if jump else None):
        # Every row has the same columns, so buttons line up and keep one width.
        cols = st.columns(TOOLBAR_ROW_MAX)[:len(row)]
        for slot, (name, label) in zip(cols, row, strict=True):
            if name in by_mode:
                m = by_mode[name]
                k = _mode_key(schema, m)
                slot.button(label, key=name, on_click=_set_mode, args=(m,), shortcut=k,
                            width="stretch", type="primary" if mode == m else "secondary",
                            disabled=locked and m != MOVE)
            else:
                kw = {"key": name, **actions[name]}
                slot.button(label, shortcut=KEYS[name][0], width="stretch", **kw)
    if c.n_ch <= DIGIT_CHANNELS:
        m = st.columns([1.3] + [1] * c.n_ch)
        m[0].markdown("**channel**")
        for k in range(c.n_ch):
            # No tooltip: a digit shortcut focuses the button, and a focused button's tooltip
            # stays open over the toolbar.
            m[k + 1].button(c.names[k], key=f"ch_{k}", on_click=set_state, args=("channel", k),
                            shortcut=str(k), width="stretch",
                            type="primary" if k == channel else "secondary")
            m[k + 1].markdown(f"<div class='clarity'>{clarity_text(clar[k])}</div>",
                              unsafe_allow_html=True)
        m[0].caption(clar_note)
        return
    st.session_state["channel_select"] = channel
    a, b = st.columns([1.3, 4])
    a.selectbox("channel", list(range(c.n_ch)), key="channel_select",
                on_change=_on_channel_select,
                format_func=lambda k: f"{c.names[k]} ({clarity_text(clar[k])})")
    b.caption(f"{clar_note}: " + " · ".join(f"{c.names[k]} {clarity_text(clar[k])}"
                                            for k in range(c.n_ch)))


def _set_edge(setup: Setup, clip_key: str, marks: mk.Marks, cls: str, item: tuple, fs: int,
              tag: str) -> None:
    """Apply an edited interval edge. A refused edit puts both boxes back to the interval as it
    stands, so the refused value is not sent again."""
    a, b, ch = item
    k0, k1 = f"s0_{tag}", f"s1_{tag}"
    new = (round(st.session_state[k0] * fs), round(st.session_state[k1] * fs), ch)
    if new[:2] == (a, b):
        return
    ok = new[1] > new[0]
    if not ok:
        flash("warning", f"A {cls}'s stop must be after its start, so the edit was not made.")
    elif _commit(setup, clip_key, marks, (cls, item, new)):
        flash("success", f"Saved: {cls} {_t(new[0], fs)}-{_t(new[1], fs)} s.")
        return
    st.session_state[k0], st.session_state[k1] = a / fs, b / fs


def _marks_editor(setup: Setup, c: Clip, marks: mk.Marks, lo: int, hi: int, ck: str,
                  locked: bool) -> None:
    """The marks list: delete, adjust or go to any mark.

    Every mark is listed, point marks `marks_list_max` to a page. The marks in the view come
    first, marked `· in view`, then the rest in time order. Widgets are keyed on the mark
    itself, never its place in the list, so deleting one never hands its values to the next. A
    pair flagged as one event marked twice gets a delete button for each of its marks.
    """
    fs, schema = c.fs, setup.schema
    cap = int(setup.cfg["marking"]["marks_list_max"])
    digits = _digits(fs)
    with st.expander("Marks list: delete, adjust or go to", key="marks_list"):
        st.caption(" · ".join(
            f"{len(marks.points[k.name])} {k.name} mark(s), "
            f"{sum(lo <= q < hi for q, _ in marks.points[k.name])} in view"
            if k.kind == "point" else f"{len(marks.intervals[k.name])} {k.name} interval(s)"
            for k in schema.classes))
        for cls in schema.points:
            pts = sorted(marks.points[cls.name])
            if not pts:
                continue
            here = [p for p in pts if lo <= p[0] < hi]
            pts = here + [p for p in pts if not lo <= p[0] < hi]
            first, pages = 0, -(-len(pts) // cap)
            if pages > 1:
                pk = f"page_{c.key}_{cls.name}"
                if st.session_state.get(f"{pk}_lo") != lo:
                    # The view moved: open the first page, where its marks are.
                    st.session_state[pk] = 1
                    st.session_state[f"{pk}_lo"] = lo
                st.session_state[pk] = min(int(st.session_state.get(pk, 1)), pages)
                page = st.number_input(f"{cls.name} marks: page (of {pages})", 1, pages, step=1,
                                       key=pk)
                first = (int(page) - 1) * cap
            shown = pts[first:first + cap]
            st.caption(f"{cls.name} marks {first + 1}-{first + len(shown)} of {len(pts)}, "
                       f"the {len(here)} in view first")
            for p in shown:
                a, g, b = st.columns([3, 2, 2])
                a.write(f"{cls.name} {_t(p[0], fs)} s · {c.names[p[1]]}"
                        + (" · in view" if lo <= p[0] < hi else ""))
                tag = f"{c.key}_{cls.name}_{p[0]}_{p[1]}"
                # Each button names its mark, so a screen reader or a glance tells them apart.
                g.button(f"go to {_t(p[0], fs)} s", key=f"gp_{tag}", on_click=_go_to,
                         args=(ck, p[0] / fs))
                b.button(f"delete {_t(p[0], fs)} s", key=f"dp_{tag}", disabled=locked,
                         on_click=_delete, args=(setup, c.key, marks, (cls.name, p, None)))
        for cls in schema.intervals:
            for item in list(marks.intervals[cls.name]):
                s0, s1, ch = item
                tag = f"{c.key}_{cls.name}_{s0}_{s1}_{ch}"
                k0, k1 = f"s0_{tag}", f"s1_{tag}"
                st.session_state.setdefault(k0, s0 / fs)
                st.session_state.setdefault(k1, s1 / fs)
                a, b, d, g, e = st.columns([2, 2, 2, 2, 2])
                a.write(f"{cls.name} {_t(s0, fs)}-{_t(s1, fs)} s · {c.names[ch]}")
                args = (setup, c.key, marks, cls.name, item, fs, tag)
                b.number_input("start s", 0.0, s1 / fs, step=1.0 / fs, format=f"%.{digits}f",
                               key=k0, disabled=locked, on_change=_set_edge, args=args)
                d.number_input("stop s", s0 / fs, c.n / fs, step=1.0 / fs,
                               format=f"%.{digits}f", key=k1, disabled=locked,
                               on_change=_set_edge, args=args)
                g.button(f"go to {_t(s0, fs)} s", key=f"go_{tag}", on_click=_go_to,
                         args=(ck, s0 / fs))
                e.button(f"delete {_t(s0, fs)}-{_t(s1, fs)} s", key=f"ds_{tag}",
                         disabled=locked, on_click=_delete,
                         args=(setup, c.key, marks, (cls.name, item, None)))
    tol = float(setup.cfg["marking"]["duplicate_warn_ms"])
    for cls in schema.points:
        dups = marks.near_duplicates(cls.name, tol)
        if dups:
            p = marks.points[cls.name]
            st.warning(f"{cls.name} marks closer than {tol:g} ms (one event marked twice?): "
                       + ", ".join(f"{_t(p[i][0], fs)}/{_t(p[j][0], fs)} s" for i, j in dups)
                       + ". Sign-off refuses a clip with such a pair; delete one of each.")
            for i, j in dups:
                row = st.columns(4)
                for slot, q in zip(row, (p[i], p[j]), strict=False):
                    slot.button(f"delete {_t(q[0], fs)} s", key=f"dd_{c.key}_{cls.name}_{q[0]}_"
                                f"{q[1]}_{i}_{j}", disabled=locked, on_click=_delete,
                                args=(setup, c.key, marks, (cls.name, q, None)))
    for cls in schema.intervals:
        over = marks.overlapping_intervals(cls.name)
        if over:
            s = marks.intervals[cls.name]
            st.warning(f"{cls.name} intervals that overlap (one {cls.name} should be one row): "
                       + ", ".join(f"{_t(s[i][0], fs)}-{_t(s[i][1], fs)}/"
                                   f"{_t(s[j][0], fs)}-{_t(s[j][1], fs)} s" for i, j in over))


def _n_warnings(schema: LabelSchema, marks: mk.Marks, tol_ms: float) -> int:
    return sum(len(marks.near_duplicates(k.name, tol_ms)) for k in schema.points) + \
        sum(len(marks.overlapping_intervals(k.name)) for k in schema.intervals)


def _append_note(setup: Setup, clip_key: str, text: str) -> None:
    try:
        mk.append_note(setup.ann_dir / NOTES_FILE, clip_key, text)
    except (OSError, ValueError) as exc:
        st.error(f"The note could not be saved ({exc}). Its text was: {text}")
        return
    st.success("Note added.")


def _notes(setup: Setup, c: Clip, lo_s: float, hi_s: float) -> None:
    with st.expander(f"Notes (written to {NOTES_FILE})", key="notes"):
        with st.form(f"note_form_{c.key}", clear_on_submit=True):
            text = st.text_input("note on this clip")
            if st.form_submit_button("Add note") and text.strip():
                _append_note(setup, c.key, text)
        with st.form(f"timed_note_form_{c.key}", clear_on_submit=True):
            st.caption("A timed note: something seen but not marked, such as a tone outside the "
                       "classes.")
            a, b, h = st.columns(3)
            t0 = a.number_input("start s", 0.0, c.dur, round(lo_s, 2), 0.01)
            t1 = b.number_input("stop s", 0.0, c.dur, round(hi_s, 2), 0.01)
            hz = h.number_input("Hz (0: none)", 0, c.fs // 2, 0, 1)
            what = st.text_input("what it is")
            if st.form_submit_button("Add timed note"):
                if t1 > t0 and what.strip():
                    _append_note(setup, c.key, f"{t0:.2f} {t1:.2f} "
                                 + (f"{hz} Hz " if hz else "") + what)
                else:
                    st.warning("A timed note needs its stop after its start and a few words "
                               "saying what it is.")


# --------------------------------------------------------------------------------- sign-off

def _signed(setup: Setup) -> dict[str, str]:
    """clip_key -> sign-off time for this annotator."""
    try:
        led = read_ledger_from_config(setup.cfg, setup.ledger)
    except (ValueError, OSError) as exc:
        st.sidebar.error(f"The sign-off record cannot be read: {exc}")
        return {}
    if led is None or not len(led):
        return {}
    mine = led[led["annotator"] == setup.annotator]
    return dict(zip(mine["clip_key"], mine["reviewed_utc"], strict=True))


def when(iso: str) -> str:
    """A ledger time such as `2026-11-16T07:54:12+00:00` as `16 Nov, 07:54 UTC`; text that is not
    such a time is returned as it is."""
    try:
        t = datetime.fromisoformat(str(iso))
    except ValueError:
        return str(iso)
    t = (t if t.tzinfo is not None else t.replace(tzinfo=UTC)).astimezone(UTC)
    return f"{t.day} {t:%b}, {t:%H:%M} UTC"


def pass_label(name: str) -> str:
    """The tick that says one class is finished on this clip."""
    return f"I have checked the whole clip for {name}"


def _seen_mask(clip_key: str, cls: str, n: int) -> np.ndarray:
    """Which samples the strip has shown while marking `cls` this session, kept per clip."""
    store = state("strip_seen", {}).setdefault(clip_key, {})
    if cls not in store or store[cls].size != n:
        store[cls] = np.zeros(n, dtype=bool)
    return store[cls]


def _first_unshown(seen: np.ndarray) -> int:
    gaps = np.flatnonzero(~seen)
    return int(gaps[0]) if gaps.size else 0


def _shown_pct(seen: np.ndarray) -> int:
    """Coverage in whole percent, rounded down, so 99.5 % never reads as 100 %."""
    return int(np.floor(100 * float(seen.mean())))


def needs_look(cls: LabelClass, marks: mk.Marks) -> bool:
    """Whether signing off `cls` needs its strip to have shown the whole clip. It does for a point
    class with marks, whose misses gather at the ends of a run, and for any class with none,
    since signing it off claims it is absent from the whole clip."""
    if cls.kind == "point":
        return True
    return not marks.intervals[cls.name]


def _short(setup: Setup, clip_key: str, n: int) -> list[str]:
    """The classes `needs_look` names whose strip has not shown the whole clip."""
    marks = st.session_state.get("marks", {}).get(clip_key)
    if marks is None:
        return []
    return [k.name for k in setup.schema.classes
            if needs_look(k, marks) and _shown_pct(_seen_mask(clip_key, k.name, n)) < 100]


def _do_sign_off(setup: Setup, clip_key: str, fs: int, n: int) -> None:
    pending = st.session_state.get(_pending_key(clip_key))
    if pending is not None:
        flash("error", f"A {pending['cls']} is started but not ended. End it or cancel it (X), "
                       "then sign off.")
        return
    path = mk.annotation_path(setup.ann_dir, clip_key)
    try:
        stale = mk.fingerprint(path) != st.session_state["fingerprint"].get(clip_key)
    except OSError:
        stale = True
    if stale:
        flash("error", "The marks file changed since this screen read it. Reload the clip, check "
                       "it, then sign off.")
        return
    if not path.exists():
        # Nothing was ever marked here: the file the record points at holds just its header.
        try:
            fp = mk.write_marks(st.session_state["marks"][clip_key], path,
                                expected_fingerprint=None)
        except (OSError, mk.StaleFileError) as exc:
            flash("error", f"Not signed off, and nothing was written: {exc}.")
            return
        st.session_state["fingerprint"][clip_key] = fp
        try:
            log_save(setup.log, clip_key, fp)
        except OSError as exc:
            flash("warning", f"The log line could not be written: {exc}.")
    audio = state("clip_sha256", {}).get(clip_key)
    try:
        # The marks, rate, length and audio sha256 are those this screen showed, so a file
        # changed since is refused rather than vouched for.
        res = sign_off_from_config(
            setup.cfg, setup.ledger, setup.annotator, [clip_key], queue_path=setup.queue_path,
            clip_set=list(setup.clip_paths), annotator_dir=setup.ann_dir,
            clip_rate=lambda _k: fs, convention_version=setup.stamp.version or None,
            expected_sha256={clip_key: st.session_state["fingerprint"].get(clip_key)},
            clip_samples=lambda _k: n,
            **({} if audio is None else {"clip_sha256": lambda _k: audio}))
    except SignOffRefused as exc:
        flash("error", f"Not signed off: {exc}")
        return
    except (ValueError, OSError) as exc:
        flash("error", f"Not signed off, and nothing was written: {exc}. Do not edit the sign-off "
                       "record by hand; ask whoever runs the project.")
        return
    st.session_state["just_signed"] = clip_key
    classes = res.rows.iloc[0]["classes"].replace(CLASS_SEPARATOR, ", ")
    flash("success", f"Signed off {clip_key} for {classes}. You have signed off {res.n_mine} of "
                     f"your {res.n_assigned} clips.")


def _request_sign_off(setup: Setup, clip_key: str, n: int, fs: int) -> None:
    """Sign off, or first ask when a class `needs_look` and its strip has not shown the whole
    clip: paging the strip, with the marks on it, is the check that finds a missed event."""
    if _short(setup, clip_key, n) and st.session_state.get(_pending_key(clip_key)) is None:
        st.session_state["confirm_sign_off"] = clip_key
        return
    _do_sign_off(setup, clip_key, fs, n)


def _sign_off_anyway(setup: Setup, clip_key: str, n: int, fs: int) -> None:
    _do_sign_off(setup, clip_key, fs, n)
    # Cleared only on success, so after fixing a refusal the person is not asked again.
    if st.session_state.get("just_signed") == clip_key:
        st.session_state.pop("confirm_sign_off", None)


def _go_unshown(setup: Setup, clip_key: str, n: int, fs: int, d: Display) -> None:
    """Open the first class still short, with the view where its first unshown stretch fills
    the strip."""
    st.session_state.pop("confirm_sign_off", None)
    short = _short(setup, clip_key, n)
    if not short:
        return
    strip_len = _strip_len(setup.schema, short[0], d)
    first = _first_unshown(_seen_mask(clip_key, short[0], n))
    st.session_state[f"centre_{clip_key}"] = min((first + strip_len // 2) / fs, n / fs)
    st.session_state["mode"] = short[0]


def _sign_off_panel(setup: Setup, c: Clip, signed_at: str | None) -> dict | None:
    """The sign-off controls in the sidebar. Returns the slots `_fill_sign_off` fills once this
    run's strip is counted, or None when the clip is already signed off."""
    sb = st.sidebar
    sb.markdown("**Sign off**")
    if signed_at is not None:
        sb.success(f"Signed off {when(signed_at)}.")
        sb.checkbox("allow changes to this signed-off clip", key=f"unlock_{c.key}",
                    help=f"Changes after sign-off are logged with their time in {TOOL_LOG}.")
        return None
    ticks, slots = {}, {}
    for k in setup.schema.classes:
        ticks[k.name] = sb.checkbox(pass_label(k.name), key=f"done_{k.name}_{c.key}")
        slots[k.name] = sb.empty()
    act = sb.empty()
    why = sb.empty()
    sb.caption((f"Records every class under convention version {setup.stamp.version}."
                if setup.stamp.configured else "No marking convention is set, so sign-offs carry "
                "no convention stamp.") + " Sign off a clip even if it has no song. A sign-off "
                "cannot be undone: later changes need 'allow changes' and are logged.")
    return {"ticks": ticks, "slots": slots, "act": act, "why": why}


def _fill_sign_off(setup: Setup, panel: dict | None, c: Clip, stale: bool) -> None:
    """The coverage lines, the sign-off button (and, when disabled, what is missing), or the
    question that replaces it. A gap is given as a duration and a place: "99%" reads as done."""
    if panel is None:
        return
    n, fs = c.n, c.fs
    short = _short(setup, c.key, n)
    asking = st.session_state.get("confirm_sign_off") == c.key and bool(short)
    for name, slot in panel["slots"].items():
        seen = _seen_mask(c.key, name, n)
        gap, start = _duration((n - int(seen.sum())) / fs), _first_unshown(seen) / fs
        if asking:
            slot.empty()
        elif panel["ticks"][name] and name in short:
            slot.warning(f"The {name} strip hasn't shown {gap} of this clip since the tool was "
                         f"opened (from {start:.1f} s). F pages through it.")
        else:
            pct, unseen = _shown_pct(seen), n - int(seen.sum())
            slot.caption(f"In 'Mark {name}' the strip has shown {pct}% of this clip this session"
                         + (f" ({1000 * unseen / fs:.0f} ms not yet)" if 0 < unseen < n
                            and pct >= 99 else "")
                         + f"; {KEYS['jump_fwd'][0]} pages forward through it, "
                           f"{KEYS['jump_back'][0]} back, with your marks on it.")
    missing = [k for k, v in panel["ticks"].items() if not v]
    pending = st.session_state.get(_pending_key(c.key))
    ready = not missing
    with panel["act"].container():
        if not asking:
            st.button("Sign off this clip", type="primary", disabled=not ready, width="stretch",
                      key="sign_off", on_click=_request_sign_off, args=(setup, c.key, n, fs))
        else:
            marks = st.session_state["marks"][c.key]
            for name in short:
                seen = _seen_mask(c.key, name, n)
                cls = setup.schema.get(name)
                none = not (marks.points[name] if cls.kind == "point" else marks.intervals[name])
                why = (f"Signing off {name} with no marks says the clip holds none, anywhere."
                       if none else "Marks at the start or end of a run are the easiest to miss.")
                st.warning(f"**Before you sign off:** the {name} strip hasn't shown "
                           f"{_duration((n - int(seen.sum())) / fs)} of this clip since the tool "
                           f"was opened, starting at {_first_unshown(seen) / fs:.1f} s. {why} "
                           f"Page through it with {KEYS['jump_fwd'][0]} in 'Mark {name}', then "
                           "sign off.")
            st.button("Show the first part not yet shown", type="primary", width="stretch",
                      key="go_unshown", on_click=_go_unshown,
                      args=(setup, c.key, n, fs, c.d))
            st.button("Sign off anyway", width="stretch", key="sign_anyway", disabled=not ready,
                      on_click=_sign_off_anyway, args=(setup, c.key, n, fs))
    needs = []
    if missing:
        needs.append("tick 'I have checked the whole clip' for " + ", ".join(missing))
    if pending is not None:
        needs.append(f"end or cancel the started {pending['cls']}")
    if stale:
        needs.append("reload the clip from its file")
    if needs:
        panel["why"].caption("To sign off: " + "; ".join(needs) + ".")


def checklist_steps(setup: Setup, c: Clip, signed_at: str | None,
                    marks: mk.Marks) -> list[tuple[bool, str]]:
    """The steps for this clip as (met, text). The whole-clip look is met once some view width has
    shown every sample since the person first moved the view on this clip."""
    seen = st.session_state.get("seen", {})
    looked = any(np.asarray(v).all() for v in seen.values())
    lines = [(looked, "look over the whole clip")]
    for k in setup.schema.classes:
        count = len(marks.points[k.name] if k.kind == "point" else marks.intervals[k.name])
        lines.append((bool(st.session_state.get(f"done_{k.name}_{c.key}")) or signed_at is not None,
                      f"mark every {k.name} ({count} so far), then tick its box"))
        if k.kind == "point":
            pct = _shown_pct(_seen_mask(c.key, k.name, c.n))
            lines.append((pct >= 100, f"page the {k.name} strip through the clip ({pct}%)"))
    lines.append((signed_at is not None, "sign off"))
    return lines


def _checklist(slot, setup: Setup, c: Clip, signed_at: str | None, marks: mk.Marks) -> None:
    """The steps for this clip in `slot`, in the sidebar under the sign-off."""
    slot.markdown("**Steps:** " + "  \n".join(
        f"{'✓' if ok else '○'} {text}" for ok, text in checklist_steps(setup, c, signed_at,
                                                                        marks)))


def _package(setup: Setup) -> None:
    out = (setup.root / RETURNS_DIR).resolve()
    try:
        check_not_practice(setup.root)
        archive, names = package_return(setup.ann_dir, setup.ledger, out, setup.annotator,
                                        new_pack_stamp(out, setup.annotator))
    except (Refused, ValueError, OSError) as exc:
        flash("error", f"Your work was not packaged: {exc}")
        return
    st.session_state["packaged"] = (str(archive), f"reviewed_{setup.annotator}.csv" in names)
    flash("success", f"Written: {archive}")


def _return_panel(setup: Setup) -> None:
    sb = st.sidebar
    sb.markdown("**Send back**")
    sb.button("Package my work", width="stretch", on_click=_package, args=(setup,),
              help=f"Writes one zip of {ANNOTATIONS_DIR}/{setup.annotator}/ and your sign-offs "
                   f"(as reviewed_{setup.annotator}.csv) into {setup.root / RETURNS_DIR}")
    done = st.session_state.get("packaged")
    if done:
        sb.success(f"Send this file: {done[0]}")
        if not done[1]:
            sb.caption("Nothing is signed off yet, so it holds no sign-off record.")


def _help(setup: Setup, c: Clip) -> None:
    with st.sidebar.expander("Keys and help", key="help"):
        st.markdown(_ui.key_table(key_rows(setup.schema, c.n_ch)))
        st.caption(f"Each button also shows its key. {ALT_NOTE} " + KEYS_PAUSE
                   + " The status line above the view always says what the next click will do. "
                   "Move view "
                   f"({KEYS['mode_move'][0]}) never marks; open a mode to mark.")
        st.caption(_ui.colour_note(c.d) + " Reloading a clip from its file clears its undo "
                   "history.")


# --------------------------------------------------------------------------------- the page

@st.cache_data(max_entries=64, show_spinner=False)
def _clip_sha256(ref: ClipRef) -> str:
    """The sha256 of the clip file as `ref` saw it; a changed file is a new `ref`."""
    return file_sha256(ref.path)


def _load_clip(setup: Setup, clip_key: str) -> Clip:
    path = setup.clip_paths[clip_key]
    try:
        ref = ClipRef.of(path, setup.cfg.n_channels)
        x, fs = _ui.clip_data(ref)
        state("clip_sha256", {})[clip_key] = _clip_sha256(ref)
        d = resolve_display(setup.cfg, fs)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Clip {clip_key} cannot be shown: {_ui.sentence(exc)} Go on to another clip, and "
                 "report this one.")
        st.stop()
    names = channel_names(setup.cfg, x.shape[1])
    if len(names) != x.shape[1]:
        st.error(f"Clip {clip_key} has {x.shape[1]} channels but the settings name "
                 f"{len(names)}. Set channels.count and channels.names to match the recordings.")
        st.stop()
    return Clip(key=clip_key, ref=ref, x=x, fs=fs, d=d, names=names)


def _completion(setup: Setup, n_signed: int) -> None:
    keys, a = setup.keys, setup.annotator
    if n_signed != len(keys):
        return
    if setup.practice:
        st.success(f"**Practice done: all {len(keys)} practice clips are signed off.** Now open "
                   f"{setup.root / ANSWERS_FILE} and compare it with your marks. Practice work is "
                   "never sent back. When you are ready, start the tool on your own clip folder.")
    else:
        st.success(f"**All {len(keys)} of your clips are signed off.** Press 'Package my work' in "
                   f"the sidebar and send the zip it names: it holds {ANNOTATIONS_DIR}/{a}/ (your "
                   f"marks, {TOOL_LOG}, {NOTES_FILE}) and your sign-offs as reviewed_{a}.csv.")


def _welcome(setup: Setup) -> None:
    if not setup.practice or st.session_state.get("welcome_dismissed"):
        return
    st.info(f"**This is a practice set.** Mark these clips as you would real ones and sign each "
            f"off, then compare your marks with {ANSWERS_FILE} in the folder. Nothing here is "
            "sent back. Open 'Keys and help' in the sidebar for every key.")
    st.button("Got it", key="dismiss_welcome", on_click=set_state,
              args=("welcome_dismissed", True))


def main(argv: list[str] | None = None) -> None:
    """Draw the marking page. Runs inside a Streamlit script run."""
    _ui.page_setup("drosomark: mark")
    message = _ui.take_flash()
    if message:
        st.toast(message[1])      # at once: a click that starts the next run cannot lose it
    try:
        setup = launch(argv)
    except LaunchRefused as exc:
        _refusal_page(exc)
        st.stop()
    _log_session(setup)
    _page(setup, message)


def count_shown(seen: np.ndarray, lo: int, hi: int, n: int, strip_len: int,
                has_strip: bool) -> None:
    """Count what a point pass showed: the strip around the view, or the view itself when the
    view is as long as the strip and none is drawn."""
    coverage(seen, *(context_bounds(lo, hi, n, strip_len) if has_strip else (lo, hi)))


def _restore_from_url(setup: Setup, spans: list[float]) -> None:
    """On a fresh session, open the clip, centre, view width, mode and channel given in the
    address bar. A value that does not fit this project is ignored."""
    q, keys = st.query_params, setup.keys
    try:
        _set_clip(int(q.get("clip", 1)), len(keys))
    except ValueError:
        _set_clip(1, len(keys))
    try:
        t = float(q.get("t", "nan"))
    except ValueError:
        t = float("nan")
    if math.isfinite(t):
        st.session_state[f"centre_{keys[st.session_state['clip_i'] - 1]}"] = t
    try:
        span = float(q.get("span", "nan"))
    except ValueError:
        span = float("nan")
    if span in spans:
        st.session_state["span"] = st.session_state["span_keep"] = span
    mode = q.get("mode")
    if mode == URL_MOVE:
        st.session_state["mode"] = MOVE
    elif mode in setup.schema.names:
        st.session_state["mode"] = mode
    ch = q.get("ch", "")
    if ch.isdigit():
        st.session_state["channel"] = int(ch)


def _write_url(setup: Setup, i: int, centre: float, mode: str, channel: int) -> None:
    q = st.query_params
    q["clip"] = str(i)
    q["t"] = f"{centre:.4f}"
    q["span"] = f"{st.session_state.get('span_keep', setup.cfg['marking']['spans_s'][0]):g}"
    q["mode"] = URL_MOVE if mode == MOVE else mode
    q["ch"] = str(channel)


def _page(setup: Setup, message: tuple[str, str] | None) -> None:
    cfg, schema, keys = setup.cfg, setup.schema, setup.keys
    sb = st.sidebar
    signed = _signed(setup)
    n_signed = sum(k in signed for k in keys)
    sb.markdown(f"**annotator {setup.annotator}** · signed off {n_signed} of {len(keys)}"
                + (" · **practice set**" if setup.practice else ""))
    _completion(setup, n_signed)
    _welcome(setup)

    spans = [float(s) for s in cfg["marking"]["spans_s"]]
    if "clip_i" not in st.session_state:
        _restore_from_url(setup, spans)
    i = int(sb.number_input("clip (queue order)", 1, len(keys), step=1, key="clip_i"))
    # One per row: the sidebar is too narrow for two buttons that each show a key name.
    sb.button("◀ previous clip", on_click=_set_clip, args=(i - 1, len(keys)), disabled=i <= 1,
              shortcut=KEYS["prev_clip"][0], width="stretch", key="prev_clip")
    sb.button("next clip ▶", on_click=_set_clip, args=(i + 1, len(keys)),
              disabled=i >= len(keys), shortcut=KEYS["next_clip"][0], width="stretch",
              key="next_clip")
    nxt = _next_unsigned(keys, signed, i)
    sb.button("next clip not signed off", on_click=_set_clip, args=(nxt or i, len(keys)),
              disabled=nxt is None, width="stretch", shortcut=KEYS["next_unsigned"][0],
              key="next_unsigned")
    clip_key = keys[i - 1]
    _on_clip_change(setup, clip_key)
    _ui.scroll_to_top_on(clip_key)
    c = _load_clip(setup, clip_key)
    st.session_state["_fs"] = c.fs
    marks, stale = _marks(setup, c)
    signed_at = signed.get(clip_key)
    sign_state = sign_off_state(setup, clip_key) if signed_at is not None else None
    if sign_state == CHANGED:
        # Edited after its sign-off: it counts as not done until it is signed off again.
        st.warning(f"This clip changed since you signed it off ({when(signed_at)}). Check it "
                   "and sign it off again; the new sign-off replaces the old one.")
        signed_at = None
    locked = signed_at is not None and not st.session_state.get(f"unlock_{clip_key}")
    if locked:
        st.session_state[_pending_key(clip_key)] = None
    state("mode", MOVE)
    state("channel", 0)
    if st.session_state["mode"] != MOVE and st.session_state["mode"] not in schema.names:
        st.session_state["mode"] = MOVE
    if locked and st.session_state["mode"] != MOVE:
        st.session_state["mode"] = MOVE
    if not 0 <= int(st.session_state["channel"]) < c.n_ch:
        st.session_state["channel"] = 0
    mode, channel = st.session_state["mode"], int(st.session_state["channel"])
    if st.session_state.get("_drawn_for") != (clip_key, mode):
        # Streamlit drops a chart's selection while it is not drawn; a new key keeps the click
        # memory in step with it.
        _fresh_selection()
        st.session_state["_drawn_for"] = (clip_key, mode)

    # The sign-off sits right under the clip controls, where it is seen without scrolling.
    panel = _sign_off_panel(setup, c, signed_at)
    if sign_state == UNVERIFIED:
        sb.caption("This sign-off's record holds no hash of the marks file, so a change since "
                   "then cannot be told.")
    steps = sb.empty()
    sb.divider()
    if mode != MOVE:
        span = float(schema.get(mode).span_s)
        sb.caption(f"View fixed at {_span_label(span)} while marking {mode}.")
    else:
        if "span" not in st.session_state:
            st.session_state["span"] = st.session_state.get("span_keep", spans[0])
        if st.session_state["span"] not in spans:
            st.session_state["span"] = spans[0]
        z = sb.columns(2)
        z[0].button("wider", key="wider", on_click=_zoom, args=(spans, -1),
                    shortcut=KEYS["wider"][0], width="stretch")
        z[1].button("narrower", key="narrower", on_click=_zoom, args=(spans, +1),
                    shortcut=KEYS["narrower"][0], width="stretch")
    views = sb.expander("View settings", key="view_settings")
    show_others = views.checkbox("show the other channels in grey", value=True,
                                 key="show_others")
    if mode == MOVE:
        span = views.radio("view", spans, key="span", horizontal=True, format_func=_span_label,
                           on_change=_moved)
        st.session_state["span_keep"] = span
    ck = f"centre_{clip_key}"
    if "_goto_t" in st.session_state:
        st.session_state[ck] = st.session_state.pop("_goto_t")
    st.session_state[ck] = float(min(max(st.session_state.get(ck, c.dur / 2), 0.0), c.dur))
    centre = views.number_input("centre (s)", 0.0, c.dur, step=float(span) / 2, format="%.4f",
                                key=ck, on_change=_moved)
    _write_url(setup, i, centre, mode, channel)
    lo, hi = window_bounds(centre, span, c.n, c.fs)
    seen = state("seen", {}).setdefault(span, np.zeros(c.n, dtype=bool))
    if st.session_state.get("moved"):
        # Views count as looked at from the first move on, so opening a clip counts for nothing.
        coverage(seen, lo, hi)
    width = hi - lo
    views.caption(f"view {lo // width + 1} of {-(-c.n // width)} · {seen.mean():.1%} of this clip "
                  "seen at this view width since you first moved the view")
    sb.button("Reload this clip from its file", on_click=_reload, args=(clip_key,),
              width="stretch", key="reload",
              help="Read the marks file again, after it was changed in another tab or copy. "
                   "This clears the clip's undo history.")
    _help(setup, c)
    sb.caption(KEYS_PAUSE)
    sb.divider()
    if setup.practice:
        sb.caption("Practice set: nothing here is sent back, so there is no 'Package my work'.")
    else:
        _return_panel(setup)

    if st.session_state.get("just_signed") == clip_key and nxt is not None:
        st.button(f"Signed off. Go to clip {nxt}, the next one not signed off ▶", type="primary",
                  key="go_next_unsigned", on_click=_set_clip, args=(nxt, len(keys)))
    st.subheader(f"clip {i} of {len(keys)} · {clip_key}")
    pending = st.session_state.get(_pending_key(clip_key))
    tol = float(cfg["marking"]["duplicate_warn_ms"])
    _banner(setup, c, mode, channel, pending, _n_warnings(schema, marks, tol), stale, locked)
    # Here, beside the controls, where the person is looking when a click is refused.
    _ui.show_flash(message, toast=False)
    _ui.show_flash(_ui.take_flash())
    point_mode = mode != MOVE and schema.get(mode).kind == "point"
    band = interval_trace_band(setup, c, mode)
    shown = _ui.band_trace(c.ref, *band) if band else _ui.trace(c.ref, c.d, point_mode)
    clar, clar_note = clarity_in_view(setup, c, mode, lo, hi)
    strip_len = _strip_len(schema, mode, c.d)
    has_strip = hi - lo < strip_len
    _toolbar(setup, c, marks, mode, channel, ck, lo, hi, locked, strip_len if has_strip else None,
             clar, clar_note)
    y_ref = float((_ui.band_y_ref(c.ref, *band, c.d.view_y_percentile) if band
                   else _ui.y_ref(c.ref, c.d, point_mode))[channel])
    if has_strip:
        _strip(setup, c, shown, lo, hi, channel, marks, pending, y_ref, mode)
    if mode != MOVE:
        # Counted once the strip is sent, so a run cut short does not count a strip never
        # shown. It records where the person looked, never where song is.
        count_shown(_seen_mask(clip_key, mode, c.n), lo, hi, c.n, strip_len, has_strip)
    _fill_sign_off(setup, panel, c, stale)
    _checklist(steps, setup, c, signed_at, marks)
    _view(setup, c, shown, lo, hi, channel, mode, marks, show_others, y_ref)
    if point_mode or band:
        lo_hz, hi_hz = band[0] if band else c.d.point_band_hz
        st.caption(f"While marking {mode} the waveform is band-passed {lo_hz:g}-{hi_hz:g} Hz "
                   "(zero phase, the same for every clip). Move view shows the raw trace.")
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
    _survey(setup, c, lo, hi, marks, channel)
    _marks_editor(setup, c, marks, lo, hi, ck, locked)
    _notes(setup, c, lo / c.fs, hi / c.fs)


def interval_trace_band(setup: Setup, c: Clip,
                        mode: str) -> tuple[tuple[float, float], int] | None:
    """(band, order) the view's trace is band-passed on while marking an interval class with
    `display.interval_band_passed` on: `review.envelope.interval_band_hz`, which keeps hum
    outside it off the trace. None for the raw trace."""
    if mode == MOVE or setup.schema.get(mode).kind != "interval":
        return None
    if not setup.cfg["display"]["interval_band_passed"]:
        return None
    env = setup.cfg["review"]["envelope"]
    lo, hi = (float(v) for v in env["interval_band_hz"])
    return ((lo, hi), int(env["butter_n"])) if hi < c.fs / 2 else None


def clarity_band(setup, c, mode: str) -> tuple[float, float] | None:
    """The band clarity is read on. It is the interval band (`review.envelope.interval_band_hz`)
    while marking an interval class, else the point band-pass, else the interval band. None (the
    raw trace) when neither applies; a raw trace would rank channels by their hum."""
    interval = mode != MOVE and setup.schema.get(mode).kind == "interval"
    if not interval and c.d.point_band_hz is not None:
        return c.d.point_band_hz
    if setup.schema.intervals:
        lo, hi = (float(v) for v in setup.cfg["review"]["envelope"]["interval_band_hz"])
        if hi < c.fs / 2:
            return lo, hi
    return c.d.point_band_hz


def clarity_in_view(setup, c, mode: str, lo: int, hi: int) -> tuple[np.ndarray, str]:
    """Per channel clarity in view on `clarity_band`, and the caption saying what it is. Takes
    either app's setup and clip."""
    band = clarity_band(setup, c, mode)
    order = int(setup.cfg["review"]["envelope"]["butter_n"])
    if band is None:
        trace, noise = c.x, _ui.noise(c.ref, c.d, False)
    elif band == c.d.point_band_hz:
        trace, noise = _ui.trace(c.ref, c.d, True), _ui.noise(c.ref, c.d, True)
    else:
        trace, noise = _ui.band_trace(c.ref, band, order), _ui.band_noise(c.ref, band, order)
    n = hi - lo
    null = clarity_null(n, c.fs, band)
    mcfg = setup.cfg["marking"]
    tails = _ui.own_tail(c.ref, (band, order, c.d.butter_n), trace, noise,
                         float(mcfg["clarity_tail_frac"]))
    ratio = float(mcfg["clarity_line_ratio"])
    lowered = []
    for k, tail in enumerate(tails):
        own = own_clarity_null(tail, trace.shape[0], n, c.fs, band,
                               min_count=int(mcfg["clarity_min_count"]))
        if own < ratio * null:
            lowered.append((c.names[k], own))
    return (clarity(trace, lo, hi, noise),
            clarity_caption(band, null, clarity_null(n, c.fs, band, 0.95), lowered))


if __name__ == "__main__":
    main()
