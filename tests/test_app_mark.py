"""The marking app, driven headless through `streamlit.testing.v1.AppTest`.

Every test builds its own synthetic project folder in `tmp_path`. AppTest cannot click a chart,
so a stub replaces `_ui.draw_chart` for the marking chart and delivers one queued selection per
run, as the browser would; every other chart is drawn for real.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from drosomark.apps import _ui, mark  # noqa: E402
from drosomark.config import load_config  # noqa: E402
from drosomark.display import (  # noqa: E402
    band_filter,
    band_pass,
    context_bounds,
    coverage,
    resolve_display,
    robust_sigma,
    survey_envelope,
    trace_frame,
    window_bounds,
    y_reference,
)
from drosomark.protocol import marks as mk  # noqa: E402
from drosomark.protocol.ledger import REVIEW_COLUMNS  # noqa: E402
from drosomark.protocol.provenance import file_sha256  # noqa: E402
from drosomark.readers import load_clip  # noqa: E402

FS = 10_000
N = 200_000
N_CH = 9
KEY_A, KEY_B = "clip-a", "clip-b"
ROSTER = ["a1", "a1_pass2", "a2", "a3"]
CONVENTION = b"# Marking rules\n\nCONVENTION VERSION: `t1`\n"
CFG = load_config()
POINT_SPAN = CFG.schema.get("pulse").span_s
INTERVAL_SPAN = CFG.schema.get("sine").span_s


# =============================================================== project folders

def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def write_clip(folder: Path, key: str, x: np.ndarray, fs: int, fmt: str = "npz") -> Path:
    if fmt == "npz":
        p = folder / f"{key}.npz"
        np.savez(p, data=x, samplerate=np.int64(fs))
    else:
        from scipy.io import wavfile
        p = folder / f"{key}.wav"
        wavfile.write(p, fs, np.asarray(x, dtype=np.float32))
    return p


def make_project(tmp_path: Path, *, name: str = "proj", keys=(KEY_A, KEY_B), n_ch: int = N_CH,
                 fs: int = FS, n: int = N, fmt: str = "npz", settings: dict | None = None,
                 convention: bool = True, annotators=("a2",), seed: int = 0) -> Path:
    """A synthetic project: clips of noise on a DC offset, a queue, a convention and settings."""
    root = tmp_path / name
    (root / "clips").mkdir(parents=True)
    for a in annotators:
        (root / "annotations" / a).mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for key in keys:
        write_clip(root / "clips", key,
                   (1.87 + 1e-3 * rng.standard_normal((n, n_ch))).astype(np.float32), fs, fmt)
    pd.DataFrame({"order": range(1, len(keys) + 1), "clip_key": list(keys)}).to_csv(
        root / "annotation_queue.csv", index=False)
    cfg: dict = {"assignment": {"annotators": ROSTER}}
    if convention:
        (root / "convention.md").write_bytes(CONVENTION)
        cfg["convention"] = {"path": "convention.md"}
    cfg = _merge(cfg, settings or {})
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root


def ann(root: Path, who: str = "a2") -> Path:
    return root / "annotations" / who


def marks_file(root: Path, key: str = KEY_A, who: str = "a2") -> Path:
    return ann(root, who) / f"{key}_annotations.csv"


def new_marks(root: Path, n_ch: int = N_CH, fs: int = FS) -> mk.Marks:
    cfg = load_config(root / "config.yaml")
    return mk.Marks(fs=fs, schema=cfg.schema, n_channels=n_ch)


def read_back(root: Path, key: str = KEY_A, n_ch: int = N_CH, fs: int = FS) -> mk.Marks:
    cfg = load_config(root / "config.yaml")
    return mk.read_marks(marks_file(root, key), fs, cfg.schema, n_ch)


def ledger_path(root: Path) -> Path:
    return root / "annotations" / "reviewed.csv"


def read_ledger(root: Path) -> pd.DataFrame:
    return pd.read_csv(ledger_path(root), dtype=str, keep_default_na=False)


def write_ledger(root: Path, rows: list[dict]) -> None:
    """Sign-off rows written directly, as the command line or another tab would leave them; by
    default under the project's convention."""
    sha = hashlib.sha256((root / "convention.md").read_bytes()).hexdigest()
    pd.DataFrame([{"classes": "pulse|sine", "reviewed_utc": "2026-10-30T00:00:00+00:00",
                   "convention_version": "t1", **{k: v for k, v in r.items() if k != "conv"},
                   "convention_sha256": r.get("conv") or sha} for r in rows],
                 columns=list(REVIEW_COLUMNS)).to_csv(ledger_path(root), index=False)


def ledger_row(root: Path, key: str, annotator: str = "a2", conv: str | None = None) -> None:
    write_ledger(root, [{"clip_key": key, "annotator": annotator, "conv": conv}])


def full_app(root: Path, annotator: str = "a2", extra: tuple[str, ...] = (),
             timeout: int = 60) -> AppTest:
    w = root.parent / f"wrapper_{uuid.uuid4().hex[:8]}.py"
    argv = ["--dir", str(root), "--annotator", annotator, *extra]
    w.write_text(f"from drosomark.apps.mark import main\nmain({argv!r})\n", encoding="utf-8")
    return AppTest.from_file(str(w), default_timeout=timeout)


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.message for e in at.exception]
    return at


def labels(at: AppTest) -> list[str]:
    return [b.label for b in at.button]


def button(at: AppTest, label: str):
    return at.button[labels(at).index(label)]


# =============================================================== the click harness

def _fn(root, annotator, action):
    """Runs one scripted action against the app's real functions, inside a Streamlit run."""
    from pathlib import Path

    import numpy as np
    import streamlit as st

    from drosomark.apps import _ui
    from drosomark.apps import mark as app
    from drosomark.display import window_bounds
    from drosomark.protocol import marks as mk

    ss = st.session_state
    setup = app.launch(["--dir", root, "--annotator", annotator])
    keys = setup.keys
    if "A" not in ss:
        n_ch = 9
        ss["A"] = mk.Marks(fs=10_000, schema=setup.schema, n_channels=n_ch)
        ss["B"] = mk.Marks(fs=10_000, schema=setup.schema, n_channels=n_ch)
        ss["marks"] = {keys[0]: ss["A"], keys[1]: ss["B"]}
        ss["fingerprint"] = {keys[0]: None, keys[1]: None}
    ka = keys[0]
    if action == "init":
        return
    if action == "commit_fails":
        ok = app._commit(setup, ka, ss["A"], ("pulse", None, (20, 1)))
        ss["out"] = (ok, list(ss["A"].points["pulse"]), ss.get("flash"),
                     ss.get("undo", {}).get(ka, []))
    elif action == "commit_A":
        app._commit(setup, ka, ss["A"], ("pulse", None, (10, 0)))
    elif action == "commit_broken_ledger":     # the record breaks after the launch check
        (Path(root) / "annotations" / "reviewed.csv").write_text("clip_key,annotator\nzz,a2\n")
        ok = app._commit(setup, ka, ss["A"], ("pulse", None, (40, 0)))
        ss["out"] = (ok, list(ss["A"].points["pulse"]), ss.get("flash"))
    elif action == "commit_A2":
        ok = app._commit(setup, ka, ss["A"], ("pulse", None, (40, 0)))
        ss["out"] = (ok, list(ss["A"].points["pulse"]), ss.get("flash"))
    elif action == "commit_B":
        app._commit(setup, keys[1], ss["B"], ("pulse", None, (30, 2)))
    elif action == "undo_A":
        app._undo(setup, ka, ss["A"])
        ss["out"] = (list(ss["A"].points["pulse"]), list(ss["B"].points["pulse"]),
                     list(ss.get("undo", {}).get(ka, [])))
    elif action.startswith("flash:"):
        for item in action.split(":", 1)[1].split(","):
            kind, text = item.split("=")
            _ui.flash(kind, text)
        ss["out"] = ss.get("flash")
    elif action.startswith("sign_off"):
        ss["fingerprint"][ka] = mk.fingerprint(mk.annotation_path(setup.ann_dir, ka))
        if action == "sign_off_broken_ledger":     # the record breaks after the launch check
            (Path(root) / "annotations" / "reviewed.csv").write_text("clip_key,annotator\nzz,a2\n")
        app._do_sign_off(setup, ka, 10_000, 200_000)
        ss["out"] = ss.get("flash")
    elif action.startswith("goto:"):
        _, param, secs = action.split(":")
        ss["strip_key_0"] = {"selection": {param: [{"t": float(secs)}]}}
        app._on_goto("strip_key_0", "strip_key")
        ss["out"] = ss.get("_goto_t")
    elif action.startswith("view"):
        # view:<mode>:<channel>[:<y_ref>[:filtered][:solo]]
        _, mode, channel, *yr = action.split(":")
        mode = app.MOVE if mode == "move" else mode
        span = 0.5 if mode == app.MOVE else setup.schema.get(mode).span_s
        q = ss.setdefault("clicks", [])

        ss["chart"] = None

        def chart(c, *, key, on_select=None, **kw):
            # The view is one chart per panel: the waveform comes first and carries the key.
            if ss["chart"] is None:
                ss.setdefault("chart_keys", []).append(key)
                ss["chart"] = c
            if q and callable(on_select):
                click = q.pop(0)

                def vals(v):
                    return [{"n": w} for w in v] if isinstance(v, list) else [{"n": v}]
                sel = ({nm: vals(v) for nm, v in click.items()} if isinstance(click, dict)
                       else {"pick_w": vals(click)})
                ss[key] = {"selection": sel}
                on_select()
        real = _ui.draw_chart
        _ui.draw_chart = chart
        try:
            c = app._load_clip(setup, ka)
            shown = _ui.trace(c.ref, c.d, "filtered" in yr[1:])
            lo, hi = window_bounds(1.0, float(span), c.n, c.fs)
            app._view(setup, c, np.asarray(shown), lo, hi, int(channel), mode, ss["A"],
                      "solo" not in yr[1:], float(yr[0]) if yr else 0.0)
        finally:
            _ui.draw_chart = real
        ss["out"] = (list(ss["A"].points["pulse"]), list(ss["A"].intervals["sine"]),
                     ss.get(f"pending_{ka}"), ss.get("flash"))


def harness(root: Path, annotator: str = "a2") -> AppTest:
    return AppTest.from_function(_fn, default_timeout=60,
                                 kwargs={"root": str(root), "annotator": annotator})


def run(at: AppTest, action: str) -> AppTest:
    at.kwargs["action"] = action
    at.run()
    return ok(at)


# =============================================================== marks: edge cases

def _marks() -> mk.Marks:
    return mk.Marks(fs=FS, schema=CFG.schema, n_channels=N_CH)


def test_trace_frame_is_raw_at_exactly_max_raw_samples_and_decimated_one_past():
    x = np.random.default_rng(0).standard_normal((10_000, 9))
    m = int(CFG["marking"]["view_max_raw_samples"])
    assert trace_frame(x, FS, 100, 100 + m, m)[1] is True
    assert trace_frame(x, FS, 100, 101 + m, m)[1] is False


def test_coverage_marks_exactly_the_view_and_no_neighbour():
    mask = np.zeros(100, dtype=bool)
    assert coverage(mask, 10, 20) == 0.10
    assert np.flatnonzero(mask).tolist() == list(range(10, 20))


def test_an_interval_stop_off_the_sample_grid_is_refused_on_add_and_on_load(tmp_path):
    with pytest.raises(ValueError, match="sample grid"):
        _marks().add_interval("sine", 10_000, 12_345.5, 2)
    p = tmp_path / "a.csv"
    p.write_text("name,start_seconds,stop_seconds,channel\nsine,1.0,1.23455,2\n")
    with pytest.raises(ValueError, match="sample grid"):
        mk.read_marks(p, FS, CFG.schema, N_CH)


def test_two_intervals_sharing_a_start_are_two_and_are_flagged_as_overlapping():
    m = _marks()
    m.add_interval("sine", 10_000, 20_000, 0)
    m.add_interval("sine", 10_000, 25_000, 0)
    assert len(m.intervals["sine"]) == 2 and m.overlapping_intervals("sine") == [(0, 1)]


def test_the_same_interval_a_sub_sample_apart_in_a_file_is_refused(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("name,start_seconds,stop_seconds,channel\nsine,1.0,2.0,0\n"
                 "sine,1.000000000001,1.999999999999,0\n")
    with pytest.raises(ValueError, match="already marked"):
        mk.read_marks(p, FS, CFG.schema, N_CH)


def test_an_interval_inside_a_long_one_is_flagged_even_when_not_adjacent():
    m = _marks()
    for a, b in ((1.0, 10.0), (2.0, 3.0), (4.0, 5.0)):
        m.add_interval("sine", round(a * FS), round(b * FS), 0)
    assert set(m.overlapping_intervals("sine")) == {(0, 1), (0, 2)}


def test_moving_a_point_to_another_channel_at_the_same_sample_is_one_edit():
    m = _marks()
    m.add_point("pulse", 500, 0)
    mk.apply_edit(m, ("pulse", (500, 0), (500, 4)))
    assert m.points["pulse"] == [(500, 4)]


@pytest.mark.parametrize("row, good", [
    ("pulse,19.9999,19.9999,1", True), ("pulse,20.0,20.0,1", False),
    ("sine,0.0,20.0,1", True), ("sine,19.0,20.0001,1", False)])
def test_the_clip_end_on_load_is_the_last_sample_for_a_point_and_the_end_for_an_interval(
        tmp_path, row, good):
    p = tmp_path / "a.csv"
    p.write_text(f"name,start_seconds,stop_seconds,channel\n{row}\n")
    if good:
        mk.read_marks(p, FS, CFG.schema, N_CH, n_samples=N)
    else:
        with pytest.raises(ValueError, match="outside"):
            mk.read_marks(p, FS, CFG.schema, N_CH, n_samples=N)


@pytest.mark.parametrize("body, match", [
    ("pulse,1.0,1.0,9\n", "channel must be"),
    ("pulse,1.0,1.0,2\npulse,1.0,1.0,5\n", "already"),
    ("sine,1.0,2.0,9\n", "channel must be"),
    ("sine,1.0,2.0,2\nsine,1.0,2.0,2\n", "already marked")])
def test_a_file_with_a_channel_past_the_last_or_a_repeated_mark_is_refused_on_load(tmp_path, body,
                                                                                   match):
    p = tmp_path / "a.csv"
    p.write_text("name,start_seconds,stop_seconds,channel\n" + body)
    with pytest.raises(ValueError, match=match):
        mk.read_marks(p, FS, CFG.schema, N_CH)


# =============================================================== saves and undo

def test_a_failed_save_reverts_the_mark_records_no_undo_and_says_so(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).mkdir()                       # the rename onto a directory fails
    ok_, points, msg, undo = run(harness(root), "commit_fails").session_state["out"]
    assert ok_ is False and points == [] and undo == []
    assert msg[0] == "error" and "Could not save" in msg[1]


def test_undo_reverses_only_this_clips_last_change(tmp_path):
    root = make_project(tmp_path)
    at = harness(root)
    run(at, "commit_A")
    run(at, "commit_B")
    a, b, stack = run(at, "undo_A").session_state["out"]
    assert a == [] and b == [(30, 2)] and stack == []
    assert read_back(root, KEY_A).points["pulse"] == []
    assert read_back(root, KEY_B).points["pulse"] == [(30, 2)]


def _failing_writes(monkeypatch) -> None:
    """Every atomic write fails at its rename, as it does in a folder that cannot be written, on
    any system. A folder's permission bits do not stop a write on Windows."""
    from drosomark import _io

    def refuse(src, dest):
        raise PermissionError(f"cannot write {dest}")
    monkeypatch.setattr(_io, "_replace", refuse)


def test_an_undo_that_cannot_save_stays_on_the_stack(tmp_path, monkeypatch):
    root = make_project(tmp_path)
    at = harness(root)
    run(at, "commit_A")
    with monkeypatch.context() as m:
        _failing_writes(m)
        run(at, "undo_A")
    a, _, stack = at.session_state["out"]
    assert a == [(10, 0)] and len(stack) == 1
    a, _, stack = run(at, "undo_A").session_state["out"]
    assert a == [] and stack == []


def test_a_save_over_a_file_changed_elsewhere_is_refused_and_the_file_is_left_alone(tmp_path):
    root = make_project(tmp_path)
    at = harness(root)
    run(at, "commit_A")
    other = "name,start_seconds,stop_seconds,channel\npulse,0.001,0.001,0\npulse,0.005,0.005,3\n"
    marks_file(root).write_text(other)
    ok_, points, msg = run(at, "commit_A2").session_state["out"]
    assert ok_ is False and points == [(10, 0)]
    assert msg[0] == "error" and "changed elsewhere" in msg[1]
    assert marks_file(root).read_text() == other


def test_every_save_is_logged_with_its_clip_and_the_files_hash(tmp_path):
    root = make_project(tmp_path)
    run(harness(root), "commit_A")
    line = (ann(root) / "marking_tool.log").read_text(encoding="utf-8").splitlines()[-1]
    assert "event=save" in line and f"clip={KEY_A}" in line
    assert f"sha256={file_sha256(marks_file(root))}" in line


def test_a_locked_clip_refuses_every_change_at_the_save_itself(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    ok_, points, msg = run(harness(root), "commit_A2").session_state["out"]
    assert ok_ is False and points == [] and "signed off" in msg[1]
    assert not marks_file(root).exists()


def test_a_change_from_a_chart_drawn_before_reload_is_refused(tmp_path):
    root = make_project(tmp_path)
    at = run(harness(root), "init")
    at.session_state["marks"] = {KEY_A: new_marks(root), KEY_B: at.session_state["B"]}
    ok_, _, msg = run(at, "commit_A2").session_state["out"]
    assert ok_ is False and "reloaded" in msg[1]
    assert not marks_file(root).exists()


def test_a_save_whose_log_line_fails_shows_the_warning_not_the_success(tmp_path):
    root = make_project(tmp_path)
    (ann(root) / "marking_tool.log").mkdir()
    at = harness(root)
    at.session_state["clicks"] = [10_007]
    points, _, _, msg = run(at, "view:pulse:0").session_state["out"]
    assert points == [(10_007, 0)]
    assert msg[0] == "warning" and "log line could not be written" in msg[1]


@pytest.mark.parametrize("seq, want", [
    ("error=E1,warning=W", ("error", "E1")), ("error=E1,success=S", ("error", "E1")),
    ("warning=W,success=S", ("warning", "W")), ("warning=W,error=E1", ("error", "E1")),
    ("error=E1,error=E2", ("error", "E2")), ("warning=W1,warning=W2", ("warning", "W2"))])
def test_a_milder_message_never_replaces_a_graver_one_and_an_equal_one_does(tmp_path, seq, want):
    assert run(harness(make_project(tmp_path)), f"flash:{seq}").session_state["out"] == want


# =============================================================== clicks on the marking view

def test_a_click_at_the_point_span_stores_that_sample_on_the_selected_channel(tmp_path):
    root = make_project(tmp_path)
    at = harness(root)
    at.session_state["clicks"] = [10_007]
    assert run(at, "view:pulse:6").session_state["out"][0] == [(10_007, 6)]
    assert read_back(root).points["pulse"] == [(10_007, 6)]


def test_two_interval_clicks_make_one_in_time_order_and_a_repeat_click_makes_none(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [10_300]
    assert run(at, "view:sine:2").session_state["out"][2] == {"n": 10_300, "channel": 2,
                                                              "cls": "sine"}
    at.session_state["clicks"] = [10_300]
    out = run(at, "view:sine:2").session_state["out"]
    assert out[1] == [] and out[3][0] == "warning" and "same sample" in out[3][1]
    at.session_state["clicks"] = [10_100]
    _, intervals, pending, _ = run(at, "view:sine:5").session_state["out"]
    assert intervals == [(10_100, 10_300, 2)] and pending is None


@pytest.mark.parametrize("between", ["view:sine:5", "view:move:2"])
def test_a_started_interval_survives_a_channel_or_mode_change_and_keeps_its_channel(tmp_path,
                                                                                   between):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [10_300]
    run(at, "view:sine:2")
    assert run(at, between).session_state["out"][2]["channel"] == 2
    at.session_state["clicks"] = [10_900]
    out = run(at, "view:sine:7").session_state["out"]
    assert out[1] == [(10_300, 10_900, 2)] and out[2] is None


def test_after_an_undo_the_same_sample_can_be_clicked_again(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [10_007]
    run(at, "view:pulse:0")
    run(at, "undo_A")
    run(at, "view:pulse:3")
    keys = at.session_state["chart_keys"]
    assert keys[0] != keys[-1]


def test_two_clicks_on_different_panels_in_one_event_mark_nothing(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [10_300]
    run(at, "view:sine:2")
    at.session_state["clicks"] = [{"pick_w": 10_900, "pick_p": 10_600}]
    _, intervals, pending, msg = run(at, "view:sine:2").session_state["out"]
    assert intervals == [] and pending["n"] == 10_300
    assert msg[0] == "error" and "arrived together" in msg[1]


def test_a_refused_click_frees_the_same_sample_for_the_next_one(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).mkdir()
    at = harness(root)
    at.session_state["clicks"] = [10_007]
    run(at, "view:pulse:0")
    first = at.session_state["chart_keys"][0]
    run(at, "view:pulse:0")
    assert at.session_state["chart_keys"][-1] != first


def test_an_interval_start_on_a_signed_off_clip_is_not_recorded(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    at = harness(root)
    at.session_state["clicks"] = [10_300]
    out = run(at, "view:sine:2").session_state["out"]
    assert out[2] is None and "signed off" in out[3][1]


@pytest.mark.parametrize("clicks", [[10_300, 10_300],
                                    [10_300, {"pick_w": 10_900, "pick_p": 10_600}]])
def test_a_same_sample_or_coalesced_interval_click_hands_the_next_click_a_fresh_chart(tmp_path,
                                                                                    clicks):
    at = harness(make_project(tmp_path))
    for c in clicks:
        at.session_state["clicks"] = [c]
        run(at, "view:sine:2")
    run(at, "view:sine:2")
    keys = at.session_state["chart_keys"]
    assert keys[-1] != keys[-2]


def test_two_point_clicks_merged_into_one_event_both_become_marks(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [[10_100]]
    run(at, "view:pulse:1")
    at.session_state["clicks"] = [[10_100, 10_200, 10_300]]
    assert sorted(run(at, "view:pulse:1").session_state["out"][0]) == [
        (10_100, 1), (10_200, 1), (10_300, 1)]


def test_two_interval_clicks_merged_into_one_event_are_both_refused(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [[10_100, 10_300]]
    _, intervals, pending, msg = run(at, "view:sine:1").session_state["out"]
    assert intervals == [] and pending is None and msg[0] == "error" and "together" in msg[1]


def test_a_click_on_a_chart_drawn_for_another_channel_or_mode_marks_nothing(tmp_path):
    root = make_project(tmp_path)
    for key, value in (("channel", 4), ("mode", "sine")):
        at = harness(root)
        at.session_state["mode"], at.session_state["channel"] = "pulse", 1
        at.session_state[key] = value
        at.session_state["clicks"] = [10_100]
        points, _, _, msg = run(at, "view:pulse:1").session_state["out"]
        assert points == [] and msg[0] == "warning" and "changed as you clicked" in msg[1]
    at = harness(make_project(tmp_path, name="p2"))
    at.session_state["mode"], at.session_state["channel"] = "pulse", 1
    at.session_state["clicks"] = [10_100]
    assert run(at, "view:pulse:1").session_state["out"][0] == [(10_100, 1)]


def test_a_click_on_a_chart_drawn_for_channel_3_is_refused_when_channel_0_is_selected(tmp_path):
    """Channel 0 is falsy, so a check written `get("channel") or channel` would let it through."""
    at = harness(make_project(tmp_path))
    at.session_state["mode"], at.session_state["channel"] = "pulse", 0
    at.session_state["clicks"] = [10_100]
    points, _, _, msg = run(at, "view:pulse:3").session_state["out"]
    assert points == [] and "changed as you clicked" in msg[1]


def test_a_click_refused_for_a_changed_channel_hands_the_retry_a_fresh_chart(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["mode"], at.session_state["channel"] = "pulse", 4
    at.session_state["clicks"] = [10_100]
    run(at, "view:pulse:1")
    keys = list(at.session_state["chart_keys"])
    run(at, "view:pulse:4")
    assert at.session_state["chart_keys"][-1] != keys[-1]


def test_a_saved_interval_hands_the_next_click_a_fresh_chart(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [10_100]
    run(at, "view:sine:1")
    before = at.session_state["mark_epoch"] if "mark_epoch" in at.session_state else 0  # noqa: SIM401
    at.session_state["clicks"] = [10_300]
    assert run(at, "view:sine:1").session_state["out"][1] == [(10_100, 10_300, 1)]
    assert at.session_state["mark_epoch"] == before + 1


def test_a_click_removed_by_the_toggle_is_never_taken_as_a_click(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [[10_100]]
    run(at, "view:sine:1")
    at.session_state["clicks"] = [[10_100, 10_300]]
    assert run(at, "view:sine:1").session_state["out"][1] == [(10_100, 10_300, 1)]
    at.session_state["clicks"] = [[20_100]]
    assert run(at, "view:sine:1").session_state["out"][2]["n"] == 20_100
    keys = list(at.session_state["chart_keys"])
    at.session_state["clicks"] = [[]]
    _, intervals, pending, msg = run(at, "view:sine:1").session_state["out"]
    assert intervals == [(10_100, 10_300, 1)] and pending["n"] == 20_100
    assert msg[0] == "warning" and "already clicked" in msg[1]
    run(at, "view:sine:1")
    assert at.session_state["chart_keys"][-1] != keys[-1]


def test_a_new_marking_chart_starts_with_no_memory_of_another_charts_clicks(tmp_path):
    at = harness(make_project(tmp_path))
    at.session_state["clicks"] = [[10_100]]
    run(at, "view:pulse:1")
    at.session_state["clicks"] = [[10_100, 10_200]]
    run(at, "view:pulse:1")
    at.session_state["clicks"] = [[10_100]]
    assert run(at, "view:sine:1").session_state["out"][2]["n"] == 10_100


def test_a_click_on_the_strip_or_its_spectrogram_moves_the_view(tmp_path):
    root = make_project(tmp_path)
    for param, secs in (("goto", 3.25), ("goto_s", 7.5)):
        assert run(harness(root), f"goto:{param}:{secs}").session_state["out"] == secs


@pytest.mark.parametrize("y_ref, louder, others", [(1.0, False, True), (1e-6, True, True),
                                                   (1e-6, True, False)])
def test_the_view_height_is_y_ref_unless_the_view_holds_something_louder(tmp_path, y_ref, louder,
                                                                         others):
    """Half-height = 1.1 x max(y_ref, the peak in view of every drawn channel): all with the grey
    traces on, the selected one alone with them off. Both traces come from the array handed in."""
    root = make_project(tmp_path)
    at = run(harness(root), f"view:pulse:2:{y_ref}:filtered" + ("" if others else ":solo"))
    x, fs = load_clip(root / "clips" / f"{KEY_A}.npz")
    d = resolve_display(load_config(root / "config.yaml"), fs)
    x = band_pass(x, fs, d)
    lo, hi = window_bounds(1.0, POINT_SPAN, x.shape[0], fs)
    sel_peak, all_peak = float(np.abs(x[lo:hi, 2]).max()), float(np.abs(x[lo:hi]).max())
    assert all_peak > 1.05 * sel_peak, "fixture cannot tell the two rules apart"
    want = 1.1 * ((all_peak if others else sel_peak) if louder else y_ref)
    spec = at.session_state["chart"].to_dict()
    layers = spec["layer"]
    domains = [ly["encoding"]["y"]["scale"]["domain"] for ly in layers
               if "scale" in ly.get("encoding", {}).get("y", {})]
    assert domains and all(np.allclose(dm, [-want, want], rtol=1e-12) for dm in domains)
    traces = [pd.DataFrame(spec["datasets"][ly["data"]["name"]]) for ly in layers
              if "name" in ly.get("data", {})]
    traces = [t for t in traces if "ch" in t.columns]
    black = [t for t in traces if set(t["ch"]) == {2}]
    grey = [t for t in traces if set(t["ch"]) == set(range(N_CH)) - {2}]
    if not others:
        assert len(black) == 1 and not grey
        return
    assert len(black) == 1 and len(grey) == 1 and len(traces) == 2
    assert np.allclose(black[0]["lo"], x[lo:hi, 2], rtol=0, atol=0)
    rest = [k for k in range(N_CH) if k != 2]
    assert np.allclose(grey[0].sort_values(["ch", "t"])["lo"], x[lo:hi][:, rest].T.ravel(),
                       rtol=0, atol=0)


# =============================================================== the whole page

@pytest.mark.parametrize("body", ["name,start_seconds,stop_seconds,channel\npulse,1.0,1.0,-1\n",
                                  "not,a,marks\n"])
def test_a_marks_file_that_cannot_be_read_stops_the_page_and_is_not_rewritten(tmp_path, body):
    root = make_project(tmp_path)
    marks_file(root).write_text(body)
    at = ok(full_app(root).run())
    assert any("cannot be opened safely" in e.value for e in at.error)
    assert not at.subheader and KEY_A not in at.session_state["marks"]
    assert marks_file(root).read_text() == body


def test_the_page_refuses_a_marks_file_with_a_mark_past_the_clip_end(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\npulse,25.0,25.0,1\n")
    at = ok(full_app(root).run())
    assert any("outside the clip" in e.value for e in at.error)


def _interval_page(tmp_path, items):
    root = make_project(tmp_path)
    m = new_marks(root)
    for it in items:
        m.add_interval("sine", *it)
    mk.write_marks(m, marks_file(root))
    return root, ok(full_app(root).run())


def _tag(it) -> str:
    return f"{KEY_A}_sine_{it[0]}_{it[1]}_{it[2]}"


def test_deleting_an_interval_leaves_the_next_ones_boxes_holding_its_own_edges(tmp_path):
    b1, b2 = (20_000, 30_000, 1), (50_000, 60_000, 2)
    root, at = _interval_page(tmp_path, [b1, b2])
    at.button(key=f"ds_{_tag(b1)}").click().run()
    ok(at.run())
    assert read_back(root).intervals["sine"] == [b2]


def test_an_edge_edit_is_saved_and_a_refused_one_resets_its_box(tmp_path):
    b1, b2 = (20_000, 30_000, 1), (20_000, 40_000, 1)
    root, at = _interval_page(tmp_path, [b1, b2])
    at.number_input(key=f"s1_{_tag(b2)}").set_value(3.0).run()      # onto b1: a duplicate
    ok(at)
    assert read_back(root).intervals["sine"] == [b1, b2]
    assert at.number_input(key=f"s1_{_tag(b2)}").value == pytest.approx(4.0)
    at.number_input(key=f"s1_{_tag(b2)}").set_value(4.5).run()
    assert read_back(root).intervals["sine"] == [b1, (20_000, 45_000, 1)]


def test_every_edit_of_the_clip_and_centre_boxes_takes_effect(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    for value, key in [(2, KEY_B), (1, KEY_A), (2, KEY_B)]:
        at.number_input(key="clip_i").set_value(value).run()
        assert ok(at).subheader[0].value == f"clip {value} of 2 · {key}"
    for c in (5.0, 7.0, 9.0):
        at.number_input(key=f"centre_{KEY_B}").set_value(c).run()
        assert ok(at).number_input(key=f"centre_{KEY_B}").value == pytest.approx(c)


def test_the_span_survives_a_round_trip_through_a_marking_mode(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.radio(key="span").set_value(0.25).run()
    at.button(key="mode_P").click().run()
    at.button(key="mode_N").click().run()
    assert ok(at).radio(key="span").value == 0.25


def test_an_annotator_folder_that_cannot_take_the_log_gives_a_message_not_a_traceback(tmp_path):
    """The log is a folder, so appending to it fails on every system."""
    root = make_project(tmp_path)
    (ann(root) / "marking_tool.log").mkdir()
    at = ok(full_app(root).run())
    assert any("Cannot write" in e.value for e in at.error)


def test_the_session_log_fingerprints_the_files_that_run(tmp_path):
    root = make_project(tmp_path)
    ok(full_app(root).run())
    line = (ann(root) / "marking_tool.log").read_text().splitlines()[-1]
    assert f"file:drosomark/apps/mark.py={file_sha256(mark.SCRIPT)}" in line
    assert f"config_sha256={file_sha256(root / 'config.yaml')}" in line
    assert f"convention_sha256={file_sha256(root / 'convention.md')}" in line
    assert "dirty=" in line and "tool=mark" in line and "lib:streamlit=" in line


def test_the_session_log_is_written_once_and_again_when_the_settings_change(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.run()
    log = ann(root) / "marking_tool.log"
    assert len(log.read_text().splitlines()) == 1
    (root / "config.yaml").write_text((root / "config.yaml").read_text() + "\n# edited\n")
    ok(at.run())
    assert len(log.read_text().splitlines()) == 2


def test_a_screen_whose_file_changed_since_it_was_read_says_so_without_a_save(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    assert not any("changed since this screen read it" in w.value for w in at.warning)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\npulse,1.0,1.0,0\n")
    assert any("changed since this screen read it" in w.value for w in ok(at.run()).warning)


def test_a_new_clip_opens_in_move_view_at_the_widest_span_and_cancels_a_started_one(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    at.session_state[f"pending_{KEY_A}"] = {"n": 32_000, "channel": 4, "cls": "sine"}
    at.number_input(key="clip_i").set_value(2).run()
    ok(at)
    assert at.session_state["mode"] == mark.MOVE
    assert at.radio(key="span").value == CFG["marking"]["spans_s"][0]
    assert any("was not ended, so it was cancelled" in w.value for w in at.warning)
    at.number_input(key="clip_i").set_value(1).run()
    assert at.session_state[f"pending_{KEY_A}"] is None


def test_reload_drops_a_started_interval(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.session_state[f"pending_{KEY_A}"] = {"n": 32_000, "channel": 4, "cls": "sine"}
    at.button(key="reload").click().run()
    assert ok(at).session_state[f"pending_{KEY_A}"] is None


def test_the_clip_in_the_address_bar_is_the_one_opened_after_a_refresh(tmp_path):
    at = full_app(make_project(tmp_path))
    at.query_params["clip"] = "2"
    assert ok(at.run()).subheader[0].value == f"clip 2 of 2 · {KEY_B}"


def test_the_view_centre_in_the_address_bar_is_restored_after_a_refresh(tmp_path):
    at = full_app(make_project(tmp_path))
    at.query_params["clip"] = "2"
    at.query_params["t"] = "3.5"
    ok(at.run())
    assert at.number_input(key=f"centre_{KEY_B}").value == pytest.approx(3.5)
    at.number_input(key=f"centre_{KEY_B}").set_value(6.0).run()
    assert at.query_params["t"] in (["6.0000"], "6.0000")


def test_cancel_drops_the_start_and_hands_the_next_click_a_fresh_chart(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_S").click().run()
    at.session_state[f"pending_{KEY_A}"] = {"n": 32_000, "channel": 4, "cls": "sine"}
    at.run()
    epoch = at.session_state["mark_epoch"] if "mark_epoch" in at.session_state else 0  # noqa: SIM401
    at.button(key="cancel_pending").click().run()
    assert ok(at).session_state[f"pending_{KEY_A}"] is None
    assert at.session_state["mark_epoch"] == epoch + 1


def test_cancel_is_on_x_not_esc(tmp_path):
    """Streamlit lets Esc through while a text box has focus."""
    at = ok(full_app(make_project(tmp_path)).run())
    assert at.button(key="cancel_pending").proto.shortcut.lower() == "x"


@pytest.mark.parametrize("signed", [False, True])
def test_an_edge_a_hair_off_the_grid_is_not_rewritten_and_does_not_hang_the_page(tmp_path,
                                                                                  signed):
    root = make_project(tmp_path)
    body = "name,start_seconds,stop_seconds,channel\nsine,1.00000000005,2.0,1\n"
    marks_file(root).write_text(body)
    if signed:
        ledger_row(root, KEY_A)
    at = ok(full_app(root, timeout=20).run())
    at.run()
    assert marks_file(root).read_text() == body
    assert "event=save" not in (ann(root) / "marking_tool.log").read_text(encoding="utf-8")


def test_a_refused_click_is_reported_beside_the_controls_not_above_the_title(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.session_state["flash"] = ("error", "probe message")
    at.run()
    els = list(at.main)
    i_title = next(i for i, e in enumerate(els)
                   if getattr(e, "value", None) and "clip 1 of 2" in str(e.value))
    i_err = next(i for i, e in enumerate(els) if getattr(e, "value", None) == "probe message")
    assert i_err > i_title


def test_a_message_is_toasted_once_at_the_top_of_the_run_and_shown_inline_once(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.session_state["flash"] = ("warning", "probe message")
    at.run()
    assert [x.value for x in at.toast].count("probe message") == 1
    assert [w.value for w in at.warning].count("probe message") == 1
    src = mark.SCRIPT.read_text(encoding="utf-8")
    body = src[src.index("def main("):]
    assert body.index("st.toast(message[1])") < body.index("launch(argv)")


def test_a_message_left_by_a_run_that_stopped_early_is_not_shown_on_a_later_run(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds\npulse,1.0,1.0\n")
    at = full_app(root)
    at.session_state["flash"] = ("error", "STALE message from an earlier event")
    at.run()
    assert any("cannot be opened safely" in e.value for e in at.error)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    ok(at.run())
    assert at.subheader
    shown = [e.value for e in at.error] + [t.value for t in at.toast]
    assert not any("STALE" in v for v in shown), shown


# =============================================================== sign-off and the lock

def tick_and_sign(at: AppTest, key: str = KEY_A, classes=("pulse", "sine")) -> AppTest:
    for c in classes:
        at.checkbox(key=f"done_{c}_{key}").check().run()
    at.button(key="sign_off").click().run()
    if "sign_anyway" in [b.key for b in at.button]:
        at.button(key="sign_anyway").click().run()
    return ok(at)


def test_signing_off_in_the_app_writes_the_ledger_row_and_locks_marking(tmp_path):
    root = make_project(tmp_path)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    mk.write_marks(m, marks_file(root))
    at = ok(full_app(root).run())
    assert at.button(key="sign_off").disabled
    tick_and_sign(at)
    led = read_ledger(root)
    assert list(led["clip_key"]) == [KEY_A] and list(led["annotator"]) == ["a2"]
    assert led["classes"].iloc[0] == "pulse|sine"
    assert led["convention_version"].iloc[0] == "t1"
    assert led["convention_sha256"].iloc[0] == file_sha256(root / "convention.md")
    assert at.button(key="mode_P").disabled and at.button(key="mode_S").disabled
    at.checkbox(key=f"unlock_{KEY_A}").check().run()
    assert not at.button(key="mode_P").disabled


def test_an_empty_clip_with_no_marks_file_is_signed_off_with_a_header_only_file(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    assert not marks_file(root).exists()
    tick_and_sign(at)
    assert list(read_ledger(root)["clip_key"]) == [KEY_A]
    assert marks_file(root).read_text() == "name,start_seconds,stop_seconds,channel\n"


def test_sign_off_refuses_one_event_marked_twice_and_writes_nothing(tmp_path):
    root = make_project(tmp_path)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 2)
    m.add_point("pulse", 10_015, 5)
    mk.write_marks(m, marks_file(root))
    at = tick_and_sign(ok(full_app(root).run()))
    assert any("one event marked twice" in e.value for e in at.error)
    assert not ledger_path(root).exists()


def test_sign_off_and_the_app_agree_on_a_pair_exactly_at_the_duplicate_threshold(tmp_path):
    root = make_project(tmp_path)
    gap = round(float(CFG["marking"]["duplicate_warn_ms"]) / 1000 * FS)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 2)
    m.add_point("pulse", 10_000 + gap, 5)
    assert m.near_duplicates("pulse", float(CFG["marking"]["duplicate_warn_ms"])) == []
    mk.write_marks(m, marks_file(root))
    at = tick_and_sign(ok(full_app(root).run()))
    assert not any("marked twice" in e.value for e in at.error)
    assert ledger_path(root).exists()


def test_with_no_convention_configured_sign_off_records_no_stamp(tmp_path):
    root = make_project(tmp_path, convention=False)
    at = ok(full_app(root).run())
    assert any("No marking convention is set" in c.value for c in at.sidebar.caption)
    tick_and_sign(at)
    led = read_ledger(root)
    assert list(led["clip_key"]) == [KEY_A]
    assert led["convention_version"].iloc[0] == "" and led["convention_sha256"].iloc[0] == ""


def test_a_signed_off_clip_cannot_be_changed_by_undo_or_the_marks_list(tmp_path):
    root = make_project(tmp_path)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    m.add_point("pulse", 30_000, 3)
    m.add_interval("sine", 50_000, 60_000, 1)
    mk.write_marks(m, marks_file(root))
    at = ok(full_app(root).run())
    at.radio(key="span").set_value(20.0).run()
    at.button(key=f"dp_{KEY_A}_pulse_30000_3").click().run()
    tick_and_sign(at)
    tag = f"{KEY_A}_sine_50000_60000_1"
    assert at.button(key="undo_button").disabled
    assert at.button(key=f"dp_{KEY_A}_pulse_10000_3").disabled
    assert at.button(key=f"ds_{tag}").disabled
    assert at.number_input(key=f"s0_{tag}").disabled and at.number_input(key=f"s1_{tag}").disabled


def test_a_sign_off_made_elsewhere_locks_the_very_next_change(tmp_path):
    root = make_project(tmp_path)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    m.add_point("pulse", 30_000, 3)
    mk.write_marks(m, marks_file(root))
    at = ok(full_app(root).run())
    at.radio(key="span").set_value(20.0).run()
    at.button(key=f"dp_{KEY_A}_pulse_30000_3").click().run()
    ledger_row(root, KEY_A)
    before = marks_file(root).read_bytes()
    at.button(key="undo_button").click().run()
    ok(at)
    assert marks_file(root).read_bytes() == before
    assert any("signed off" in w.value for w in at.warning)


def test_an_undo_whose_log_line_fails_is_shown_to_the_annotator(tmp_path):
    root = make_project(tmp_path)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    m.add_point("pulse", 30_000, 3)
    mk.write_marks(m, marks_file(root))
    at = ok(full_app(root).run())
    at.radio(key="span").set_value(20.0).run()
    at.button(key=f"dp_{KEY_A}_pulse_30000_3").click().run()
    log = ann(root) / "marking_tool.log"
    log.unlink()
    log.mkdir()
    at.button(key="undo_button").click().run()
    ok(at)
    assert read_back(root).points["pulse"] == [(10_000, 3), (30_000, 3)]
    assert any("log line could not be written" in w.value for w in at.warning)


def test_a_sign_off_over_an_unreadable_record_is_a_message_not_a_traceback(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    msg = run(harness(root), "sign_off_broken_ledger").session_state["out"]
    assert msg[0] == "error" and "Not signed off" in msg[1] and "missing column" in msg[1]


def test_a_sign_off_over_a_marks_file_changed_since_it_was_read_is_refused(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    at = ok(full_app(root).run())
    at.session_state["strip_seen"] = paged()
    at.checkbox(key=f"done_pulse_{KEY_A}").check().run()
    at.checkbox(key=f"done_sine_{KEY_A}").check().run()
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\npulse,1.0,1.0,0\n")
    ok(at.button(key="sign_off").click().run())
    assert any("changed since this screen read it" in e.value for e in at.error)
    assert not ledger_path(root).exists()


def test_a_sign_off_whose_record_cannot_be_written_is_a_message_not_a_traceback(tmp_path,
                                                                                monkeypatch):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    at = ok(full_app(root).run())
    with monkeypatch.context() as m:
        _failing_writes(m)
        tick_and_sign(at)
    assert any("Not signed off" in e.value for e in at.error)
    assert not ledger_path(root).exists()


def test_after_a_sign_off_the_next_unsigned_clip_is_one_click_away(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    assert "go_next_unsigned" not in [b.key for b in at.button]
    tick_and_sign(at)
    at.button(key="go_next_unsigned").click().run()
    assert ok(at).subheader[0].value == f"clip 2 of 2 · {KEY_B}"


def test_the_next_unsigned_button_is_not_shown_again_after_leaving_and_returning(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    tick_and_sign(at)
    assert "go_next_unsigned" in [b.key for b in at.button]
    at.button(key="next_clip").click().run()
    assert at.subheader[0].value == f"clip 2 of 2 · {KEY_B}"
    assert "go_next_unsigned" not in [b.key for b in at.button]
    at.button(key="prev_clip").click().run()
    assert ok(at).subheader[0].value == f"clip 1 of 2 · {KEY_A}"
    assert "go_next_unsigned" not in [b.key for b in at.button]


def test_when_every_clip_is_signed_off_the_page_says_what_to_send(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    assert not any("are signed off" in s.value for s in at.success)
    write_ledger(root, [{"clip_key": KEY_A, "annotator": "a2"},
                        {"clip_key": KEY_B, "annotator": "a2"}])
    done = [s.value for s in ok(at.run()).success if "are signed off" in s.value]
    assert done and "All 2" in done[0] and "reviewed_a2.csv" in done[0]
    assert "Package my work" in done[0]


@pytest.mark.parametrize("practice", [False, True])
def test_with_one_of_two_clips_signed_off_no_completion_message_is_shown(tmp_path, practice):
    root = make_project(tmp_path)
    if practice:
        (root / mark.PRACTICE_MARKER).write_text("practice\n")
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    assert "signed off 1 of 2" in at.sidebar.markdown[0].value
    shown = [s.value for s in at.success]
    assert not any("are signed off" in v or "Practice done" in v for v in shown), shown


def test_package_my_work_zips_exactly_the_folder_and_the_renamed_record(tmp_path):
    import zipfile
    root = make_project(tmp_path, annotators=("a2", "a3"))
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    mk.write_marks(m, marks_file(root))
    (ann(root, "a3") / f"{KEY_A}_annotations.csv").write_text("not mine\n")
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    button(at, "Package my work").click().run()
    ok(at)
    zips = sorted((root / "returns").glob("return_a2_*.zip"))
    assert len(zips) == 1
    from drosomark._io import is_lock_file
    want = {f"annotations/a2/{f.name}" for f in ann(root).iterdir()
            if not is_lock_file(f)} | {"reviewed_a2.csv"}
    with zipfile.ZipFile(zips[0]) as z:
        assert set(z.namelist()) == want and len(z.namelist()) == len(want)
        assert z.read("reviewed_a2.csv") == ledger_path(root).read_bytes()
        assert "annotations/a2/marking_tool.log" in want
    assert any(str(zips[0]) in s.value for s in at.sidebar.success)


def test_a_practice_set_has_no_package_button_and_its_completion_points_at_the_answers(tmp_path):
    root = make_project(tmp_path)
    (root / mark.PRACTICE_MARKER).write_text("practice\n")
    at = ok(full_app(root).run())
    assert "Package my work" not in labels(at)
    write_ledger(root, [{"clip_key": KEY_A, "annotator": "a2"},
                        {"clip_key": KEY_B, "annotator": "a2"}])
    ok(at.run())
    assert not any("All 2 of your clips" in s.value for s in at.success)
    done = [s.value for s in at.success if "Practice done" in s.value]
    assert done and "answers.csv" in done[0] and "Package my work" not in done[0]
    assert "Package my work" not in labels(at)


# =============================================================== launch refusals

def stopped_before_marking(at: AppTest, root: Path, who: str = "a2") -> list[str]:
    ok(at)
    assert not at.subheader or at.subheader[0].value == "drosomark: mark", "the page was drawn"
    assert not (ann(root, who) / "marking_tool.log").exists(), "a session was logged"
    return [e.value for e in at.error]


@pytest.mark.parametrize("body, says", [
    (b"# rules\r\nCONVENTION VERSION: `t`\r\n", "Windows line endings"),
    (b"# rules, no version line\n", "no version line")])
def test_a_convention_sign_off_would_refuse_stops_the_tool_at_launch(tmp_path, body, says):
    root = make_project(tmp_path)
    (root / "convention.md").write_bytes(body)
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("will not start" in e and says in e for e in errors), errors


def test_a_missing_convention_file_stops_the_tool_at_launch(tmp_path):
    root = make_project(tmp_path)
    (root / "convention.md").unlink()
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("will not start" in e and "cannot read the marking convention" in e
               for e in errors), errors
    assert "sign_off" not in [b.key for b in full_app(root).run().button]


@pytest.mark.parametrize("row", ["other_convention", "not_in_queue"])
def test_a_sign_off_record_left_from_an_earlier_pass_stops_the_tool(tmp_path, row):
    root = make_project(tmp_path)
    if row == "other_convention":
        ledger_row(root, KEY_A, conv="0" * 64)
    else:
        pd.DataFrame({"order": [1], "clip_key": [KEY_A]}).to_csv(root / "annotation_queue.csv",
                                                                index=False)
        (root / "clips" / f"{KEY_B}.npz").unlink()
        ledger_row(root, KEY_A)
        led = read_ledger(root)
        pd.concat([led, led.assign(clip_key="clip-z")]).to_csv(ledger_path(root), index=False)
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("do not belong to this pass" in e for e in errors), errors


def test_another_annotators_old_sign_off_does_not_stop_this_one(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A, annotator="a3", conv="0" * 64)
    at = ok(full_app(root).run())
    assert not at.error and at.subheader


def test_an_unreadable_sign_off_record_stops_the_tool_with_a_sentence(tmp_path):
    root = make_project(tmp_path)
    ledger_path(root).write_text("clip_key,annotator\nclip-a,a2\n", encoding="utf-8")
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("cannot be read" in e for e in errors), errors


def test_a_stale_sign_off_after_a_current_one_still_stops_the_tool(tmp_path):
    root = make_project(tmp_path)
    write_ledger(root, [{"clip_key": KEY_A, "annotator": "a2"},
                        {"clip_key": KEY_B, "annotator": "a2", "conv": "0" * 64}])
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("do not belong to this pass" in e for e in errors), errors


def test_a1_is_not_stopped_by_a1_pass2s_old_sign_offs(tmp_path):
    root = make_project(tmp_path, annotators=("a1",))
    write_ledger(root, [{"clip_key": KEY_A, "annotator": "a1_pass2", "conv": "0" * 64}])
    at = ok(full_app(root, annotator="a1").run())
    assert not at.error and at.subheader


def test_a_prefix_annotators_sign_off_for_a_clip_outside_their_prefix_stops_the_tool(tmp_path):
    root = make_project(tmp_path, annotators=("a3",),
                        settings={"assignment": {"rule": "prefix:1",
                                                 "coverage_annotator": "a1"}})
    write_ledger(root, [{"clip_key": KEY_B, "annotator": "a3"}])
    at = full_app(root, annotator="a3").run()
    errors = stopped_before_marking(at, root, "a3")
    assert any("do not belong to this pass" in e and KEY_B in e for e in errors), errors


def test_an_annotator_with_no_clips_gets_a_message_not_a_traceback(tmp_path):
    root = make_project(tmp_path)
    pd.DataFrame({"order": [], "clip_key": []}).to_csv(root / "annotation_queue.csv", index=False)
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("will not start" in e for e in errors), errors


# =============================================================== the tool manifest

def _manifest(root: Path, change: dict | None = None, drop: str | None = None) -> None:
    from drosomark.protocol.provenance import manifest_text, tool_hashes
    hashes = tool_hashes()
    hashes.update(change or {})
    if drop:
        hashes.pop(drop)
    (root / "tool.sha256").write_text(manifest_text(hashes))
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    cfg.setdefault("marking", {})["tool_manifest"] = "tool.sha256"
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))


def test_a_tool_matching_its_manifest_runs(tmp_path):
    root = make_project(tmp_path)
    _manifest(root)
    at = ok(full_app(root).run())
    assert not at.error and at.subheader


@pytest.mark.parametrize("how", ["differs", "missing_entry", "no_file"])
def test_a_tool_that_differs_from_its_manifest_stops_before_any_mark_and_names_the_file(tmp_path,
                                                                                       how):
    root = make_project(tmp_path)
    name = "drosomark/apps/mark.py"
    if how == "differs":
        _manifest(root, change={name: "f" * 64})
    elif how == "missing_entry":
        _manifest(root, drop=name)
    else:
        _manifest(root)
        (root / "tool.sha256").unlink()
    errors = stopped_before_marking(full_app(root).run(), root)
    assert any("will not start" in e for e in errors), errors
    if how != "no_file":
        assert any(name in e for e in errors), errors


# =============================================================== what is drawn

def _recording(monkeypatch, module, name: str) -> list:
    calls = []
    real = getattr(module, name)

    def rec(x, *a, **k):
        calls.append(np.array(x, copy=True))
        return real(x, *a, **k)
    monkeypatch.setattr(module, name, rec)
    return calls


def test_each_pass_draws_its_own_band_and_move_view_the_raw_trace(tmp_path, monkeypatch):
    """Move view draws the raw trace, a point pass the point band-pass, and an interval pass the
    interval band (`review.envelope.interval_band_hz`), each with its own view height."""
    import streamlit as st

    from drosomark.apps import _ui
    root = make_project(tmp_path)
    x, fs = load_clip(root / "clips" / f"{KEY_A}.npz")
    filt = band_pass(x, fs, resolve_display(load_config(root / "config.yaml"), fs))
    assert not np.allclose(filt, x)
    st.cache_data.clear()
    st.cache_resource.clear()
    frames = _recording(monkeypatch, mark, "trace_frame")
    refs = _recording(monkeypatch, _ui, "y_reference")
    at = ok(full_app(root).run())
    at.button(key="ch_3").click().run()

    def drawn(mode_key, span, want):
        frames.clear()
        refs.clear()
        st.cache_data.clear()
        if mode_key:
            at.button(key=mode_key).click().run()
        if span is not None:
            at.radio(key="span").set_value(span).run()
        ok(at)
        # The selected channel is passed whole, for the view and the strip; the others only
        # over the view.
        mine = [c for c in frames if c.shape == (N, 1)]
        rest = [k for k in range(N_CH) if k != 3]
        others = [c for c in frames if c.shape[1] == N_CH - 1]
        assert len(mine) >= 2 and others, [c.shape for c in frames]
        assert all(np.array_equal(c, want[:, [3]]) for c in mine)
        for c in others:
            starts = np.flatnonzero((want[:, rest] == c[0]).all(axis=1))
            assert any(np.array_equal(c, want[i:i + len(c)][:, rest]) for i in starts)
        assert all(np.array_equal(c, want) for c in refs)

    env = load_config(root / "config.yaml")["review"]["envelope"]
    interval = band_filter(x, fs, tuple(env["interval_band_hz"]), int(env["butter_n"]))
    assert not np.allclose(interval, x) and not np.allclose(interval, filt)
    drawn(None, 0.5, x)
    drawn("mode_P", None, filt)
    assert refs, "the point pass's height was not taken from the band-passed trace"
    drawn("mode_S", None, interval)
    assert refs, "the interval pass's height was not taken from the interval band"


def test_an_interval_pass_draws_the_raw_trace_when_interval_band_passed_is_off(tmp_path,
                                                                               monkeypatch):
    root = make_project(tmp_path, settings={"display": {"interval_band_passed": False}})
    x, _ = load_clip(root / "clips" / f"{KEY_A}.npz")
    frames = _recording(monkeypatch, mark, "trace_frame")
    at = ok(full_app(root).run())
    frames.clear()
    ok(at.button(key="mode_S").click().run())
    mine = [c for c in frames if c.shape == (N, 1)]
    assert mine and all(np.array_equal(c, x[:, [0]]) for c in mine)
    assert not [c for c in at.caption if "the waveform is band-passed" in c.value]


def test_the_point_view_height_is_the_selected_channels_own_y_ref(tmp_path):
    root = make_project(tmp_path)
    rng = np.random.default_rng(5)
    gains = 10.0 ** np.arange(N_CH)
    write_clip(root / "clips", KEY_A, 1.87 + 1e-3 * gains * rng.standard_normal((N, N_CH)), FS)
    at = ok(full_app(root).run())
    at.checkbox(key="show_others").uncheck().run()
    at.button(key="ch_5").click().run()
    at.button(key="mode_P").click().run()
    ok(at)
    chart = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith(f"mark_{KEY_A}_P"))
    layer = json.loads(chart.proto.spec)["layer"][0]["encoding"]
    t0, t1 = layer["x"]["scale"]["domain"]
    half = layer["y"]["scale"]["domain"][1]
    x, fs = load_clip(root / "clips" / f"{KEY_A}.npz")
    f = band_pass(x, fs, resolve_display(load_config(root / "config.yaml"), fs))
    y_ref = y_reference(f, float(CFG["marking"]["view_y_percentile"]))
    lo, hi = round(t0 * fs + 0.5), round(t1 * fs + 0.5)
    assert float(np.abs(f[lo:hi, 5]).max()) < y_ref[5], "premise: y_ref sets the height"
    assert half == pytest.approx(1.1 * y_ref[5], rel=1e-9)


def _clarity_shown(at: AppTest, n: int = N_CH) -> list[float]:
    vals = [re.fullmatch(r"<div class='clarity'>(.*)</div>", m.value) for m in at.markdown]
    got = [float(v.group(1)) for v in vals if v]
    assert len(got) == n, got
    return got


def _view_samples(at: AppTest, prefix: str) -> tuple[int, int]:
    chart = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith(prefix))
    t0, t1 = json.loads(chart.proto.spec)["layer"][0]["encoding"]["x"]["scale"]["domain"]
    return round(t0 * FS + 0.5), round(t1 * FS + 0.5)


def test_the_channel_numbers_are_each_ones_peak_in_view_over_its_own_noise(tmp_path):
    import streamlit as st
    root = make_project(tmp_path)
    rng = np.random.default_rng(11)
    gains = 10.0 ** np.arange(N_CH)
    data = 1e-3 * rng.standard_normal((N, N_CH))
    write_clip(root / "clips", KEY_A, 1.87 + gains * data, FS)
    at = ok(full_app(root).run())
    lo, hi = _view_samples(at, "chart_key")
    burst = np.zeros((N, N_CH))
    burst[(lo + hi) // 2, 4] = 0.05
    write_clip(root / "clips", KEY_A, 1.87 + gains * (data + burst), FS)
    st.cache_data.clear()
    st.cache_resource.clear()
    ok(at.run())
    assert any(c.value.startswith(mark.CLARITY_CAPTION + ", 100-600 Hz") for c in at.caption)
    shown = _clarity_shown(at)
    x, _ = load_clip(root / "clips" / f"{KEY_A}.npz")
    # Move view reads clarity on the point band-pass, as a pulse is marked.
    y = band_pass(x, FS, resolve_display(load_config(root / "config.yaml"), FS))
    want = np.abs(y[lo:hi]).max(axis=0) / robust_sigma(y)
    assert np.allclose(shown, np.round(want), atol=0.5001), (shown, want)
    assert int(np.argmax(shown)) == 4 and shown[4] > 3 * max(np.delete(shown, 4))


def test_the_channel_numbers_in_a_point_mode_use_the_band_passed_trace_and_its_noise(tmp_path):
    root = make_project(tmp_path)
    rng = np.random.default_rng(12)
    t = np.arange(N) / FS
    data = 1e-3 * rng.standard_normal((N, N_CH)) + 0.05 * np.sin(2 * np.pi * 30 * t)[:, None]
    write_clip(root / "clips", KEY_A, 1.87 + data, FS)
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    lo, hi = _view_samples(ok(at), f"mark_{KEY_A}_P")
    shown = np.array(_clarity_shown(at))
    x, _ = load_clip(root / "clips" / f"{KEY_A}.npz")
    f = band_pass(x, FS, resolve_display(load_config(root / "config.yaml"), FS))
    want = np.abs(f[lo:hi]).max(axis=0) / robust_sigma(f)
    raw_noise = np.abs(f[lo:hi]).max(axis=0) / robust_sigma(x)
    assert np.all(np.round(raw_noise) < 0.5 * np.round(want)), "premise: the noises differ"
    assert np.allclose(shown, np.round(want), atol=0.5001), (shown, want)


def test_the_survey_draws_the_band_passed_trace_clipped_at_the_configured_level(tmp_path):
    from drosomark.apps import _ui
    root = make_project(tmp_path)
    cfg = load_config(root / "config.yaml")
    assert cfg["survey"]["band_passed"] is True
    path = root / "clips" / f"{KEY_A}.npz"
    x, fs = load_clip(path)
    d = resolve_display(cfg, fs)
    got = _ui.survey_env(_ui.ClipRef.of(path), d)
    want = survey_envelope(band_pass(x, fs, d), d.survey_columns, d.survey_clip_sigma)
    raw = survey_envelope(x, d.survey_columns, d.survey_clip_sigma)
    assert not np.array_equal(want["hi"], raw["hi"]), "premise: raw and band-passed differ"
    assert np.array_equal(got["hi"], want["hi"]) and np.array_equal(got["lo"], want["lo"])


def _chart_spec(at: AppTest, prefix: str) -> dict:
    return json.loads(next(e for e in at.get("vega_lite_chart")
                           if str(e.key).startswith(prefix)).proto.spec)


def _x_span_s(panel: dict) -> float:
    t0, t1 = panel["layer"][0]["encoding"]["x"]["scale"]["domain"]
    return t1 - t0


def test_while_marking_an_interval_the_strip_is_longer_with_the_interval_spectrogram_under_it(
        tmp_path):
    long_s = float(CFG["marking"]["interval_context_strip_s"])
    short_s = float(CFG["marking"]["context_strip_s"])
    assert long_s > short_s and long_s * FS < N
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    spec = _chart_spec(ok(at), "strip_key")
    assert abs(_x_span_s(spec) - short_s) < 2 / FS
    assert not [e for e in at.get("vega_lite_chart") if str(e.key).startswith("strip_spec_key")]
    at.button(key="mode_S").click().run()
    wave, panel = _chart_spec(ok(at), "strip_key"), _chart_spec(at, "strip_spec_key")
    spec = {"params": wave.get("params", []) + panel.get("params", [])}
    assert abs(_x_span_s(wave) - long_s) < 2 / FS
    cells = panel["layer"][0]
    assert cells["mark"]["type"] == "rect" and cells["encoding"]["color"]["scale"]["scheme"] \
        == "magma"
    assert cells["encoding"]["y"]["axis"]["title"] == "sine Hz"
    params = [p["name"] for p in spec.get("params", [])]
    params += [p["name"] for pnl in (wave, panel) for lay in pnl["layer"]
               for p in lay.get("params", [])]
    assert sorted(params) == sorted(["goto", "goto_s", _ui.PLAYHEAD]), params


def test_a_started_interval_is_shaded_on_the_strip_up_to_the_view(tmp_path):
    sine = CFG.schema.get("sine")

    def is_shade(lay: dict) -> bool:
        m = lay["mark"]
        return isinstance(m, dict) and m.get("type") == "rect" and m.get("opacity") == 0.15 \
            and m.get("color") == sine.colour

    m = _marks()
    for start, upto in ((5_000, 9_000), (9_000, 5_000)):
        got = [c for c in mark._own_marks(CFG.schema, m, 4_000, 20_000, FS,
                                          {"n": start, "channel": 0, "cls": "sine"}, upto=upto)
               if is_shade(c.to_dict())]
        assert len(got) == 1
        row = got[0].data.iloc[0]
        assert abs(row["a"] - 4_999.5 / FS) < 1e-9 and abs(row["b"] - 8_999.5 / FS) < 1e-9
    assert not [c for c in mark._own_marks(CFG.schema, m, 4_000, 20_000, FS, None, upto=9_000)
                if is_shade(c.to_dict())]
    assert not [c for c in mark._own_marks(CFG.schema, m, 4_000, 20_000, FS,
                                           {"n": 5_000, "channel": 0, "cls": "sine"})
                if is_shade(c.to_dict())], "the marking view itself is not shaded"
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_S").click().run()
    spec = _chart_spec(ok(at), "strip_key")
    assert not [lay for lay in spec["layer"] if is_shade(lay)]
    t0, t1 = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    at.session_state[f"pending_{KEY_A}"] = {"n": round((t0 + t1) / 2 * FS) - FS // 2,
                                            "channel": 0, "cls": "sine"}
    spec = _chart_spec(ok(at.run()), "strip_key")
    assert len([lay for lay in spec["layer"] if is_shade(lay)]) == 1


def test_interval_edges_and_a_started_one_on_a_spectrogram_are_white_over_a_wider_black():
    m = _marks()
    m.add_interval("sine", 5_000, 6_000, 2)
    for pending in (None, {"n": 7_000, "channel": 2, "cls": "sine"}):
        rules = [(d["mark"]["color"], d["mark"]["strokeWidth"])
                 for d in (c.to_dict() for c in mark._own_marks(CFG.schema, m, 4_000, 8_000, FS,
                                                                pending, on_spectrogram=True))
                 if isinstance(d["mark"], dict) and d["mark"].get("type") == "rule"]
        assert rules == [("black", 4), ("white", 2)] * (1 if pending is None else 2), rules


def test_the_marking_click_layers_toggle_so_a_merged_event_carries_every_click(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    for mode, names in (("mode_P", {"pick_w"}), ("mode_S", {"pick_w", "pick_p"})):
        at.button(key=mode).click().run()
        params = []
        for e in ok(at).get("vega_lite_chart"):
            if str(e.key).startswith(f"mark_{KEY_A}_"):
                spec = json.loads(e.proto.spec)
                params += spec.get("params", [])
                for lay in spec.get("layer", []):
                    params += lay.get("params", [])
        picks = {p["name"]: p for p in params if p["name"].startswith("pick_")}
        assert set(picks) == names, picks
        assert all(p["select"].get("toggle") == "true" for p in picks.values())


def test_a_marking_chart_drawn_again_after_another_mode_gets_a_new_key(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())

    def mark_key() -> str:
        return next(str(e.key) for e in at.get("vega_lite_chart")
                    if str(e.key).startswith(f"mark_{KEY_A}_"))
    at.button(key="mode_P").click().run()
    first = mark_key()
    at.button(key="step_fwd").click().run()
    assert mark_key() == first, "premise: a step keeps the chart"
    at.button(key="mode_N").click().run()
    at.button(key="mode_P").click().run()
    assert mark_key() != first


def test_the_survey_draws_marks_as_ticks_above_the_top_row_not_over_the_traces(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text(
        "name,start_seconds,stop_seconds,channel\npulse,2.0,2.0,1\nsine,5.0,6.0,2\n")
    spec = _chart_spec(ok(full_app(root).run()), "survey_key")
    _, hi_dom = spec["layer"][0]["encoding"]["y"]["scale"]["domain"]
    colours = {c.colour for c in CFG.schema.classes}
    marks_ = [lay for lay in spec["layer"] if isinstance(lay["mark"], dict)
              and lay["mark"].get("color") in colours]
    assert len(marks_) == 2, marks_
    band = 0.5 * 2.4 * float(CFG["survey"]["clip_sigma"])
    env_top = hi_dom - band * len(CFG.schema.classes)
    tops = []
    for lay in marks_:
        y, y2 = lay["encoding"]["y"]["datum"], lay["encoding"]["y2"]["datum"]
        assert env_top < y2 < y <= hi_dom, (y, y2, env_top, hi_dom)
        tops.append(y)
    assert len(set(tops)) == 2, "each class has its own row"


def test_a_spectrogram_panel_with_no_cell_in_view_still_has_a_finite_frequency_axis(tmp_path):
    import altair as alt
    root = make_project(tmp_path)
    setup = mark.launch(["--dir", str(root), "--annotator", "a2"])
    path = root / "clips" / f"{KEY_A}.npz"
    x, fs = load_clip(path)
    c = mark.Clip(key=KEY_A, ref=mark.ClipRef.of(path), x=x, fs=fs,
                  d=resolve_display(setup.cfg, fs), names=mark.channel_names(setup.cfg, N_CH))
    width = round(POINT_SPAN * FS)
    for kind in ("point", "interval"):
        for lo, hi in ((0, width), (N - width, N)):
            xs = alt.Scale(domain=[(lo - 0.5) / FS, (hi - 0.5) / FS], nice=False)
            chart, _ = mark._spec(setup, c, 0, kind, lo, hi, xs, 110)
            js = chart.to_json()
            assert "NaN" not in js and "Infinity" not in js
            y = chart.to_dict()["encoding"]["y"]["scale"]["domain"]
            sp = CFG["display"]["spectrogram"][kind]
            assert sp["fmin_hz"] - 50 <= y[0] < y[1] <= sp["fmax_hz"] + 50


# =============================================================== the strip and the coverage gate

def _seen_samples(at: AppTest, cls: str = "pulse") -> int:
    store = at.session_state["strip_seen"] if "strip_seen" in at.session_state else {}  # noqa: SIM401
    key = at.session_state["clip_key"]
    return int(np.asarray(store[key][cls]).sum()) if key in store and cls in store[key] else 0


def _strip_pct(at: AppTest) -> float:
    cap = next(c.value for c in at.caption if "the strip has shown" in c.value)
    return float(re.search(r"shown (\d+)%", cap).group(1))


def test_the_strip_jump_moves_the_view_by_one_strip_and_the_strip_coverage_is_shown(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    ck = f"centre_{KEY_A}"
    at.button(key="mode_P").click().run()
    c0, first = at.session_state[ck], _strip_pct(at)
    at.button(key="jump_fwd").click().run()
    ok(at)
    assert abs(at.session_state[ck] - c0 - float(CFG["marking"]["context_strip_s"])) < 2 / FS
    assert abs(_strip_pct(at) - first - 100 * float(CFG["marking"]["context_strip_s"]) * FS / N) \
        <= 1
    at.button(key="jump_back").click().run()
    assert abs(at.session_state[ck] - c0) < 2 / FS
    at.button(key="mode_S").click().run()
    at.button(key="jump_fwd").click().run()
    assert abs(at.session_state[ck] - c0 - float(CFG["marking"]["interval_context_strip_s"])) \
        < 2 / FS
    assert at.button(key="jump_fwd").proto.shortcut.lower() == "f"
    assert at.button(key="jump_back").proto.shortcut.lower() == "b"


def test_the_strip_coverage_counts_exactly_one_point_strip_per_view_and_tiles_on_a_jump(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    strip = round(float(CFG["marking"]["context_strip_s"]) * FS)
    at.button(key="mode_P").click().run()
    assert _seen_samples(at) == strip
    at.button(key="jump_fwd").click().run()
    assert at.session_state[f"centre_{KEY_A}"] * FS == pytest.approx(N // 2 + strip, abs=1e-6)
    assert _seen_samples(at) == 2 * strip


def test_the_strip_coverage_is_counted_per_mode_and_never_in_move_view(tmp_path):
    """Move view counts nothing; 'Mark sine' counts the sine strip only."""
    at = ok(full_app(make_project(tmp_path)).run())
    at.radio(key="span").set_value(0.125).run()
    for _ in range(2):
        at.button(key="jump_fwd").click().run()
    assert _seen_samples(ok(at)) == 0
    store = at.session_state["strip_seen"] if "strip_seen" in at.session_state else {}  # noqa: SIM401
    assert not any(np.asarray(m).any() for v in store.values() for m in v.values())
    at.button(key="mode_S").click().run()
    for _ in range(3):
        at.button(key="jump_fwd").click().run()
    store = at.session_state["strip_seen"]
    assert store[KEY_A]["sine"].any()
    assert not np.asarray(store[KEY_A].get("pulse", [False])).any(), "counted under sine"


def test_the_strip_coverage_is_kept_per_clip(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    a_seen = _seen_samples(at)
    assert a_seen > 0
    at.number_input(key="clip_i").set_value(2).run()
    assert _seen_samples(ok(at)) == 0 and _strip_pct(at) == 0
    at.number_input(key="clip_i").set_value(1).run()
    assert _seen_samples(at) == a_seen


@pytest.mark.parametrize("seen, pct, rest", [(199_200, "99%", "80 ms not yet"),
                                             (200_000, "100%", None), (100_000, "50%", None)])
def test_the_strip_readout_rounds_down_and_never_says_100_percent_too_early(tmp_path, seen, pct,
                                                                           rest):
    at = ok(full_app(make_project(tmp_path)).run())
    mask = np.zeros(N, dtype=bool)
    mask[:seen] = True
    at.session_state["strip_seen"] = {KEY_A: {"pulse": mask}}
    ok(at.run())
    cap = next(c.value for c in at.caption if "the strip has shown" in c.value)
    assert f"shown {pct} " in cap and ((rest in cap) if rest else "not yet" not in cap), cap


def test_the_strip_is_counted_as_shown_only_after_it_is_drawn(tmp_path, monkeypatch):
    import streamlit as st
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    assert _seen_samples(ok(at)) > 0
    at.session_state["strip_seen"] = {}
    real = mark._strip

    def stopped(*a, **k):
        st.stop()
    monkeypatch.setattr(mark, "_strip", stopped)
    ok(at.run())
    assert _seen_samples(at) == 0, "a strip that was never drawn was counted"
    monkeypatch.setattr(mark, "_strip", real)
    assert _seen_samples(ok(at.run())) > 0


def _one_point(tmp_path, name: str = "proj") -> Path:
    root = make_project(tmp_path, name=name)
    m = new_marks(root)
    m.add_point("pulse", 10_000, 3)
    mk.write_marks(m, marks_file(root))
    return root


def paged(key: str = KEY_A, n: int = N, classes=("pulse", "sine")) -> dict:
    """A `strip_seen` store whose strips have shown the whole clip for `classes`."""
    return {key: {k: np.ones(n, dtype=bool) for k in classes}}


def tick_and_press(at: AppTest) -> AppTest:
    at.checkbox(key=f"done_pulse_{KEY_A}").check().run()
    at.checkbox(key=f"done_sine_{KEY_A}").check().run()
    at.button(key="sign_off").click().run()
    return ok(at)


def test_signing_off_a_clip_with_points_whose_strip_was_not_paged_asks_first(tmp_path):
    root = _one_point(tmp_path)
    at = tick_and_press(ok(full_app(root).run()))
    assert not ledger_path(root).exists()
    warn = [w.value for w in at.sidebar.warning if "Before you sign off" in w.value]
    assert len(warn) == 2 and all("hasn't shown 20.0 s of this clip" in w
                                  and "starting at 0.0 s" in w for w in warn), warn
    assert "the start or end of a run" in warn[0], "pulse has marks"
    assert "with no marks says the clip holds none" in warn[1], "sine is claimed absent"
    assert not [c for c in at.sidebar.caption if "the strip has shown" in c.value], "said twice"
    assert "Show the first part not yet shown" in labels(at) and "Sign off anyway" in labels(at)
    assert "sign_off" not in [b.key for b in at.button]
    ok(at.button(key="sign_anyway").click().run())
    assert list(read_ledger(root)["clip_key"]) == [KEY_A]


def test_a_clip_with_no_marks_asks_first_and_one_paged_in_full_signs_off_at_once(tmp_path):
    """Signing off a class with no marks claims it is absent from the whole clip, so it needs
    that class's strip to have shown all of it, as a class with marks does."""
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    at = tick_and_press(ok(full_app(root).run()))
    assert not ledger_path(root).exists(), "an absent claim was signed off unlooked"
    assert "Sign off anyway" in labels(at)
    root1 = make_project(tmp_path, name="looked")
    marks_file(root1).write_text("name,start_seconds,stop_seconds,channel\n")
    at = ok(full_app(root1).run())
    at.session_state["strip_seen"] = paged()
    tick_and_press(at)
    assert list(read_ledger(root1)["clip_key"]) == [KEY_A]
    root2 = _one_point(tmp_path, "second")
    at = ok(full_app(root2).run())
    at.session_state["strip_seen"] = paged()
    tick_and_press(at)
    assert list(read_ledger(root2)["clip_key"]) == [KEY_A]


def test_an_interval_class_with_marks_does_not_need_its_strip_paged(tmp_path):
    root = make_project(tmp_path)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n"
                                "pulse,1.0,1.0,0\nsine,2.0,2.5,0\n")
    at = ok(full_app(root).run())
    at.session_state["strip_seen"] = paged(classes=("pulse",))
    tick_and_press(at)
    assert list(read_ledger(root)["clip_key"]) == [KEY_A]


def test_the_reminder_takes_you_to_the_first_part_not_shown_in_the_point_mode(tmp_path):
    root = _one_point(tmp_path)
    at = ok(full_app(root).run())
    seen = np.zeros(N, dtype=bool)
    seen[:3 * FS] = True
    at.session_state["strip_seen"] = {KEY_A: {"pulse": seen}}
    tick_and_press(at)
    at.button(key="go_unshown").click().run()
    ok(at)
    strip_s = float(CFG["marking"]["context_strip_s"])
    assert at.session_state["mode"] == "pulse"
    assert abs(at.session_state[f"centre_{KEY_A}"] - (3.0 + strip_s / 2)) < 2 / FS
    shown = at.session_state["strip_seen"][KEY_A]["pulse"]
    assert shown[3 * FS:3 * FS + int(strip_s * FS)].all(), "the strip starts at the gap"
    assert "sign_off" in [b.key for b in at.button]
    assert not [w for w in at.sidebar.warning if "Before you sign off" in w.value]


def test_the_reminder_does_not_follow_you_to_another_clip(tmp_path):
    at = tick_and_press(ok(full_app(_one_point(tmp_path)).run()))
    assert "Sign off anyway" in labels(at)
    at.number_input(key="clip_i").set_value(2).run()
    at.number_input(key="clip_i").set_value(1).run()
    assert "Sign off anyway" not in labels(at)


def test_ticking_a_point_pass_with_part_of_the_strip_unshown_says_how_much_and_where(tmp_path):
    at = ok(full_app(_one_point(tmp_path)).run())
    seen = np.zeros(N, dtype=bool)
    seen[:4 * FS] = True
    at.session_state["strip_seen"] = {KEY_A: {"pulse": seen}}
    at.run()
    assert not [w for w in at.sidebar.warning if "hasn't shown" in w.value], "only once ticked"
    at.checkbox(key=f"done_pulse_{KEY_A}").check().run()
    warn = [w.value for w in at.sidebar.warning if "hasn't shown" in w.value]
    assert len(warn) == 1 and "16.0 s" in warn[0] and "from 4.0 s" in warn[0], warn


def test_the_question_goes_away_on_the_run_the_strip_reaches_100_percent(tmp_path):
    at = ok(full_app(_one_point(tmp_path)).run())
    at.button(key="mode_P").click().run()
    lo_strip = int(np.argmax(at.session_state["strip_seen"][KEY_A]["pulse"]))
    seen = np.ones(N, dtype=bool)
    seen[lo_strip:lo_strip + 10] = False
    at.session_state["strip_seen"] = {KEY_A: {"pulse": seen, "sine": np.ones(N, dtype=bool)}}
    at.session_state["confirm_sign_off"] = KEY_A
    at.checkbox(key=f"done_pulse_{KEY_A}").check()
    at.checkbox(key=f"done_sine_{KEY_A}").check().run()
    ok(at)
    assert "sign_off" in [b.key for b in at.button]
    assert not [w for w in at.sidebar.warning if "Before you sign off" in w.value]


def test_a_refused_sign_off_anyway_keeps_the_question_and_a_started_interval_is_reported_first(
        tmp_path):
    root = _one_point(tmp_path)
    at = ok(full_app(root).run())
    pending = {"n": 30_000, "channel": 0, "cls": "sine"}
    at.session_state[f"pending_{KEY_A}"] = pending
    at.run()
    tick_and_press(at)
    assert "Sign off anyway" not in labels(at)
    assert any("sine is started" in e.value for e in at.error), [e.value for e in at.error]
    at.session_state[f"pending_{KEY_A}"] = None
    at.run()
    at.button(key="sign_off").click().run()
    assert "Sign off anyway" in labels(at)
    at.session_state[f"pending_{KEY_A}"] = pending
    at.run()
    at.button(key="sign_anyway").click().run()
    assert not ledger_path(root).exists()
    assert "Sign off anyway" in labels(at), "the question was dropped by a refusal"
    at.session_state[f"pending_{KEY_A}"] = None
    at.run()
    at.button(key="sign_anyway").click().run()
    assert list(read_ledger(root)["clip_key"]) == [KEY_A]


def test_a_sign_off_records_the_audio_the_screen_showed(tmp_path):
    """The row carries the sha256, rate and length of the clip file as it was loaded."""
    import hashlib
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.session_state["strip_seen"] = paged()
    for k in ("pulse", "sine"):
        at.checkbox(key=f"done_{k}_{KEY_A}").check().run()
    ok(at.button(key="sign_off").click().run())
    row = read_ledger(root).iloc[-1]
    want = hashlib.sha256((root / "clips" / f"{KEY_A}.npz").read_bytes()).hexdigest()
    assert (row["clip_sha256"], int(row["samplerate"]), int(row["n_samples"])) == (want, FS, N)


def test_a_sign_off_passes_the_marks_the_screen_read_to_the_ledger(tmp_path, monkeypatch):
    """The marks fingerprint the screen holds is what the ledger checks against, so a file
    changed between the screen's own check and the write is refused there too."""
    from drosomark.protocol import ledger as lg
    seen = {}
    real = lg.sign_off_from_config

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(mark, "sign_off_from_config", spy)
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.session_state["strip_seen"] = paged()
    for k in ("pulse", "sine"):
        at.checkbox(key=f"done_{k}_{KEY_A}").check().run()
    ok(at.button(key="sign_off").click().run())
    fp = mk.fingerprint(marks_file(root))
    assert fp is not None and seen["expected_sha256"] == {KEY_A: fp}
    assert seen["clip_sha256"](KEY_A) == read_ledger(root).iloc[-1]["clip_sha256"]


# =============================================================== the playhead

def _playhead_params(spec: dict) -> list[dict]:
    return [p for p in spec.get("params", []) if p.get("name") == _ui.PLAYHEAD]


def _player_offsets(at: AppTest) -> dict | None:
    for e in at.get("html"):
        m = re.search(r"__drosomarkPlayers = (\{.*?\});", e.proto.body)
        if m:
            return json.loads(m.group(1))
    return None


def test_the_playhead_is_on_the_view_strip_and_survey_and_follows_the_view_players_start(
        tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    for prefix in ("mark_", "strip_key", "survey_key"):
        params = _playhead_params(_chart_spec(ok(at), prefix))
        assert len(params) == 1 and params[0]["bind"]["input"] == "number", prefix
        assert params[0]["value"] < 0, "hidden until a player has a position"
    offsets = _player_offsets(at)
    assert offsets is not None and offsets["audio_clip"] == 0.0
    d0, d1 = _chart_spec(at, "mark_")["layer"][0]["encoding"]["x"]["scale"]["domain"]
    lo, hi = round(d0 * FS + 0.5), round(d1 * FS + 0.5)
    a0, _ = context_bounds(lo, hi, N, resolve_display(CFG, FS).audio_context_len)
    assert 0 < a0 < lo, "premise: the view player starts inside the clip, before the view"
    assert offsets["audio_view"] == a0 / FS


def test_the_playhead_is_left_out_when_display_playhead_is_off(tmp_path):
    root = make_project(tmp_path, settings={"display": {"playhead": False}})
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    for prefix in ("mark_", "strip_key", "survey_key"):
        assert not _playhead_params(_chart_spec(ok(at), prefix)), prefix
    assert _player_offsets(at) is None
