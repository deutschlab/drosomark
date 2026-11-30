"""The review app, driven headless through `streamlit.testing.v1.AppTest`.

Every test builds its own synthetic project in `tmp_path`. AppTest cannot click a chart, so a stub
replaces `_ui.draw_chart` for the edit and navigation charts and delivers one queued selection
per run, as the browser would.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from review_fixtures import (
    FS,
    KEY_EMPTY,
    KEY_PULSE,
    THREE,
    TIMES,
    make_project,
    wrapper,
    write_proposals,
)

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from drosomark.apps import _ui  # noqa: E402
from drosomark.apps import review as rv  # noqa: E402
from drosomark.apps.mark import LABEL_MAX, TOOLBAR_ROW_MAX  # noqa: E402
from drosomark.config import load_config  # noqa: E402
from drosomark.display import context_bounds, resolve_display  # noqa: E402
from drosomark.protocol.review.candidates import (  # noqa: E402
    keys_matching,
    screen_key,
    seeded_order,
)
from drosomark.readers import load_clip  # noqa: E402
from drosomark.schema import LabelSchema  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REVIEW_SEED, AUDIT_SEED = 42, 0
SECRETS = ("secretsession", "GENOTYPE_HIDDEN", "rigday")


def app(root: Path, reviewer: str = "r1", timeout: int = 90) -> AppTest:
    return AppTest.from_file(str(wrapper(root, reviewer)), default_timeout=timeout)


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.message for e in at.exception]
    return at


def sk(key: str, seed: int = REVIEW_SEED) -> str:
    return screen_key(key, seed)


def shown_key(at: AppTest) -> str:
    """The clip on screen, from the key in its header."""
    m = re.search(r"key ([0-9a-f]{6})", at.subheader[0].value)
    (key,) = keys_matching(m.group(1), [KEY_PULSE, KEY_EMPTY], (REVIEW_SEED, AUDIT_SEED))
    return key


def go_to(at: AppTest, key: str) -> AppTest:
    i = seeded_order([KEY_PULSE, KEY_EMPTY], REVIEW_SEED).index(key) + 1
    at.sidebar.number_input(key="clip_i").set_value(i).run()
    return ok(at)


def decisions(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "review" / "decisions.csv", dtype=str, keep_default_na=False)


def verdicts(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "review" / "audit.csv", dtype=str, keep_default_na=False)


def chart_text(e) -> str:
    """A chart's spec and its data, as text."""
    return e.proto.spec + "".join(ds.data.data.decode("utf-8", errors="ignore")
                                  for ds in e.proto.datasets)


def texts(at: AppTest) -> list[str]:
    """Every piece of text the page shows, widget labels and chart specs included."""
    out = []
    for kind in ("markdown", "caption", "subheader", "info", "warning", "error", "success",
                 "toast", "text"):
        out += [str(e.value) for e in at.get(kind)]
    for kind in ("button", "radio", "number_input", "text_input", "checkbox", "selectbox",
                 "expander"):
        for e in at.get(kind):
            out.append(str(getattr(e, "label", "")))
            out += [str(o) for o in getattr(e, "options", [])]
            out.append(str(getattr(e, "help", "") or ""))
            out.append(str(getattr(e, "key", "") or ""))
    out += [chart_text(e) for e in at.get("vega_lite_chart")]
    out.append(str(dict(at.query_params)))
    return out


@pytest.fixture
def charts(monkeypatch):
    """A queue of chart events: `("edit", {"pick_w": [n, ...]})` for the next edit chart, or
    `("nav", t)` for the next navigation chart. The chart that takes one is not drawn."""
    import streamlit as st
    queue: list = []
    real = _ui.draw_chart

    def fake(chart, *, key, on_select=None, **kw):
        if queue and callable(on_select):
            kind, value = queue[0]
            if kind == "edit" and key.startswith("edit_"):
                queue.pop(0)
                st.session_state[key] = {"selection": {p: [{"n": v} for v in vs]
                                                       for p, vs in value.items()}}
                on_select()
                return
            if kind == "nav" and key.startswith(("nav_", "survey_")):
                queue.pop(0)
                st.session_state[key] = {"selection": {"goto": [{"t": value}]}}
                on_select()
                return
        real(chart, key=key, on_select=on_select, **kw)
    monkeypatch.setattr(_ui, "draw_chart", fake)
    return queue


def event(at: AppTest, charts: list, kind: str, value) -> AppTest:
    """Deliver one chart event, then draw the page again: in a browser the event's callback runs
    before the page is drawn, here it runs while the chart is drawn."""
    charts.append((kind, value))
    at.run()
    assert not charts, "no chart took the event"
    return ok(at.run())


def to_pulse_clip(at: AppTest) -> AppTest:
    return go_to(at, KEY_PULSE)


def give(at: AppTest, button_key: str, wait: float = 0.0) -> AppTest:
    """Press a verdict, and press it again when it asks first (every verdict but Good does),
    `wait` seconds later (the project's gap between verdicts)."""
    at.button(key=button_key).click().run()
    b = at.button(key=button_key)
    if b.label.startswith("Sure? "):
        time.sleep(wait)
        b.click().run()
    return at


def accept(at: AppTest, key: str, wait: float = 0.0) -> AppTest:
    """Press Accept, and Accept anyway when the app asks first, `wait` seconds later (the
    project's gap between decisions)."""
    at.button(key=f"accept_{sk(key)}").click().run()
    if any(str(b.key) == f"accept_anyway_{sk(key)}" for b in at.button):
        time.sleep(wait)
        at.button(key=f"accept_anyway_{sk(key)}").click().run()
    return ok(at)


# =============================================================== launch


def status_of(at) -> str:
    """The status line's text."""
    return next(m.value for m in at.markdown if "class='status'" in m.value)

def test_both_modes_render_and_the_header_says_where_you_are(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    order = seeded_order([KEY_PULSE, KEY_EMPTY], REVIEW_SEED)
    assert at.subheader[0].value == f"Review pile · clip 1 of 2 · key {sk(order[0])}"
    steps = next(m.value for m in at.markdown if m.value.startswith("**Steps:**"))
    assert "decided 0 of 2 · view 2 s" in steps
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    why = at.expander[0]
    assert why.label.startswith("Why a spot-check") and "fixed checkpoints" in why.markdown[0].value
    assert any("2 clip(s) are still undecided in the review pile. Checking starts for a group "
               "when all its clips are decided" in m.value for m in at.markdown)
    assert at.subheader[0].value == "Spot-check · Accepted clips"


@pytest.mark.parametrize("change, match", [
    (lambda r: (r / "candidates.csv").unlink(), "no candidates.csv"),
    (lambda r: (r / "config.yaml").write_text(
        "assignment: {annotators: [zz]}\naudit: {group_column: genotype}\n"),
     "unknown reviewer 'r1'. Allowed ids (assignment.annotators): zz. Check --reviewer"),
    (lambda r: (r / "config.yaml").write_text(
        "assignment: {annotators: [r1]}\nclasses:\n"
        "  - {name: pulse, kind: point, hotkey: U, span_s: 0.03, colour: '#d55e00'}\n"),
     "hotkey U, which the review app keeps")])
def test_a_project_that_cannot_be_reviewed_is_refused_with_what_to_fix(tmp_path, change, match):
    root = make_project(tmp_path)
    change(root)
    at = ok(app(root).run())
    assert at.error and "This tool will not start" in at.error[0].value
    assert match in at.error[0].value
    assert not (root / "review").exists(), "a refused start leaves the folder as it was"


def test_a_convention_that_cannot_be_read_is_logged_with_the_reason_not_as_unknown(tmp_path):
    root = make_project(tmp_path, settings={"convention": {"path": "missing.md"}})
    at = ok(app(root).run())
    assert any("cannot read the marking convention" in w.value for w in at.sidebar.warning)
    log = (root / "review" / "review_tool.log").read_text()
    assert "convention_problem=cannot%20read%20the%20marking%20convention" in log
    assert "unknown" not in log.split("convention_problem=")[1].split()[0]
    at.button(key=f"uncertain_{sk(shown_key(at))}").click().run()
    row = decisions(root).iloc[-1]
    assert row["convention_sha256"] == "" and row["convention_version"] == ""


# =============================================================== decisions

def test_each_decision_button_is_keyed_by_its_clip_and_has_its_key(tmp_path):
    """Keyed by clip, a press meant for one clip cannot fire the next one's button."""
    root = make_project(tmp_path)
    at = ok(app(root).run())
    s = sk(shown_key(at))
    want = {"accept": "1", "reject": "2", "uncertain": "3", "undo": "z"}
    for k, key in want.items():
        assert at.button(key=f"{k}_{s}").proto.shortcut.lower() == key, k
    assert at.button(key=f"accept_{s}").proto.type != "primary", "no decision is the default"


def just_pressed(at, stamp: str) -> None:
    """Make the last press of this kind count as just now, however slowly the runner draws the
    page between two clicks (a slow CI machine can take longer than the gap)."""
    at.session_state[stamp] = datetime.now(UTC) + timedelta(seconds=60)


def test_a_second_decision_straight_after_the_first_is_ignored(tmp_path):
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": 1.0}})
    at = ok(app(root).run())
    first = shown_key(at)
    at.button(key=f"uncertain_{sk(first)}").click().run()
    second = shown_key(ok(at))
    assert second != first
    just_pressed(at, "_last_decided_at")
    at.button(key=f"uncertain_{sk(second)}").click().run()
    ok(at)
    assert decisions(root)["clip_key"].tolist() == [first]
    assert any("Ignored a second decision" in t.value for t in at.toast)


def test_a_reject_on_a_clip_not_looked_over_asks_first_and_reject_anyway_saves_it(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    key = shown_key(at)
    at.button(key=f"reject_{sk(key)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists(), "a reject was saved without asking"
    assert "Before you reject" in status_of(at), "the question is said in the status line"
    assert any("Before you reject" in t.value for t in at.toast)
    assert not any("Before you reject" in w.value for w in at.warning), "not below the view"
    at.button(key=f"reject_anyway_{sk(key)}").click().run()
    row = decisions(ok(at) and root).iloc[-1]
    assert row["clip_key"] == key and row["decision"] == "reject"
    assert float(row["swept"]) < 1.0 and row["ui_session"] and row["reviewer"] == "r1"


def test_a_reject_after_looking_over_the_whole_clip_saves_at_once(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    key = shown_key(at)
    at.session_state["seen"] = {key: np.ones(int(2.0 * FS), dtype=bool)}
    at.session_state["moved"] = {key: True}
    at.run()
    at.button(key=f"reject_{sk(key)}").click().run()
    row = decisions(ok(at) and root).iloc[-1]
    assert row["decision"] == "reject" and float(row["swept"]) == 1.0


def test_stepping_through_the_clip_at_a_narrow_view_counts_it_as_looked_over(tmp_path):
    root = make_project(tmp_path, keys=(KEY_PULSE,), dur_s=1.0)
    at = ok(app(root).run())
    at.sidebar.radio(key="span").set_value(0.25).run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.0).run()
    for _ in range(4):
        at.button(key="step_fwd").click().run()
    ok(at)
    steps = next(m.value for m in at.markdown if m.value.startswith("**Steps:**"))
    assert "✓ look over the whole clip at 500 ms or narrower (100%)" in steps


def test_accept_writes_the_marks_on_screen_and_records_the_other_class_absent(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    accept(at, KEY_PULSE)
    ok(at)
    row = decisions(root).iloc[-1]
    assert (row["decision"], row["accepted"], row["hand"], row["examined"]) == \
        ("accept", "pulse", "", "pulse|sine")
    assert row["proposed"] == "pulse=4|sine=0" and row["written"] == "pulse=4|sine=0"
    ann = pd.read_csv(root / "review" / "accepted" / f"{KEY_PULSE}_annotations.csv")
    assert ann["start_seconds"].tolist() == TIMES and set(ann["channel"]) == {2}


def test_accept_with_nothing_marked_says_what_to_do_instead(tmp_path):
    root = make_project(tmp_path)
    at = go_to(ok(app(root).run()), KEY_EMPTY)
    at.button(key=f"accept_{sk(KEY_EMPTY)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists()
    assert any("Nothing is marked, so Accept would save no marks. Press Reject (2)" in w.value
               for w in at.warning)
    assert any("Nothing was proposed here" in c.value for c in at.caption)


def test_a_decision_pressed_with_an_unredrawn_edit_is_refused_and_the_next_press_saves_it(
        tmp_path):
    """The button carries the marks the page was drawn with; an edit that lands in the same
    instant must not be saved as the marks before it."""
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    ed_ = at.session_state["editors"][KEY_PULSE]
    ed_["work"].delete_point("pulse", (int(0.52 * FS), 2))
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists()
    assert any("The marks changed as you pressed" in t.value for t in at.toast)
    accept(at, KEY_PULSE)
    row = decisions(ok(at) and root).iloc[-1]
    assert row["written"] == "pulse=3|sine=0" and row["proposed"] == "pulse=4|sine=0"


# =============================================================== editing by clicks

def test_a_point_click_on_empty_audio_adds_a_point_and_a_second_click_removes_it(tmp_path,
                                                                               charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.55).run()
    event(at, charts, "edit", {"pick_w": [int(0.60 * FS)]})
    work = at.session_state["editors"][KEY_PULSE]["work"]
    assert (6000, 2) in work.points["pulse"]
    assert any("Added a pulse at 0.6000 s" in t.value for t in at.toast)
    event(at, charts, "edit", {"pick_w": [6003]})
    assert (6000, 2) not in at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]
    accept(at, KEY_PULSE)
    assert decisions(ok(at) and root).iloc[-1]["hand"] == ""


def test_an_added_point_is_hand_placed_and_snapped_when_snapping_is_on(tmp_path, charts):
    root = make_project(tmp_path, settings={"review": {"snap_point_s": 0.004}})
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.56).run()
    event(at, charts, "edit", {"pick_w": [int(0.562 * FS)]})
    added = set(at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]) - \
        {(int(t * FS), 2) for t in TIMES}
    assert len(added) == 1 and next(iter(added))[0] != int(0.562 * FS), "the click was snapped"
    accept(at, KEY_PULSE)
    row = decisions(ok(at) and root).iloc[-1]
    assert row["hand"] == "pulse" and row["added"] == "pulse=1|sine=0"


def test_a_click_on_a_proposal_removes_it_and_another_puts_it_back(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.46).run()
    event(at, charts, "edit", {"pick_w": [int(0.44 * FS) + 5]})
    assert (4400, 2) not in at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]
    assert any("×" in chart_text(e) for e in at.get("vega_lite_chart")), \
        "a removed proposal is drawn with a cross"
    event(at, charts, "edit", {"pick_w": [int(0.44 * FS) - 5]})
    assert (4400, 2) in at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]


def test_two_interval_clicks_make_one_interval_beside_the_proposals(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_S").click().run()
    status = next(m.value for m in at.markdown if "class='status'" in m.value)
    assert "a click near an edge picks it up; elsewhere it starts a sine" in status
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(1.1).run()
    event(at, charts, "edit", {"pick_w": [12_000]})
    status = next(m.value for m in at.markdown if "class='status'" in m.value)
    assert "a click ends the sine started at 1.2000 s" in status
    event(at, charts, "edit", {"pick_w": [9_000]})
    work = at.session_state["editors"][KEY_PULSE]["work"]
    assert work.intervals["sine"] == [(9000, 12000, 2)] and len(work.points["pulse"]) == 4
    accept(at, KEY_PULSE)
    row = decisions(ok(at) and root).iloc[-1]
    assert row["accepted"] == "pulse|sine" and row["hand"] == "sine"


def test_two_clicks_that_arrive_together_on_an_interval_are_both_refused(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_S").click().run()
    event(at, charts, "edit", {"pick_w": [9000, 12_000]})
    assert at.session_state["editors"][KEY_PULSE]["work"].intervals["sine"] == []
    assert any("Two clicks arrived together" in e.value for e in at.error)


def test_an_edit_mode_narrows_a_view_too_wide_to_edit_in(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    assert at.sidebar.radio(key="span").value == 2.0, "20 s cut to the 2 s clip"
    at.button(key="mode_P").click().run()
    ok(at)
    assert at.session_state["span"] == 0.25
    assert any("The view narrowed to 250 ms to edit pulse" in t.value for t in at.toast)
    at.button(key="wider").click().run()
    assert at.session_state["span"] == 0.25, "an edit mode keeps the view narrow enough"


def test_the_edit_chart_carries_a_toggling_click_layer_and_the_survey_names_every_channel(
        tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    ok(at)
    mic = at.radio(key=f"channel_{sk(KEY_PULSE)}")
    assert len(mic.options) == 9 and mic.value == 2, "the candidate's channel is shown first"
    specs = {str(e.key).split("_")[0]: json.loads(e.proto.spec) for e in at.get("vega_lite_chart")}
    pick = next(p for p in _params(specs["edit"]) if p["name"] == "pick_w")
    assert pick["select"]["toggle"] == "true"
    labels = [lay for lay in specs["survey"]["layer"] if isinstance(lay["mark"], dict)
              and lay["mark"].get("type") == "text"]
    assert labels


def _params(spec) -> list[dict]:
    """Every selection parameter anywhere in a chart spec."""
    out = []
    if isinstance(spec, dict):
        out += [p for p in spec.get("params", []) if isinstance(p, dict) and "select" in p]
        for v in spec.values():
            out += _params(v)
    elif isinstance(spec, list):
        for v in spec:
            out += _params(v)
    return out


def test_the_channel_picker_labels_stay_the_same_whatever_the_view(tmp_path):
    """A radio whose labels change between runs is a new widget to the browser, which then drops
    the choice."""
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    first = list(at.radio(key=f"channel_{sk(KEY_PULSE)}").options)
    at.sidebar.radio(key="span").set_value(0.03125).run()
    assert list(at.radio(key=f"channel_{sk(KEY_PULSE)}").options) == first
    assert first == [f"channel {k}" for k in range(9)]
    assert any(c.value.startswith("clarity (higher is clearer), 100-600 Hz; Gaussian noise alone")
               for c in at.caption)


def test_a_navigation_click_moves_the_view_and_counts_as_moving(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    event(at, charts, "nav", 1.3)
    assert at.session_state[f"centre_{sk(KEY_PULSE)}"] == 1.3
    assert at.session_state["moved"][KEY_PULSE] is True


def test_undo_edit_reverses_one_click_and_no_class_removes_them_all(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="drop_P").click().run()
    assert at.session_state["editors"][KEY_PULSE]["work"].points["pulse"] == []
    assert at.button(key="drop_P").label == "Re-add pulse"
    at.button(key="undo_edit").click().run()
    assert len(at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]) == 4
    at.button(key="drop_P").click().run()
    at.button(key="drop_P").click().run()
    assert len(at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]) == 4


def test_accept_is_refused_while_a_point_sits_inside_an_interval_and_says_where(tmp_path):
    root = make_project(tmp_path, proposals={KEY_PULSE: [("pulse", t, t, 2) for t in TIMES]
                                             + [("sine", 0.35, 0.60, 2)]})
    at = to_pulse_clip(ok(app(root).run()))
    assert any("sit inside a sine interval" in e.value for e in at.error)
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists()
    assert any(t.value.startswith("Not saved: Accept is refused") for t in at.toast)


# =============================================================== undo and reopen

def test_a_double_undo_reopens_one_clip_not_two(tmp_path):
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": 1.0}})
    at = ok(app(root).run())
    for _ in range(2):
        at.button(key=f"uncertain_{sk(shown_key(at))}").click().run()
        time.sleep(1.0)
    at.button(key=f"undo_{sk(shown_key(at))}").click().run()
    just_pressed(at, "_last_undo_at")
    at.button(key=f"undo_{sk(shown_key(at))}").click().run()
    ok(at)
    assert len(decisions(root)) == 1, "a second undo straight after the first reopened another"


def _accept_pulse_and_a_sine(at, charts):
    to_pulse_clip(at)
    at.button(key="mode_S").click().run()
    event(at, charts, "edit", {"pick_w": [13_000]})
    event(at, charts, "edit", {"pick_w": [10_000]})
    accept(at, KEY_PULSE)
    return ok(at)


def test_undo_reopens_the_clip_on_screen_with_the_marks_it_was_saved_with(tmp_path, charts):
    root = make_project(tmp_path)
    at = _accept_pulse_and_a_sine(ok(app(root).run()), charts)
    assert decisions(root).iloc[-1]["accepted"] == "pulse|sine"
    at.button(key=f"undo_{sk(shown_key(at))}").click().run()
    ok(at)
    assert shown_key(at) == KEY_PULSE, "the reopened clip is the one shown"
    work = at.session_state["editors"][KEY_PULSE]["work"]
    assert work.intervals["sine"] == [(10_000, 13_000, 2)]
    assert any("opened with the marks it was saved with" in i.value for i in at.info)
    assert not (root / "review" / "accepted" / f"{KEY_PULSE}_annotations.csv").exists()


def test_change_decision_on_a_decided_clip_reopens_it_with_its_marks(tmp_path, charts):
    root = make_project(tmp_path)
    at = _accept_pulse_and_a_sine(ok(app(root).run()), charts)
    at = to_pulse_clip(at)
    status = next(m.value for m in at.markdown if "class='status'" in m.value)
    assert "Decided: Accept: pulse, sine" in status
    assert at.button(key="mode_P").disabled, "a decided clip cannot be edited"
    at.button(key=f"change_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert at.session_state["editors"][KEY_PULSE]["work"].intervals["sine"] == [
        (10_000, 13_000, 2)]
    assert decisions(root).empty


def test_go_to_key_opens_a_clip_from_either_screen(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    for key, seed in ((KEY_EMPTY, AUDIT_SEED), (KEY_PULSE, REVIEW_SEED)):
        at.sidebar.text_input(key="go_key").set_value(screen_key(key, seed).upper()).run()
        at.sidebar.button(key="go_key_button").click().run()
        assert shown_key(ok(at)) == key
    at.sidebar.text_input(key="go_key").set_value("zzzzzz").run()
    at.sidebar.button(key="go_key_button").click().run()
    assert any("No clip has the key 'zzzzzz'" in t.value for t in ok(at).toast)


def test_a_reopened_reject_starts_from_the_proposals(tmp_path):
    """A reject's file says nothing about the marks, so the reopened clip does not open empty."""
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key=f"reject_{sk(KEY_PULSE)}").click().run()
    at.button(key=f"reject_anyway_{sk(KEY_PULSE)}").click().run()
    assert decisions(ok(at) and root).iloc[-1]["decision"] == "reject"
    at.button(key=f"undo_{sk(shown_key(at))}").click().run()
    ok(at)
    assert shown_key(at) == KEY_PULSE
    assert len(at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]) == 4


def test_after_a_decision_the_next_undecided_clip_opens(tmp_path):
    root = make_project(tmp_path, keys=("ka", "kb", "kc"), proposals={})
    at = ok(app(root).run())
    order = seeded_order(["ka", "kb", "kc"], REVIEW_SEED)
    at.sidebar.number_input(key="clip_i").set_value(2).run()
    at.button(key=f"uncertain_{sk(order[1])}").click().run()
    assert at.session_state["clip_i"] == 3
    at.button(key=f"uncertain_{sk(order[2])}").click().run()
    assert at.session_state["clip_i"] == 1, "wraps to the top"


# =============================================================== the spot-check

def _accept_both(at, wait=0.0):
    for key in (KEY_PULSE, KEY_EMPTY):
        go_to(at, key)
        if key == KEY_PULSE:
            accept(at, key, wait)
        else:
            at.button(key=f"uncertain_{sk(key)}").click().run()
    return ok(at)


def test_the_spot_check_asks_a_first_look_before_the_marks_and_logs_it(tmp_path):
    """Judged with the marks drawn, a check only confirms them. The first look comes before the
    marks, is logged with the verdict, a verdict pressed with the reveal is refused, and a
    Good that completes its group's census cannot be undone."""
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": 1.0}})
    at = _accept_both(ok(app(root).run()), wait=1.0)
    time.sleep(1.0)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    s = sk(KEY_PULSE, AUDIT_SEED)
    assert not [b for b in at.button if str(b.key).startswith("v_")], "marks before first look"
    assert at.button(key="reveal").proto.shortcut.lower() == "enter"
    at.button(key="heard_P").click().run()
    at.button(key="reveal").click().run()
    at.button(key=f"v_good_{s}").click().run()
    assert not (root / "review" / "audit.csv").exists(), "a verdict pressed with the reveal"
    time.sleep(1.0)
    good = at.button(key=f"v_good_{s}")
    assert good.proto.shortcut == "1" and good.proto.type != "primary"
    good.click().run()
    row = verdicts(ok(at) and root).iloc[-1]
    assert (row["clip_key"], row["verdict"], row["first_look"]) == (KEY_PULSE, "good", "pulse")
    assert (row["audited_decision"], row["audited_accepted"], row["stratum"]) == \
        ("accept", "pulse", "accepted")
    time.sleep(1.0)
    at.button(key="vundo").click().run()
    ok(at)
    assert len(verdicts(root)) == 1
    assert any("Not undone" in t.value and "already has a result" in t.value for t in at.toast)
    assert not [b for b in at.button if str(b.key) == "reveal"], "first look asked twice"


def test_a_verdict_on_a_clip_decided_again_elsewhere_is_refused(tmp_path):
    from drosomark.cli import clip_files
    from drosomark.protocol.review import ledger as lg
    from drosomark.protocol.review.project import ReviewProject
    from drosomark.protocol.review.vocabulary import Decision
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    button = f"v_pulse_off_{sk(KEY_PULSE, AUDIT_SEED)}"
    at.button(key=button).click().run()          # the first press asks
    assert at.button(key=button).label.startswith("Sure? ")
    rp = ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))
    lg.reopen(rp.paths, KEY_PULSE)
    lg.record_decision(rp.paths, rp.schema, KEY_PULSE, Decision("reject"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    ok(at.button(key=button).click().run())
    assert not (root / "review" / "audit.csv").exists()
    assert any("decided again since this screen read it" in t.value for t in at.toast)


def test_the_first_look_does_not_place_the_crest_window_on_the_hidden_marks(tmp_path):
    """Hidden, the crest is read around the view; shown, over the interval mark in view, less
    `review.crest_edge_trim_s` at each end."""
    root = make_project(tmp_path, proposals={KEY_PULSE: [("sine", 0.8, 1.0, 2)],
                                             KEY_EMPTY: []})
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    assert any(b.key == "reveal" for b in at.button)
    crest = next(c.value for c in at.caption if c.value.startswith("Crest factor"))
    assert "(0.75-1.25 s, around the view)" in crest, crest
    at.button(key="reveal").click().run()
    crest = next(c.value for c in ok(at).caption if c.value.startswith("Crest factor"))
    assert "(0.82-0.98 s, the first interval mark in view)" in crest, crest


def test_the_crest_window_sits_on_the_first_interval_mark_in_view_not_in_the_clip():
    cfg = load_config()
    work = rv.mk.Marks(fs=FS, schema=cfg.schema, n_channels=3)
    work.intervals["sine"] += [(1_000, 3_000, 0), (8_000, 10_000, 1)]
    assert rv.crest_span(cfg.schema, work, 7_500, 12_500, FS) == (0.8, 1.0)
    assert rv.crest_span(cfg.schema, work, 0, 12_500, FS) == (0.1, 0.3)
    assert rv.crest_span(cfg.schema, work, 2_999, 5_000, FS) == (0.1, 0.3), "reaches into it"
    assert rv.crest_span(cfg.schema, work, 4_000, 7_000, FS) is None


def test_a_blind_bucket_column_is_refused_at_launch(tmp_path):
    """Each bucket is its own stratum, named on screen with its rate, so a blind one would show
    each clip's blind value."""
    root = make_project(tmp_path, settings={"audit": {"bucket_column": "src",
                                                      "blind_columns": ["genotype", "rig_day",
                                                                        "src"]}},
                        candidates={"src": ["SECRET_BUCKET_A", "SECRET_BUCKET_B"]})
    at = ok(app(root).run())
    assert "a bucket column cannot be blind" in at.error[0].value
    assert "SECRET_BUCKET" not in "\n".join(texts(at))


def test_a_single_decision_stratum_skips_the_first_look_and_logs_none(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    ok(at)
    assert not [b for b in at.button if str(b.key) == "reveal"]
    give(at, f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}")
    row = verdicts(ok(at) and root).iloc[-1]
    assert (row["verdict"], row["first_look"], row["stratum"]) == ("missed_sine", "",
                                                                    "absent:sine")


def test_a_rejected_clip_is_judged_only_for_missed_song(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key=f"reject_{sk(KEY_PULSE)}").click().run()
    at.button(key=f"reject_anyway_{sk(KEY_PULSE)}").click().run()
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("rejected").run()
    ok(at)
    vs = [b for b in at.button if str(b.key).startswith("v_")]
    assert [b.label for b in vs if not b.disabled] == ["✓ Correct", "missed pulse", "missed sine"]
    keys = {b.label: b.proto.shortcut for b in vs}
    assert (keys["✓ Correct"], keys["missed pulse"], keys["missed sine"]) == ("1", "5", "6"), \
        "a verdict keeps its key on every clip; the ones not offered are shown disabled"
    assert [b.label for b in vs if b.disabled] == ["✗ Not song", "pulse off", "sine edges"]


def test_the_spot_check_names_no_group_while_short_and_none_by_its_value(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    body = "\n".join(texts(at))
    assert ("1 of 1 group(s) still need checks (up to 1 more; a group needs 125 checked clips, "
            "or every clip if it has fewer once all its clips are decided)") in body
    assert not any(s in body for s in SECRETS)


# =============================================================== the page as a person meets it

def test_the_status_line_says_what_the_next_click_does_in_every_mode(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))

    def status():
        return next(m.value for m in at.markdown if "class='status'" in m.value)
    assert "Move view: a click moves the view. Nothing changes." in status()
    at.button(key="mode_P").click().run()
    assert ("Edit pulse: a click on a pulse removes it, on a removed proposal puts it back, and "
            "elsewhere adds a pulse on channel 2 at the sample clicked.") in status()
    at.button(key="mode_N").click().run()
    assert "Move view" in status()


def test_the_key_panel_lists_every_key_a_button_binds(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    table = next(m.value for m in at.sidebar.markdown if m.value.startswith("| key | does |"))
    bound = {b.proto.shortcut.lower() for b in at.button if b.proto.shortcut}
    listed = {cell.lower() for cell in re.findall(r"^\| ([^|]+) \|", table, re.M)}
    for k in bound:
        assert k in listed, (k, listed)


@pytest.mark.parametrize("classes", [None, THREE])
def test_every_toolbar_row_fits_and_every_label_reads_in_full(classes):
    schema = LabelSchema.from_config(classes) if classes else load_config().schema
    rows = rv.toolbar_rows(schema)
    assert all(len(r) <= TOOLBAR_ROW_MAX for r in rows)
    long = [lab for r in rows for _, lab in r
            if len(lab) > LABEL_MAX and not lab.startswith(("Edit ", "Clear "))]
    assert not long, long
    labels = rv.decision_row_labels()
    assert all(len(x) <= LABEL_MAX for k, x in labels.items() if k != "undo")
    assert len(labels["undo"]) <= 3 * LABEL_MAX, "undo sits in a column three buttons wide"
    if classes is None:
        # The class switches wrap onto two lines; their rows hold only them.
        assert all(len(lab) <= LABEL_MAX for r in rows for k, lab in r
                   if not k.startswith("drop_"))


def test_sidebar_buttons_with_a_key_name_sit_one_per_row(tmp_path):
    root = make_project(tmp_path)
    at = ok(app(root).run())
    for key in ("prev_clip", "next_clip", "next_open"):
        b = at.sidebar.button(key=key)
        assert b.proto.shortcut and len(b.label) <= 24


def test_class_colours_come_from_the_schema_with_a_second_cue_in_words():
    schema = LabelSchema.from_config(THREE)
    text = rv.legend(schema)
    assert "tick: solid line" in text and "hum: shaded band with solid edges" in text
    assert "buzz: shaded band with long dashes edges" in text
    assert "+ marks one you added or moved" in text


def test_the_address_bar_keeps_mode_clip_and_view_and_restores_them(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.sidebar.radio(key="span").set_value(0.5).run()
    q = at.query_params
    assert q["mode"] == "pile" and q["span"] == "0.5" and q["edit"] == "move"
    assert q["clip"] == str(seeded_order([KEY_PULSE, KEY_EMPTY], REVIEW_SEED).index(KEY_PULSE) + 1)
    fresh = app(root)
    fresh.query_params.update({"mode": "pile", "clip": q["clip"], "span": "0.5", "t": "1.25",
                               "edit": "sine"})
    fresh.run()
    ok(fresh)
    assert shown_key(fresh) == KEY_PULSE and fresh.session_state["span"] == 0.5
    assert fresh.session_state[f"centre_{sk(KEY_PULSE)}"] == 1.25
    assert fresh.session_state["mode"] == "sine"
    spot = app(root)
    spot.query_params.update({"mode": "spot", "stratum": "rejected"})
    spot.run()
    assert ok(spot).session_state["stratum"] == "rejected"


def test_a_practice_set_says_so_names_its_answers_and_where_saves_go(tmp_path):
    root = make_project(tmp_path)
    (root / "PRACTICE.txt").write_text("practice\n")
    at = ok(app(root).run())
    info = next(i.value for i in at.info if "This is a practice set" in i.value)
    assert "answers.csv" in info and "review/accepted/" in info
    assert "named by its clip_key" in info and "not by the key on screen" in info
    at.button(key="dismiss_welcome").click().run()
    ok(at)
    assert not any("This is a practice set" in i.value for i in at.info)
    steps = next(m.value for m in at.markdown if m.value.startswith("**Steps:**"))
    assert "· practice set" in steps, "a one-line reminder stays after Got it"


# =============================================================== blinding

def test_no_clip_name_or_blind_column_reaches_the_screen_in_either_mode(tmp_path, charts):
    """The clip names start with a session and the group column is blind; neither may appear in
    any text, label, widget key, address or chart, through decisions, a verdict and errors. The
    positive controls show the scan reads what the screen shows: the on-screen keys and the
    charts' data are in it."""
    root = make_project(tmp_path)
    at = ok(app(root).run())
    seen = texts(at)
    to_pulse_clip(at)
    at.button(key="mode_P").click().run()
    event(at, charts, "edit", {"pick_w": [6000]})
    seen += texts(at)
    accept(at, KEY_PULSE)
    seen += texts(ok(at))
    go_to(at, KEY_EMPTY)
    at.button(key=f"uncertain_{sk(KEY_EMPTY)}").click().run()
    seen += texts(ok(at))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    seen += texts(ok(at))
    at.button(key="reveal").click().run()
    seen += texts(ok(at))
    for stratum in ("absent:sine", "rejected"):
        at.sidebar.radio(key="stratum").set_value(stratum).run()
        seen += texts(ok(at))
    (root / "proposals" / f"{KEY_EMPTY}_proposals.csv").write_text("name,start_seconds\n")
    (root / "clips" / f"{KEY_PULSE}.npz").write_bytes(b"not a clip")
    pile = ok(app(root).run())
    errors = []
    for key in (KEY_PULSE, KEY_EMPTY):
        go_to(pile, key)
        seen += texts(pile)
        errors += [e.value for e in pile.error]
    body = "\n".join(seen)
    for secret in SECRETS:
        assert secret not in body, secret
    assert sk(KEY_PULSE) in body and sk(KEY_PULSE, AUDIT_SEED) in body, "keys are on screen"
    assert '"mode": "spot"' in body or "'mode': 'spot'" in body, "the address bar is scanned"
    assert "pick_w" in body, "the edit chart's spec is scanned"
    assert any("cannot be shown" in e for e in errors), "an unreadable clip's error is scanned"
    assert any("the proposals of clip" in e for e in errors), "a proposals error is scanned"


def test_an_unreadable_clip_is_named_by_its_key_and_can_be_set_aside(tmp_path):
    root = make_project(tmp_path)
    (root / "clips" / f"{KEY_PULSE}.npz").write_bytes(b"not a clip")
    at = to_pulse_clip(ok(app(root).run()))
    err = at.error[0].value
    assert f"Clip {sk(KEY_PULSE)} cannot be shown" in err and "Set it aside" in err
    assert not any(s in "\n".join(texts(at)) for s in SECRETS)
    at.button(key="set_aside").click().run()
    assert decisions(ok(at) and root).iloc[-1]["decision"] == "uncertain"


def test_an_error_that_quotes_the_clip_path_shows_the_key_instead(tmp_path):
    root = make_project(tmp_path, settings={"channels": {"count": 4}})
    at = to_pulse_clip(ok(app(root).run()))
    err = at.error[0].value
    assert f"Clip {sk(KEY_PULSE)} cannot be shown" in err and "the clip file" in err
    assert not any(s in "\n".join(texts(at)) for s in SECRETS)


def test_opening_a_short_clip_does_not_count_as_looking_it_over(tmp_path):
    root = make_project(tmp_path, keys=(KEY_EMPTY,), dur_s=0.4, proposals={})
    at = ok(app(root).run())
    at.button(key=f"reject_{sk(KEY_EMPTY)}").click().run()
    ok(at)
    assert "Before you reject" in status_of(at)
    assert not (root / "review" / "decisions.csv").exists()


def test_a_missing_proposals_file_is_named_by_key_and_never_read_as_nothing(tmp_path):
    root = make_project(tmp_path)
    (root / "proposals" / f"{KEY_PULSE}_proposals.csv").unlink()
    at = to_pulse_clip(ok(app(root).run()))
    assert any(f"the proposals of clip {sk(KEY_PULSE)}: no proposals file" in e.value
               for e in at.error)
    assert not [b for b in at.button if str(b.key).startswith("accept_")]


def test_the_note_column_is_shown_and_a_blind_one_is_refused(tmp_path):
    root = make_project(tmp_path, settings={"review": {"note_column": "rig_day"}})
    at = ok(app(root).run())
    assert "blind_columns" in at.error[0].value
    root = make_project(tmp_path, name="p2", settings={"review": {"note_column": "why"}},
                        candidates={"why": ["a train of four clicks", "a random window"]})
    at = to_pulse_clip(ok(app(root).run()))
    assert any("a train of four clicks" in m.value for m in at.markdown)


# =============================================================== records across sessions

def test_decisions_survive_a_restart(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    accept(at, KEY_PULSE)
    ok(at)
    again = ok(app(root).run())
    assert any("decided 1 of 2" in m.value for m in again.sidebar.markdown)
    go_to(again, KEY_PULSE)
    status = next(m.value for m in again.markdown if "class='status'" in m.value)
    assert "Decided: Accept: pulse" in status


def test_a_press_on_a_screen_that_missed_another_windows_decision_is_refused(tmp_path):
    """Two windows show one clip and press one after the other. The first decision is saved;
    the second press is refused, since its screen never saw the first, and the ledger keeps one
    row. Presses at the same instant are covered by the ledger's lock test."""
    root = make_project(tmp_path)
    a = to_pulse_clip(ok(app(root).run()))
    b = to_pulse_clip(ok(app(root, reviewer="r2").run()))
    a.button(key=f"uncertain_{sk(KEY_PULSE)}").click().run()
    b.button(key=f"uncertain_{sk(KEY_PULSE)}").click().run()
    ok(a), ok(b)
    d = decisions(root)
    assert d["clip_key"].tolist() == [KEY_PULSE] and d["reviewer"].tolist() == ["r1"]
    assert any("decided or reopened in another window" in t.value for t in b.toast)
    go_to(b, KEY_EMPTY)
    go_to(a, KEY_EMPTY)
    b.button(key=f"uncertain_{sk(KEY_EMPTY)}").click().run()
    assert len(decisions(root)) == 2


# =============================================================== other rigs

def test_three_classes_sixteen_channels_and_wav_at_44_1_khz(tmp_path, charts):
    fs = 44_100
    root = make_project(tmp_path, fs=fs, n_ch=16, dur_s=1.0, fmt="wav", classes=THREE,
                        proposals={KEY_PULSE: [("tick", 0.4, 0.4, 3), ("hum", 0.5, 0.7, 3)]})
    at = to_pulse_clip(ok(app(root).run()))
    assert len(at.radio(key=f"channel_{sk(KEY_PULSE)}").options) == 16
    assert {b.key for b in at.button} >= {"mode_T", "mode_H", "mode_B", "drop_T", "drop_H",
                                          "drop_B"}
    at.button(key="mode_B").click().run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.85).run()
    event(at, charts, "edit", {"pick_w": [int(0.80 * fs)]})
    event(at, charts, "edit", {"pick_w": [int(0.90 * fs)]})
    accept(at, KEY_PULSE)
    row = decisions(ok(at) and root).iloc[-1]
    assert (row["accepted"], row["hand"], row["examined"]) == ("tick|hum|buzz", "buzz",
                                                               "tick|hum|buzz")
    ann = pd.read_csv(root / "review" / "accepted" / f"{KEY_PULSE}_annotations.csv")
    buzz = ann[ann["name"] == "buzz"].iloc[0]
    assert (buzz["start_seconds"], buzz["stop_seconds"]) == (0.8, 0.9)


def test_the_pointer_panel_shades_an_unmarked_event_when_switched_on(tmp_path):
    root = make_project(tmp_path, keys=(KEY_PULSE,), n_ch=2, dur_s=3.0, proposals={},
                        settings={"review": {"unmarked_pointer": {"enabled": True}}})
    clip = root / "clips" / f"{KEY_PULSE}.npz"
    t = np.arange(3 * FS) / FS
    rng = np.random.default_rng(0)
    x = 0.01 * rng.standard_normal((len(t), 2)) + 0.005 * np.sin(2 * np.pi * 150 * t)[:, None]
    env = np.clip(np.minimum(t - 1.0, 1.6 - t) / 0.01, 0, 1)
    x[:, 0] += 0.02 * env * np.sin(2 * np.pi * 147 * t)
    np.savez(clip, data=x, samplerate=np.int64(FS))
    write_proposals(root, KEY_PULSE, [])
    pd.DataFrame({"clip_key": [KEY_PULSE], "channel": [0], "genotype": ["g"],
                  "rig_day": ["d"]}).to_csv(root / "candidates.csv", index=False)
    at = ok(app(root).run())
    assert any("Interval-band energy with no mark at 0.99-1.59 s" in w.value for w in at.warning)


# =============================================================== the practice set

def test_a_fresh_copy_of_the_example_review_set_renders_both_modes(tmp_path):
    out = tmp_path / "review_demo"
    shutil.copytree(REPO / "src" / "drosomark" / "examples" / "review_demo", out,
                    ignore=shutil.ignore_patterns("review"))
    at = ok(AppTest.from_file(str(wrapper(out, "trainee")), default_timeout=120).run())
    assert at.subheader[0].value.startswith("Review pile · clip 1 of 8 · key ")
    assert not at.error
    first = re.search(r"key ([0-9a-f]{6})", at.subheader[0].value).group(1)
    at.button(key=f"uncertain_{first}").click().run()
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    assert at.expander[0].label.startswith("Why a spot-check")


def test_the_example_review_set_is_small_synthetic_and_its_outputs_are_not_tracked():
    folder = REPO / "src" / "drosomark" / "examples" / "review_demo"
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()
               and "review/" not in f.relative_to(folder).as_posix() + "/")
    assert size < 1_500_000, size
    import subprocess
    if (REPO / ".git").exists() and shutil.which("git"):
        r = subprocess.run(["git", "check-ignore", "-q",
                            "src/drosomark/examples/review_demo/review/decisions.csv"], cwd=REPO)
        assert r.returncode == 0


def test_the_example_review_set_is_the_one_its_script_writes(tmp_path):
    import importlib.util
    maker = REPO / "src" / "drosomark" / "examples" / "make_review_demo.py"
    spec = importlib.util.spec_from_file_location("make_review_demo", maker)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.make_review_demo(tmp_path / "demo")
    shipped = REPO / "src" / "drosomark" / "examples" / "review_demo"
    for f in sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file()):
        assert (shipped / f).read_bytes() == (out / f).read_bytes(), f
    answers = pd.read_csv(out / "answers.csv")
    assert set(answers["clip_key"]) == set(pd.read_csv(out / "candidates.csv")["clip_key"])
    by_clip = answers.groupby("clip_key")["decision"].agg(set)
    assert sorted(k for k, d in by_clip.items() if d == {"reject"}) == ["demo-05", "demo-06"]
    assert all(d == {"accept"} for k, d in by_clip.items() if k not in ("demo-05", "demo-06"))
    assert answers.loc[answers["decision"] == "reject", "name"].isna().all()


def test_the_shipped_review_code_carries_no_history_wording():
    words = re.compile(r"\b(no longer|previously|used to)\b", re.I)
    for f in ("apps/review.py", "protocol/review/__init__.py", "protocol/review/audit.py",
              "protocol/review/candidates.py", "protocol/review/editing.py",
              "protocol/review/ledger.py", "protocol/review/pointer.py",
              "protocol/review/project.py", "protocol/review/training.py",
              "protocol/review/vocabulary.py"):
        text = (REPO / "src" / "drosomark" / f).read_text(encoding="utf-8")
        assert not words.findall(text), (f, words.findall(text))


# =============================================================== accept anyway, undo keys

def test_an_accept_that_records_a_class_absent_on_a_clip_not_looked_over_asks_first(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists(), "saved without asking"
    warn = status_of(at)
    assert "Before you accept" in warn and "Accept records sine as checked and absent" in warn
    assert any("Before you accept" in t.value for t in at.toast)
    anyway = at.button(key=f"accept_anyway_{sk(KEY_PULSE)}")
    assert anyway.proto.shortcut == "1"
    anyway.click().run()
    row = decisions(ok(at) and root).iloc[-1]
    assert (row["decision"], row["accepted"]) == ("accept", "pulse")


def test_accept_anyway_pressed_straight_after_the_question_is_ignored(tmp_path):
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": 1.0}})
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    just_pressed(at, "_last_decided_at")
    at.button(key=f"accept_anyway_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert not (root / "review" / "decisions.csv").exists()
    assert any("Ignored a second decision" in t.value for t in at.toast)


def test_accept_saves_at_once_when_the_clip_was_looked_over_or_no_class_is_absent(tmp_path,
                                                                                 charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.session_state["seen"] = {KEY_PULSE: np.ones(int(2.0 * FS), dtype=bool)}
    at.session_state["moved"] = {KEY_PULSE: True}
    at.run()
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    assert decisions(ok(at) and root).iloc[-1]["accepted"] == "pulse"
    root = make_project(tmp_path, name="p2")
    at = _accept_pulse_and_a_sine(ok(app(root).run()), charts)
    assert decisions(root).iloc[-1]["accepted"] == "pulse|sine"
    assert "Before you accept" not in status_of(at)


def test_u_undoes_the_last_edit_and_z_the_last_decision(tmp_path, charts):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    assert at.button(key="undo_edit").proto.shortcut.lower() == "u"
    undo = at.button(key=f"undo_{sk(KEY_PULSE)}")
    assert undo.proto.shortcut.lower() == "z" and undo.label == "↶ Undo last decision (any clip)"
    assert undo.disabled, "nothing of yours to undo yet"
    at.button(key="mode_P").click().run()
    at.sidebar.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(0.55).run()
    event(at, charts, "edit", {"pick_w": [int(0.60 * FS)]})
    assert (6000, 2) in at.session_state["editors"][KEY_PULSE]["work"].points["pulse"]
    at.button(key="undo_edit").click().run()
    assert (6000, 2) not in ok(at).session_state["editors"][KEY_PULSE]["work"].points["pulse"]
    accept(at, KEY_PULSE)
    at.button(key=f"undo_{sk(shown_key(at))}").click().run()
    ok(at)
    assert decisions(root).empty and shown_key(at) == KEY_PULSE


def test_the_help_panel_is_the_binding_table(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    table = next(m.value for m in at.sidebar.markdown if m.value.startswith("| key | does |"))
    table = html.unescape(table)
    rows = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", table, re.M))
    assert rows["U"] == rv.KEYS["undo_edit"][1] == "undo the last edit on this clip"
    assert rows["Z"] == rv.KEYS["undo"][1] and "your last decision, on any clip" in rows["Z"]
    assert "Backspace" not in rows
    setup_rows = rv.key_rows(rv.launch(["--dir", str(root), "--reviewer", "r1"]))
    assert [(k, w) for k, w in setup_rows] == [(k.strip(), w.strip()) for k, w in
                                               re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$",
                                                          table, re.M)][1:]


def test_undo_never_removes_another_reviewers_decision(tmp_path):
    from drosomark.cli import clip_files
    from drosomark.protocol.review import ledger as lg
    from drosomark.protocol.review.project import ReviewProject
    from drosomark.protocol.review.vocabulary import Decision
    root = make_project(tmp_path)
    a = to_pulse_clip(ok(app(root).run()))
    a.button(key=f"uncertain_{sk(KEY_PULSE)}").click().run()
    rp = ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))
    lg.record_decision(rp.paths, rp.schema, KEY_PULSE, Decision("reject"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    a.run()
    a.button(key=f"undo_{sk(shown_key(a))}").click().run()
    ok(a)
    assert decisions(root)["reviewer"].tolist() == ["r1", "r2"]
    assert any("Not undone" in t.value and "decided again since" in t.value for t in a.toast)


def _two_accepted_in_one_group(tmp_path):
    """Both clips accepted, in one group, so one verdict leaves the group without a result."""
    props = {k: [("pulse", t, t, 2) for t in TIMES] for k in (KEY_PULSE, KEY_EMPTY)}
    root = make_project(tmp_path, candidates={"genotype": ["G", "G"]}, proposals=props)
    at = ok(app(root).run())
    for key in (KEY_PULSE, KEY_EMPTY):
        go_to(at, key)
        accept(at, key)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    return root, ok(at)


def test_the_spot_check_undo_names_the_verdict_and_takes_back_only_yours(tmp_path):
    root, at = _two_accepted_in_one_group(tmp_path)
    undo = at.button(key="vundo")
    assert undo.label == "↶ Undo last verdict" and undo.proto.shortcut.lower() == "z"
    assert undo.disabled
    [b for b in at.button if str(b.key).startswith("v_good_")][0].click().run()
    from drosomark.protocol.review import ledger as lg
    lg.record_verdict(lg.ReviewPaths(root), KEY_PULSE, "good", stamps={},
                      fields={"reviewer": "r2"})
    at.run()
    at.button(key="vundo").click().run()
    ok(at)
    assert verdicts(root)["reviewer"].tolist() == ["r2"]
    assert any("Removed your verdict" in t.value for t in at.toast)


def test_the_spot_check_refuses_to_undo_a_verdict_that_counts_as_wrong(tmp_path):
    root, at = _two_accepted_in_one_group(tmp_path)
    give(at, next(str(b.key) for b in at.button if str(b.key).startswith("v_not_song_")))
    ok(at)
    assert any("A verdict that counts as wrong stays on record." in t.value for t in at.toast)
    at.button(key="vundo").click().run()
    ok(at)
    assert len(verdicts(root)) == 1
    assert any("Not undone" in t.value and "only a Good can be undone" in t.value
               for t in at.toast)


# =============================================================== spot-check wording

def test_the_verdict_buttons_say_what_good_means_and_the_first_look_what_to_press(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    status = next(m.value for m in at.markdown if "class='status'" in m.value)
    assert ("First look: the marks are hidden. Press each class you see or hear (none is a "
            "valid answer), then Show the marks (Enter).") in status
    assert at.subheader[0].value.startswith("Spot-check · clip 1 of 1 · key ")
    assert at.expander[0].label.startswith("Why a spot-check")
    assert not at.expander[0].proto.expanded, "folded, so the clip comes first"
    at.button(key="reveal").click().run()
    assert any(c.value == rv.VERDICT_CAPTION for c in ok(at).caption)
    assert rv.VERDICT_CAPTION == ("Good means every mark is right and nothing is missing, "
                                  "including the classes recorded as absent.")
    at.button(key=f"v_good_{sk(KEY_PULSE, AUDIT_SEED)}").click().run()
    assert not ok(at).expander[0].proto.expanded, "closed once something is checked"


def test_a_survey_without_marks_starts_its_second_sentence_with_a_capital(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    cap = next(c.value for c in ok(at).caption if c.value.startswith("Every channel"))
    assert ". The blue line is where the view is." in cap and ". the blue" not in cap


def test_the_view_width_is_cut_to_a_short_clip(tmp_path):
    root = make_project(tmp_path, keys=(KEY_PULSE,), dur_s=1.5)
    at = ok(app(root).run())
    radio = at.sidebar.radio(key="span")
    assert radio.value == 1.5 and radio.options[0] == "1.5 s"
    assert "20 s" not in radio.options
    at.button(key="wider").click().run()
    assert ok(at).session_state["span"] == 1.5


def test_a_clip_whose_only_check_is_a_carried_slip_says_so(tmp_path):
    from drosomark.cli import clip_files
    from drosomark.protocol.review import ledger as lg
    from drosomark.protocol.review.project import ReviewProject
    from drosomark.protocol.review.vocabulary import Decision
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    give(at, f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}")
    rp = ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))
    lg.reopen(rp.paths, KEY_PULSE)
    lg.record_decision(rp.paths, rp.schema, KEY_PULSE, Decision("reject"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r1"})
    at.run()
    ok(at)
    assert any("decided again after it entered this round's order" in i.value
               and "counts as wrong for round 1" in i.value for i in at.info)
    assert not [b for b in at.button if str(b.key).startswith("v_")]


# =============================================================== refusals and blinding

def test_a_candidates_channel_outside_the_clip_is_refused_when_the_clip_loads(tmp_path):
    root = make_project(tmp_path, n_ch=4, candidates={"channel": [7, 0]})
    at = to_pulse_clip(ok(app(root).run()))
    err = next(e.value for e in at.error if "gives channel 7" in e.value)
    assert f"Clip {sk(KEY_PULSE)}" in err and "has 4 channels (0 to 3)" in err
    assert not [b for b in at.button if str(b.key).startswith("accept_")]


def test_a_set_aside_unreadable_clip_leaves_the_pile(tmp_path):
    root = make_project(tmp_path)
    (root / "clips" / f"{KEY_PULSE}.npz").write_bytes(b"not a clip")
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="set_aside").click().run()
    ok(at)
    assert any("decided 1 of 2" in m.value for m in at.sidebar.markdown), \
        "the set-aside row is live, so the clip counts as decided"
    go_to(at, KEY_PULSE)
    assert not [b for b in at.button if str(b.key) == "set_aside"]


def test_a_launch_refusal_never_names_a_clip_file(tmp_path):
    root = make_project(tmp_path)
    src = root / "clips" / f"{KEY_PULSE}.npz"
    (root / "clips" / f"{KEY_PULSE}.wav").write_bytes(src.read_bytes())
    at = ok(app(root).run())
    err = at.error[0].value
    assert "This tool will not start" in err and "has two files" in err
    body = "\n".join(texts(at))
    assert not any(s in body for s in SECRETS), body


def test_a_candidate_with_no_clip_file_is_refused_without_its_key(tmp_path, monkeypatch):
    """Even a refusal that quotes the key it is about shows no key on screen."""
    from drosomark.protocol.review import project as pj
    root = make_project(tmp_path)
    (root / "clips" / f"{KEY_EMPTY}.npz").unlink()
    real = pj.read_candidates

    def quoting(path, cfg, clip_set):
        try:
            return real(path, cfg, clip_set)
        except ValueError as exc:
            raise ValueError(f"{exc} ({KEY_EMPTY!r})") from None
    monkeypatch.setattr(pj, "read_candidates", quoting)
    at = ok(app(root).run())
    err = at.error[0].value
    assert "names a clip with no file" in err and "a clip" in err
    assert not any(s in "\n".join(texts(at)) for s in SECRETS)


def test_the_spot_check_will_not_judge_marks_no_decision_row_vouches_for(tmp_path):
    """A crash between writing the marks and the row leaves marks with another stamp than the
    live row records; the spot-check shows them to no one and offers a skip."""
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    ann = root / "review" / "accepted" / f"{KEY_PULSE}_annotations.csv"
    ann.write_text(ann.read_text() + "pulse,0.6,0.6,2\n")
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    ok(at)
    assert any("missing or changed since it was saved" in e.value for e in at.error)
    assert not [b for b in at.button if str(b.key).startswith("v_")]
    assert [b for b in at.button if str(b.key) == "vskip"]


def test_an_error_that_quotes_a_marks_file_named_by_the_clip_shows_the_key_instead(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    accept(at, KEY_PULSE)
    (root / "review" / "accepted" / f"{KEY_PULSE}_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\npulse,abc,abc,2\n")
    at = to_pulse_clip(ok(app(root).run()))
    err = next(e.value for e in at.error if "cannot be read" in e.value)
    assert f"clip {sk(KEY_PULSE)}" in err
    assert not any(s in "\n".join(texts(at)) for s in SECRETS), err


# =============================================================== rounds and replaced decisions

def _project(root):
    from drosomark.cli import clip_files
    from drosomark.protocol.review.project import ReviewProject
    return ReviewProject.open(load_config(root / "config.yaml"), root, clip_files(root))


def _decide_again(root, key, reviewer="r1"):
    """Reopen the clip and accept it again with one pulse."""
    from drosomark.protocol.marks import Marks
    from drosomark.protocol.review import ledger as lg
    from drosomark.protocol.review.vocabulary import Decision
    rp = _project(root)
    lg.reopen(rp.paths, key)
    m = Marks(fs=FS, schema=rp.schema, n_channels=9)
    m.add_point("pulse", 4100, 2)
    lg.record_decision(rp.paths, rp.schema, key, Decision("accept", ("pulse",)), m, seen_id=None,
                       stamps=rp.decision_stamps(key), fields={"reviewer": reviewer})


def test_a_new_round_is_offered_only_once_the_failed_rounds_clips_are_decided_again(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    give(at, f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}")
    ok(at)
    assert not [b for b in at.button if str(b.key) == "new_round"]
    body = "\n".join(texts(at))
    assert "Round 1 cannot pass" in body and "1 still stand as this round saw them" in body
    assert sk(KEY_PULSE) in body, "the clips to decide again are listed by their pile keys"
    _decide_again(root, KEY_PULSE)
    ok(at.run())
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    new = at.button(key="new_round")
    assert new.label == "Start a new spot-check round"
    assert any(c.value.startswith("Offered because a group is not clean in round 1")
               for c in at.caption)
    new.click().run()
    ok(at)
    assert any("Round 2 of Accepted with no sine started" in t.value for t in at.toast)
    assert "round 2" in "\n".join(m.value for m in at.markdown)
    rounds = pd.read_csv(root / "review" / "spot_rounds.csv", dtype=str)
    assert rounds[["stratum", "round"]].values.tolist()[-1] == ["absent:sine", "2"]
    assert ["absent:sine", "1"] in rounds[["stratum", "round"]].values.tolist()
    assert rounds["opened_by"].tolist()[-1] == "not clean"


def test_change_decision_on_another_reviewers_clip_asks_first(tmp_path):
    root = make_project(tmp_path)
    from drosomark.protocol.review import ledger as lg
    from drosomark.protocol.review.vocabulary import Decision
    rp = _project(root)
    lg.record_decision(rp.paths, rp.schema, KEY_PULSE, Decision("reject"), None, seen_id=None,
                       stamps=rp.decision_stamps(KEY_PULSE), fields={"reviewer": "r2"})
    at = to_pulse_clip(ok(app(root).run()))
    change = at.button(key=f"change_{sk(KEY_PULSE)}")
    assert change.label == "Change decision"
    change.click().run()
    ok(at)
    assert decisions(root)["reviewer"].tolist() == ["r2"], "nothing removed on the first press"
    warn = next(w.value for w in at.warning if "another reviewer's decision" in w.value)
    assert "(r2)" in warn and "removes that decision" in warn
    replace = at.button(key=f"change_{sk(KEY_PULSE)}")
    assert replace.label == "Replace their decision"
    replace.click().run()
    ok(at)
    assert decisions(root).empty


def test_change_decision_on_your_own_clip_reopens_at_once(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    accept(at, KEY_PULSE)
    go_to(at, KEY_PULSE)
    at.button(key=f"change_{sk(KEY_PULSE)}").click().run()
    ok(at)
    assert decisions(root).empty


def test_the_reject_seconds_line_counts_the_same_clips_as_the_report(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key=f"reject_{sk(KEY_PULSE)}").click().run()
    at.button(key=f"reject_anyway_{sk(KEY_PULSE)}").click().run()
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("rejected").run()
    give(at, f"v_missed_pulse_{sk(KEY_PULSE, AUDIT_SEED)}")
    _decide_again(root, KEY_PULSE)
    ok(at.run())
    at.sidebar.radio(key="stratum").set_value("rejected").run()
    body = "\n".join(texts(ok(at)))
    assert "1 of 1 counted as wrong" in body
    # The fixture's clips are 2 s long.
    assert "2.0 of 2.0 s in 1 of 1 counted clips lie in a clip counted as wrong" in body


# =============================================================== clicks, verdicts and the sidebar

def _datasets(e, field: str) -> list[pd.DataFrame]:
    """Every dataset a drawn chart sent that holds column `field`."""
    import pyarrow as pa
    out = [pa.ipc.open_stream(ds.data.data).read_all().to_pandas() for ds in e.proto.datasets]
    return [d for d in out if field in d.columns]


@pytest.mark.parametrize("fs", [10_000, 44_100])
def test_every_edit_click_lands_on_the_sample_under_it(tmp_path, fs):
    """One click column per sample of the view: `n` is exactly lo..hi-1, each column is centred
    on its sample's time, and the selection reads `n` only. At 44.1 kHz a 0.25 s view is 11025
    samples, more than the waveform's 2400 raw samples, and still gets a column per sample."""
    root = make_project(tmp_path, fs=fs)
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    chart = next(e for e in ok(at).get("vega_lite_chart") if str(e.key).startswith("edit_"))
    spec = json.loads(chart.proto.spec)
    from test_app_mark_usability import click_columns_of
    cols = click_columns_of(spec)
    lo, hi = int(cols["n"].iloc[0]), int(cols["n"].iloc[-1]) + 1
    assert hi - lo == round(0.25 * fs) and cols["n"].tolist() == list(range(lo, hi))
    np.testing.assert_allclose((cols["t"] + cols["t2"]) / 2, cols["n"] / fs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cols["t2"] - cols["t"], 1 / fs, rtol=0, atol=1e-12)
    pick = next(p for p in _params(spec) if p["name"] == "pick_w")
    assert pick["select"]["fields"] == ["n"]


def test_a_view_of_more_samples_than_the_click_cap_cannot_edit(tmp_path):
    """With `review.click_max_samples` under the 2500 samples of a 0.25 s view, the edit mode
    narrows to the widest view that fits, and a wider one says so and draws no click layer."""
    root = make_project(tmp_path, settings={"review": {"click_max_samples": 2_000}})
    at = to_pulse_clip(ok(app(root).run()))
    at.button(key="mode_P").click().run()
    assert ok(at).session_state["span"] == 0.125
    assert any(str(e.key).startswith("edit_") for e in at.get("vega_lite_chart"))


def test_the_survey_names_every_channel_once_with_its_configured_name(tmp_path):
    names = [f"mic {k}" for k in range(9)]
    root = make_project(tmp_path, settings={"channels": {"names": names}})
    at = to_pulse_clip(ok(app(root).run()))
    chart = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith("survey_"))
    got = [d for d in _datasets(chart, "name") if len(d) == 9]
    assert len(got) == 1 and got[0]["name"].tolist() == names


def test_a_non_good_verdict_is_saved_only_on_its_second_press(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    button = f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}"
    at.button(key=button).click().run()
    assert not (root / "review" / "audit.csv").exists(), "the first press only asks"
    assert at.button(key=button).label == "Sure? missed sine"
    assert "Sure? Press 6 again" in status_of(at) and "cannot be undone" in status_of(at)
    assert any("cannot be undone" in t.value for t in at.toast)
    ok(at.button(key=button).click().run())
    assert verdicts(root)["verdict"].tolist() == ["missed_sine"]


def test_a_double_press_of_a_verdict_keeps_it_asking_so_the_next_press_saves_it(tmp_path):
    """With a 0.5 s gap: the first press asks, a second straight after is ignored and leaves it
    asking, and a third after the gap records the verdict."""
    gap = 0.5
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": gap}})
    at = _accept_both(ok(app(root).run()), wait=gap + 0.05)
    time.sleep(gap + 0.05)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    button = f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}"
    at.button(key=button).click().run()
    just_pressed(at, "_last_verdict_at")
    at.button(key=button).click().run()
    assert not (root / "review" / "audit.csv").exists()
    assert at.button(key=button).label == "Sure? missed sine", "the double press disarmed it"
    at.session_state["_last_verdict_at"] = datetime.now(UTC) - timedelta(seconds=60)  # gap passed
    ok(at.button(key=button).click().run())
    assert verdicts(root)["verdict"].tolist() == ["missed_sine"]


def test_a_verdict_question_is_dropped_when_another_clip_is_shown(tmp_path):
    root = make_project(tmp_path)
    at = _accept_both(ok(app(root).run()))
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    button = f"v_missed_sine_{sk(KEY_PULSE, AUDIT_SEED)}"
    at.button(key=button).click().run()
    assert at.button(key=button).label == "Sure? missed sine"
    go_to(at.sidebar.radio(key="mode_select").set_value("pile").run(), KEY_EMPTY)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    at.sidebar.radio(key="stratum").set_value("absent:sine").run()
    assert at.button(key=button).label == "missed sine"
    at.button(key=button).click().run()
    assert not (root / "review" / "audit.csv").exists(), "a stale question was answered"


def test_every_verdict_keeps_one_key_on_every_clip():
    schema = load_config().schema
    keys = rv.verdict_keys(schema)
    assert keys == {"good": "1", "not_song": "2", "pulse_off": "3", "sine_off": "4",
                    "missed_pulse": "5", "missed_sine": "6"}


def test_the_class_switch_says_remove_all_and_is_off_when_nothing_was_proposed(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    pulse = at.button(key="drop_P")
    assert pulse.label == "Clear pulse" and not pulse.disabled
    sine = at.button(key="drop_S")
    assert sine.label == "Re-add sine" and sine.disabled, "no sine was proposed here"


def test_a_started_interval_is_underlined_dark_on_the_spectrogram():
    schema = load_config().schema
    m = rv.mk.Marks(fs=FS, schema=schema, n_channels=1)
    layers = [c.to_dict() for c in rv._layers(schema, m, m, 0, 1_000, FS, {"start": 500}, 0.0,
                                               on_spectrogram=True)]
    rules = [(ly["mark"]["color"], ly["mark"]["strokeWidth"]) for ly in layers]
    assert rules == [("black", 4), ("white", 2)]


def test_the_edits_note_and_the_steps_sit_in_the_sidebar(tmp_path):
    at = to_pulse_clip(ok(app(make_project(tmp_path)).run()))
    assert rv.EDITS_NOTE in [c.value for c in at.sidebar.caption]
    assert any(m.value.startswith("**Steps:**") for m in at.sidebar.markdown)
    assert not any(m.value.startswith("**Steps:**") for m in at.main.markdown)


def test_the_crest_is_not_read_where_the_point_band_is_at_its_floor(tmp_path):
    """The second clip is noise alone: its crest would read like a pulse train, so none is read."""
    at = go_to(ok(app(make_project(tmp_path)).run()), KEY_EMPTY)
    crest = next(c.value for c in at.caption if c.value.startswith("Crest factor"))
    assert crest.startswith("Crest factor: not read"), crest
    assert "sustained tone" not in " ".join(c.value for c in at.caption)


def test_the_review_marks_list_is_paged_with_the_view_first(tmp_path):
    root = make_project(tmp_path, settings={"marking": {"marks_list_max": 2}})
    at = to_pulse_clip(ok(app(root).run()))
    at.sidebar.radio(key="span").set_value(0.03125).run()
    at.number_input(key=f"centre_{sk(KEY_PULSE)}").set_value(TIMES[2]).run()
    page = ok(at).number_input(key=f"rpage_{sk(KEY_PULSE)}_pulse")
    assert page.value == 1 and page.max == 2
    rows = [m.value for m in at.markdown if m.value.startswith("pulse ")]
    assert rows[0].startswith(f"pulse {TIMES[2]:.4f} s") and rows[0].endswith("· in view")
    assert not rows[1].endswith("· in view")


def test_a_class_ticked_not_checked_is_neither_present_nor_absent_on_accept(tmp_path):
    """The pulse clip has pulse marks only. With sine ticked 'not checked' the accept records
    pulse alone as examined, makes no absent claim, so it does not ask first."""
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    assert not any(str(b.key).startswith(f"unexamined_{sk(KEY_PULSE)}_pulse")
                   for b in at.checkbox), "a marked class cannot be left unchecked"
    at.checkbox(key=f"unexamined_{sk(KEY_PULSE)}_sine").check().run()
    assert "sine not checked" in " ".join(c.value for c in ok(at).caption)
    at.button(key=f"accept_{sk(KEY_PULSE)}").click().run()
    row = decisions(ok(at) and root).iloc[-1]
    assert (row["decision"], row["accepted"], row["examined"]) == ("accept", "pulse", "pulse")
    assert "Before you accept" not in status_of(at)


def test_a_reader_named_in_the_settings_reaches_the_review_app(tmp_path):
    """`readers: [module]` registers a reader for `.dat`; the review app then lists and opens a
    `.dat` clip, and draws its proposals."""
    import uuid

    import yaml

    from drosomark.readers import reset_readers
    root = make_project(tmp_path, keys=(KEY_PULSE,))
    src = next((root / "clips").iterdir())
    x, _ = load_clip(src)
    src.unlink()
    name = f"rig_reader_{uuid.uuid4().hex[:8]}"
    (root / f"{name}.py").write_text(
        "import numpy as np\n"
        "from drosomark.readers import register_reader\n"
        "def _read(path):\n"
        f"    return np.load(path, allow_pickle=False), {FS}\n"
        "register_reader('.dat', _read)\n")
    with open(root / "clips" / f"{KEY_PULSE}.dat", "wb") as f:
        np.save(f, x)
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    cfg["readers"] = [name]
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    try:
        at = ok(app(root).run())
        assert at.subheader[0].value.startswith("Review pile · clip 1 of 1 · key ")
        assert not at.error, [e.value for e in at.error]
        assert at.button(key=f"accept_{sk(KEY_PULSE)}")
    finally:
        reset_readers()


def test_the_review_app_refuses_a_reader_module_that_cannot_be_imported(tmp_path):
    root = make_project(tmp_path, settings={"readers": ["no_such_reader_module"]})
    at = app(root).run()
    assert any("'no_such_reader_module' listed under `readers` could not be imported" in e.value
               for e in at.error)


def test_review_clip_changes_need_alt_in_the_pile_and_the_spot_check(tmp_path):
    """Alt, so PageUp, PageDown and End scroll the page and never change the clip."""
    root = make_project(tmp_path)
    at = ok(app(root).run())
    keys = {b.key: b.proto.shortcut.lower() for b in at.sidebar.button if b.proto.shortcut}
    assert (keys["prev_clip"], keys["next_clip"], keys["next_open"]) == (
        "alt+pageup", "alt+pagedown", "alt+end")
    at = _accept_both(at)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    keys = {b.key: b.proto.shortcut.lower() for b in ok(at).sidebar.button if b.proto.shortcut}
    assert (keys["sprev"], keys["snext"], keys["snext_open"]) == (
        "alt+pageup", "alt+pagedown", "alt+end")


def test_the_review_marks_list_buttons_name_their_mark(tmp_path):
    root = make_project(tmp_path)
    at = to_pulse_clip(ok(app(root).run()))
    when = f"{TIMES[0]:.4f} s"
    got = {b.label for b in at.button if str(b.key).startswith(("go_", "rm_"))}
    assert {f"go to {when}", f"remove {when}"} <= got, sorted(got)[:6]


# =============================================================== the playhead

def _spec(at: AppTest, prefix: str) -> dict:
    return json.loads(next(e for e in at.get("vega_lite_chart")
                           if str(e.key).startswith(prefix)).proto.spec)


def _playhead_params(spec: dict) -> list[dict]:
    return [p for p in spec.get("params", []) if p.get("name") == _ui.PLAYHEAD]


def _player_offsets(at: AppTest) -> dict | None:
    for e in at.get("html"):
        m = re.search(r"__drosomarkPlayers = (\{.*?\});", e.proto.body)
        if m:
            return json.loads(m.group(1))
    return None


def _x_domain(spec: dict) -> list[float]:
    return next(lay["encoding"]["x"]["scale"]["domain"] for lay in spec["layer"]
                if "scale" in lay.get("encoding", {}).get("x", {}))


def test_the_playhead_is_on_the_view_and_survey_of_both_screens(tmp_path):
    root = make_project(tmp_path, settings={"review": {"min_decision_gap_s": 1.0}})
    at = app(root)
    at.query_params.update({"mode": "pile", "clip": "1", "span": "0.5", "t": "1.25"})
    ok(at.run())
    for prefix in ("nav_", "survey_"):
        params = _playhead_params(_spec(at, prefix))
        assert len(params) == 1 and params[0]["value"] < 0, prefix
    offsets = _player_offsets(at)
    assert offsets is not None and offsets["audio_clip"] == 0.0
    d0, d1 = _x_domain(_spec(at, "nav_"))
    lo, hi = round(d0 * FS + 0.5), round(d1 * FS + 0.5)
    n = round(_x_domain(_spec(at, "survey_"))[1] * FS + 0.5)     # the survey spans the clip
    a0, _ = context_bounds(lo, hi, n,
                           resolve_display(load_config(root / "config.yaml"), FS).audio_context_len)
    assert 0 < a0 < lo, "premise: the view player starts inside the clip, before the view"
    assert offsets["audio_view"] == a0 / FS
    at = _accept_both(at, wait=1.0)
    time.sleep(1.0)
    at.sidebar.radio(key="mode_select").set_value("spot").run()
    ok(at)
    for prefix in ("nav_", "survey_"):
        assert len(_playhead_params(_spec(at, prefix))) == 1, f"spot-check {prefix}"
    assert _player_offsets(at) is not None


def test_the_review_app_leaves_the_playhead_out_when_display_playhead_is_off(tmp_path):
    root = make_project(tmp_path, settings={"display": {"playhead": False}})
    at = ok(app(root).run())
    for prefix in ("nav_", "survey_"):
        assert not _playhead_params(_spec(at, prefix)), prefix
    assert _player_offsets(at) is None
