"""The marking app as a person meets it: what it says, where things are, what each control does,
and the checks that keep its saves and sign-offs correct."""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402
from test_app_mark import (  # noqa: E402
    KEY_A,
    N_CH,
    ann,
    full_app,
    harness,
    ledger_path,
    ledger_row,
    make_project,
    marks_file,
    ok,
    read_back,
    run,
    write_clip,
)
from test_app_mark_general import THREE  # noqa: E402

from drosomark import cli  # noqa: E402
from drosomark.apps import _ui, mark  # noqa: E402
from drosomark.config import load_config  # noqa: E402
from drosomark.display import resolve_display  # noqa: E402
from drosomark.protocol import marks as mk  # noqa: E402
from drosomark.schema import LabelSchema  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HEADER = "name,start_seconds,stop_seconds,channel\n"


def _status(at) -> str:
    (line,) = [m.value for m in at.markdown if "class='status'" in m.value]
    return line


def _with_points(tmp_path, times_s, settings=None) -> Path:
    root = make_project(tmp_path, settings=settings)
    marks_file(root).write_text(HEADER + "".join(f"pulse,{t},{t},0\n" for t in times_s))
    return root


def _centre(at, key: str = KEY_A) -> float:
    return float(at.number_input(key=f"centre_{key}").value)


# =============================================================== theme, chrome and text size

def test_charts_sit_on_a_fixed_white_background_whatever_the_page_theme(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    charts = ok(at).get("vega_lite_chart")
    assert charts
    for e in charts:
        spec = json.loads(e.proto.spec)
        assert e.proto.theme == "", "the page theme must not restyle the chart"
        assert spec["config"]["background"] == _ui.CHART_BACKGROUND
        assert spec["config"]["axis"]["labelFontSize"] >= 12
        assert spec["config"]["axis"]["titleFontSize"] >= 12


def test_the_page_style_sets_no_text_colour_and_buttons_read_at_14_px():
    assert "#1a1a1a" not in _ui.CSS
    assert not re.search(r"(?<![-\w])color\s*:", _ui.CSS), "text must take the theme's colour"
    rem = float(re.search(r"button p \{font-size: ([\d.]+)rem", _ui.CSS).group(1))
    assert rem * 16 >= 14


def test_text_inside_charts_is_at_least_12_px(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    survey = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith("survey_key"))
    sizes = [ly["mark"]["fontSize"] for ly in json.loads(survey.proto.spec)["layer"]
             if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "text"]
    assert sizes and min(sizes) >= 12


def test_the_default_chart_stack_fits_a_1366_by_768_screen():
    d = load_config()["display"]
    point = d["context_strip_height_px"] + d["view_height_px"] + 2 * d["spectrogram_height_px"]
    interval = 2 * (d["context_strip_height_px"] * 2 // 3) + d["view_height_px"] \
        + 2 * d["spectrogram_height_px"]
    assert max(point, interval) <= 450, (point, interval)


def test_the_default_class_colours_are_colour_blind_safe():
    schema = load_config().schema
    assert schema.get("pulse").colour == "#d55e00" and schema.get("sine").colour == "#009e73"


# =============================================================== the toolbar

@pytest.mark.parametrize("classes", [None, THREE, [
    {"name": f"c{i}", "kind": "point", "hotkey": h, "span_s": 0.03125, "colour": "#d55e00"}
    for i, h in enumerate("ADEGHIMOQ")]])
def test_every_toolbar_row_and_label_fits_the_length_budget(classes):
    schema = LabelSchema.from_config(classes) if classes else load_config().schema
    rows = mark.toolbar_rows(schema, 3.0)
    assert all(len(r) <= mark.TOOLBAR_ROW_MAX for r in rows)
    long = [lab for r in rows for lab in (x[1] for x in r)
            if len(lab) > mark.LABEL_MAX and not lab.startswith("Mark ")]
    assert not long, long
    if classes is None:
        assert all(len(x[1]) <= mark.LABEL_MAX for r in rows for x in r)


def test_the_toolbar_draws_exactly_its_rows_and_sidebar_labels_fit(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    rows = mark.toolbar_rows(load_config().schema, None)   # a 20 s view of a 20 s clip: no strip
    want = {key: label for r in rows for key, label in r}
    keys = {"undo": "undo_button", "cancel": "cancel_pending"}
    got = {b.key: b.label for b in at.button}
    for key, label in want.items():
        assert got[keys.get(key, key)] == label
    for key in ("wider", "narrower"):                      # a pair sharing one row
        assert len(got[key]) <= 8, got[key]
    for key in ("prev_clip", "next_clip", "next_unsigned"):  # full-width rows
        assert len(got[key]) <= 24, got[key]


def test_a_caption_says_keys_pause_while_a_box_has_focus(tmp_path):
    """Clicking a chart to get the keys back would mark: the caption names an empty part of the
    page instead."""
    at = ok(full_app(make_project(tmp_path)).run())
    assert mark.KEYS_PAUSE in [c.value for c in at.sidebar.caption]
    assert "not the view" in mark.KEYS_PAUSE and "chart" not in mark.KEYS_PAUSE


def test_the_help_panel_label_promises_no_key_it_cannot_bind(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    names = [e.label for e in at.sidebar.expander]
    assert "Keys and help" in names and not [n for n in names if "?" in n]


# =============================================================== the checklist

def test_the_whole_clip_look_is_not_ticked_for_opening_the_clip(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    steps = next(m.value for m in at.sidebar.markdown if m.value.startswith("**Steps:**"))
    assert "○ look over the whole clip" in steps
    at.button(key="step_fwd").click().run()     # a step at full width still shows it all
    steps = next(m.value for m in ok(at).sidebar.markdown if m.value.startswith("**Steps:**"))
    assert "✓ look over the whole clip" in steps


# =============================================================== words on the page

def test_the_refusal_page_says_when_a_reload_is_enough(tmp_path):
    at = ok(full_app(make_project(tmp_path), annotator="a9").run())
    text = " ".join(c.value for c in at.caption)
    assert "If the fix is in the settings file, reload this page." in text
    assert "If it is --dir or --annotator, stop the tool (Ctrl+C) and start it again." in text


def test_the_pass_ticks_clarity_and_empty_clip_wording_are_plain(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    ticks = [c.label for c in at.sidebar.checkbox if str(c.key).startswith("done_")]
    assert ticks == ["I have checked the whole clip for pulse",
                     "I have checked the whole clip for sine"]
    assert mark.CLARITY_CAPTION == "clarity (higher is clearer)"
    assert [c.value for c in at.caption if c.value.startswith(mark.CLARITY_CAPTION)] == [
        "clarity (higher is clearer), 100-600 Hz; Gaussian noise alone ≈ 4.5, under 5.0 in 95% "
        "of views"]
    assert any("Sign off a clip even if it has no song. A sign-off cannot be undone" in c.value
               for c in at.sidebar.caption)


def test_the_spectrogram_db_note_is_in_the_help_panel_not_under_the_view(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    assert not [c for c in at.main.caption if "dB or more below" in c.value]
    help_panel = next(e for e in at.sidebar.expander if e.label == "Keys and help")
    assert [c for c in help_panel.caption if "dB or more below" in c.value]


@pytest.mark.parametrize("iso, shown", [("2026-11-16T07:54:12+00:00", "16 Nov, 07:54 UTC"),
                                        ("2026-11-16T09:54:00+02:00", "16 Nov, 07:54 UTC"),
                                        ("2026-01-05T23:01:00", "5 Jan, 23:01 UTC"),
                                        ("not a time", "not a time")])
def test_a_sign_off_time_reads_as_day_month_and_utc(iso, shown):
    assert mark.when(iso) == shown


def test_the_header_and_sidebar_show_the_sign_off_time_plainly(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    assert "Signed off 30 Oct, 00:00 UTC." in [s.value for s in at.sidebar.success]


def test_the_status_line_says_what_a_click_does_and_the_advice_sits_under_it(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    assert "On the strip" not in _status(ok(at))
    assert ("Wrong mark? U undoes the last; the Marks list deletes any. On the strip, check "
            "before the first and after the last of each run." in [c.value for c in at.caption])


def _clip(n_ch=2):
    return SimpleNamespace(names=tuple(f"channel {k}" for k in range(n_ch)), fs=10_000,
                           d=SimpleNamespace(point=object()))


def test_the_status_line_carries_the_lock_and_the_warning_count():
    schema = load_config().schema
    text, _, _ = mark.status_text(schema, _clip(), mark.MOVE, 0, None, 0, locked=True)
    assert text.endswith("This clip is signed off, so marking is off.")
    text, _, _ = mark.status_text(schema, _clip(), "pulse", 1, None, 2, locked=False)
    assert text.endswith("2 warning(s) under the marks list.")
    assert "signed off" not in text
    text, _, _ = mark.status_text(schema, _clip(), "pulse", 1, None, 0, locked=False)
    assert "warning" not in text


def test_view_settings_are_folded_into_one_expander(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    views = next(e for e in at.sidebar.expander if e.label == "View settings")
    assert [r.key for r in views.radio] == ["span"]
    assert [c.key for c in views.checkbox] == ["show_others"]
    assert [n.key for n in views.number_input] == [f"centre_{KEY_A}"]


# =============================================================== the address bar

def test_the_address_bar_restores_mode_channel_and_view_width(tmp_path):
    at = full_app(make_project(tmp_path))
    at.query_params.update({"mode": "pulse", "ch": "4"})
    ok(at.run())
    assert at.session_state["mode"] == "pulse" and at.session_state["channel"] == 4
    assert "a pulse on channel 4" in _status(at)
    at2 = full_app(make_project(tmp_path, name="p2"))
    at2.query_params.update({"mode": "move", "span": "0.25", "ch": "99"})
    ok(at2.run())
    assert at2.radio(key="span").value == 0.25 and at2.session_state["channel"] == 0


def test_the_address_bar_follows_the_clip_mode_channel_and_width(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="narrower").click().run()
    at.button(key="ch_5").click().run()
    at.button(key="mode_S").click().run()
    q = {k: (v[0] if isinstance(v, list) else v) for k, v in ok(at).query_params.items()}
    assert (q["mode"], q["ch"], q["span"]) == ("sine", "5", "1")
    at.number_input(key="clip_i").set_value(2).run()
    q = {k: (v[0] if isinstance(v, list) else v) for k, v in ok(at).query_params.items()}
    assert q["clip"] == "2" and q["mode"] == "move"


# =============================================================== the marks list and mark keys

def test_the_marks_list_lists_points_outside_the_view_and_goes_to_them(tmp_path):
    root = _with_points(tmp_path, [1.0, 10.0, 19.0])
    at = ok(full_app(root).run())
    at.radio(key="span").set_value(1.0).run()
    at.number_input(key=f"centre_{KEY_A}").set_value(10.0).run()
    go = {b.key for b in ok(at).button if str(b.key).startswith("gp_")}
    assert go == {f"gp_{KEY_A}_pulse_{n}_0" for n in (10_000, 100_000, 190_000)}
    at.button(key=f"gp_{KEY_A}_pulse_190000_0").click().run()
    assert _centre(ok(at)) == pytest.approx(19.0)


def test_a_long_marks_list_is_paged_and_lists_the_marks_in_view_first(tmp_path):
    root = _with_points(tmp_path, [1, 2, 3, 4, 5], settings={"marking": {"marks_list_max": 2}})
    at = ok(full_app(root).run())
    page = at.number_input(key=f"page_{KEY_A}_pulse")
    assert page.value == 1 and page.max == 3
    at.radio(key="span").set_value(1.0).run()
    at.number_input(key=f"centre_{KEY_A}").set_value(4.5).run()
    assert ok(at).number_input(key=f"page_{KEY_A}_pulse").value == 1
    shown = [b.key for b in at.button if str(b.key).startswith("gp_")]
    assert shown == [f"gp_{KEY_A}_pulse_40000_0", f"gp_{KEY_A}_pulse_10000_0"], \
        "the one mark in view (4 s) first, then the rest in time order"
    rows = [m.value for m in at.markdown if m.value.startswith("pulse ")]
    assert rows[0].endswith("· in view") and not rows[1].endswith("· in view")
    at.number_input(key=f"page_{KEY_A}_pulse").set_value(3).run()
    shown = [b.key for b in ok(at).button if str(b.key).startswith("gp_")]
    assert shown == [f"gp_{KEY_A}_pulse_50000_0"]


def test_the_mark_keys_step_to_the_next_and_previous_mark(tmp_path):
    root = _with_points(tmp_path, [1.0, 10.0, 19.0])
    at = ok(full_app(root).run())
    at.radio(key="span").set_value(1.0).run()
    at.number_input(key=f"centre_{KEY_A}").set_value(10.0).run()
    assert at.button(key="next_mark").proto.shortcut.lower() == "k"
    assert at.button(key="prev_mark").proto.shortcut.lower() == "j"
    at.button(key="next_mark").click().run()
    assert _centre(ok(at)) == pytest.approx(19.0)
    assert ok(at).button(key="next_mark").disabled
    at.button(key="prev_mark").click().run()
    at.button(key="prev_mark").click().run()
    assert _centre(ok(at)) == pytest.approx(1.0)
    assert at.button(key="prev_mark").disabled


def test_the_mark_keys_follow_the_class_being_marked():
    schema = load_config().schema
    m = mk.Marks(fs=10_000, schema=schema, n_channels=2)
    m.add_point("pulse", 500, 0)
    m.add_interval("sine", 300, 900, 1)
    assert mark.mark_times(schema, m, "pulse") == [500]
    assert mark.mark_times(schema, m, "sine") == [300]
    assert mark.mark_times(schema, m, mark.MOVE) == [300, 500]
    assert mark.neighbour_mark([300, 500], 300, +1) == 500
    assert mark.neighbour_mark([300, 500], 300, -1) is None


# =============================================================== messages after a change

def test_a_delete_says_what_went_and_that_undo_brings_it_back(tmp_path):
    root = _with_points(tmp_path, [10.0])
    at = ok(full_app(root).run())
    at.button(key=f"dp_{KEY_A}_pulse_100000_0").click().run()
    assert "Deleted pulse at 10.0000 s. U undoes it." in [t.value for t in ok(at).toast]
    assert read_back(root).points["pulse"] == []


def test_reload_clears_undo_and_says_so(tmp_path, clicks):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [100_000]})
    ok(at.run())
    assert not ok(at.run()).button(key="undo_button").disabled
    saved = marks_file(root).read_bytes()
    at.button(key="reload").click().run()
    assert ok(at).button(key="undo_button").disabled
    assert any("Undo history for this clip is cleared" in t.value for t in at.toast)
    assert marks_file(root).read_bytes() == saved
    assert "clears the clip's undo history" in at.button(key="reload").help


# =============================================================== saves, locks and undo

def test_after_unlocking_a_signed_off_clip_a_click_is_saved(tmp_path, clicks):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    assert at.button(key="mode_P").disabled
    at.checkbox(key=f"unlock_{KEY_A}").check().run()
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [100_000]})
    ok(at.run())
    assert read_back(root).points["pulse"] == [(100_000, 0)]


def test_another_annotators_sign_off_does_not_lock_my_clip(tmp_path, clicks):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A, annotator="a1")
    at = ok(full_app(root).run())
    assert not at.button(key="mode_P").disabled
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [100_000]})
    ok(at.run())
    assert read_back(root).points["pulse"] == [(100_000, 0)]


def test_two_edits_then_one_undo_removes_only_the_second(tmp_path):
    at = harness(make_project(tmp_path))
    run(at, "init")
    run(at, "commit_A")
    run(at, "commit_A2")
    pts, _, stack = run(at, "undo_A").session_state["out"]
    assert pts == [(10, 0)] and len(stack) == 1


def test_an_unreadable_sign_off_record_refuses_a_change_and_says_why(tmp_path):
    root = make_project(tmp_path)
    at = harness(root)
    run(at, "init")
    saved, pts, msg = run(at, "commit_broken_ledger").session_state["out"]
    assert saved is False and pts == []
    assert msg[0] == "warning" and "sign-off record cannot be read" in msg[1]
    assert not marks_file(root).exists()
    assert "an unreadable record locks every clip" in mark.lock_reason.__doc__


def test_a_click_on_a_clip_signed_off_elsewhere_drops_the_started_interval(tmp_path):
    root = make_project(tmp_path)
    at = harness(root)
    run(at, "init")
    at.session_state["clicks"] = [12_000]
    _, _, pending, _ = run(at, "view:sine:0").session_state["out"]
    assert pending == {"n": 12_000, "channel": 0, "cls": "sine"}
    ledger_row(root, KEY_A)
    at.session_state["clicks"] = [15_000]
    _, sine, pending, msg = run(at, "view:sine:0").session_state["out"]
    assert sine == [] and pending is None
    assert msg[0] == "warning" and "signed off" in msg[1]


def test_a_failed_header_only_write_stops_the_sign_off(tmp_path, monkeypatch):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(mark.mk, "write_marks", fail)
    at.session_state["strip_seen"] = {KEY_A: {k: np.ones(200_000, dtype=bool)
                                              for k in ("pulse", "sine")}}
    for cls in ("pulse", "sine"):
        at.checkbox(key=f"done_{cls}_{KEY_A}").check().run()
    at.button(key="sign_off").click().run()
    assert any("Not signed off, and nothing was written: disk full" in e.value
               for e in ok(at).error)
    assert not ledger_path(root).exists() and not marks_file(root).exists()


def test_a_stale_screen_names_the_reload_as_what_sign_off_needs(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    marks_file(root).write_text(HEADER + "pulse,1.0,1.0,0\n")
    why = [c.value for c in ok(at.run()).sidebar.caption if c.value.startswith("To sign off")]
    assert len(why) == 1 and why[0].endswith("; reload the clip from its file.")


def test_a_convention_edited_after_a_sign_off_stops_the_next_run(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    assert at.subheader
    (root / "convention.md").write_bytes(b"# Marking rules, edited\n\nCONVENTION VERSION: `t1`\n")
    ok(at.run())
    (err,) = [e.value for e in at.error]
    assert err.startswith("This tool will not start") and "another convention" in err


def test_the_session_log_names_the_files_it_loaded(tmp_path):
    root = make_project(tmp_path / "my lab")
    ok(full_app(root).run())
    line = (ann(root) / "marking_tool.log").read_text().splitlines()[-1]

    def logged(p: Path) -> str:
        return quote(str(p.resolve()), safe="/\\:")
    assert f"project={logged(root)}" in line and "my%20lab" in line
    assert f"config_file={logged(root / 'config.yaml')}" in line
    assert f"convention_file={logged(root / 'convention.md')}" in line


# =============================================================== navigation helpers

def _picked_twice(step: int):
    import streamlit as st

    from drosomark.apps import mark as app
    ss = st.session_state
    sel = ({"goto": [{"t": 1.0}], "goto_s": [{"t": 2.0}]} if step == 0
           else {"goto": [{"t": 1.0}], "goto_s": [{"t": 3.0}]})
    ss["k"] = {"selection": sel}
    ss.pop("flash", None)
    ss["out"] = (app._picked("k", ("goto", "goto_s"), "t"), ss.get("flash"))


def test_two_navigation_clicks_in_one_event_move_nothing_and_the_next_one_counts():
    at = AppTest.from_function(_picked_twice, kwargs={"step": 0})
    got, msg = ok(at.run()).session_state["out"]
    assert got is None and msg[0] == "error" and "Two clicks" in msg[1]
    at.kwargs["step"] = 1
    got, msg = ok(at.run()).session_state["out"]
    assert got == 3.0 and msg is None


@pytest.mark.parametrize("signed, i, want", [({"c"}, 3, 1), ({"a"}, 3, 2), ({"a", "c"}, 2, None),
                                             ({"b"}, 1, 3), (set(), 2, 3)])
def test_the_next_unsigned_clip_wraps_to_the_top(signed, i, want):
    assert mark._next_unsigned(["a", "b", "c"], {k: "t" for k in signed}, i) == want


def test_packaging_with_no_sign_off_says_the_zip_holds_no_record(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key=next(b.key for b in at.button if b.label == "Package my work")).click().run()
    assert at.session_state["packaged"][1] is False
    assert [s for s in ok(at).sidebar.success if s.value.startswith("Send this file")]
    assert "Nothing is signed off yet, so it holds no sign-off record." in [
        c.value for c in at.sidebar.caption]


# =============================================================== the coverage gate

def test_a_point_view_as_long_as_the_strip_is_refused_at_load(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("marking: {context_strip_s: 1.0}\nclasses: [{name: pulse, kind: point, "
                 "hotkey: P, span_s: 1.0, colour: '#d55e00'}]\n")
    with pytest.raises(ValueError, match="not shorter than marking.context_strip_s"):
        load_config(p)
    msg = cli.main(["check-config", str(p)])
    assert msg == cli.EXIT_REFUSED


def test_with_no_strip_drawn_the_view_itself_is_counted():
    seen = np.zeros(100, dtype=bool)
    mark.count_shown(seen, 40, 60, 100, 30, has_strip=False)
    assert np.flatnonzero(seen).tolist() == list(range(40, 60))
    seen[:] = False
    mark.count_shown(seen, 40, 60, 100, 30, has_strip=True)
    assert np.flatnonzero(seen).tolist() == list(range(35, 65))


# =============================================================== a fast, many-channel rig

def test_a_250_khz_16_channel_run_sends_a_bounded_chart_payload(tmp_path):
    root = make_project(tmp_path, n_ch=16, fs=250_000, n=500_000)
    at = ok(full_app(root, timeout=300).run())

    def sent() -> int:
        return sum(e.proto.ByteSize() for e in at.get("vega_lite_chart"))
    sizes = {"move": sent()}
    for key in ("mode_P", "mode_S"):
        at.button(key=key).click().run()
        sizes[key] = sent()
    assert max(sizes.values()) < 2_600_000, sizes


# =============================================================== caches

def test_a_clip_rewritten_at_the_same_path_is_read_again(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    before = [m.value for m in at.markdown if m.value.startswith("<div class='clarity'>")]
    rng = np.random.default_rng(3)
    x = 1.87 + 1e-3 * rng.standard_normal((200_000, N_CH))
    x[100_000, 4] += 0.5
    write_clip(root / "clips", KEY_A, x.astype(np.float32), 10_000)
    after = [m.value for m in ok(at.run()).markdown
             if m.value.startswith("<div class='clarity'>")]
    assert after != before and float(re.sub(r"<[^>]+>", "", after[4])) > 100


def test_a_new_point_band_is_a_new_display_key():
    cfg = load_config()
    d1 = resolve_display(cfg, 10_000)
    d2 = dataclasses.replace(d1, point_band_hz=(150.0, 600.0))
    assert _ui._display_key(d1) != _ui._display_key(d2)


def test_a_long_view_max_pools_its_spectrogram_so_no_pulse_is_drawn_low(tmp_path):
    """572 identical pulses 35 ms apart over a 20 s view of the point panel: the view holds more
    cells than `display.max_chart_cells`, so its columns are pooled. Every pulse is drawn at its
    own brightest column's level, where taking one column in every few draws many of them over
    6 dB low."""
    from drosomark.display import spectrogram_cells
    fs, n = 10_000, 22 * 10_000
    x = np.random.default_rng(4).standard_normal(n)
    t = np.arange(n) / fs
    centres = np.arange(fs, 21 * fs, 350)
    for c in centres:
        u = t - c / fs
        x += 6 * np.exp(-0.5 * (u / 0.0015) ** 2) * np.cos(2 * np.pi * 300 * u)
    p = write_clip(tmp_path, "k", x[:, None], fs)
    ref = _ui.ClipRef.of(p)
    d = resolve_display(load_config(), fs)
    tt, f, db, lim = _ui.spectrogram(ref, 0, d.point, d)
    cap = int(load_config()["display"]["max_chart_cells"])
    cells = spectrogram_cells(tt, f, db, d.point, 1.0, 21.0, lim, cap)
    assert len(cells) <= cap and len(cells) < ((tt > 1) & (tt < 21)).sum() * f.size
    k = int(np.argmin(np.abs(f - 312.5)))
    row = cells[cells["hz"] == f[k]]
    half = d.point.nperseg / 2 / fs
    shown = np.array([row[(row["t0"] <= c / fs + half) & (row["t1"] >= c / fs - half)]["db"].max()
                      for c in centres])
    level = np.clip(db[k] - lim[0], 0, lim[1] - lim[0])
    near = [np.abs(tt - c / fs) <= half for c in centres]
    true = np.array([level[m].max() for m in near])
    assert len(centres) == 572 and (shown >= true - 1e-4).all()
    step = -(-((tt > 1) & (tt < 21)).sum() * f.size // cap)
    # One column in `step`, as a picture narrower than the columns draws them: each pulse
    # shows the kept column nearest its brightest one.
    best = np.array([np.flatnonzero(m)[np.argmax(level[m])] for m in near])
    sampled = level[np.round(best / step).astype(int) * step]
    assert ((true - sampled) > 6).sum() > 20, "premise: one column in every few drops pulses"


# =============================================================== the practice set

def test_a_fresh_copy_of_the_example_practice_set_opens(tmp_path):
    out = tmp_path / "practice"
    shutil.copytree(REPO / "src" / "drosomark" / "examples" / "practice", out,
                    ignore=shutil.ignore_patterns("annotations", "returns"))
    assert not (out / "annotations").exists()
    at = ok(full_app(out, annotator="trainee").run())
    assert not at.error and at.subheader[0].value.startswith("clip 1 of 3")
    assert (out / "annotations" / "trainee" / "marking_tool.log").is_file()


def test_an_annotator_on_the_roster_gets_a_folder_and_one_off_it_does_not(tmp_path):
    root = make_project(tmp_path)
    at = ok(full_app(root, annotator="a3").run())
    assert at.subheader and ann(root, "a3").is_dir()
    ok(full_app(root, annotator="a9").run())
    assert not ann(root, "a9").exists()


def test_marks_made_in_the_example_practice_set_are_not_repository_files():
    if not (REPO / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git checkout")
    for f in ("src/drosomark/examples/practice/annotations/trainee/practice-01_annotations.csv",
              "src/drosomark/examples/practice/annotations/reviewed.csv",
              "src/drosomark/examples/practice/returns/return_trainee_x.zip"):
        assert subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO).returncode == 0, f


def test_the_practice_names_are_the_command_lines():
    assert mark.PRACTICE_MARKER is cli.PRACTICE_MARKER and mark.ANSWERS_FILE is cli.ANSWERS_FILE


# =============================================================== settings and wording

def test_a_relative_manifest_is_found_beside_its_settings_file_or_in_the_project(tmp_path):
    root = tmp_path / "proj"
    assert mark.resolve_path(load_config(), "m.txt", root) == root / "m.txt"
    other = tmp_path / "elsewhere" / "s.yaml"
    other.parent.mkdir()
    other.write_text("{}\n")
    assert mark.resolve_path(load_config(other), "m.txt", root) == other.parent / "m.txt"


def test_the_shipped_code_carries_no_history_wording():
    words = re.compile(r"\b(no longer|previously|piled up)\b", re.I)
    for f in ("apps/mark.py", "apps/_ui.py", "cli.py", "default.yaml"):
        text = (REPO / "src" / "drosomark" / f).read_text(encoding="utf-8")
        assert not words.findall(text), (f, words.findall(text))


def test_default_channel_names_are_described_as_they_are_drawn():
    text = (REPO / "src" / "drosomark" / "default.yaml").read_text(encoding="utf-8")
    assert '"mic 0"' not in text and '"channel 0", "channel 1"' in text
    assert mark.channel_names(load_config(), 2) == ("channel 0", "channel 1")



def test_an_edge_a_tenth_of_a_sample_off_the_grid_is_refused_and_a_float_hair_is_not(tmp_path):
    schema = load_config().schema
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "sine,1.0,1.23451,2\n")         # 12345.1 samples at 10 kHz
    with pytest.raises(ValueError, match="sample grid"):
        mk.read_marks(p, 10_000, schema, N_CH)
    p.write_text(HEADER + "sine,1.0,1.234500000001,2\n")
    assert mk.read_marks(p, 10_000, schema, N_CH).intervals["sine"] == [(10_000, 12_345, 2)]


# =============================================================== clicks, keys and accessibility

def click_columns_of(spec: dict) -> pd.DataFrame:
    """The click columns a chart spec makes in the browser: the `n` its sequence generates and
    the `t`, `t2` its transforms compute, evaluated here."""
    def walk(v):
        if isinstance(v, dict):
            if "sequence" in (v.get("data") or {}):
                yield v
            for w in v.values():
                yield from walk(w)
        elif isinstance(v, list):
            for w in v:
                yield from walk(w)
    (layer,) = list(walk(spec))
    seq = layer["data"]["sequence"]
    n = np.arange(seq["start"], seq["stop"])
    out = pd.DataFrame({seq["as"]: n})
    for tr in layer["transform"]:
        expr = tr["calculate"]
        assert re.fullmatch(r"\(datum\.n [-+] 0\.5\) / \d+", expr), expr
        out[tr["as"]] = eval(expr.replace("datum.n", "n"), {"n": n.astype(float)})
    return out


def test_the_click_layer_holds_one_column_per_view_sample_centred_on_it():
    """`n` is exactly lo..hi-1, each column spans its sample's half-sample either side, and the
    selection reads `n` only: keying on `t`, or a one-sample shift, fails here."""
    import altair as alt
    lo, hi, fs = 1_234, 1_546, 10_000
    xs = alt.Scale(domain=[(lo - 0.5) / fs, (hi - 0.5) / fs])
    spec = mark._click_layer("pick_w", lo, hi, fs, xs, (-1.0, 1.0)).to_dict()
    cols = click_columns_of(spec)
    assert cols["n"].tolist() == list(range(lo, hi))
    np.testing.assert_allclose((cols["t"] + cols["t2"]) / 2, cols["n"] / fs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cols["t2"] - cols["t"], 1 / fs, rtol=0, atol=1e-12)
    assert spec["encoding"]["x"]["field"] == "t" and spec["encoding"]["x2"]["field"] == "t2"
    (param,) = spec["params"]
    assert param["select"]["fields"] == ["n"] and param["select"]["toggle"] == "true"


def test_clip_changes_need_alt_so_page_keys_scroll_the_page(tmp_path):
    """PageUp, PageDown and End scroll a page; bound bare, a person scrolling changes the clip
    and loses a started interval."""
    at = ok(full_app(make_project(tmp_path)).run())
    keys = {b.key: b.proto.shortcut.lower() for b in at.sidebar.button if b.proto.shortcut}
    assert (keys["prev_clip"], keys["next_clip"], keys["next_unsigned"]) == (
        "alt+pageup", "alt+pagedown", "alt+end")
    bare = {k for b in at.button for k in [b.proto.shortcut.lower()] if k}
    assert not bare & {"pageup", "pagedown", "end", "home"}


def test_delete_nearest_removes_the_mark_nearest_the_last_click(tmp_path, clicks):
    """Two pulses marked; the button deletes the one nearest the last click and leaves the
    other. A click itself never deletes."""
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    assert not at.button(key="delete_near").disabled, "D must answer, not stay silent"
    ok(at.button(key="delete_near").click().run())
    assert any("there has been no click yet" in t.value for t in at.toast)
    at.button(key="mode_P").click().run()
    centre = round(_centre(at) * 10_000)
    clicks.append({"pick_w": [centre - 50]})
    ok(at.run())
    clicks.append({"pick_w": [centre + 40]})
    ok(at.run())
    assert sorted(p[0] for p in read_back(root).points["pulse"]) == [centre - 50, centre + 40]
    ok(at.button(key="delete_near").click().run())
    assert [p[0] for p in read_back(root).points["pulse"]] == [centre - 50]
    assert any("Deleted pulse" in t.value for t in at.toast)


def test_the_marks_list_buttons_name_their_mark(tmp_path):
    root = _with_points(tmp_path, [1.0, 5.0])
    at = ok(full_app(root).run())
    got = {b.label for b in at.button if str(b.key).startswith(("gp_", "dp_"))}
    assert {"go to 1.0000 s", "delete 1.0000 s", "go to 5.0000 s", "delete 5.0000 s"} <= got


def test_a_pair_marked_twice_gets_a_delete_button_for_each_mark(tmp_path):
    root = _with_points(tmp_path, [1.0, 1.002, 5.0])
    at = ok(full_app(root).run())
    dd = sorted(str(b.key) for b in at.button if str(b.key).startswith("dd_"))
    assert len(dd) == 2 and all("_10000_0_" in k or "_10020_0_" in k for k in dd)
    ok(at.button(key=next(k for k in dd if "_10020_0_" in k)).click().run())
    assert [p[0] for p in read_back(root).points["pulse"]] == [10_000, 50_000]


def test_the_marking_app_refuses_a_review_project(tmp_path):
    """A folder where decisions were made is a review project, as the review command refuses a
    folder with sign-offs. A folder that only lists candidates opens."""
    root = make_project(tmp_path)
    (root / "candidates.csv").write_text("clip_key\nclip-a\n")
    assert not ok(full_app(root).run()).error
    (root / "review").mkdir()
    (root / "review" / "decisions.csv").write_text("clip_key\n")
    at = ok(full_app(root).run())
    assert any("is a review project: it holds review/decisions.csv" in e.value for e in at.error)


def test_the_page_keeps_full_contrast_on_key_hints_and_a_visible_focus_ring():
    assert ("button:focus-visible {outline: 2px solid #0072b2 !important; outline-offset: 2px "
            "!important;}") in _ui.CSS
    assert "button kbd {opacity: 1 !important;}" in _ui.CSS
    assert "blur()" in _ui.FOCUS_SCRIPT and "checkbox" in _ui.FOCUS_SCRIPT


def test_the_audio_players_and_the_view_are_named_for_a_screen_reader(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    alts = [e.proto.alt for e in at.get("audio")]
    assert len(alts) == 2 and all(a.startswith("Audio ") for a in alts)
    view = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith("chart_key"))
    assert view.proto.alt.startswith("The view: channel 0")


def test_the_view_shades_and_says_the_band_pass_start_up_at_the_clip_start(tmp_path):
    from drosomark.display.view import window_bounds
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    at.number_input(key=f"centre_{KEY_A}").set_value(0.0).run()
    caps = " ".join(c.value for c in ok(at).caption)
    assert "Shaded grey: the first and last" in caps and "does not remove it" in caps
    # The interval panel's first cell starts at nperseg / 2 - hop / 2 = 350 samples in.
    assert "The spectrogram is blank for the first 35.0 ms" in caps
    at.number_input(key=f"centre_{KEY_A}").set_value(10.0).run()
    assert "Shaded grey" not in " ".join(c.value for c in ok(at).caption)
    d = resolve_display(load_config(root / "config.yaml"), 10_000)
    lo, hi = window_bounds(0.0, 0.03125, 200_000, 10_000)
    import altair as alt
    settle = int(np.ceil(d.settling_s * 10_000))
    assert 0 < settle < hi - lo, "premise: the start-up is shorter than the view"
    layers = _ui.edge_layers(lo, hi, 200_000, settle, alt.Scale(), (-1.0, 1.0))
    (shade,) = [pd.DataFrame(next(iter(ly.to_dict()["datasets"].values()))) for ly in layers]
    assert shade[["a", "b"]].values.tolist() == [[lo - 0.5, settle - 0.5]]
    assert _ui.edge_layers(1_000, 1_312, 200_000, settle, alt.Scale(), (-1.0, 1.0)) == []


def test_interval_mode_reads_clarity_on_the_interval_band(tmp_path):
    """A loud 50 Hz hum on channel 1 and a 150 Hz bout on channel 3: on the raw trace the hum
    ranks first, on the interval band the bout does."""
    root = make_project(tmp_path)
    t = np.arange(200_000) / 10_000
    x = 1.87 + 1e-3 * np.random.default_rng(0).standard_normal((200_000, N_CH))
    x[:, 1] += 0.2 * np.sin(2 * np.pi * 50 * t)
    x[:, 3] += 0.01 * np.sin(2 * np.pi * 150 * t) * ((t > 9) & (t < 11))
    write_clip(root / "clips", KEY_A, x.astype(np.float32), 10_000)
    at = ok(full_app(root).run())
    at.number_input(key=f"centre_{KEY_A}").set_value(10.0).run()
    at.button(key="mode_S").click().run()
    vals = [float(re.sub(r"<[^>]+>", "", m.value)) for m in ok(at).markdown
            if m.value.startswith("<div class='clarity'>")]
    assert int(np.argmax(vals)) == 3, vals
    assert any(c.value.startswith("clarity (higher is clearer), 120-190 Hz; Gaussian noise alone ≈")
               for c in at.caption)
    assert mark.clarity_text(4.25) == "4.2" and mark.clarity_text(12.6) == "13"


@pytest.mark.parametrize("fmt", ["npz", "wav", "npy", "h5"])
def test_a_clip_in_any_built_in_format_is_marked_and_saved(tmp_path, clicks, fmt):
    root = make_project(tmp_path, keys=(KEY_A,))
    x = (1.87 + 1e-3 * np.random.default_rng(1).standard_normal((40_000, N_CH))).astype(
        np.float32)
    for p in (root / "clips").iterdir():
        p.unlink()
    clip = root / "clips" / f"{KEY_A}.{fmt}"
    if fmt in ("npz", "wav"):
        write_clip(root / "clips", KEY_A, x, 10_000, fmt)
    elif fmt == "npy":
        np.save(clip, x)
        clip.with_suffix(".json").write_text('{"samplerate": 10000}')
    else:
        import h5py
        with h5py.File(clip, "w") as h:
            h["data"] = x
            h.attrs["samplerate"] = 10_000
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [20_000]})
    ok(at.run())
    assert read_back(root).points["pulse"] == [(20_000, 0)]


def test_a_reader_named_in_the_settings_reaches_the_app(tmp_path, clicks):
    """`readers: [module]` imports a module beside the settings file, which registers a reader
    for `.dat`; the app then lists and opens `.dat` clips."""
    import uuid

    import yaml

    from drosomark.readers import reset_readers
    root = make_project(tmp_path, keys=(KEY_A,))
    for p in (root / "clips").iterdir():
        p.unlink()
    name = f"rig_reader_{uuid.uuid4().hex[:8]}"
    (root / f"{name}.py").write_text(
        "import numpy as np\n"
        "from drosomark.readers import register_reader\n"
        "def _read(path):\n"
        "    return np.load(path, allow_pickle=False), 10000\n"
        "register_reader('.dat', _read)\n")
    with open(root / "clips" / f"{KEY_A}.dat", "wb") as f:
        np.save(f, (1.87 + 1e-3 * np.random.default_rng(2).standard_normal((40_000, N_CH))))
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    cfg["readers"] = [name]
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    try:
        at = ok(full_app(root).run())
        assert at.subheader[0].value == f"clip 1 of 1 · {KEY_A}"
        at.button(key="mode_P").click().run()
        clicks.append({"pick_w": [20_000]})
        ok(at.run())
        assert read_back(root).points["pulse"] == [(20_000, 0)]
    finally:
        reset_readers()


def test_a_reader_module_that_cannot_be_imported_is_refused_by_name(tmp_path):
    import yaml
    root = make_project(tmp_path)
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    cfg["readers"] = ["no_such_reader_module"]
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    at = ok(full_app(root).run())
    assert any("'no_such_reader_module' listed under `readers` could not be imported" in e.value
               for e in at.error)


def test_a_clip_changed_after_its_sign_off_asks_to_be_signed_off_again(tmp_path):
    root = _with_points(tmp_path, [1.0])
    at = ok(full_app(root).run())
    at.session_state["strip_seen"] = {KEY_A: {k: np.ones(200_000, dtype=bool)
                                              for k in ("pulse", "sine")}}
    for name in ("pulse", "sine"):
        at.checkbox(key=f"done_{name}_{KEY_A}").check().run()
    ok(at.button(key="sign_off").click().run())
    assert any(s.value.startswith("Signed off") for s in at.sidebar.success)
    marks_file(root).write_text(HEADER + "pulse,1.0,1.0,0\npulse,2.0,2.0,0\n")
    at.button(key="reload").click().run()
    ok(at)
    assert any("changed since you signed it off" in w.value for w in at.warning)
    assert not any(s.value.startswith("Signed off") for s in at.sidebar.success)
    assert "sign_off" in {b.key for b in at.sidebar.button}


def test_a_sign_off_with_no_hash_says_a_change_cannot_be_told(tmp_path):
    root = make_project(tmp_path)
    ledger_row(root, KEY_A)
    at = ok(full_app(root).run())
    assert any("holds no hash of the marks file" in c.value for c in at.sidebar.caption)


def test_delete_nearest_treats_a_click_inside_an_interval_as_distance_zero():
    schema = load_config().schema
    m = mk.Marks(fs=10_000, schema=schema, n_channels=2,
                 intervals={"sine": [(100, 1000, 0), (1100, 1200, 0)]})
    assert mark.nearest_mark(schema, m, "sine", 900, 0, 5000) == ("sine", (100, 1000, 0))


def test_the_page_style_rings_a_focused_tick_or_choice_and_clears_the_header():
    """Streamlit hides a tick's input, so the ring sits on its label; the header is shorter than
    the top padding, so it never covers the clip heading (checked in a browser at 1366 x 657:
    header ends at 36 px, heading starts at 58 px)."""
    css = _ui.CSS
    for kind in ("checkbox", "radio"):
        assert f"label:has(input[type='{kind}']:focus-visible)" in css
    assert f"outline: 2px solid {_ui.FOCUS_COLOUR}" in css
    header = float(re.search(r"stHeader'\] \{height: ([\d.]+)rem", css).group(1))
    top = float(re.search(r"\{padding: ([\d.]+)rem", css).group(1))
    assert header < top


def test_the_focus_script_stops_alt_shortcuts_only_while_typing_and_untabs_chart_toolbars():
    js = _ui.FOCUS_SCRIPT
    assert 'w.addEventListener("keydown"' in js and "}, true);" in js, "capture phase, on window"
    assert "e.altKey && isTyping(" in js and "e.stopPropagation()" in js
    assert "e.preventDefault()" not in js, "the typed character must still land in the box"
    assert "stElementToolbar" in js and 'setAttribute("tabindex", "-1")' in js


def test_a_new_clip_scrolls_the_page_to_the_top_and_the_same_clip_does_not():
    js = _ui.TOP_SCRIPT % '"k1"'
    assert "w.__drosomarkClip === key" in js and "scrollTop = 0" in js
