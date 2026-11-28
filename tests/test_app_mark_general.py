"""The marking app on other rigs and schemas, and what it tells the person using it."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from test_app_mark import (  # noqa: E402
    KEY_A,
    KEY_B,
    N,
    full_app,
    labels,
    make_project,
    marks_file,
    ok,
    read_ledger,
)

from drosomark.apps import mark  # noqa: E402
from drosomark.config import load_config  # noqa: E402
from drosomark.protocol import marks as mk  # noqa: E402

THREE = [{"name": "tick", "kind": "point", "hotkey": "T", "span_s": 0.03125, "colour": "#d62728"},
         {"name": "hum", "kind": "interval", "hotkey": "H", "span_s": 0.125, "colour": "#2ca02c"},
         {"name": "buzz", "kind": "interval", "hotkey": "Z", "span_s": 0.25,
          "colour": "#9467bd"}]
EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "drosomark" / "examples"


def _status(at) -> str:
    lines = [m.value for m in at.markdown if "class='status'" in m.value]
    assert len(lines) == 1, lines
    return lines[0]


# =============================================================== other rigs and schemas

def test_a_four_channel_44k_clip_with_three_classes_works_end_to_end(tmp_path, clicks):
    fs = 44_100
    root = make_project(tmp_path, n_ch=4, fs=fs, n=2 * fs, settings={"classes": THREE})
    at = ok(full_app(root).run())
    assert [at.button(key=f"ch_{k}").label for k in range(4)] == [f"channel {k}" for k in range(4)]
    assert {"mode_N", "mode_T", "mode_H", "mode_Z"} <= {b.key for b in at.button}
    at.button(key="ch_2").click().run()
    at.button(key="mode_T").click().run()
    assert "Mark tick" in _status(ok(at)) and "a tick on channel 2" in _status(at)
    clicks.append({"pick_w": [44_000]})
    ok(at.run())
    at.button(key="mode_H").click().run()
    clicks.append({"pick_w": [44_100]})
    ok(at.run())
    ok(at.run())                     # the status line is drawn before the chart takes the click
    assert "ends the hum started at" in _status(at)
    clicks.append({"pick_p": [44_500]})
    ok(at.run())
    at.button(key="mode_Z").click().run()
    clicks += [{"pick_w": [50_000]}, {"pick_w": [49_000]}]
    ok(at.run())
    ok(at.run())
    m = mk.read_marks(marks_file(root), fs, load_config(root / "config.yaml").schema, 4)
    assert m.points == {"tick": [(44_000, 2)]}
    assert m.intervals == {"hum": [(44_100, 44_500, 2)], "buzz": [(49_000, 50_000, 2)]}
    at.session_state["strip_seen"] = {KEY_A: {"tick": np.ones(2 * fs, dtype=bool)}}
    for name in ("tick", "hum", "buzz"):
        at.checkbox(key=f"done_{name}_{KEY_A}").check().run()
    ok(at.button(key="sign_off").click().run())
    led = read_ledger(root)
    assert list(led["clip_key"]) == [KEY_A] and led["classes"].iloc[0] == "tick|hum|buzz"


def test_a_sixteen_channel_clip_uses_a_selector_and_its_channel_is_stored(tmp_path, clicks):
    root = make_project(tmp_path, n_ch=16, n=40_000)
    at = ok(full_app(root).run())
    assert not [b for b in at.button if str(b.key).startswith("ch_")]
    sel = at.selectbox(key="channel_select")
    assert len(sel.options) == 16
    sel.set_value(12).run()
    assert ok(at).session_state["channel"] == 12
    at.button(key="mode_P").click().run()
    assert "channel 12" in _status(ok(at))
    clicks.append({"pick_w": [20_000]})
    ok(at.run())
    m = mk.read_marks(marks_file(root), 10_000, load_config(root / "config.yaml").schema, 16)
    assert m.points["pulse"] == [(20_000, 12)]
    assert not [r for r in mark.key_rows(load_config().schema, 16) if r[0].startswith("0-")]


def test_an_interval_only_schema_has_no_point_panel_and_its_strip_is_counted(tmp_path):
    only = [{"name": "buzz", "kind": "interval", "hotkey": "Z", "span_s": 0.125,
             "colour": "#9467bd"}]
    root = make_project(tmp_path, settings={"classes": only, "survey": {"band_passed": False}})
    at = ok(full_app(root).run())
    at.button(key="mode_Z").click().run()
    chart = next(e for e in at.get("vega_lite_chart") if str(e.key).startswith(f"mark_{KEY_A}_Z"))
    spec = json.loads(chart.proto.spec)
    specs = [json.loads(e.proto.spec) for e in at.get("vega_lite_chart")
             if not str(e.key).startswith("strip_")]
    panels = [p for p in specs if p.get("layer") and isinstance(p["layer"][0]["mark"], dict)
              and p["layer"][0]["encoding"].get("color", {}).get("scale", {}).get("scheme")
              == "magma"]
    assert len(panels) == 1, "the interval panel only"
    assert [p["layer"][0]["encoding"]["y"]["axis"]["title"] for p in panels] == ["buzz Hz"]
    params = [p["name"] for p in spec.get("params", [])]
    params += [p["name"] for lay in spec["layer"] for p in lay.get("params", [])]
    assert "pick_p" not in params and "pick_w" in params
    assert [c for c in at.caption if "band-passed 120-190 Hz" in c.value], \
        "an interval pass draws the interval band"
    assert [c for c in at.sidebar.caption if "In 'Mark buzz' the strip has shown" in c.value]
    assert "on the waveform or the point spectrogram" not in _status(at)
    at.session_state["strip_seen"] = {KEY_A: {"buzz": np.ones(N, dtype=bool)}}
    at.checkbox(key=f"done_buzz_{KEY_A}").check().run()
    ok(at.button(key="sign_off").click().run())
    assert list(read_ledger(root)["classes"]) == ["buzz"]


def _clarity(at) -> list[str]:
    return [m.value for m in at.markdown if m.value.startswith("<div class='clarity'>")]


def test_a_folder_of_wav_clips_works(tmp_path, clicks):
    root = make_project(tmp_path, fmt="wav", n_ch=2, fs=22_050, n=22_050)
    at = ok(full_app(root).run())
    assert at.subheader[0].value == f"clip 1 of 2 · {KEY_A}"
    assert len(_clarity(at)) == 2 and "flat" not in "".join(_clarity(at))
    at.button(key="ch_1").click().run()
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [11_000]})
    ok(at.run())
    m = mk.read_marks(marks_file(root), 22_050, load_config(root / "config.yaml").schema, 2)
    assert m.points["pulse"] == [(11_000, 1)]
    at.button(key="mode_S").click().run()
    ok(at)


def test_a_250_khz_clip_renders_in_every_mode_in_reasonable_time(tmp_path, clicks):
    root = make_project(tmp_path, n_ch=4, fs=250_000, n=500_000)
    at = full_app(root, timeout=120)
    t0 = time.monotonic()
    ok(at.run())
    assert len(_clarity(at)) == 4
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [250_001]})
    ok(at.run())
    m = mk.read_marks(marks_file(root), 250_000, load_config(root / "config.yaml").schema, 4)
    assert m.points["pulse"] == [(250_001, 0)]
    for key in ("mode_P", "mode_S", "mode_N"):
        at.button(key=key).click().run()
        ok(at)
    again = time.monotonic()
    at.button(key="step_fwd").click().run()
    ok(at)
    assert time.monotonic() - again < 15, "a step at 250 kHz should not redo the whole-clip work"
    assert time.monotonic() - t0 < 120


# =============================================================== the practice set

def test_the_example_practice_set_is_synthetic_complete_and_renders(tmp_path):
    out = tmp_path / "practice"
    subprocess.run([sys.executable, str(EXAMPLES / "make_practice.py"), str(out)], check=True,
                   capture_output=True)
    assert (out / mark.PRACTICE_MARKER).is_file()
    queue = pd.read_csv(out / "annotation_queue.csv")
    answers = pd.read_csv(out / "answers.csv")
    assert set(answers["clip_key"]) <= set(queue["clip_key"])
    assert {p.stem for p in (out / "clips").glob("*.wav")} == set(queue["clip_key"])
    assert set(answers["name"]) == {"pulse", "sine"}
    at = ok(full_app(out, annotator="trainee").run())
    assert not at.error and at.subheader[0].value.startswith("clip 1 of 3")
    assert any("practice set" in i.value for i in at.info)
    assert "Package my work" not in labels(at)
    at.button(key="dismiss_welcome").click().run()
    assert not any("practice set" in i.value for i in ok(at).info)
    # The answers are where the song is: each pulse answer sits on the loudest channel.
    from drosomark.readers import load_clip
    first = answers[(answers["clip_key"] == queue["clip_key"][0]) & (answers["name"] == "pulse")]
    x, fs = load_clip(out / "clips" / f"{queue['clip_key'][0]}.wav")
    n = round(first["start_seconds"].iloc[0] * fs)
    assert int(np.argmax(np.abs(x[n - 5:n + 5]).max(axis=0))) == int(first["channel"].iloc[0])


def test_the_shipped_practice_set_matches_its_generator(tmp_path):
    shipped = EXAMPLES / "practice"
    if not shipped.is_dir():
        pytest.skip("no generated practice set in the package")
    out = tmp_path / "practice"
    subprocess.run([sys.executable, str(EXAMPLES / "make_practice.py"), str(out)], check=True,
                   capture_output=True)
    for f in ("annotation_queue.csv", "answers.csv", "config.yaml", "convention.md",
              mark.PRACTICE_MARKER, *(f"clips/{p.name}" for p in (out / "clips").iterdir())):
        assert (shipped / f).read_bytes() == (out / f).read_bytes(), f


# =============================================================== launching

def _refusal(at) -> str:
    ok(at)
    errors = [e.value for e in at.error]
    assert len(errors) == 1 and errors[0].startswith("This tool will not start"), errors
    assert not [b for b in at.button], "nothing to click on a refusal page"
    return errors[0]


def test_a_wrong_folder_annotator_or_argument_gives_one_page_saying_what_to_fix(tmp_path):
    root = make_project(tmp_path)
    assert "--dir" in _refusal(full_app(tmp_path / "nowhere").run())
    msg = _refusal(full_app(root, annotator="a9").run())
    assert "not in assignment.annotators" in msg and "--annotator" in msg
    msg = _refusal(full_app(root, annotator="a 2").run())
    assert "whitespace" in msg
    w = tmp_path / "noargs.py"
    w.write_text("from drosomark.apps.mark import main\nmain(['--annotator', 'a2'])\n")
    from streamlit.testing.v1 import AppTest
    assert "--dir" in _refusal(AppTest.from_file(str(w), default_timeout=30).run())


def test_a_folder_with_no_clips_or_two_files_for_one_clip_is_refused(tmp_path):
    root = make_project(tmp_path)
    (root / "clips" / f"{KEY_A}.wav").write_bytes(b"")
    assert "two files" in _refusal(full_app(root).run())
    root2 = make_project(tmp_path, name="p2")
    for f in (root2 / "clips").iterdir():
        f.unlink()
    assert "holds no clip file" in _refusal(full_app(root2).run())


def test_hidden_files_in_the_clip_folder_are_skipped(tmp_path):
    root = make_project(tmp_path)
    (root / "clips" / f"._{KEY_A}.npz").write_bytes(b"metadata")
    at = ok(full_app(root).run())
    assert not at.error, [e.value for e in at.error]
    assert at.subheader[0].value == f"clip 1 of 2 · {KEY_A}"
    assert "mode_P" in {b.key for b in at.button}


@pytest.mark.parametrize("key, why", [("U", "undo"), ("N", "Move view"), ("C", "cache"),
                                      ("R", "rerunning")])
def test_a_class_hotkey_the_app_keeps_is_refused_at_launch(tmp_path, key, why):
    classes = [{"name": "pulse", "kind": "point", "hotkey": key, "span_s": 0.03125,
                "colour": "#d62728"}]
    msg = _refusal(full_app(make_project(tmp_path, settings={"classes": classes})).run())
    assert f"hotkey {key}" in msg and why in msg


def test_without_config_the_folders_config_yaml_is_used_and_config_overrides_it(tmp_path):
    root = make_project(tmp_path, settings={"channels": {"names": [f"mic {k}" for k in
                                                                   range(9)]}})
    at = ok(full_app(root).run())
    assert at.button(key="ch_4").label == "mic 4"
    other = tmp_path / "other.yaml"
    other.write_text("assignment: {annotators: [a2]}\nconvention: {path: "
                     f"{root / 'convention.md'}}}\n")
    at = ok(full_app(root, extra=("--config", str(other))).run())
    assert at.button(key="ch_4").label == "channel 4"
    msg = _refusal(full_app(root, extra=("--config", str(tmp_path / "missing.yaml"))).run())
    assert "missing.yaml" in msg


def test_a_clip_whose_display_settings_cannot_work_at_its_rate_says_which_setting(tmp_path):
    root = make_project(tmp_path, fs=1_000, n=10_000)
    at = ok(full_app(root).run())
    assert any("cannot be shown" in e.value and "Nyquist" in e.value for e in at.error)


# =============================================================== orientation and help

def test_the_status_line_always_says_what_the_next_click_does(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    assert "A click moves the view. Nothing is marked." in _status(at)
    at.button(key="ch_5").click().run()
    at.button(key="mode_P").click().run()
    assert "a pulse on channel 5" in _status(ok(at))
    at.button(key="mode_S").click().run()
    assert "starts a sine on channel 5" in _status(ok(at))
    at.session_state[f"pending_{KEY_A}"] = {"n": 30_000, "channel": 2, "cls": "sine"}
    assert "ends the sine started at 3.0000 s on channel 2" in _status(ok(at.run()))
    at.button(key="mode_N").click().run()
    assert "X cancels it" in _status(ok(at))


def test_the_header_is_one_line_and_the_rest_is_said_where_it_is_used(tmp_path):
    """The header names the clip only, so the view starts high: the progress is in the sidebar,
    the mode and channel in the status line, the view width beside the zoom and the counts in
    the steps."""
    at = ok(full_app(make_project(tmp_path)).run())
    at.button(key="mode_P").click().run()
    assert [s.value for s in ok(at).main.subheader] == [f"clip 1 of 2 · {KEY_A}"]
    assert not [c for c in at.main.caption if c.value.startswith("signed off")]
    assert any("signed off 0 of 2" in m.value for m in at.sidebar.markdown)
    assert "Mark pulse: A click marks a pulse on channel 0" in _status(at)
    assert "View fixed at 31.25 ms while marking pulse." in [c.value for c in at.sidebar.caption]
    steps = next(m.value for m in at.sidebar.markdown if m.value.startswith("**Steps:**"))
    assert "mark every pulse (0 so far)" in steps and "○ sign off" in steps


def test_the_help_panel_lists_every_key_a_button_binds_and_nothing_else(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    at.radio(key="span").set_value(0.25).run()
    bound = {b.proto.shortcut.lower() for b in at.button if b.proto.shortcut}
    help_md = next(m.value for m in at.sidebar.markdown if m.value.startswith("| key |"))
    listed = {row.split("|")[1].strip().lower() for row in help_md.splitlines()[2:]}
    digits = {str(k) for k in range(9)}
    assert bound - digits == listed - {"0-8"}, (bound, listed)
    assert "0-8" in listed and digits <= bound


def test_the_sign_off_button_says_what_is_still_missing(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    why = [c.value for c in at.sidebar.caption if c.value.startswith("To sign off")]
    assert why == ["To sign off: tick 'I have checked the whole clip' for pulse, sine."]
    at.checkbox(key=f"done_pulse_{KEY_A}").check().run()
    at.session_state[f"pending_{KEY_A}"] = {"n": 30_000, "channel": 2, "cls": "sine"}
    why = [c.value for c in ok(at.run()).sidebar.caption if c.value.startswith("To sign off")]
    assert why == ["To sign off: tick 'I have checked the whole clip' for sine; end or cancel the "
                   "started sine."]


def test_the_checklist_ticks_each_step_as_it_is_met(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())

    def steps() -> str:
        return next(m.value for m in at.sidebar.markdown if m.value.startswith("**Steps:**"))
    assert "○ look over the whole clip" in steps(), "opening the clip is not looking it over"
    assert "○ sign off" in steps()
    at.button(key="narrower").click().run()
    assert "○ look over the whole clip" in steps(), "a 1 s view has not shown the 20 s clip"
    at.button(key="wider").click().run()
    assert "✓ look over the whole clip" in steps()
    at.checkbox(key=f"done_sine_{KEY_A}").check().run()
    assert "✓ mark every sine (0 so far), then tick its box" in steps()
    at.checkbox(key=f"done_sine_{KEY_A}").uncheck().run()
    assert "○ mark every sine (0 so far), then tick its box" in steps()
    assert "○ page the pulse strip through the clip (0%)" in steps()


def test_the_checklist_is_in_the_sidebar_under_the_sign_off_and_the_status_leads_the_page(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    main = [m.value for m in at.main.markdown]
    assert "class='status'" in main[1 if main[0].startswith("<style>") else 0]
    assert not [m for m in main if m.startswith("**Steps:**")]
    side = [m.value for m in at.sidebar.markdown]
    steps = next(i for i, v in enumerate(side) if v.startswith("**Steps:**"))
    sign = next(i for i, v in enumerate(side) if v == "**Sign off**")
    assert sign < steps


def test_every_mark_class_is_drawn_with_its_own_colour_and_a_second_cue(tmp_path):
    schema = load_config(make_project(tmp_path, settings={"classes": THREE}) /
                         "config.yaml").schema
    m = mk.Marks(fs=10_000, schema=schema, n_channels=2)
    m.add_point("tick", 100, 0)
    m.add_interval("hum", 200, 300, 0)
    m.add_interval("buzz", 400, 500, 0)
    layers = [c.to_dict()["mark"] for c in mark._own_marks(schema, m, 0, 1_000, 10_000, None)]
    rules = {(d["color"], tuple(d.get("strokeDash", []))) for d in layers
             if d["type"] == "rule"}
    assert rules == {("#d62728", ()), ("#2ca02c", ()), ("#9467bd", (8, 4))}
    assert {d["color"] for d in layers if d["type"] == "rect"} == {"#2ca02c", "#9467bd"}
    legend = mark._legend(schema)
    assert "tick: solid line" in legend and "hum: shaded band with solid edges" in legend
    assert "buzz: shaded band with long dashes edges" in legend


def test_a_save_is_confirmed_and_a_refusal_says_what_to_do(tmp_path, clicks):
    root = make_project(tmp_path)
    at = ok(full_app(root).run())
    at.button(key="mode_P").click().run()
    clicks.append({"pick_w": [100_000]})
    ok(at.run())
    ok(at.run())
    assert any(t.value.startswith("Saved: pulse at 10.0000 s on channel 0") for t in at.toast)
    marks_file(root).write_text("name,start_seconds,stop_seconds,channel\n")
    clicks.append({"pick_w": [100_010]})
    ok(at.run())
    ok(at.run())
    err = [e.value for e in at.error if "changed elsewhere" in e.value]
    assert err and "Reload this clip from its file" in err[0]


def test_wider_and_narrower_change_the_view_in_move_view_only(tmp_path):
    at = ok(full_app(make_project(tmp_path)).run())
    spans = load_config()["marking"]["spans_s"]
    at.button(key="narrower").click().run()
    assert ok(at).radio(key="span").value == spans[1]
    at.button(key="wider").click().run()
    at.button(key="wider").click().run()
    assert ok(at).radio(key="span").value == spans[0]
    at.button(key="mode_P").click().run()
    assert "wider" not in {b.key for b in ok(at).button}


def test_the_next_unsigned_key_skips_signed_clips(tmp_path):
    root = make_project(tmp_path, keys=(KEY_A, KEY_B, "clip-c"))
    from test_app_mark import write_ledger
    write_ledger(root, [{"clip_key": KEY_B, "annotator": "a2"}])
    at = ok(full_app(root).run())
    assert at.button(key="next_unsigned").proto.shortcut.lower() == "alt+end"
    at.button(key="next_unsigned").click().run()
    assert ok(at).subheader[0].value == "clip 3 of 3 · clip-c"


@pytest.mark.parametrize("letter", ["N", "C", "Z", "D"])
def test_check_config_refuses_a_hotkey_an_app_refuses(tmp_path, letter, capsys):
    """One check for both apps and the command line, which refuses a key either app keeps: N and
    D are the marking app's, Z the review app's, C Streamlit's. A free letter passes."""
    from drosomark.apps import review
    from drosomark.cli import main as cli_main
    from drosomark.schema import LabelSchema
    cfg = tmp_path / "config.yaml"
    cfg.write_text("classes:\n  - {name: pulse, kind: point, hotkey: " + letter
                   + ", span_s: 0.03125, colour: '#d55e00'}\n")
    assert cli_main(["check-config", str(cfg)]) != 0
    assert f"hotkey {letter}" in capsys.readouterr().err
    schema = LabelSchema.from_config(load_config()["classes"])
    for app in (mark, review):
        app.check_hotkeys(schema)  # the default P and S are free
    cfg.write_text(cfg.read_text().replace(f"hotkey: {letter}", "hotkey: Q"))
    assert cli_main(["check-config", str(cfg)]) == 0
