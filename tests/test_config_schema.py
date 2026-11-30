"""Settings load over the packaged defaults, refuse what they cannot use, and name the classes."""
from pathlib import Path

import pytest

from drosomark.config import load_config
from drosomark.schema import LabelClass, LabelSchema


def write(tmp_path, text):
    p = tmp_path / "project.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_the_defaults_reproduce_the_reference_rig_settings():
    """The packaged defaults hold the reference rig's marking and audit values."""
    cfg = load_config()
    assert cfg.schema.names == ("pulse", "sine")
    assert cfg.schema.get("pulse").kind == "point" and cfg.schema.get("pulse").span_s == 0.03125
    assert cfg.schema.get("sine").kind == "interval" and cfg.schema.get("sine").span_s == 0.125
    assert cfg["marking"]["duplicate_warn_ms"] == 5.0
    assert cfg["display"]["point_band_hz"] == [100.0, 600.0]
    assert cfg["display"]["spectrogram"]["interval"]["window_s"] == 0.08
    assert cfg["display"]["spectrogram"]["point"]["window_s"] == 0.0256
    assert cfg["display"]["pad_s"] == 0.2
    assert cfg["audit"]["conf"] == 0.99 and cfg["audit"]["tolerance"] == 0.05
    assert cfg["audit"]["min_audited"] == 90 and cfg["audit"]["n_boot"] == 5000
    assert cfg.n_channels is None   # read from each clip, never assumed


def test_a_project_file_overrides_only_what_it_names(tmp_path):
    cfg = load_config(write(tmp_path, "channels: {count: 4}\nmarking: {duplicate_warn_ms: 3.0}\n"))
    assert cfg.n_channels == 4
    assert cfg["marking"]["duplicate_warn_ms"] == 3.0
    assert cfg["marking"]["context_strip_s"] == 1.0    # untouched default kept


def test_a_misspelt_setting_is_refused_not_ignored(tmp_path):
    with pytest.raises(KeyError, match="duplicate_warn_msec"):
        load_config(write(tmp_path, "marking: {duplicate_warn_msec: 3.0}\n"))


def test_a_misspelt_section_is_refused(tmp_path):
    with pytest.raises(KeyError, match="auditt"):
        load_config(write(tmp_path, "auditt: {conf: 0.9}\n"))


@pytest.mark.parametrize("text, match", [
    ("channels: {count: 0}\n", "positive whole number"),
    ("channels: {count: 2.5}\n", "positive whole number"),
    ("channels: {count: 2, names: [a, b, c]}\n", "3 names for 2 channels"),
    ("channels: {names: [a, a]}\n", "unique"),
    ("display: {point_band_hz: [600, 100]}\n", "low < high"),
    ("assignment: {rule: 'prefix:0'}\n", "prefix:N"),
    ("assignment: {rule: 'prefix:100'}\n", "coverage_annotator"),
    ("audit: {conf: 1.0}\n", "strictly between"),
    ("audit: {min_audited: 0}\n", "positive whole number"),
])
def test_values_the_tools_cannot_use_are_refused(tmp_path, text, match):
    with pytest.raises((ValueError, TypeError), match=match):
        load_config(write(tmp_path, text))


def test_a_project_can_define_its_own_classes(tmp_path):
    text = ("classes:\n"
            "  - {name: click, kind: point, hotkey: C, span_s: 0.01, colour: '#000000'}\n"
            "  - {name: buzz, kind: interval, hotkey: Z, span_s: 0.5, colour: '#111111'}\n"
            "  - {name: hum, kind: interval, hotkey: H, span_s: 0.5, colour: '#222222'}\n")
    s = load_config(write(tmp_path, text)).schema
    assert s.names == ("click", "buzz", "hum")
    assert [c.name for c in s.points] == ["click"]
    assert [c.name for c in s.intervals] == ["buzz", "hum"]


@pytest.mark.parametrize("kwargs, match", [
    ({"name": "Pulse"}, "lower case"),
    ({"name": "a b"}, "lower case"),
    ({"kind": "event"}, "point' or 'interval"),
    ({"hotkey": "PP"}, "one letter"),
    ({"hotkey": "1"}, "one letter"),
    ({"span_s": 0.0}, "positive"),
])
def test_a_class_that_could_not_be_written_or_used_is_refused(kwargs, match):
    base = {"name": "pulse", "kind": "point", "hotkey": "P", "span_s": 0.03, "colour": "#d62728"}
    with pytest.raises(ValueError, match=match):
        LabelClass(**{**base, **kwargs})


def test_duplicate_names_or_hotkeys_are_refused():
    a = LabelClass("pulse", "point", "P", 0.03, "#000")
    with pytest.raises(ValueError, match="names must be unique"):
        LabelSchema((a, LabelClass("pulse", "interval", "Q", 0.1, "#111")))
    with pytest.raises(ValueError, match="hotkeys must be unique"):
        LabelSchema((a, LabelClass("sine", "interval", "p", 0.1, "#111")))


def test_an_unknown_class_names_the_ones_that_exist():
    with pytest.raises(KeyError, match="pulse"):
        load_config().schema.get("song")


@pytest.mark.parametrize("text, match", [
    ("audit: {seed: 1.5}\n", "audit.seed must be a whole number"),
    ("audit: {review_seed: '42'}\n", "audit.review_seed must be a whole number"),
    ("audit: {seed: true}\n", "audit.seed must be a whole number"),
    ("marking: {duplicate_warn_ms: 0}\n", "duplicate_warn_ms must be a positive"),
    ("marking: {duplicate_warn_ms: -5}\n", "duplicate_warn_ms must be a positive"),
    ("marking: {clarity_tail_frac: 0}\n", "clarity_tail_frac must lie in"),
    ("marking: {clarity_tail_frac: 1.0}\n", "clarity_tail_frac must lie in"),
    ("marking: {clarity_min_count: 0}\n", "clarity_min_count must be a positive"),
    ("marking: {clarity_min_count: 2.5}\n", "clarity_min_count must be a positive"),
    ("assignment: {rule: 'prefix:3', coverage_annotator: 'a 1'}\n", "coverage_annotator"),
    ("assignment: {coverage_annotator: 'a/1'}\n", "coverage_annotator.*path separator"),
    ("assignment: {annotators: [a1, a1]}\n", "unique"),
    ("assignment: {annotators: ['a:1']}\n", "Windows"),
    ("assignment: {annotators: [a1], coverage_annotator: a2}\n", "not in"),
    ("assignment: {annotators: [a1], person_of: {a9: a1}}\n", "not in"),
    ("assignment: {person_of: {a1: ''}}\n", "must name a person"),
    ("assignment: {person_of: [a1]}\n", "must be a mapping"),
    ("display: null\n", "`display` must be a mapping"),
    ("audit: 5\n", "`audit` must be a mapping"),
    ("display: {spectrogram: null}\n", "`display.spectrogram` must be a mapping"),
    ("mains_fundamental_hz: 0\n", "mains_fundamental_hz must be a positive"),
    ("mains_fundamental_hz: fifty\n", "mains_fundamental_hz must be a positive"),
    ("audit: {blind_columns: genotype}\n", "blind_columns"),
    ("audit: {blind_columns: [genotype, '']}\n", "blind_columns"),
    ("display: {pad_s: 0}\n", "pad_s"),
    ("display: {playhead: 'yes'}\n", "display.playhead must be true or false"),
    ("display: {axis_ticks_hz: []}\n", "axis_ticks_hz"),
    ("display: {spectrogram: {point: {overlap_frac: 1.0}}}\n", "overlap_frac"),
    ("display: {spectrogram: {interval: {fmin_hz: 300}}}\n", "low < high"),
])
def test_further_values_the_tools_cannot_use_are_refused(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("text", ["- a\n- b\n", "just text\n"])
def test_a_project_file_that_is_not_a_mapping_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="mapping of settings at the top level"):
        load_config(write(tmp_path, text))


def test_a_roster_and_the_person_behind_each_id_load(tmp_path):
    cfg = load_config(write(tmp_path, "assignment: {annotators: [a1, a1_pass2, a2], "
                                      "person_of: {a1_pass2: a1}}\n"))
    assert cfg["assignment"]["annotators"] == ["a1", "a1_pass2", "a2"]
    assert cfg["assignment"]["person_of"] == {"a1_pass2": "a1"}
    assert load_config()["assignment"]["annotators"] == []


def test_the_default_audit_size_is_the_first_rung_of_the_ladder():
    from drosomark.stats.bounds import audit_ladder
    a = load_config()["audit"]
    assert audit_ladder(0.05, 0.99)[0] == 90 == a["min_audited"]
    assert audit_ladder(a["tolerance"], a["conf"])[0] == a["min_audited"]


def test_min_audited_raises_the_first_checkpoint_and_never_lowers_it(tmp_path, recwarn):
    from drosomark.protocol.review.audit import audit_checkpoints
    from drosomark.stats.bounds import checkpoints
    base = checkpoints(0.05, 0.995)
    assert audit_checkpoints(load_config()) == base == [125, 162, 193]
    assert audit_checkpoints(load_config(write(tmp_path, "audit: {min_audited: 3}\n"))) == base
    high = audit_checkpoints(load_config(write(tmp_path, "audit: {min_audited: 150}\n")))
    assert high == [150, 155, 192], high
    assert not [w for w in recwarn if "min_audited" in str(w.message)]


def test_a_class_name_may_have_32_characters_but_not_33():
    ok = "p" + "x" * 31
    assert LabelClass(ok, "point", "P", 0.03, "#000").name == ok
    with pytest.raises(ValueError, match="lower case"):
        LabelClass(ok + "x", "point", "P", 0.03, "#000")


# ------------------------------------------------------------------- a key written twice

@pytest.mark.parametrize("text, key, lines", [
    ("channels:\n  count: 4\nmains_fundamental_hz: 60\nchannels:\n  count: 2\n", "channels",
     (1, 4)),
    ("review:\n  min_decision_gap_s: 1.0\n  click_tolerance_s: 0.002\n  min_decision_gap_s: 2\n",
     "min_decision_gap_s", (2, 4)),
    ("channels: {count: 4, count: 2}\n", "count", (1, 1)),
])
def test_a_key_written_twice_is_refused_with_the_key_and_both_lines(tmp_path, text, key, lines):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match=rf"the key '{key}' appears twice in one section, at line "
                                         rf"{lines[0]} and line {lines[1]}"):
        load_config(p)


def test_the_cli_says_which_key_is_written_twice(tmp_path, capsys):
    from drosomark import cli

    p = tmp_path / "c.yaml"
    p.write_text("channels:\n  count: 4\nchannels:\n  names: [a, b, c, d]\n")
    assert cli.main(["check-config", str(p)]) == cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "'channels' appears twice" in err and "line 1 and line 3" in err and str(p) in err


def test_the_same_key_in_two_sections_and_a_merge_key_override_are_fine(tmp_path):
    from drosomark.config import safe_load_unique

    assert safe_load_unique("a: {x: 1}\nb: {x: 2}\n") == {"a": {"x": 1}, "b": {"x": 2}}
    assert safe_load_unique("base: &b {x: 1}\nd:\n  <<: *b\n  x: 2\n")["d"] == {"x": 2}


def test_every_bundled_settings_file_loads_with_the_strict_loader(tmp_path):
    from drosomark import cli

    repo = Path(__file__).resolve().parents[1]
    found = (sorted(repo.glob("src/drosomark/examples/*/config.yaml"))
             + sorted(repo.glob("configs/*.yaml")))
    assert len(found) >= 3
    for f in found:
        load_config(f)
    load_config()
    for review in ([], ["--review"]):
        d = tmp_path / f"p{len(review)}"
        assert cli.main(["init", str(d), "--annotators", "a1,a2", *review]) == 0
        load_config(d / "config.yaml")
