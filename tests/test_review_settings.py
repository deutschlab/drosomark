"""The review settings: their defaults, and the values refused before the app could use them."""
from __future__ import annotations

import pytest

from drosomark.config import default_config_text, load_config


def write(tmp_path, text):
    p = tmp_path / "project.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_the_review_defaults_are_documented_beside_each_setting():
    r = load_config()["review"]
    assert r["click_tolerance_s"] == 0.002 and r["edge_grab_frac"] == 0.04
    assert r["click_max_view_s"] == 0.25 and r["sweep_max_view_s"] == 0.5
    assert r["snap_point_s"] == 0.0 and r["exclusive_classes"] is True
    assert r["unmarked_pointer"]["enabled"] is False
    assert load_config()["audit"]["bucket_column"] is None
    text = default_config_text()
    for key in ("click_tolerance_s", "edge_grab_frac", "click_max_view_s", "sweep_max_view_s",
                "snap_point_s", "exclusive_classes", "prominence_window_s",
                "prominence_floor_percentile", "break_reminder_min", "note_column",
                "unmarked_pointer", "bucket_column", "floor_mult", "point_pad_s"):
        line = next(ln for ln in text.splitlines() if ln.strip().startswith(f"{key}:"))
        assert "#" in line or key in ("unmarked_pointer",), f"{key} has no comment"


@pytest.mark.parametrize("text, match", [
    ("review: {click_tolerance_s: 0}\n", "review.click_tolerance_s must be a positive"),
    ("review: {edge_grab_frac: 0.5}\n", "edge_grab_frac must lie in"),
    ("review: {click_max_view_s: -1}\n", "click_max_view_s"),
    ("review: {sweep_max_view_s: 0}\n", "sweep_max_view_s"),
    ("review: {snap_point_s: -0.1}\n", "snap_point_s must be a number >= 0"),
    ("review: {exclusive_classes: 'yes'}\n", "exclusive_classes must be true or false"),
    ("review: {prominence_window_s: 0}\n", "prominence_window_s"),
    ("review: {prominence_floor_percentile: 0}\n", "percentile in"),
    ("review: {break_reminder_min: -5}\n", "break_reminder_min"),
    ("review: {note_column: ''}\n", "note_column must be a column name"),
    ("review: {unmarked_pointer: {enabled: 1}}\n", "unmarked_pointer.enabled must be true"),
    ("review: {unmarked_pointer: {floor_mult: 0}}\n", "unmarked_pointer.floor_mult"),
    ("review: {unmarked_pointer: {edge_trim_s: -1}}\n", "edge_trim_s must be a number >= 0"),
    ("review: {unmarked_pointer: {max_point_over_interval_db: x}}\n", "must be a number"),
    ("review: {unmarked_pointer: true}\n", "must be a mapping"),
    ("audit: {bucket_column: 3}\n", "audit.bucket_column must be a column name"),
    ("review: {note_column: g}\naudit: {blind_columns: [g]}\n", "would show the reviewer"),
    ("review: {snap_points_s: 1}\n", "unknown setting `review.snap_points_s`"),
    ("audit: {bucket_column: g, blind_columns: [g]}\n", "a bucket column cannot be blind"),
    ("audit: {bucket_column: g, group_column: g}\n", "are both 'g'"),
    ("audit: {blind_columns: [clip_key]}\n", "leave clip_key out"),
    ("review: {sweep_max_view_s: 0.01}\n", "below the narrowest view width"),
    ("review: {click_max_view_s: 0.03}\n", "review.click_max_view_s is 0.03 s, below"),
    ("review: {click_tolerance_s: .inf}\n", "click_tolerance_s must be a positive number"),
    ("review: {unmarked_pointer: {floor_mult: .inf}}\n", "floor_mult must be a positive"),
    ("review: {unmarked_pointer: {floor_mult: .nan}}\n", "floor_mult must be a positive"),
    ("audit: {seed: 5, review_seed: 5}\n", "are both 5"),
    ("review: {edge_grab_frac: 0}\n", "edge_grab_frac must lie in"),
    ("review: {edge_grab_frac: 0.0}\n", "edge_grab_frac must lie in"),
    ("review: {unmarked_pointer: {floor_percentile: 0}}\n", "floor_percentile must be a percen"),
    ("review: {unmarked_pointer: {floor_percentile: 100.5}}\n", "floor_percentile must be a"),
    ("review: {unmarked_pointer: {smooth_s: 0}}\n", "unmarked_pointer.smooth_s must be a pos"),
    ("review: {unmarked_pointer: {min_run_s: 0}}\n", "unmarked_pointer.min_run_s must be a pos"),
    ("review: {unmarked_pointer: {point_pad_s: -0.001}}\n", "point_pad_s must be a number >= 0"),
    ("audit: {max_slips: -1}\n", "audit.max_slips must be a whole number"),
    ("training: {hold_strata: [absent:buzz]}\n", "'absent:buzz', which is not a stratum"),
    ("training: {hold_strata: [bucket:1]}\n", "which is not a stratum"),
    ("training: {hold_rejects: 1}\n", "hold_rejects must be true or false"),
    ("training: {hold_strata: [rejected], hold_rejects: true}\n", "use one of them"),
    ("training: {hold_reject_buckets: [a]}\n", "hold_rejects is off"),
    ("training: {hold_rejects: true, hold_reject_buckets: [a]}\n", "needs audit.bucket_column"),
])
def test_review_values_the_app_cannot_use_are_refused(tmp_path, text, match):
    with pytest.raises((ValueError, KeyError), match=match):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("text", [
    "review: {edge_grab_frac: 0.4999}\n", "review: {unmarked_pointer: {floor_percentile: 100}}\n",
    "review: {unmarked_pointer: {point_pad_s: 0}}\n",
    "review: {unmarked_pointer: {edge_trim_s: 0}}\n",
    "review: {sweep_max_view_s: 0.03125, click_max_view_s: 0.03125}\n",
    "audit: {max_slips: 0}\n", "training: {hold_strata: [accepted, absent:sine]}\n"])
def test_the_edge_values_the_app_can_use_are_accepted(tmp_path, text):
    load_config(write(tmp_path, text))


def test_a_project_switches_the_pointer_on_and_keeps_its_other_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "review: {unmarked_pointer: {enabled: true}}\n"))
    p = cfg["review"]["unmarked_pointer"]
    assert p["enabled"] is True and p["floor_mult"] == 2.5 and p["min_run_s"] == 0.1
