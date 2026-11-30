"""Settings: one YAML file over the packaged defaults.

A project file holds only the keys that differ from `default.yaml`. Unknown keys are refused, so
a misspelt setting fails instead of the default silently applying.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from drosomark.protocol.names import check_annotator_id
from drosomark.schema import LabelSchema
from drosomark.stats.bounds import checkpoints, round_alpha

# Sections that may hold keys the defaults lack. Elsewhere every key must exist in the defaults.
_OPEN_SECTIONS: frozenset[str] = frozenset({"assignment.person_of"})


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a key repeated in one mapping. Plain YAML silently keeps
    the last copy."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen: dict[Any, int] = {}
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            line = key_node.start_mark.line + 1
            try:
                first = seen.get(key)
            except TypeError:
                continue
            if first is not None:
                raise ValueError(f"the key {key!r} appears twice in one section, at line {first} "
                                 f"and line {line}. Keep one: YAML would keep only the second.")
            seen[key] = line
        return super().construct_mapping(node, deep)


def safe_load_unique(text: str) -> Any:
    """`yaml.safe_load`, refusing a key repeated in one mapping (ValueError, with the key and both
    lines)."""
    return yaml.load(text, Loader=_UniqueKeyLoader)


def default_config_text() -> str:
    """The packaged default settings, as text (to copy and edit)."""
    return resources.files("drosomark").joinpath("default.yaml").read_text(encoding="utf-8")


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        here = f"{where}.{k}" if where else k
        if k not in base and where not in _OPEN_SECTIONS:
            raise KeyError(f"unknown setting `{here}`; "
                           "the known ones are in drosomark's default.yaml")
        if isinstance(base.get(k), dict):
            if not isinstance(v, dict):
                raise ValueError(f"`{here}` must be a mapping of settings, as in default.yaml, "
                                 f"got {v!r}. Leave it out to keep the defaults.")
            out[k] = _merge(base[k], v, here)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class Config:
    """Validated settings. `raw` is the merged dictionary and `schema` the label classes."""

    raw: dict[str, Any]
    schema: LabelSchema
    source: Path | None

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def n_channels(self) -> int | None:
        return self.raw["channels"]["count"]


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _positive(value: object, where: str) -> float:
    if not (_number(value) and math.isfinite(value) and value > 0):
        raise ValueError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _band(value: object, where: str) -> tuple[float, float]:
    if not (isinstance(value, list) and len(value) == 2 and all(_number(v) for v in value)
            and 0 < value[0] < value[1]):
        raise ValueError(f"{where} must be [low, high] in Hz with 0 < low < high, got {value!r}")
    return float(value[0]), float(value[1])


def _validate_display(d: dict[str, Any]) -> None:
    _band(d["point_band_hz"], "display.point_band_hz")
    if not (_whole(d["butter_n"]) and d["butter_n"] > 0):
        raise ValueError(f"display.butter_n must be a positive whole number, got {d['butter_n']!r}")
    _positive(d["pad_s"], "display.pad_s")
    if not isinstance(d["interval_band_passed"], bool):
        raise ValueError("display.interval_band_passed must be true or false, got "
                         f"{d['interval_band_passed']!r}")
    ticks = d["axis_ticks_hz"]
    if ticks is not None and not (isinstance(ticks, list) and ticks
                                  and all(_number(t) and t > 0 for t in ticks)):
        raise ValueError("display.axis_ticks_hz must be null (multiples of mains_fundamental_hz) "
                         f"or a list of positive frequencies, got {ticks!r}")
    for panel in ("point", "interval"):
        sp = d["spectrogram"][panel]
        where = f"display.spectrogram.{panel}"
        if not isinstance(sp, dict):
            raise ValueError(f"{where} must be a mapping, got {sp!r}")
        _positive(sp["window_s"], f"{where}.window_s")
        f = sp["overlap_frac"]
        if not (_number(f) and 0 <= f < 1):
            raise ValueError(f"{where}.overlap_frac must lie in [0, 1), got {f!r}")
        _band([sp["fmin_hz"], sp["fmax_hz"]], f"{where} [fmin_hz, fmax_hz]")


def _validate_app(raw: dict[str, Any]) -> None:
    d, m = raw["display"], raw["marking"]
    for k in ("max_chart_cells", "view_height_px", "spectrogram_height_px",
              "survey_height_px", "context_strip_height_px"):
        if not (_whole(d[k]) and d[k] > 0):
            raise ValueError(f"display.{k} must be a positive whole number, got {d[k]!r}")
    if not isinstance(d["playhead"], bool):
        raise ValueError(f"display.playhead must be true or false, got {d['playhead']!r}")
    w = d["chart_width_px"]
    if w is not None and not (_whole(w) and w > 0):
        raise ValueError("display.chart_width_px must be null (the page's width) or a positive "
                         f"whole number, got {w!r}")
    readers = raw["readers"]
    if not (isinstance(readers, list) and all(isinstance(r, str) and r.strip() for r in readers)):
        raise ValueError(f"readers must be a list of module names, got {readers!r}")
    if not (_whole(m["marks_list_max"]) and m["marks_list_max"] > 0):
        raise ValueError("marking.marks_list_max must be a positive whole number, got "
                         f"{m['marks_list_max']!r}")
    lr = m["clarity_line_ratio"]
    if not (_number(lr) and 0 < lr <= 1):
        raise ValueError(f"marking.clarity_line_ratio must lie in (0, 1], got {lr!r}")
    tf = m["clarity_tail_frac"]
    if not (_number(tf) and 0 < tf < 1):
        raise ValueError(f"marking.clarity_tail_frac must lie in (0, 1), got {tf!r}")
    if not (_whole(m["clarity_min_count"]) and m["clarity_min_count"] > 0):
        raise ValueError("marking.clarity_min_count must be a positive whole number, got "
                         f"{m['clarity_min_count']!r}")
    man = m["tool_manifest"]
    if man is not None and not (isinstance(man, str) and man.strip()):
        raise ValueError(f"marking.tool_manifest must be a file path or null, got {man!r}")


def _percentile(value: object, where: str) -> None:
    if not (_number(value) and 0 < value <= 100):
        raise ValueError(f"{where} must be a percentile in (0, 100], got {value!r}")


def _validate_views(raw: dict[str, Any]) -> None:
    m, sv, sp = raw["marking"], raw["survey"], raw["display"]["spectrogram"]
    _percentile(m["view_y_percentile"], "marking.view_y_percentile")
    spans = m["spans_s"]
    if not (isinstance(spans, list) and spans and all(_number(s) and s > 0 for s in spans)):
        raise ValueError(f"marking.spans_s must be a list of positive widths in s, got {spans!r}")
    _positive(m["context_strip_s"], "marking.context_strip_s")
    _positive(m["interval_context_strip_s"], "marking.interval_context_strip_s")
    b = m["audio_clip_budget_s"]
    if not (_number(b) and math.isfinite(b) and b >= 0):
        raise ValueError(f"marking.audio_clip_budget_s must be a number >= 0, got {b!r}")
    r = m["audio_max_rate_hz"]
    if not (_whole(r) and r >= 1):
        raise ValueError(f"marking.audio_max_rate_hz must be a positive whole number, got {r!r}")
    if not (_whole(m["view_max_raw_samples"]) and m["view_max_raw_samples"] >= 2):
        raise ValueError("marking.view_max_raw_samples must be a whole number >= 2, got "
                         f"{m['view_max_raw_samples']!r}")
    _positive(m["audio_context_s"], "marking.audio_context_s")
    h = m["audio_headroom"]
    if not (_number(h) and 0 < h <= 1):
        raise ValueError(f"marking.audio_headroom must lie in (0, 1], got {h!r}")
    if not (_number(m["audio_fade_s"]) and m["audio_fade_s"] >= 0):
        raise ValueError(f"marking.audio_fade_s must be a number >= 0, got {m['audio_fade_s']!r}")
    if not (_whole(sv["columns"]) and sv["columns"] >= 1):
        raise ValueError(f"survey.columns must be a positive whole number, got {sv['columns']!r}")
    _positive(sv["clip_sigma"], "survey.clip_sigma")
    if not isinstance(sv["band_passed"], bool):
        raise ValueError(f"survey.band_passed must be true or false, got {sv['band_passed']!r}")
    _positive(sp["colour_span_db"], "display.spectrogram.colour_span_db")
    f = sp["floor_below_median_db"]
    if not _number(f):
        raise ValueError(f"display.spectrogram.floor_below_median_db must be a number, got {f!r}")
    if sp["colour_reference"] not in ("clip_median", "row_floor"):
        raise ValueError("display.spectrogram.colour_reference must be clip_median or row_floor, "
                         f"got {sp['colour_reference']!r}")
    _percentile(sp["row_floor_percentile"], "display.spectrogram.row_floor_percentile")


def _validate_review(r: dict[str, Any]) -> None:
    gap = r["min_decision_gap_s"]
    if not (_number(gap) and gap >= 0):
        raise ValueError(f"review.min_decision_gap_s must be a number >= 0, got {gap!r}")
    ceiling = _positive(r["spectrogram_ceiling_hz"], "review.spectrogram_ceiling_hz")
    _, hi = _band(r["interval_panel_hz"], "review.interval_panel_hz")
    if hi > ceiling:
        raise ValueError(f"review.interval_panel_hz tops out at {hi:g} Hz, above "
                         f"review.spectrogram_ceiling_hz {ceiling:g} Hz")
    _positive(r["interval_panel_span_db"], "review.interval_panel_span_db")
    _positive(r["crest_context_s"], "review.crest_context_s")
    lo_cut = _positive(r["crest_interval_max"], "review.crest_interval_max")
    hi_cut = _positive(r["crest_point_min"], "review.crest_point_min")
    if not lo_cut < hi_cut:
        raise ValueError(f"review.crest_interval_max ({lo_cut:g}) must be below "
                         f"review.crest_point_min ({hi_cut:g})")
    _positive(r["crest_floor_mult"], "review.crest_floor_mult")
    for k in ("crest_min_s", "crest_null_s", "dropout_min_s"):
        _positive(r[k], f"review.{k}")
    if not (_number(r["crest_edge_trim_s"]) and r["crest_edge_trim_s"] >= 0):
        raise ValueError("review.crest_edge_trim_s must be a number >= 0, got "
                         f"{r['crest_edge_trim_s']!r}")
    q = r["crest_null_quantile"]
    if not (_number(q) and 0 < q < 1):
        raise ValueError(f"review.crest_null_quantile must lie in (0, 1), got {q!r}")
    m = r["click_max_samples"]
    if not (_whole(m) and m >= 2):
        raise ValueError(f"review.click_max_samples must be a whole number >= 2, got {m!r}")
    env = r["envelope"]
    _band(env["point_band_hz"], "review.envelope.point_band_hz")
    _band(env["interval_band_hz"], "review.envelope.interval_band_hz")
    if not (_whole(env["butter_n"]) and env["butter_n"] > 0):
        raise ValueError("review.envelope.butter_n must be a positive whole number, got "
                         f"{env['butter_n']!r}")
    _positive(env["smooth_s"], "review.envelope.smooth_s")
    _positive(r["click_tolerance_s"], "review.click_tolerance_s")
    f = r["edge_grab_frac"]
    if not (_number(f) and 0 < f < 0.5):
        raise ValueError(f"review.edge_grab_frac must lie in (0, 0.5), got {f!r}")
    _positive(r["click_max_view_s"], "review.click_max_view_s")
    _positive(r["sweep_max_view_s"], "review.sweep_max_view_s")
    if not (_number(r["snap_point_s"]) and r["snap_point_s"] >= 0):
        raise ValueError(f"review.snap_point_s must be a number >= 0, got {r['snap_point_s']!r}")
    if not isinstance(r["exclusive_classes"], bool):
        raise ValueError("review.exclusive_classes must be true or false, got "
                         f"{r['exclusive_classes']!r}")
    _positive(r["prominence_window_s"], "review.prominence_window_s")
    _percentile(r["prominence_floor_percentile"], "review.prominence_floor_percentile")
    b = r["break_reminder_min"]
    if not (_number(b) and b >= 0):
        raise ValueError(f"review.break_reminder_min must be a number >= 0, got {b!r}")
    if r["note_column"] is not None and not (isinstance(r["note_column"], str)
                                             and r["note_column"]):
        raise ValueError(f"review.note_column must be a column name or null, got "
                         f"{r['note_column']!r}")
    p = r["unmarked_pointer"]
    if not isinstance(p["enabled"], bool):
        raise ValueError("review.unmarked_pointer.enabled must be true or false, got "
                         f"{p['enabled']!r}")
    for k in ("smooth_s", "floor_mult", "min_run_s"):
        _positive(p[k], f"review.unmarked_pointer.{k}")
    _percentile(p["floor_percentile"], "review.unmarked_pointer.floor_percentile")
    for k in ("edge_trim_s", "point_pad_s"):
        if not (_number(p[k]) and p[k] >= 0):
            raise ValueError(f"review.unmarked_pointer.{k} must be a number >= 0, got {p[k]!r}")
    if not _number(p["max_point_over_interval_db"]):
        raise ValueError("review.unmarked_pointer.max_point_over_interval_db must be a number, "
                         f"got {p['max_point_over_interval_db']!r}")


def _validate_spans(raw: dict[str, Any]) -> None:
    r, spans = raw["review"], raw["marking"]["spans_s"]
    for k in ("click_max_view_s", "sweep_max_view_s"):
        if r[k] < min(spans):
            raise ValueError(f"review.{k} is {r[k]:g} s, below the narrowest view width in "
                             f"marking.spans_s ({min(spans):g} s), so no view would qualify. "
                             f"Raise it, or add a narrower width to marking.spans_s.")


def _validate_assignment(a: dict[str, Any]) -> None:
    roster = a["annotators"]
    if not isinstance(roster, list):
        raise ValueError(f"assignment.annotators must be a list of annotator ids, got {roster!r}")
    for x in roster:
        try:
            check_annotator_id(x)
        except ValueError as exc:
            raise ValueError(f"assignment.annotators: {exc}") from None
        if not isinstance(x, str):
            raise ValueError(f"assignment.annotators: write each id as text, got {x!r}")
    if len(set(roster)) != len(roster):
        raise ValueError(f"assignment.annotators must be unique, got {roster}")
    cov = a["coverage_annotator"]
    if cov is not None:
        try:
            check_annotator_id(cov)
        except ValueError as exc:
            raise ValueError(f"assignment.coverage_annotator: {exc}") from None
        if roster and cov not in roster:
            raise ValueError(f"assignment.coverage_annotator {cov!r} is not in "
                             f"assignment.annotators {roster}")
    rule = a["rule"]
    if rule != "all":
        if not (isinstance(rule, str) and rule.startswith("prefix:") and rule[7:].isdigit()
                and int(rule[7:]) > 0):
            raise ValueError("assignment.rule must be 'all' or 'prefix:N' with N > 0, "
                             f"got {rule!r}")
        if not cov:
            raise ValueError("assignment.rule 'prefix:N' needs assignment.coverage_annotator: "
                             "the one annotator who gets the whole queue")
    if not (_whole(a["queue_seed"]) and a["queue_seed"] >= 0):
        raise ValueError(f"assignment.queue_seed must be a whole number >= 0, got "
                         f"{a['queue_seed']!r}")
    person_of = a["person_of"]
    if not isinstance(person_of, dict):
        raise ValueError("assignment.person_of must map annotator ids to people, got "
                         f"{person_of!r}")
    for k, v in person_of.items():
        try:
            check_annotator_id(k)
        except ValueError as exc:
            raise ValueError(f"assignment.person_of: {exc}") from None
        if roster and k not in roster:
            raise ValueError(f"assignment.person_of names {k!r}, which is not in "
                             f"assignment.annotators {roster}")
        if not (isinstance(v, str) and v.strip()):
            raise ValueError(f"assignment.person_of[{k!r}] must name a person, got {v!r}")


def _validate_audit(a: dict[str, Any]) -> None:
    for k in ("conf", "tolerance"):
        if not (_number(a[k]) and 0 < a[k] < 1):
            raise ValueError("audit.conf and audit.tolerance must lie strictly between 0 and 1, "
                             f"got audit.{k} = {a[k]!r}")
    for k in ("min_audited", "n_boot"):
        if not (_whole(a[k]) and a[k] > 0):
            raise ValueError(f"audit.{k} must be a positive whole number, got {a[k]!r}")
    for k in ("seed", "review_seed"):
        if not (_whole(a[k]) and a[k] >= 0):
            raise ValueError(f"audit.{k} must be a whole number >= 0, got {a[k]!r}")
    if a["seed"] == a["review_seed"]:
        raise ValueError(f"audit.seed and audit.review_seed are both {a['seed']}, so the "
                         "spot-check would show each clip under the key the review pile shows "
                         "and in the same order. Give them different values.")
    if not isinstance(a["draw_seed"], bool):
        raise ValueError(f"audit.draw_seed must be true or false, got {a['draw_seed']!r}")
    if not (_whole(a["max_slips"]) and a["max_slips"] >= 0):
        raise ValueError(f"audit.max_slips must be a whole number >= 0, got {a['max_slips']!r}")
    if not (isinstance(a["blind_columns"], list)
            and all(isinstance(c, str) and c for c in a["blind_columns"])):
        raise ValueError("audit.blind_columns must be a list of column names")
    for k in ("group_column", "cluster_column", "bucket_column"):
        if a[k] is not None and not (isinstance(a[k], str) and a[k]):
            raise ValueError(f"audit.{k} must be a column name or null, got {a[k]!r}")
    if "clip_key" in a["blind_columns"]:
        raise ValueError("audit.blind_columns lists clip_key. The screen never shows a clip's "
                         "key, only a seeded short key, so leave clip_key out of the list.")
    bucket = a["bucket_column"]
    if bucket is not None and bucket in a["blind_columns"]:
        raise ValueError(f"audit.bucket_column {bucket!r} is one of audit.blind_columns. Each "
                         "bucket gets its own spot-check stratum, which shows the reviewer which "
                         "bucket a clip is in and its rate, so a bucket column cannot be blind.")
    if bucket is not None and bucket == a["group_column"]:
        raise ValueError(f"audit.bucket_column and audit.group_column are both {bucket!r}. Use "
                         "the column as the group, or as the bucket, not both.")
    try:
        checkpoints(float(a["tolerance"]), 1.0 - round_alpha(float(a["conf"]), 1),
                    a["max_slips"], a["min_audited"])
    except ValueError as exc:
        raise ValueError(f"audit: no checkpoints fit these settings: {exc}") from None


def _validate_training(raw: dict[str, Any], schema_names: tuple[str, ...]) -> None:
    t, a = raw["training"], raw["audit"]
    allowed = ["accepted", "rejected"] + [f"absent:{c}" for c in schema_names]
    hold = t["hold_strata"]
    if not (isinstance(hold, list) and all(isinstance(x, str) for x in hold)):
        raise ValueError(f"training.hold_strata must be a list of strata, got {hold!r}")
    for x in hold:
        if x not in allowed:
            raise ValueError(f"training.hold_strata names {x!r}, which is not a stratum. The "
                             f"strata are {allowed}.")
    if not isinstance(t["hold_rejects"], bool):
        raise ValueError(f"training.hold_rejects must be true or false, got {t['hold_rejects']!r}")
    if "rejected" in hold and t["hold_rejects"]:
        raise ValueError("training.hold_strata lists rejected and training.hold_rejects is on: "
                         "use one of them")
    b = t["hold_reject_buckets"]
    if not (isinstance(b, list) and all(isinstance(x, str | int) and not isinstance(x, bool)
                                        for x in b)):
        raise ValueError(f"training.hold_reject_buckets must be a list of bucket values, got {b!r}")
    if b and not t["hold_rejects"]:
        raise ValueError("training.hold_reject_buckets is set but training.hold_rejects is off, "
                         "so it would hold nothing")
    if b and a["bucket_column"] is None:
        raise ValueError("training.hold_reject_buckets needs audit.bucket_column: the bucket "
                         "values come from that column")


def _validate_score(sc: dict[str, Any]) -> None:
    _positive(sc["point_tol_ms"], "score.point_tol_ms")
    iou = sc["bout_min_iou"]
    if not (_number(iou) and 0 < iou <= 1):
        raise ValueError(f"score.bout_min_iou must lie in (0, 1], got {iou!r}")
    if not (_whole(sc["boot_n"]) and sc["boot_n"] >= 1):
        raise ValueError(f"score.boot_n must be a whole number >= 1, got {sc['boot_n']!r}")
    if not _whole(sc["boot_seed"]) or sc["boot_seed"] < 0:
        raise ValueError(f"score.boot_seed must be a whole number >= 0, got {sc['boot_seed']!r}")
    conf = sc["boot_conf"]
    if not (_number(conf) and 0 < conf < 1):
        raise ValueError(f"score.boot_conf must lie in (0, 1), got {conf!r}")


def _validate(raw: dict[str, Any]) -> None:
    _validate_score(raw["score"])
    ch = raw["channels"]
    n = ch["count"]
    if n is not None and not (_whole(n) and n >= 1):
        raise ValueError(f"channels.count must be a positive whole number or null, got {n!r}")
    names = ch["names"]
    if names is not None:
        if not isinstance(names, list) or not all(isinstance(s, str) and s for s in names):
            raise ValueError("channels.names must be a list of non-empty strings or null")
        if len(set(names)) != len(names):
            raise ValueError(f"channels.names must be unique, got {names}")
        if n is not None and len(names) != n:
            raise ValueError(f"channels.names has {len(names)} names for {n} channels")
    _positive(raw["mains_fundamental_hz"], "mains_fundamental_hz")
    _positive(raw["marking"]["duplicate_warn_ms"], "marking.duplicate_warn_ms")
    _validate_display(raw["display"])
    _validate_views(raw)
    _validate_app(raw)
    _validate_review(raw["review"])
    _validate_spans(raw)
    _validate_assignment(raw["assignment"])
    _validate_audit(raw["audit"])
    keep = raw["export"]["keep_columns"]
    if keep is not None and not (isinstance(keep, list)
                                 and all(isinstance(c, str) and c for c in keep)):
        raise ValueError(f"export.keep_columns must be a list of column names or null, got "
                         f"{keep!r}")
    note = raw["review"]["note_column"]
    if note is not None and note in raw["audit"]["blind_columns"]:
        raise ValueError(f"review.note_column {note!r} is one of audit.blind_columns, so it would "
                         "show the reviewer a column they must not see")


def load_config(path: str | Path | None = None) -> Config:
    """Load the defaults, overlay `path` if given, and validate."""
    raw = safe_load_unique(default_config_text())
    source = None
    if path is not None:
        source = Path(path)
        over = safe_load_unique(source.read_text(encoding="utf-8")) or {}
        if not isinstance(over, dict):
            raise ValueError(f"{source} must hold a mapping of settings at the top level")
        raw = _merge(raw, over)
    _validate(raw)
    schema = LabelSchema.from_config(raw["classes"])
    _validate_strip(schema, raw["marking"]["context_strip_s"])
    _validate_training(raw, schema.names)
    return Config(raw=raw, schema=schema, source=source)


def _validate_strip(schema: LabelSchema, strip_s: float) -> None:
    """Refuse a point class whose view is not shorter than the strip. The sign-off's whole-clip
    check counts the strip, so without one that check could never be met."""
    for c in schema.points:
        if c.span_s >= strip_s:
            raise ValueError(f"class {c.name!r} has span_s {c.span_s:g} s, which is not shorter "
                             f"than marking.context_strip_s ({strip_s:g} s). Make span_s smaller "
                             "or context_strip_s larger.")
