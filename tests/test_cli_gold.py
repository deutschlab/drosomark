"""The commands around signed-off work: progress after an edit, pack names, hand-outs, the gold
export, agreement and scoring, and copying an example."""
import json

import numpy as np
import pandas as pd
import pytest

from drosomark import cli
from drosomark.protocol.ledger import REVIEW_LEDGER

FS = 10_000
KEYS = ["ka", "kb", "kc"]
HEADER = "name,start_seconds,stop_seconds,channel\n"


def run(capsys, *argv):
    capsys.readouterr()
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def project(tmp_path):
    d = tmp_path / "proj"
    assert cli.main(["init", str(d), "--annotators", "a1,a2"]) == 0
    rng = np.random.default_rng(0)
    for k in KEYS:
        np.savez(d / "clips" / f"{k}.npz", data=rng.normal(size=(FS, 2)), samplerate=FS)
    pd.DataFrame({"order": [1, 2, 3], "clip_key": KEYS}).to_csv(d / "annotation_queue.csv",
                                                                index=False)
    return d


def marks(project, key, body, who="a1"):
    d = project / "annotations" / who
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}_annotations.csv").write_text(HEADER + body, encoding="utf-8", newline="\n")


def sign(capsys, project, who, *keys, classes=None):
    extra = ["--classes", classes] if classes else []
    code, out, err = run(capsys, "sign-off", "--dir", project, "--annotator", who, *extra, *keys)
    assert code == 0, err
    return out


# ----------------------------------------------------------------------------- progress

def test_progress_does_not_count_a_clip_edited_after_its_sign_off(capsys, project):
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    sign(capsys, project, "a1", "ka", "kb")
    assert "2 of 3 signed off" in run(capsys, "progress", "--dir", project, "--annotator", "a1")[1]
    marks(project, "ka", "pulse,0.1,0.1,0\npulse,0.3,0.3,0\n")
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0 and "1 of 3 signed off" in out
    assert "changed after their sign-off" in err and "ka" in err
    assert "next in queue order: ka" in out
    sign(capsys, project, "a1", "ka")
    assert "2 of 3 signed off" in run(capsys, "progress", "--dir", project, "--annotator", "a1")[1]


def test_progress_warns_about_a_sign_off_with_no_hash(capsys, project):
    marks(project, "ka", "")
    led = project / "annotations" / REVIEW_LEDGER
    led.write_text("clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"
                   "ka,a1,pulse|sine,2026-11-01T00:00:00+00:00,,\n")
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0 and "1 of 3 signed off" in out and "record no annotation_sha256" in err


# --------------------------------------------------------------------------------- pack

def test_two_packs_in_a_row_make_two_zips(capsys, project):
    marks(project, "ka", "")
    a = run(capsys, "pack", "--dir", project, "--annotator", "a1")
    b = run(capsys, "pack", "--dir", project, "--annotator", "a1")
    assert a[0] == b[0] == 0
    assert len(list((project / "returns").glob("return_a1_*.zip"))) == 2


# ------------------------------------------------------------------------------ handout

def test_handout_writes_only_the_annotators_own_work(capsys, project, tmp_path):
    marks(project, "ka", "pulse,0.1,0.1,0\n", who="a1")
    marks(project, "ka", "pulse,0.2,0.2,0\n", who="a2")
    sign(capsys, project, "a1", "ka")
    sign(capsys, project, "a2", "ka")
    out = tmp_path / "for_a2"
    code, text, err = run(capsys, "handout", "--dir", project, "--annotator", "a2", "--out", out)
    assert code == 0, err
    assert not (out / "annotations" / "a1").exists()
    led = pd.read_csv(out / "annotations" / REVIEW_LEDGER, dtype=str)
    assert list(led["annotator"]) == ["a2"]
    assert run(capsys, "progress", "--dir", out, "--annotator", "a2")[0] == 0
    code, _, err = run(capsys, "handout", "--dir", project, "--annotator", "a2", "--out", out)
    assert code == 1 and "not an empty folder" in err
    code, _, err = run(capsys, "handout", "--dir", project, "--annotator", "a9", "--out",
                       tmp_path / "x")
    assert code == 1 and "unknown annotator" in err and not (tmp_path / "x").exists()


# --------------------------------------------------------------------------- gold-export

@pytest.fixture
def gold(capsys, project, tmp_path):
    marks(project, "ka", "pulse,0.1,0.1,0\npulse,0.3,0.3,1\nsine,0.5,0.8,0\n", who="a1")
    marks(project, "kb", "pulse,0.2,0.2,0\nsine,0.1,0.2,0\n", who="a1")
    marks(project, "ka", "pulse,0.102,0.102,0\npulse,0.6,0.6,1\nsine,0.5,0.7,0\n", who="a2")
    sign(capsys, project, "a1", "ka")
    sign(capsys, project, "a1", "kb", classes="pulse")
    sign(capsys, project, "a2", "ka")
    out = tmp_path / "gold"
    code, text, err = run(capsys, "gold-export", "--dir", project, "--out", out)
    assert code == 0, err
    return out, text


def test_gold_export_writes_the_signed_files_a_manifest_and_a_sidecar(gold, project):
    out, text = gold
    man = pd.read_csv(out / "manifest.csv", dtype=str, keep_default_na=False)
    assert sorted(zip(man["clip_key"], man["annotator"], man["classes_examined"],
                      strict=True)) == [("ka", "a1", "pulse|sine"), ("ka", "a2", "pulse|sine"),
                                        ("kb", "a1", "pulse")]
    ka = project / "annotations" / "a1" / "ka_annotations.csv"
    assert (out / "a1" / "ka_annotations.csv").read_bytes() == ka.read_bytes()
    # kb was signed off for pulse only, so its sine mark is not in the export.
    assert (out / "a1" / "kb_annotations.csv").read_text() == HEADER + "pulse,0.2,0.2,0\n"
    kb = man[man["clip_key"] == "kb"].iloc[0]
    assert kb["annotation_sha256"] != kb["exported_sha256"]
    side = json.loads((out / "gold_export.json").read_text())
    assert {"drosomark", "config", "score", "exported_utc", "classes", "manifest_sha256",
            "files"} <= set(side)
    from drosomark.config import load_config
    from drosomark.protocol.provenance import resolved_config_sha256
    cfg = load_config(project / "config.yaml")
    assert side["config"] == {"file": "config.yaml", "sha256": resolved_config_sha256(cfg.raw)}
    assert side["score"] == cfg["score"] and side["files"] == 3
    assert str(project) not in (out / "gold_export.json").read_text()
    # The same bytes on every OS, so an export hashes alike wherever it is checked.
    assert not [f.name for f in out.rglob("*") if f.is_file() and b"\r" in f.read_bytes()]
    assert "signed off for some classes only" in text


def test_gold_export_refuses_a_clip_changed_since_its_sign_off_and_writes_nothing(
        capsys, project, tmp_path):
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    sign(capsys, project, "a1", "ka")
    marks(project, "ka", "pulse,0.1,0.1,0\npulse,0.2,0.2,0\n")
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", tmp_path / "g")
    assert code == 1 and "changed since their sign-off" in err and "ka (a1)" in err
    assert not (tmp_path / "g").exists()


def test_gold_export_refuses_a_folder_that_is_not_empty(capsys, project, tmp_path):
    marks(project, "ka", "")
    sign(capsys, project, "a1", "ka")
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "keep").write_text("x")
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", tmp_path / "g")
    assert code == 1 and "not an empty folder" in err
    assert [f.name for f in (tmp_path / "g").iterdir()] == ["keep"]


# ------------------------------------------------------------------- agreement and score

def test_agreement_scores_the_clips_and_classes_both_signed(capsys, gold, project):
    code, out, err = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2")
    assert code == 0, err
    assert "1 clip(s) signed off by both" in out
    assert "pulse (point, 1 clip(s)): 2 a1, 2 a2, 1 matched within 10 ms" in out
    assert "Bouts: 1 a1, 1 a2, 1 matched at IoU >= 0.5" in out
    code, out, _ = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2",
                       "--tol-ms", "1")
    assert "0 matched within 1 ms" in out


def test_agreement_is_symmetric_in_its_counts(capsys, gold, project):
    ab = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2")[1]
    ba = run(capsys, "agreement", "--dir", project, "--a", "a2", "--b", "a1")[1]
    assert "2 a1, 2 a2, 1 matched" in ab and "2 a2, 2 a1, 1 matched" in ba


def test_score_against_the_gold_restricts_each_clip_to_its_examined_classes(capsys, gold,
                                                                            tmp_path):
    out, _ = gold
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "ka_annotations.csv").write_text(HEADER + "pulse,0.1004,0.1004,0\nsine,0.5,0.8,0\n")
    (pred / "kb_annotations.csv").write_text(HEADER + "pulse,0.5,0.5,0\nsine,0.1,0.2,0\n")
    code, text, err = run(capsys, "score", "--gold", out, "--pred", pred)
    assert code == 1 and "--annotator" in err
    code, text, err = run(capsys, "score", "--gold", out, "--pred", pred, "--annotator", "a1",
                          "--out", tmp_path / "per_clip.csv")
    assert code == 0, err
    assert "pulse (point, 2 clip(s)): 3 gold, 2 predicted, 1 matched" in text
    assert "sine (interval, 1 clip(s))" in text          # kb's sine is not scored
    per = pd.read_csv(tmp_path / "per_clip.csv")
    assert sorted(zip(per["clip_key"], per["class"], strict=True)) == \
        [("ka", "pulse"), ("ka", "sine"), ("kb", "pulse")]


def test_score_refuses_a_missing_prediction_and_an_edited_export(capsys, gold, tmp_path):
    out, _ = gold
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "ka_annotations.csv").write_text(HEADER)
    code, _, err = run(capsys, "score", "--gold", out, "--pred", pred, "--annotator", "a1")
    assert code == 1 and "kb_annotations.csv" in err
    (pred / "kb_annotations.csv").write_text(HEADER)
    assert run(capsys, "score", "--gold", out, "--pred", pred, "--annotator", "a1")[0] == 0
    (out / "a1" / "kb_annotations.csv").write_text(HEADER)
    code, _, err = run(capsys, "score", "--gold", out, "--pred", pred, "--annotator", "a1")
    assert code == 1 and "edited after it was written" in err


# ------------------------------------------------------------------------------ example

@pytest.mark.parametrize("name", cli.EXAMPLES)
def test_example_copies_without_written_folders_and_refuses_an_existing_folder(capsys, tmp_path,
                                                                               name):
    dest = tmp_path / name
    code, out, err = run(capsys, "example", name, dest)
    assert code == 0, err
    src = cli.examples_dir() / name
    assert (dest / "config.yaml").read_bytes() == (src / "config.yaml").read_bytes()
    for written in ("annotations", "review", "returns"):
        assert not (dest / written).exists()
    assert not [f for f in dest.rglob("*") if f.name.endswith((".log", ".lock", ".tmp"))]
    code, _, err = run(capsys, "example", name, dest)
    assert code == 1 and "already exists" in err


# -------------------------------------------------------------------- hand-outs leak nothing

def test_handout_copies_no_answers_export_or_lock_file_and_says_what_it_copied(capsys, project,
                                                                             tmp_path, gold):
    out_gold, _ = gold
    import shutil
    shutil.copytree(out_gold, project / "gold_copy")
    (project / "answers.csv").write_text("name,start_seconds\npulse,0.1\n")
    (project / "annotations" / "a1" / "ka_annotations.csv.lock").write_bytes(b"")
    (project / "config.yaml.lock").write_bytes(b"")
    out = tmp_path / "for_a1"
    code, text, err = run(capsys, "handout", "--dir", project, "--annotator", "a1", "--out", out)
    assert code == 0, err
    got = sorted(f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file())
    assert not [g for g in got if g.startswith("gold_copy") or g == "answers.csv"
                or g.endswith(".lock") or g.startswith("annotations/a2")]
    assert "3 clip file(s) from clips/" in text and "config.yaml" in text
    assert "No other annotator" not in text


def test_handout_refuses_a_review_project(capsys, project, tmp_path):
    (project / "review").mkdir()
    code, _, err = run(capsys, "handout", "--dir", project, "--annotator", "a1", "--out",
                       tmp_path / "h")
    assert code == 1 and "review project" in err and not (tmp_path / "h").exists()


# --------------------------------------------------------------- the gold export is sealed

def test_gold_export_refuses_a_folder_inside_the_project(capsys, project):
    marks(project, "ka", "")
    sign(capsys, project, "a1", "ka")
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", project / "gold")
    assert code == 1 and "inside the project" in err and not (project / "gold").exists()


def test_gold_export_refuses_a_sign_off_with_no_hash_and_writes_nothing(capsys, project, tmp_path):
    marks(project, "ka", "")
    (project / "annotations" / "reviewed.csv").write_text(
        "clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"
        "ka,a1,pulse|sine,2026-11-01T00:00:00+00:00,,\n")
    out = tmp_path / "gold"
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", out)
    assert code == 1 and "record no annotation_sha256" in err and not out.exists()


def _edit_csv(path, fn):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    fn(df)
    df.to_csv(path, index=False, lineterminator="\n")


def _reseal(folder):
    """Make the sidecar agree with an edited manifest, as a careful forger would."""
    import hashlib
    side = json.loads((folder / "gold_export.json").read_text())
    side["manifest_sha256"] = hashlib.sha256((folder / "manifest.csv").read_bytes()).hexdigest()
    (folder / "gold_export.json").write_text(json.dumps(side))


@pytest.mark.parametrize("edit, why", [
    ("manifest", "manifest.csv differs from the sha256"),
    ("count", "lists 2 file"),
    ("outside", "lies outside the export"),
    ("stray", "does not list"),
    ("class", "examined only"),
    ("whole", "signed off for every class"),
])
def test_an_edited_gold_export_is_refused(gold, edit, why):
    import hashlib

    from drosomark.protocol.gold import read_gold_export
    out, _ = gold
    man = out / "manifest.csv"
    if edit == "manifest":
        _edit_csv(man, lambda d: d.__setitem__("reviewed_utc", "2020-01-01T00:00:00+00:00"))
    elif edit == "count":
        _edit_csv(man, lambda d: d.drop(index=d.index[-1], inplace=True))
        _reseal(out)
    elif edit == "outside":
        (out.parent / "planted.csv").write_text(HEADER, newline="\n")
        sha = hashlib.sha256(HEADER.encode()).hexdigest()
        def plant(d):
            d.loc[d.index[-1], ["file", "exported_sha256"]] = ["../planted.csv", sha]
        _edit_csv(man, plant)
        _reseal(out)
    elif edit == "stray":
        (out / "a1" / "extra_annotations.csv").write_text(HEADER)
    else:
        key = "kb" if edit == "class" else "ka"
        f = out / "a1" / f"{key}_annotations.csv"
        body = HEADER + ("pulse,0.2,0.2,0\nsine,0.1,0.2,0\n" if edit == "class"
                         else "pulse,0.1,0.1,0\n")
        f.write_text(body, newline="\n")
        sha = hashlib.sha256(body.encode()).hexdigest()

        def put(d):
            at = (d["clip_key"] == key) & (d["annotator"] == "a1")
            d.loc[at, "exported_sha256"] = sha
        _edit_csv(man, put)
        _reseal(out)
    with pytest.raises(ValueError, match=why):
        read_gold_export(out)


def test_sign_off_records_the_audio_and_the_gold_export_carries_it(capsys, project, tmp_path):
    import hashlib
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    sign(capsys, project, "a1", "ka")
    led = pd.read_csv(project / "annotations" / REVIEW_LEDGER, dtype=str)
    clip_sha = hashlib.sha256((project / "clips" / "ka.npz").read_bytes()).hexdigest()
    assert (led.loc[0, "clip_sha256"], led.loc[0, "samplerate"], led.loc[0, "n_samples"]) == \
        (clip_sha, str(FS), str(FS))
    (project / "clips.csv").write_text("clip_key,source,start_sample,n_samples,group\n"
                                       "ka,rec7,0,10000,fly3\n")
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", tmp_path / "g")
    assert code == 0, err
    m = pd.read_csv(tmp_path / "g" / "manifest.csv", dtype=str, keep_default_na=False).iloc[0]
    assert (m["clip_sha256"], m["samplerate"], m["n_samples"], m["recording"], m["group"]) == \
        (clip_sha, str(FS), str(FS), "rec7", "fly3")
    assert m["saved_by_app"] == "false" and m["header_only"] == "false"
    assert "not saved by the marking app" in err


def test_saved_by_app_is_true_when_the_last_logged_save_is_the_signed_bytes(capsys, project,
                                                                          tmp_path):
    import hashlib

    from drosomark.protocol.provenance import log_save
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    f = project / "annotations" / "a1" / "ka_annotations.csv"
    log = project / "annotations" / "a1" / "marking_tool.log"
    log_save(log, "ka", "0" * 64)
    log_save(log, "ka", hashlib.sha256(f.read_bytes()).hexdigest())
    log_save(log, "kb", "1" * 64)
    sign(capsys, project, "a1", "ka", "kb")          # kb gets a header-only file at sign-off
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", tmp_path / "g")
    assert code == 0, err
    m = pd.read_csv(tmp_path / "g" / "manifest.csv", dtype=str).set_index("clip_key")
    assert m.loc["ka", "saved_by_app"] == "true"
    assert (m.loc["kb", "saved_by_app"], m.loc["kb", "header_only"]) == ("false", "true")
    assert "1 gold file(s) were not saved" in err and "1 of them are header-only" in err


def test_a_header_only_file_with_no_name_column_exports_for_some_classes(capsys, project,
                                                                       tmp_path):
    d = project / "annotations" / "a1"
    d.mkdir(parents=True)
    (d / "ka_annotations.csv").write_text("start_seconds,stop_seconds\n")
    sign(capsys, project, "a1", "ka", classes="pulse")
    code, _, err = run(capsys, "gold-export", "--dir", project, "--out", tmp_path / "g")
    assert code == 0, err
    assert (tmp_path / "g" / "a1" / "ka_annotations.csv").read_text() == \
        "start_seconds,stop_seconds\n"


# ------------------------------------------------------------------- score: settings, units

@pytest.fixture
def pred(tmp_path):
    p = tmp_path / "pred"
    p.mkdir()
    (p / "ka_annotations.csv").write_text(HEADER + "pulse,0.1004,0.1004,0\nsine,0.5,0.8,0\n")
    (p / "kb_annotations.csv").write_text(HEADER + "pulse,0.2,0.2,0\n")
    return p


def score(capsys, gold_dir, pred_dir, *extra):
    return run(capsys, "score", "--gold", gold_dir, "--pred", pred_dir, "--annotator", "a1",
               *extra)


def test_score_uses_the_exports_settings_and_refuses_others_unless_forced(capsys, gold, pred,
                                                                         project, tmp_path):
    out, _ = gold
    code, text, err = score(capsys, out, pred)
    assert code == 0, err
    assert "points match within 10 ms, bouts at IoU >= 0.5 (the gold export's)" in text
    rig = tmp_path / "rig.yaml"
    rig.write_text("assignment:\n  annotators: [a1, a2]\nscore:\n  point_tol_ms: 1.0\n")
    for extra in (["--tol-ms", "2"], ["--min-iou", "0.9"], ["--config", rig]):
        code, text, err = score(capsys, out, pred, *extra)
        assert code == 1 and "differ from the ones the gold export was made with" in err, extra
        assert text == ""
    code, text, err = score(capsys, out, pred, "--tol-ms", "0.1", "--force-settings")
    assert code == 0 and "WARNING: scoring under settings other" in err
    assert "--tol-ms 0.1 (the export: 10)" in err and "1 matched within 0.1 ms" in text
    assert score(capsys, out, pred, "--tol-ms", "10")[0] == 0     # the same value is no override


def test_score_checks_out_before_computing(capsys, gold, pred, tmp_path):
    out, _ = gold
    taken = tmp_path / "taken.csv"
    taken.write_text("x")
    code, text, err = score(capsys, out, pred, "--out", taken)
    assert code == 1 and "already exists" in err and text == ""
    code, text, err = score(capsys, out, pred, "--out", tmp_path / "nope" / "x.csv")
    assert code == 1 and "not a folder" in err and text == ""


@pytest.mark.parametrize("row, why", [
    ("pulse,-0.001,-0.001,0\n", "before the clip starts"),
    ("pulse,1.0,1.0,0\n", "past the clip's end"),
    ("sine,0.5,1.0001,0\n", "past the clip's end"),
])
def test_score_refuses_a_prediction_outside_its_clip(capsys, gold, pred, row, why):
    out, _ = gold
    (pred / "kb_annotations.csv").write_text(HEADER + row)
    code, _, err = score(capsys, out, pred)
    assert code == 1 and why in err and "kb" in err


def test_a_prediction_ending_on_the_clips_end_is_scored(capsys, gold, pred):
    out, _ = gold
    (pred / "ka_annotations.csv").write_text(HEADER + "pulse,0.9999,0.9999,0\nsine,0.5,1.0,0\n")
    assert score(capsys, out, pred)[0] == 0


def test_score_warns_about_unscored_files_and_doubled_points(capsys, gold, pred):
    out, _ = gold
    (pred / "kz_annotations.csv").write_text(HEADER)
    (pred / "kb_annotations.csv").write_text(HEADER + "pulse,0.2,0.2,0\npulse,0.201,0.201,0\n")
    code, text, err = score(capsys, out, pred)
    assert code == 0, err
    assert "1 prediction file(s)" in err and "no gold clip" in err and "kz" in err
    assert "closer than 5 ms" in err and "kb (pulse)" in err


def test_score_prints_the_gold_annotators_units_offsets_and_a_bootstrap(capsys, project, pred,
                                                                       tmp_path):
    (project / "clips.csv").write_text("clip_key,recording,start_sample,n_samples,group\n"
                                       "ka,r1,0,10000,g1\nkb,r2,0,10000,g2\nkc,r2,10000,10000,g2\n")
    marks(project, "ka", "pulse,0.1,0.1,0\nsine,0.5,0.8,0\n")
    marks(project, "kb", "pulse,0.2,0.2,0\n")
    sign(capsys, project, "a1", "ka", "kb")
    out = tmp_path / "g"
    assert run(capsys, "gold-export", "--dir", project, "--out", out)[0] == 0
    (pred / "kb_annotations.csv").write_text(HEADER + "pulse,0.199,0.199,0\n")
    code, text, err = score(capsys, out, pred, "--boot-by", "recording", "--boot-n", "50",
                            "--out", tmp_path / "per.csv")
    assert code == 0, err
    assert "the gold rests on a1 (2 clip(s))" in text
    assert "2 recording(s)" in text and "2 group(s)" in text
    assert "per group" in text and "  g1: pulse" in text and "  g2: pulse" in text
    assert "pulse: signed offset predicted - gold of 2 matched pair(s): median -0.300 ms" in text
    assert "cluster bootstrap over 2 recording(s), 50 replicates, seed 0" in text
    assert "descriptive only" in text
    per = pd.read_csv(tmp_path / "per.csv", dtype=str)
    assert set(zip(per["clip_key"], per["recording"], per["group"], strict=True)) == \
        {("ka", "r1", "g1"), ("kb", "r2", "g2")}


# -------------------------------------------------------------------------- agreement

def test_agreement_leaves_out_a_clip_edited_after_its_sign_off(capsys, project):
    for who in ("a1", "a2"):
        marks(project, "ka", "pulse,0.1,0.1,0\n", who=who)
        marks(project, "kb", "pulse,0.2,0.2,0\n", who=who)
        sign(capsys, project, who, "ka", "kb")
    marks(project, "kb", "pulse,0.7,0.7,0\n", who="a2")
    code, out, err = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2")
    assert code == 0, err
    assert "1 clip(s) signed off by both" in out and "kb (a2)" in err
    assert "1 a1, 1 a2, 1 matched" in out
    assert "inter-annotator" in out and "points match within 10 ms" in out


def test_agreement_between_two_passes_of_one_person_is_test_retest(capsys, project):
    cfg = project / "config.yaml"
    text = cfg.read_text().replace("person_of: {}", "person_of: {a2: a1}")
    assert text != cfg.read_text()
    cfg.write_text(text)
    for who in ("a1", "a2"):
        marks(project, "ka", "pulse,0.1,0.1,0\n", who=who)
        sign(capsys, project, who, "ka")
    code, out, err = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2")
    assert code == 0, err
    assert "test-retest (same person, a1)" in out and "inter-annotator" not in out


def test_agreement_checks_out_before_computing(capsys, gold, project, tmp_path):
    taken = tmp_path / "taken.csv"
    taken.write_text("x")
    code, out, err = run(capsys, "agreement", "--dir", project, "--a", "a1", "--b", "a2",
                         "--out", taken)
    assert code == 1 and "already exists" in err and out == ""


# ---------------------------------------------------------------------------- collect

def test_collect_takes_return_zips_into_the_project(capsys, project, tmp_path):
    marks(project, "ka", "pulse,0.1,0.1,0\n", who="a2")
    sign(capsys, project, "a2", "ka")
    code, _, err = run(capsys, "pack", "--dir", project, "--annotator", "a2", "--out",
                       tmp_path / "zips")
    assert code == 0, err
    z = next((tmp_path / "zips").glob("return_a2_*.zip"))
    home = tmp_path / "home"
    assert cli.main(["init", str(home), "--annotators", "a1,a2"]) == 0
    bad = tmp_path / "zips" / "not_a_return.zip"
    bad.write_bytes(b"PK")
    code, text, err = run(capsys, "collect", "--dir", home, z, bad)
    assert code == 1 and "not_a_return.zip" in err and "1 of 2 return(s) were refused" in err
    assert f"{z.name}: 1 file(s) from a2; 1 sign-off row(s) added" in text
    assert (home / "annotations" / "a2" / "ka_annotations.csv").read_text() == \
        HEADER + "pulse,0.1,0.1,0\n"
    code, text, _ = run(capsys, "collect", "--dir", home, z)
    assert code == 0 and "not newer than the last return" in text
