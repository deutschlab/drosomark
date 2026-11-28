"""The `review` and `audit-report` commands, and the review launchers."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from review_fixtures import KEY_EMPTY, KEY_PULSE, make_project

import drosomark
from drosomark import cli
from drosomark.config import load_config
from drosomark.protocol.marks import Marks
from drosomark.protocol.review import ledger as lg
from drosomark.protocol.review.project import ReviewProject
from drosomark.protocol.review.vocabulary import Decision

REPO = Path(__file__).resolve().parents[1]


def run(capsys, *argv):
    capsys.readouterr()
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def launched(monkeypatch, tmp_path):
    app = tmp_path / "review.py"
    app.write_text("# app\n")
    monkeypatch.setattr(cli, "_review_path", lambda: app)
    calls = []
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd, check=False: calls.append(cmd)
                        or subprocess.CompletedProcess(cmd, 0))
    return calls, app


def test_review_launches_streamlit_with_the_mark_apps_settings(capsys, tmp_path, launched):
    calls, app = launched
    root = make_project(tmp_path)
    code, out, _ = run(capsys, "review", "--dir", root, "--reviewer", "r1", "--port", "8610")
    assert code == 0 and len(calls) == 1
    cmd = calls[0]
    assert cmd[:5] == [sys.executable, "-m", "streamlit", "run", str(app)]
    settings = dict(zip(cmd[5:cmd.index("--"):2], cmd[6:cmd.index("--"):2], strict=True))
    assert settings == {"--theme.base": "light", "--client.toolbarMode": "viewer",
                        "--browser.gatherUsageStats": "false",
                        "--logger.hideWelcomeMessage": "true",
                        "--server.fileWatcherType": "none", "--server.address": "localhost",
                        "--server.port": "8610"}
    assert cmd[cmd.index("--") + 1:] == ["--dir", str(root.resolve()), "--reviewer", "r1",
                                         "--config", str((root / "config.yaml").resolve())]
    assert "http://localhost:8610" in out and "Ctrl+C" in out


def test_review_without_a_port_picks_a_free_one(capsys, tmp_path, launched):
    calls, _ = launched
    root = make_project(tmp_path)
    code, out, _ = run(capsys, "review", "--dir", root, "--reviewer", "r2")
    port = calls[0][calls[0].index("--server.port") + 1]
    assert code == 0 and f"http://localhost:{port}" in out


@pytest.mark.parametrize("reviewer, match", [("zz", "unknown reviewer 'zz'"),
                                             ("a b", "--reviewer: ")])
def test_review_refuses_a_reviewer_before_launching(capsys, tmp_path, launched, reviewer, match):
    root = make_project(tmp_path)
    code, _, err = run(capsys, "review", "--dir", root, "--reviewer", reviewer)
    assert code == 1 and match in err and launched[0] == []


def test_review_refuses_a_folder_with_no_candidates(capsys, tmp_path, launched):
    root = make_project(tmp_path)
    (root / "candidates.csv").unlink()
    code, _, err = run(capsys, "review", "--dir", root, "--reviewer", "r1")
    assert code == 1 and "no candidates.csv" in err and launched[0] == []


def test_review_without_streamlit_says_how_to_install_it(capsys, tmp_path, launched,
                                                       monkeypatch):
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name, *a: None if name == "altair" else real(name, *a))
    code, _, err = run(capsys, "review", "--dir", make_project(tmp_path), "--reviewer", "r1")
    assert code == 1 and cli.APP_EXTRA in err and launched[0] == []


def test_the_review_path_is_the_packaged_module():
    assert cli._review_path() == Path(drosomark.__file__).parent / "apps" / "review.py"


def _decide_both(root):
    rp = ReviewProject.open(load_config(root / "config.yaml"), root, cli.clip_files(root))
    m = Marks(fs=10_000, schema=rp.schema, n_channels=9)
    m.add_point("pulse", 4000, 2)
    for key, d, marks in ((KEY_PULSE, Decision("accept", ("pulse",)), m),
                          (KEY_EMPTY, Decision("reject"), None)):
        lg.record_decision(rp.paths, rp.schema, key, d, marks, seen_id=None,
                           stamps=rp.decision_stamps(key), fields={})
    return rp


def _verdict(rp, key, v, stratum):
    d = rp.state().decisions[key]
    lg.record_verdict(rp.paths, key, v, stamps=rp.verdict_stamps(key),
                      fields={"stratum": stratum, "audited_decision": d.kind,
                              "audited_accepted": "|".join(d.accepted)})


def test_audit_report_prints_counts_bounds_and_whether_each_group_is_short(capsys, tmp_path):
    root = make_project(tmp_path)
    rp = _decide_both(root)
    _verdict(rp, KEY_PULSE, "missed_sine", "accepted")
    code, out, _ = run(capsys, "audit-report", "--dir", root)
    assert code == 0
    assert "2 candidate(s), 2 with a live decision, 1 with a live spot-check verdict" in out
    assert "Accepted clips, round 1: 1 clip(s), 1 checked, 0 skipped." in out
    assert "All groups together, sample only: 1 of 1 counted as wrong; one-sided 99.5% " \
           "Clopper-Pearson figure over the pooled sample 100.0%" in out
    pooled = next(line for line in out.splitlines() if line.startswith("All groups together"))
    assert "upper bound" not in pooled and "not a bound" in pooled
    assert "group 1: all 1 checked, 1 wrong (100.0%), the exact share of these clips with no " \
           "bound" in out
    assert "GENOTYPE_HIDDEN" not in out, "a blind group is not named by default"
    assert "training: 0 accepted, 1 negative, 0 undecided, 0 uncertain, 1 failed spot-check, " \
           "0 held" in out
    assert "spot_check_failed" not in out
    assert "Training gates: none." in out
    assert "Checkpoints of round 1: a group is clean with none wrong among its first 125" in out
    assert ("this rule calls the group clean with probability at most 0.498%, within the 0.5% "
            "round 1 may spend") in out
    assert "so while audit.conf is unchanged all rounds together stay within 1%." in out
    assert "The rounds of this stratum so far may spend 0.5% in all: round 1 0.5% at tolerance " \
        "5.0%." in out


def test_audit_report_names_every_group_when_asked(capsys, tmp_path):
    root = make_project(tmp_path)
    rp = _decide_both(root)
    _verdict(rp, KEY_PULSE, "good", "accepted")
    code, out, _ = run(capsys, "audit-report", "--dir", root, "--show-groups")
    assert code == 0 and "GENOTYPE_HIDDEN_ALPHA: all 1 checked, 0 wrong (0.0%)" in out
    assert "group 1" not in out


def test_audit_report_shows_a_closed_training_gate(capsys, tmp_path):
    root = make_project(tmp_path, settings={"training": {"hold_rejects": True}})
    _decide_both(root)
    code, out, _ = run(capsys, "audit-report", "--dir", root)
    assert code == 0 and "1 held" in out
    assert "Training gate on Rejected clips: was song missed?: closed, 1 clip(s) held" in out


def test_audit_report_on_a_header_only_candidates_file_says_there_is_nothing_yet(capsys,
                                                                                 tmp_path):
    root = make_project(tmp_path)
    (root / "candidates.csv").write_text("clip_key,channel,genotype,rig_day\n")
    code, out, err = run(capsys, "audit-report", "--dir", root)
    assert code == 0 and "lists no clip, so there is nothing to report yet" in out and not err


def test_review_names_a_bad_dir_without_suggesting_init(capsys, tmp_path, launched):
    code, _, err = run(capsys, "review", "--dir", tmp_path / "nope", "--reviewer", "r1")
    assert code == 1 and launched[0] == []
    assert f"{tmp_path / 'nope'} is not a folder. --dir is the folder holding clips/, " \
           "candidates.csv and proposals/." in err
    assert "init" not in err


def test_an_unknown_reviewer_is_told_the_allowed_ids(capsys, tmp_path, launched):
    root = make_project(tmp_path)
    code, _, err = run(capsys, "review", "--dir", root, "--reviewer", "bob")
    assert code == 1
    assert ("unknown reviewer 'bob'. Allowed ids (assignment.annotators): r1, r2. Check "
            "--reviewer, or add the id to the settings.") in err


# --------------------------------------------------------------------------------- export

def test_export_writes_the_clips_that_train_and_a_manifest(capsys, tmp_path):
    root = make_project(tmp_path)
    _decide_both(root)
    out_dir = tmp_path / "train"
    code, out, err = run(capsys, "export", "--dir", root, "--out", out_dir)
    assert code == 0 and not err
    assert "exported 2 clip(s) that train" in out
    assert "manifest.csv lists all 2 candidate(s), with a trains column." in out
    assert "Training gates: none." in out
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        [f"{KEY_PULSE}_annotations.csv", f"{KEY_EMPTY}_annotations.csv", "manifest.csv",
         "export.json"])


def test_export_refuses_a_folder_that_is_not_empty_and_writes_nothing(capsys, tmp_path):
    root = make_project(tmp_path)
    _decide_both(root)
    out_dir = tmp_path / "train"
    out_dir.mkdir()
    (out_dir / "old.csv").write_text("x\n")
    code, _, err = run(capsys, "export", "--dir", root, "--out", out_dir)
    assert code == 1 and "is not empty" in err
    assert [p.name for p in out_dir.iterdir()] == ["old.csv"]


def test_export_with_a_bad_clip_exits_refused_and_leaves_no_folder(capsys, tmp_path):
    root = make_project(tmp_path)
    rp = _decide_both(root)
    rp.paths.annotation(KEY_EMPTY).write_text("name,start_seconds,stop_seconds,channel\n"
                                              "pulse,0.5,0.5,2\n")
    code, _, err = run(capsys, "export", "--dir", root, "--out", tmp_path / "train")
    assert code == 1 and "changed since its decision" in err
    assert not (tmp_path / "train").exists()


def test_export_on_a_header_only_candidates_file_is_refused(capsys, tmp_path):
    root = make_project(tmp_path)
    (root / "candidates.csv").write_text("clip_key\n")
    code, _, err = run(capsys, "export", "--dir", root, "--out", tmp_path / "t")
    assert code == 1 and "nothing to export" in err


def test_audit_report_refuses_a_folder_with_no_review(capsys, tmp_path):
    root = make_project(tmp_path)
    (root / "candidates.csv").unlink()
    code, _, err = run(capsys, "audit-report", "--dir", root)
    assert code == 1 and "no candidates.csv" in err


def test_audit_report_refuses_a_damaged_ledger_with_its_reason(capsys, tmp_path):
    root = make_project(tmp_path)
    (root / "review").mkdir()
    (root / "review" / "decisions.csv").write_text("clip_key,decision\nx,accept\n")
    code, _, err = run(capsys, "audit-report", "--dir", root)
    assert code == 1 and "not written by drosomark review" in err


@pytest.mark.parametrize("ext", ["command", "sh", "bat"])
def test_the_review_launchers_start_the_review_command(ext):
    text = (REPO / "scripts" / f"launch_review.{ext}").read_text(encoding="utf-8")
    assert "-m drosomark review --dir" in text and "--reviewer" in text
    assert "REVIEWER.txt" in text and "mark --dir" not in text
    if ext != "bat" and os.name != "nt":
        # Windows sets execute bits only by file type, so the check holds elsewhere.
        assert (REPO / "scripts" / f"launch_review.{ext}").stat().st_mode & 0o111
