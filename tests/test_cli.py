"""The command line: each command's happy path, and each refusal with its status and message."""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import drosomark
from drosomark import cli
from drosomark.config import default_config_text, load_config
from drosomark.protocol.ledger import REVIEW_COLUMNS, REVIEW_LEDGER
from drosomark.protocol.queue import read_queue

FS = 10_000
KEYS = ["ka", "kb", "kc"]
HEADER = "name,start_seconds,stop_seconds,channel\n"
SHA0 = "0" * 64
REPO = Path(__file__).resolve().parents[1]


def run(capsys, *argv):
    """(exit status, stdout, stderr) of one command."""
    capsys.readouterr()
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def project(tmp_path):
    """A project with three two-channel clips in the queue and empty annotation files for a1."""
    d = tmp_path / "proj"
    assert cli.main(["init", str(d), "--annotators", "a1,a2"]) == 0
    rng = np.random.default_rng(0)
    for k in KEYS:
        np.savez(d / "clips" / f"{k}.npz", data=rng.normal(size=(FS, 2)), samplerate=FS)
    pd.DataFrame({"order": [1, 2, 3], "clip_key": KEYS}).to_csv(d / "annotation_queue.csv",
                                                                index=False)
    mine = d / "annotations" / "a1"
    mine.mkdir()
    for k in KEYS:
        (mine / f"{k}_annotations.csv").write_text(HEADER, encoding="utf-8")
    return d


def marks(project, key, body, who="a1"):
    (project / "annotations" / who / f"{key}_annotations.csv").write_text(HEADER + body,
                                                                          encoding="utf-8")


def ledger_rows(project):
    p = project / "annotations" / REVIEW_LEDGER
    return None if not p.exists() else pd.read_csv(p, dtype=str, keep_default_na=False)


def configure(project, **sections):
    """Overwrite config.yaml with only `sections` over the defaults, keeping the roster."""
    over = {"assignment": {"annotators": ["a1", "a2"]}}
    for k, v in sections.items():
        over.setdefault(k, {}).update(v) if isinstance(v, dict) else over.update({k: v})
    (project / "config.yaml").write_text(yaml.safe_dump(over), encoding="utf-8")


@pytest.fixture
def conv(project):
    p = project / "convention.md"
    p.write_bytes(b"CONVENTION VERSION: `v1`.\nMark the largest excursion.\n")
    configure(project, convention={"path": "convention.md"})
    return p


# ------------------------------------------------------------------------------------ general

def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"drosomark {drosomark.__version__}"
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0
    for name in ("init", "mark", "sign-off", "progress", "pack", "check-config"):
        assert name in out


@pytest.mark.parametrize("argv", [[], ["frobnicate"], ["sign-off", "--dir", "x"],
                                  ["check-config", "--rate", "-5"], ["mark", "--dir", "x",
                                                                     "--annotator", "a1",
                                                                     "--port", "70000"]])
def test_a_wrong_command_line_exits_2(capsys, argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_a_refusal_has_no_traceback_unless_debug(capsys, tmp_path):
    code, out, err = run(capsys, "progress", "--dir", tmp_path / "none", "--annotator", "a1")
    assert code == 1 and out == ""
    assert err.startswith("drosomark progress: error: ") and "Traceback" not in err
    for argv in (["--debug", "progress"], ["progress", "--debug"]):
        code, _, err = run(capsys, *argv, "--dir", tmp_path / "none", "--annotator", "a1")
        assert code == 1 and "Traceback" in err and "is not a folder" in err


def test_python_dash_m_runs_the_command_line():
    out = subprocess.run([sys.executable, "-m", "drosomark", "--version"], capture_output=True,
                         text=True, check=False)
    assert out.returncode == 0 and out.stdout.strip() == f"drosomark {drosomark.__version__}"


def test_the_console_script_is_declared():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert '[project.scripts]\ndrosomark = "drosomark.cli:main"' in text


# --------------------------------------------------------------------------------------- init

def test_init_writes_a_project_that_loads(capsys, tmp_path):
    d = tmp_path / "new"
    code, out, _ = run(capsys, "init", d)
    assert code == 0 and "created a drosomark project" in out
    assert sorted(p.name for p in d.iterdir()) == ["README.txt", "annotation_queue.csv",
                                                   "annotations", "clips", "config.yaml"]
    assert (d / "config.yaml").read_text(encoding="utf-8") == default_config_text()
    assert list((d / "annotations").iterdir()) == [] and list((d / "clips").iterdir()) == []
    assert (d / "annotation_queue.csv").read_text(encoding="utf-8") == "order,clip_key\n"
    assert read_queue(d / "annotation_queue.csv", []) == []
    readme = (d / "README.txt").read_text(encoding="utf-8")
    for part in (cli.CONFIG_FILE, f"{cli.CLIPS_DIR}/", cli.QUEUE_FILE,
                 f"{cli.ANNOTATIONS_DIR}/<id>/", f"{cli.ANNOTATIONS_DIR}/{REVIEW_LEDGER}"):
        assert part in readme


def test_init_fills_the_roster_and_keeps_the_comments(capsys, tmp_path):
    assert run(capsys, "init", tmp_path / "p", "--annotators", "a1, a2")[0] == 0
    text = (tmp_path / "p" / "config.yaml").read_text(encoding="utf-8")
    assert re.search(r"^  annotators: \[a1, a2\] +# every id", text, re.M)
    assert "# Who marks what." in text
    assert load_config(tmp_path / "p" / "config.yaml")["assignment"]["annotators"] == ["a1", "a2"]


@pytest.mark.parametrize("ids, match", [("a1,a1", "repeats an id"), ("a 1", "whitespace"),
                                        ("../x", "path separator")])
def test_init_refuses_a_bad_roster_and_writes_nothing(capsys, tmp_path, ids, match):
    code, _, err = run(capsys, "init", tmp_path / "p", "--annotators", ids)
    assert code == 1 and match in err
    assert not (tmp_path / "p").exists()


def test_init_never_overwrites_and_lists_every_clash(capsys, tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    (d / "config.yaml").write_text("mine: 1\n", encoding="utf-8")
    (d / "README.txt").write_text("my notes\n", encoding="utf-8")
    code, out, err = run(capsys, "init", d)
    assert code == 1 and out == ""
    assert "README.txt, config.yaml" in err and "Nothing was written" in err
    assert (d / "config.yaml").read_text(encoding="utf-8") == "mine: 1\n"
    assert (d / "README.txt").read_text(encoding="utf-8") == "my notes\n"
    assert sorted(p.name for p in d.iterdir()) == ["README.txt", "config.yaml"]


def test_init_refuses_a_file_where_a_folder_goes(capsys, tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    (d / "clips").write_text("", encoding="utf-8")
    code, _, err = run(capsys, "init", d)
    assert code == 1 and "already holds clips" in err and "Nothing was written" in err
    assert sorted(p.name for p in d.iterdir()) == ["clips"]


def test_init_into_an_existing_empty_folder_and_a_file_path(capsys, tmp_path):
    (tmp_path / "empty").mkdir()
    assert run(capsys, "init", tmp_path / "empty")[0] == 0
    (tmp_path / "f").write_text("", encoding="utf-8")
    code, _, err = run(capsys, "init", tmp_path / "f")
    assert code == 1 and "is not a folder" in err


# --------------------------------------------------------------------------------------- mark

@pytest.fixture
def app(monkeypatch, tmp_path):
    """A stand-in app file, so these tests do not depend on the app's own code."""
    f = tmp_path / "app" / "mark.py"
    f.parent.mkdir()
    f.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "_app_path", lambda: f)
    return f


@pytest.fixture
def launched(monkeypatch, app):
    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    return calls


def test_mark_launches_streamlit_with_the_arguments(capsys, project, launched, app):
    code, _, _ = run(capsys, "mark", "--dir", project, "--annotator", "a1", "--port", "8600")
    assert code == 0 and len(launched) == 1
    cmd = launched[0]
    assert cmd[:5] == [sys.executable, "-m", "streamlit", "run", str(app)]
    assert cmd[cmd.index("--server.port") + 1] == "8600"
    tail = cmd[cmd.index("--") + 1:]
    assert tail == ["--dir", str(project.resolve()), "--annotator", "a1",
                    "--config", str((project / "config.yaml").resolve())]
    assert cmd.index("--server.port") < cmd.index("--")


def test_mark_without_a_port_picks_a_free_one_and_prints_its_address(capsys, project, launched,
                                                                    tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("assignment: {annotators: [zz]}\n", encoding="utf-8")
    code, out, _ = run(capsys, "mark", "--dir", project, "--annotator", "zz", "--config", other)
    assert code == 0
    cmd = launched[0]
    port = cmd[cmd.index("--server.port") + 1]
    assert f"http://localhost:{port}" in out and "Ctrl+C" in out
    assert cmd[-2:] == ["--config", str(other.resolve())]


def test_mark_hides_streamlits_banner_and_prompts(capsys, project, launched):
    run(capsys, "mark", "--dir", project, "--annotator", "a1", "--port", "8600")
    cmd = launched[0]
    assert cmd[cmd.index("--logger.hideWelcomeMessage") + 1] == "true"
    assert cmd[cmd.index("--client.toolbarMode") + 1] == "viewer"


def test_free_port_skips_a_port_already_in_use():
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("localhost", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert cli.free_port("localhost", start=taken, tries=5) != taken


def test_mark_without_a_project_config_uses_the_defaults(capsys, project, launched):
    (project / "config.yaml").unlink()
    code, _, err = run(capsys, "mark", "--dir", project, "--annotator", "a1")
    assert code == 1 and "no annotators are configured in the packaged defaults" in err
    assert launched == []


def test_the_app_path_is_the_packaged_mark_module():
    assert cli._app_path() == Path(drosomark.__file__).parent / "apps" / "mark.py"


def test_mark_returns_the_apps_exit_status(capsys, project, monkeypatch, app):
    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd, check=False: subprocess.CompletedProcess(cmd, 3))
    assert run(capsys, "mark", "--dir", project, "--annotator", "a1")[0] == 3


def test_mark_without_streamlit_says_how_to_install_it(capsys, project, launched, monkeypatch):
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name, *a: None if name == "streamlit" else real(name, *a))
    code, out, err = run(capsys, "mark", "--dir", project, "--annotator", "a1")
    assert code == 1 and out == "" and launched == []
    assert cli.APP_EXTRA in err and "Traceback" not in err


def test_mark_without_the_app_file_is_refused(capsys, project, launched, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_app_path", lambda: tmp_path / "missing" / "mark.py")
    code, _, err = run(capsys, "mark", "--dir", project, "--annotator", "a1")
    assert code == 1 and "no marking app" in err and launched == []


@pytest.mark.parametrize("annotator, match", [("zz", "unknown annotator 'zz'"),
                                              ("a 1", "whitespace"), ("", "blank")])
def test_mark_refuses_an_annotator_before_launching(capsys, project, launched, annotator, match):
    code, _, err = run(capsys, "mark", "--dir", project, "--annotator", annotator)
    assert code == 1 and match in err and launched == []


def test_mark_refuses_a_folder_that_is_not_a_project(capsys, project, launched, tmp_path):
    code, _, err = run(capsys, "mark", "--dir", tmp_path / "nope", "--annotator", "a1")
    assert code == 1 and "drosomark init" in err
    (project / "annotation_queue.csv").unlink()
    code, _, err = run(capsys, "mark", "--dir", project, "--annotator", "a1")
    assert code == 1 and "annotation_queue.csv" in err and launched == []


# ----------------------------------------------------------------------------------- sign-off

def test_sign_off_writes_one_row_per_clip_and_shows_the_marks(capsys, project):
    marks(project, "ka", "pulse,0.1,0.1,0\npulse,0.2,0.2,1\nsine,0.3,0.5,0\n")
    code, out, err = run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka", "kb")
    assert code == 0 and err == ""
    led = ledger_rows(project)
    assert list(led.columns) == list(REVIEW_COLUMNS)
    assert list(led["clip_key"]) == ["ka", "kb"] and set(led["annotator"]) == {"a1"}
    assert set(led["classes"]) == {"pulse|sine"}
    assert set(led["convention_version"]) == {""} and set(led["convention_sha256"]) == {""}
    assert "created the sign-off ledger" in out
    assert "  ka: 2 pulse, 1 sine\n" in out and "  kb: no marks: signed off as empty\n" in out
    assert "you have signed off 2 of your 3 clip(s)" in out


def test_sign_off_default_classes_are_every_configured_class(capsys, project):
    configure(project, classes=[
        {"name": "pulse", "kind": "point", "hotkey": "P", "span_s": 0.03, "colour": "#d62728"},
        {"name": "sine", "kind": "interval", "hotkey": "S", "span_s": 0.1, "colour": "#2ca02c"},
        {"name": "clack", "kind": "point", "hotkey": "C", "span_s": 0.03, "colour": "#000000"}])
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0
    assert ledger_rows(project)["classes"].iloc[0] == "pulse|sine|clack"


def test_sign_off_collapses_repeated_classes(capsys, project):
    code, _, _ = run(capsys, "sign-off", "--dir", project, "--annotator", "a1",
                     "--classes", "sine,pulse,pulse", "ka")
    assert code == 0 and ledger_rows(project)["classes"].iloc[0] == "pulse|sine"


def test_a_hand_added_ledger_column_survives_the_next_sign_off(capsys, project):
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0
    p = project / "annotations" / REVIEW_LEDGER
    led = pd.read_csv(p, dtype=str, keep_default_na=False).assign(note="edge unclear")
    led.to_csv(p, index=False)
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "kb")[0] == 0
    after = ledger_rows(project)
    assert after.loc[after["clip_key"] == "ka", "note"].iloc[0] == "edge unclear"


def refused(capsys, project, *argv, match):
    """Run a sign-off that must be refused; check its message and that the ledger is unchanged."""
    p = project / "annotations" / REVIEW_LEDGER
    before = p.read_bytes() if p.exists() else None
    code, out, err = run(capsys, "sign-off", "--dir", project, *argv)
    assert code == 1, (out, err)
    assert match in err, err
    assert "Traceback" not in err
    assert (p.read_bytes() if p.exists() else None) == before
    return err


def test_a_second_row_for_the_same_pass_is_refused(capsys, project):
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0
    refused(capsys, project, "--annotator", "a1", "--classes", "pulse", "ka",
            match="already carry a sign-off by 'a1'")
    assert ledger_rows(project)["classes"].tolist() == ["pulse|sine"]


def test_one_unknown_key_in_a_batch_writes_nothing(capsys, project):
    err = refused(capsys, project, "--annotator", "a1", "ka", "kb", "kdeadbeef",
                  match="in no row of the queue")
    assert "Nothing was written" in err
    assert ledger_rows(project) is None


def test_the_same_key_twice_is_refused(capsys, project):
    refused(capsys, project, "--annotator", "a1", "ka", "ka", match="same clip was given twice")


@pytest.mark.parametrize("classes", ["quiver", ",", "pulse,quiver"])
def test_a_class_outside_the_schema_is_refused(capsys, project, classes):
    refused(capsys, project, "--annotator", "a1", "--classes", classes, "ka",
            match="must be a non-empty subset")


@pytest.mark.parametrize("annotator, match", [("someone_else", "unknown annotator"),
                                              ("   ", "blank"), ("a1/..", "path separator")])
def test_an_annotator_outside_the_roster_or_unfit_is_refused(capsys, project, annotator, match):
    refused(capsys, project, "--annotator", annotator, "ka", match=match)


def test_an_empty_roster_is_refused(capsys, project):
    (project / "config.yaml").unlink()
    refused(capsys, project, "--annotator", "a1", "ka", match="roster is empty")


def test_no_clip_named_is_refused(capsys, project):
    refused(capsys, project, "--annotator", "a1", match="name at least one clip")


def test_a_clip_never_assigned_is_refused(capsys, project):
    configure(project, assignment={"rule": "prefix:1", "coverage_annotator": "a2"})
    refused(capsys, project, "--annotator", "a1", "kc",
            match="never assigned to annotator 'a1'")
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0


def test_marks_saved_next_to_the_audio_are_refused(capsys, project):
    (project / "clips" / "ka_annotations.csv").write_text(HEADER + "pulse,0.1,0.1,0\n",
                                                          encoding="utf-8")
    refused(capsys, project, "--annotator", "a1", "ka", match="next to the audio")


def test_a_stray_beside_marks_in_the_right_place_is_not_refused(capsys, project):
    (project / "clips" / "ka_annotations.csv").write_text(HEADER + "pulse,0.1,0.1,0\n",
                                                          encoding="utf-8")
    marks(project, "ka", "pulse,0.2,0.2,0\n")
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0


def test_an_empty_stray_beside_an_empty_file_is_not_a_lost_pass(capsys, project):
    (project / "clips" / "ka_annotations.csv").write_text(HEADER, encoding="utf-8")
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0


def test_a_clip_with_no_marks_file_signs_off_as_examined_and_empty(capsys, project):
    f = project / "annotations" / "a1" / "kb_annotations.csv"
    f.unlink()
    code, out, err = run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka", "kb")
    assert code == 0, err
    assert "1 clip(s) had no marks file (kb); an empty one was written" in out
    assert f.read_text() == HEADER and sorted(ledger_rows(project)["clip_key"]) == ["ka", "kb"]


def test_a_mark_outside_the_clip_is_refused_at_sign_off(capsys, project):
    marks(project, "ka", "pulse,1.0,1.0,0\n")          # the clips are one second long
    refused(capsys, project, "--annotator", "a1", "ka", match="outside the clip")
    marks(project, "ka", "pulse,0.9999,0.9999,0\n")      # the clip's last sample
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0


def test_a_mark_off_the_sample_grid_is_refused_at_sign_off(capsys, project):
    marks(project, "ka", "pulse,0.10005,0.10005,0\n")
    refused(capsys, project, "--annotator", "a1", "ka", match="not on the sample grid")


def test_an_unreadable_annotation_file_is_refused(capsys, project):
    marks(project, "ka", "quiver,0.1,0.1,0\n")
    refused(capsys, project, "--annotator", "a1", "ka", match="cannot be read as an annotation")


def test_one_pulse_marked_twice_is_refused(capsys, project):
    marks(project, "ka", "pulse,0.1000,0.1000,0\npulse,0.1020,0.1020,1\n")
    refused(capsys, project, "--annotator", "a1", "ka", match="closer than 5 ms")


def test_a_clip_that_cannot_be_read_is_refused_by_name(capsys, project):
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    (project / "clips" / "ka.npz").write_bytes(b"not a zip")
    refused(capsys, project, "--annotator", "a1", "ka", match="cannot read clip ka")


def test_two_files_for_one_clip_are_refused(capsys, project):
    shutil.copy(project / "clips" / "ka.npz", project / "clips" / "ka.npy")
    refused(capsys, project, "--annotator", "a1", "ka", match="clip ka has two files")


def test_hidden_files_in_clips_are_not_clips(capsys, project):
    (project / "clips" / "._ka.npz").write_bytes(b"\x00\x05")
    assert sorted(cli.clip_files(project)) == KEYS
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0


def test_a_queue_that_names_a_clip_with_no_file_is_refused(capsys, project):
    (project / "clips" / "kc.npz").unlink()
    refused(capsys, project, "--annotator", "a1", "ka", match="name different clips")


# ------------------------------------------------------------------- sign-off, convention

def test_sign_off_under_a_convention_stamps_its_version_and_hash(capsys, project, conv):
    code, _, _ = run(capsys, "sign-off", "--dir", project, "--annotator", "a1",
                     "--convention-version", "v1", "ka")
    assert code == 0
    import hashlib
    r = ledger_rows(project).iloc[0]
    assert r["convention_version"] == "v1"
    assert r["convention_sha256"] == hashlib.sha256(conv.read_bytes()).hexdigest()


def test_the_version_is_required_when_a_convention_is_configured(capsys, project, conv):
    err = refused(capsys, project, "--annotator", "a1", "ka",
                  match="--convention-version is required")
    assert "v1" not in err.replace(str(project), "")
    refused(capsys, project, "--annotator", "a1", "--convention-version", "  ", "ka",
            match="--convention-version is required")


def test_a_version_the_convention_does_not_state_is_refused(capsys, project, conv):
    refused(capsys, project, "--annotator", "a1", "--convention-version", "v2", "ka",
            match="does not match")


def test_a_version_with_no_convention_configured_is_refused(capsys, project):
    refused(capsys, project, "--annotator", "a1", "--convention-version", "v1", "ka",
            match="no convention is configured")


def test_a_crlf_convention_is_refused(capsys, project, conv):
    conv.write_bytes(conv.read_bytes().replace(b"\n", b"\r\n"))
    refused(capsys, project, "--annotator", "a1", "--convention-version", "v1", "ka",
            match="Windows line endings")


def test_a_missing_convention_file_is_refused(capsys, project, conv):
    conv.unlink()
    refused(capsys, project, "--annotator", "a1", "--convention-version", "v1", "ka",
            match="cannot read the marking convention")


def test_a_clip_signed_under_another_convention_cannot_gain_a_row(capsys, project, conv):
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1",
               "--convention-version", "v1", "ka")[0] == 0
    conv.write_bytes(b"CONVENTION VERSION: `v2`.\nMark the onset.\n")
    (project / "annotations" / "a2").mkdir()
    marks(project, "ka", "", who="a2")
    refused(capsys, project, "--annotator", "a2", "--convention-version", "v2", "ka",
            match="under a different convention")


# ----------------------------------------------------------------------------------- progress

def test_progress_with_no_ledger(capsys, project):
    marks(project, "kb", "pulse,0.1,0.1,0\n")
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0 and err == ""
    assert out.splitlines() == [
        "a1: 0 of 3 signed off, 3 to go", "next in queue order: ka",
        "There is no sign-off ledger yet. Your first sign-off creates it.",
        "marked but not signed off: 1: kb",
        "  Sign a clip off once every class is marked on it. Until then it reads as a clip "
        "nobody opened."]


def test_progress_counts_only_sign_offs_under_the_current_convention(capsys, project, conv):
    import hashlib
    live = hashlib.sha256(conv.read_bytes()).hexdigest()
    rows = [{"clip_key": "ka", "annotator": "a1", "classes": "pulse|sine",
             "reviewed_utc": "2026-11-12T00:00:00+00:00", "convention_version": "v1",
             "convention_sha256": live},
            {"clip_key": "kb", "annotator": "a1", "classes": "pulse|sine",
             "reviewed_utc": "2026-10-20T00:00:00+00:00", "convention_version": "v0",
             "convention_sha256": "7" * 64}]
    pd.DataFrame(rows, columns=list(REVIEW_COLUMNS)).to_csv(
        project / "annotations" / REVIEW_LEDGER, index=False)
    before = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0
    assert "a1: 1 of 3 signed off, 2 to go" in out
    assert "next in queue order: kb" in out
    assert "1 sign-off(s) by a1 were made under a different convention" in err
    assert "version 'v0'" in err
    after = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    assert after == before, "progress must write nothing"


def test_progress_when_everything_is_signed_off(capsys, project):
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", *KEYS)[0] == 0
    code, out, _ = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0 and "a1: 3 of 3 signed off, 0 to go" in out
    assert "(none, every assigned clip is signed off)" in out


def test_progress_follows_the_assignment_and_warns_outside_it(capsys, project):
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "kc")[0] == 0
    configure(project, assignment={"rule": "prefix:2", "coverage_annotator": "a2"})
    marks(project, "kb", "sine,0.1,0.2,0\n")
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0
    assert "a1: 0 of 2 signed off, 2 to go" in out and "marked but not signed off: 1: kb" in out
    assert "1 signed-off clip(s) are outside your assignment (e.g. kc)" in err


def test_progress_lists_at_most_five_then_counts_the_rest(capsys, tmp_path):
    d = tmp_path / "p"
    assert cli.main(["init", str(d), "--annotators", "a1"]) == 0
    keys = [f"k{i}" for i in range(7)]
    (d / "annotations" / "a1").mkdir()
    for k in keys:
        np.savez(d / "clips" / f"{k}.npz", data=np.ones((10, 1)), samplerate=FS)
        marks(d, k, "pulse,0.0001,0.0001,0\n")
    pd.DataFrame({"order": range(7), "clip_key": keys}).to_csv(d / "annotation_queue.csv",
                                                              index=False)
    out = run(capsys, "progress", "--dir", d, "--annotator", "a1")[1]
    assert "marked but not signed off: 7: k0, k1, k2, k3, k4 and 2 more" in out


def test_progress_reports_an_unreadable_file(capsys, project):
    marks(project, "kb", "quiver,0.1,0.1,0\n")
    code, _, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 0 and "1 annotation file(s) cannot be read" in err


@pytest.mark.parametrize("annotator, match", [("zz", "unknown annotator"), ("", "blank")])
def test_progress_refuses_an_unknown_annotator(capsys, project, annotator, match):
    code, out, err = run(capsys, "progress", "--dir", project, "--annotator", annotator)
    assert code == 1 and out == "" and match in err


def test_progress_refuses_a_broken_ledger(capsys, project):
    (project / "annotations" / REVIEW_LEDGER).write_text("clip_key,annotator\nka,a1\n",
                                                         encoding="utf-8")
    code, _, err = run(capsys, "progress", "--dir", project, "--annotator", "a1")
    assert code == 1 and "missing column(s)" in err


# --------------------------------------------------------------------------------------- pack

def test_pack_writes_the_return_zip(capsys, project):
    marks(project, "ka", "pulse,0.1,0.1,0\n")
    assert run(capsys, "sign-off", "--dir", project, "--annotator", "a1", "ka")[0] == 0
    code, out, _ = run(capsys, "pack", "--dir", project, "--annotator", "a1")
    assert code == 0
    zips = list((project / "returns").glob("return_a1_*.zip"))
    assert len(zips) == 1 and str(zips[0]) in out
    with zipfile.ZipFile(zips[0]) as z:
        names = z.namelist()
        assert names == [f"annotations/a1/{k}_annotations.csv" for k in KEYS] + ["reviewed_a1.csv"]
        assert z.read("annotations/a1/ka_annotations.csv") == (
            project / "annotations" / "a1" / "ka_annotations.csv").read_bytes()
    assert "3 file(s)" in out and "and your sign-off rows" in out


def test_pack_to_a_chosen_folder_with_no_sign_offs(capsys, project, tmp_path):
    code, out, _ = run(capsys, "pack", "--dir", project, "--annotator", "a1",
                       "--out", tmp_path / "out")
    assert code == 0 and "no sign-off rows yet" in out
    (z,) = (tmp_path / "out").glob("*.zip")
    assert "reviewed_a1.csv" not in zipfile.ZipFile(z).namelist()


def test_pack_refuses_a_missing_folder_and_an_output_inside_it(capsys, project):
    code, _, err = run(capsys, "pack", "--dir", project, "--annotator", "a2")
    assert code == 1 and "is not a folder" in err
    code, _, err = run(capsys, "pack", "--dir", project, "--annotator", "a1",
                       "--out", project / "annotations" / "a1" / "out")
    assert code == 1 and "inside" in err
    assert not (project / "annotations" / "a1" / "out").exists()


# ------------------------------------------------------------------------------- check-config

def test_check_config_at_10_khz(capsys):
    code, out, _ = run(capsys, "check-config", "--rate", FS)
    assert code == 0 and out.rstrip().endswith("ok")
    assert "settings: the packaged defaults" in out
    assert "at 10000 Hz:" in out
    assert "point spectrogram: 256-sample window, 224 overlap" in out
    assert "interval spectrogram: 800-sample window, 700 overlap" in out
    assert "padding 2000 samples" in out


def test_check_config_refuses_a_rate_too_low_for_the_point_band(capsys):
    code, out, err = run(capsys, "check-config", "--rate", 1000)
    assert code == 1 and "ok" not in out.split()
    assert "at 1000 Hz" in err and "display.point_band_hz" in err and "Nyquist" in err


def test_check_config_names_the_file_and_its_convention(capsys, project, conv):
    code, out, _ = run(capsys, "check-config", project / "config.yaml")
    assert code == 0
    assert f"settings: {project / 'config.yaml'}" in out
    assert "version 'v1'" in out and "annotators: a1, a2" in out
    assert "pass --rate" in out


def test_check_config_full_prints_every_setting(capsys):
    code, out, _ = run(capsys, "check-config", "--full")
    assert code == 0
    dumped = yaml.safe_load(out.split("# every setting, defaults included\n", 1)[1]
                            .rsplit("\nok", 1)[0])
    assert dumped == load_config().raw


@pytest.mark.parametrize("text, match", [
    ("marking: {duplicate_warn_mss: 5}\n", "unknown setting `marking.duplicate_warn_mss`"),
    ("marking: [1\n", "not valid YAML"),
    ("- 1\n", "mapping of settings"),
    ("classes: [{name: Pulse, kind: point, hotkey: P, span_s: 0.1, colour: red}]\n",
     "lower case"),
    ("display: {point_band_hz: [600, 100]}\n", "display.point_band_hz"),
    ("convention: {path: missing.md}\n", "cannot read the marking convention")])
def test_check_config_refuses_a_bad_file(capsys, tmp_path, text, match):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    code, out, err = run(capsys, "check-config", p)
    assert code == 1 and out == "", out
    assert match in err and "Traceback" not in err


def test_check_config_refuses_a_missing_file(capsys, tmp_path):
    code, _, err = run(capsys, "check-config", tmp_path / "nope.yaml")
    assert code == 1 and "no settings file" in err


def test_check_config_shows_a_settings_warning(capsys, tmp_path, monkeypatch):
    import warnings

    import drosomark.cli as cli_mod
    real = cli_mod.load_config

    def warning_load(path):
        warnings.warn("a setting looks odd", UserWarning, stacklevel=2)
        return real(path)
    monkeypatch.setattr(cli_mod, "load_config", warning_load)
    p = tmp_path / "c.yaml"
    p.write_text("audit: {min_audited: 3}\n", encoding="utf-8")
    code, out, err = run(capsys, "check-config", p)
    assert code == 0 and err.startswith("warning: a setting looks odd")
    assert "Checkpoints of round 1: a group is clean with none wrong among its first 125" in out


# ---------------------------------------------------------------------------------- launchers

@pytest.mark.skipif(os.name == "nt", reason="the shell launchers run on macOS and Linux")
@pytest.mark.parametrize("name", ["launch_mark.sh", "launch_mark.command"])
def test_the_shell_launchers_find_python_and_the_annotator(tmp_path, name):
    d = tmp_path / "proj"
    d.mkdir()
    shutil.copy(REPO / "scripts" / name, d / name)
    record = tmp_path / "calls.txt"
    stub = d / ".venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    stub.write_text(f'#!/bin/sh\nprintf "%s|" "$@" >> "{record}"\necho >> "{record}"\n',
                    encoding="utf-8")
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DROSOMARK_")}

    (d / "ANNOTATOR.txt").write_bytes(b"\r\n  a1  \r\n")
    out = subprocess.run(["bash", str(d / name)], env=env, capture_output=True, text=True,
                         input="", check=False)
    assert out.returncode == 0, out.stderr
    calls = record.read_text(encoding="utf-8").splitlines()
    assert calls[-1] == f"-m|drosomark|mark|--dir|{d}|--annotator|a1|"

    (d / "ANNOTATOR.txt").unlink()
    out = subprocess.run(["bash", str(d / name)], env=env, capture_output=True, text=True,
                         input=" a2 \n", check=False)
    assert out.returncode == 0, out.stderr
    assert record.read_text(encoding="utf-8").splitlines()[-1].endswith("--annotator|a2|")

    out = subprocess.run(["bash", str(d / name)], env=env, capture_output=True, text=True,
                         input="\n\n", check=False)
    assert out.returncode == 1 and "no annotator id given" in out.stderr

    other = tmp_path / "py"
    other.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    other.chmod(0o755)
    out = subprocess.run(["bash", str(d / name)], env={**env, "DROSOMARK_PYTHON": str(other)},
                         capture_output=True, text=True, input="\n", check=False)
    # The launcher says the command of cli.APP_EXTRA, without its "in the drosomark folder".
    command = cli.APP_EXTRA.split(" in the ")[0]
    assert out.returncode == 1 and command in out.stderr


def test_the_launchers_share_one_header_and_the_bat_uses_crlf():
    heads = {}
    for name, mark in (("launch_mark.sh", "#"), ("launch_mark.command", "#"),
                       ("launch_mark.bat", "rem")):
        text = (REPO / "scripts" / name).read_bytes().decode("ascii")
        lines = [ln.removeprefix(mark).strip() for ln in text.splitlines()
                 if ln.startswith(mark + " ") and "launch_mark" not in ln and "Open" not in ln]
        heads[name] = [ln for ln in lines[:8]]
        assert "ANNOTATOR.txt" in text and "DROSOMARK_CONDA_ENV" in text
        assert "DROSOMARK_PYTHON" in text and "DROSOMARK_DIR" in text
    assert heads["launch_mark.sh"][:6] == heads["launch_mark.command"][:6]
    bat = (REPO / "scripts" / "launch_mark.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"")
    for name in ("launch_mark.sh", "launch_mark.command"):
        assert os.access(REPO / "scripts" / name, os.X_OK)


# ------------------------------------------------------------------- the app's launch options

def test_mark_opens_a_light_viewer_only_app_on_this_computer(capsys, project, launched):
    assert run(capsys, "mark", "--dir", project, "--annotator", "a1")[0] == 0
    cmd = launched[0]
    head = cmd[:cmd.index("--")]

    def opt(name):
        return head[head.index(name) + 1]
    assert opt("--theme.base") == "light"
    assert opt("--client.toolbarMode") == "viewer"
    assert opt("--browser.gatherUsageStats") == "false"
    assert opt("--server.address") == "localhost"


def test_mark_host_opens_the_app_to_another_address(capsys, project, launched):
    assert run(capsys, "mark", "--dir", project, "--annotator", "a1", "--host", "0.0.0.0")[0] == 0
    head = launched[0][:launched[0].index("--")]
    assert head[head.index("--server.address") + 1] == "0.0.0.0"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(["mark", "--help"])
    assert "--host ADDRESS" in capsys.readouterr().out


def test_ctrl_c_while_marking_exits_130(capsys, project, monkeypatch, app):
    def interrupted(cmd, check=False):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli.subprocess, "run", interrupted)
    assert run(capsys, "mark", "--dir", project, "--annotator", "a1")[0] == cli.EXIT_INTERRUPTED
    assert cli.EXIT_INTERRUPTED == 130


def test_ctrl_c_in_any_command_exits_130_without_a_traceback(capsys, monkeypatch):
    def interrupted(args):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "cmd_check_config", interrupted)
    code, _, err = run(capsys, "check-config")
    assert code == 130 and "Traceback" not in err and "stopped" in err


def test_mark_starts_without_matplotlib(capsys, project, launched, monkeypatch):
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name, *a: None if name == "matplotlib" else real(name, *a))
    code, _, err = run(capsys, "mark", "--dir", project, "--annotator", "a1")
    assert code == 0 and len(launched) == 1, err


def test_no_source_file_imports_matplotlib():
    src = Path(cli.__file__).resolve().parent
    users = [p.name for p in src.rglob("*.py") if "matplotlib" in p.read_text(encoding="utf-8")]
    assert not users, users


def test_a_relative_config_is_resolved_from_the_current_folder(capsys, tmp_path, monkeypatch):
    (tmp_path / "rel.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert cli.config_path("rel.yaml", None) == tmp_path / "rel.yaml"
    code, out, _ = run(capsys, "check-config", "rel.yaml")
    assert code == 0 and f"settings: {tmp_path / 'rel.yaml'}" in out


def test_init_readme_lists_the_formats_this_install_reads(monkeypatch):
    monkeypatch.setattr(cli, "registered_extensions", lambda: (".npz", ".flac"))
    assert "(.npz, .flac;" in cli.readme()
    assert "{" not in cli.readme() and "}" not in cli.readme()


def test_pack_refuses_a_practice_set_and_writes_nothing(capsys, project):
    (project / cli.PRACTICE_MARKER).write_text("practice\n", encoding="utf-8")
    code, _, err = run(capsys, "pack", "--dir", project, "--annotator", "a1")
    assert code == 1 and "practice set" in err and cli.ANSWERS_FILE in err
    assert not (project / "returns").exists()


@pytest.mark.skipif(os.name == "nt", reason="the shell launchers run on macOS and Linux")
@pytest.mark.parametrize("name", ["launch_mark.sh", "launch_mark.command"])
def test_a_launcher_in_a_folder_with_a_space_reports_the_apps_status(tmp_path, name):
    d = tmp_path / "my project"
    d.mkdir()
    shutil.copy(REPO / "scripts" / name, d / name)
    record = tmp_path / "calls.txt"
    stub = d / ".venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    stub.write_text(f'#!/bin/sh\n[ "$1" = "-c" ] && exit 0\nprintf "%s|" "$@" >> "{record}"\n'
                    "exit 3\n", encoding="utf-8")
    stub.chmod(0o755)
    (d / "ANNOTATOR.txt").write_text("; who marks here\na1\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("DROSOMARK_")}
    out = subprocess.run(["bash", str(d / name)], env=env, capture_output=True, text=True,
                         input="\n", check=False)
    assert out.returncode == 1 and "status 3" in out.stderr
    assert record.read_text(encoding="utf-8") == f"-m|drosomark|mark|--dir|{d}|--annotator|a1|"
