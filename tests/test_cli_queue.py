"""`drosomark queue` and `drosomark init --review`: what they write, and each refusal."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.io import wavfile

from drosomark import cli
from drosomark.config import load_config
from drosomark.protocol.queue import (
    QUEUE_FILE,
    QUEUE_RECORD,
    assigned_from_config,
    queue_order,
    read_queue,
)
from drosomark.protocol.review.candidates import CANDIDATES_FILE

FS = 10_000


def run(capsys, *argv):
    """(exit status, stdout, stderr) of one command."""
    capsys.readouterr()
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def wav(folder, key, n=FS, ch=2):
    x = np.random.default_rng(len(key)).normal(scale=0.01, size=(n, ch)).astype(np.float32)
    wavfile.write(folder / f"{key}.wav", FS, x)


def make(tmp_path, keys, name="p", annotators="a1,a2"):
    d = tmp_path / name
    assert cli.main(["init", str(d), "--annotators", annotators]) == 0
    for k in keys:
        wav(d / "clips", k)
    return d


def queued(d):
    q = pd.read_csv(d / QUEUE_FILE, dtype=str, keep_default_na=False)
    assert list(q.columns) == ["order", "clip_key"]
    return q


KEYS = [f"clip-{i:02d}" for i in range(12)]


# ------------------------------------------------------------------------------- what it writes

def test_queue_lists_every_clip_once_numbered_from_one_and_passes_the_queue_check(capsys,
                                                                                  tmp_path):
    d = make(tmp_path, KEYS)
    code, out, err = run(capsys, "queue", "--dir", d)
    assert code == 0 and err == ""
    q = queued(d)
    assert list(q["order"]) == [str(i) for i in range(1, 13)]
    assert sorted(q["clip_key"]) == KEYS
    assert read_queue(d / QUEUE_FILE, cli.clip_files(d)) == list(q["clip_key"])
    assert "12 clip(s) in random order, seed 0" in out and QUEUE_RECORD in out
    assert f"first in the queue: {', '.join(q['clip_key'][:cli.SHOWN])} and 7 more" in out


def test_queue_takes_every_readable_format(capsys, tmp_path):
    d = make(tmp_path, ["w"])
    np.savez(d / "clips" / "z.npz", data=np.zeros((FS, 2)), samplerate=FS)
    np.save(d / "clips" / "y.npy", np.zeros((FS, 2)))
    (d / "clips" / "y.json").write_text('{"samplerate": 10000}')
    (d / "clips" / "notes.txt").write_text("not a clip\n")
    h5py = pytest.importorskip("h5py")
    with h5py.File(d / "clips" / "h.h5", "w") as f:
        f.create_dataset("data", data=np.zeros((FS, 2))).attrs["samplerate"] = FS
    code, _, err = run(capsys, "queue", "--dir", d, "--order", "name")
    assert code == 0
    assert list(queued(d)["clip_key"]) == ["h", "w", "y", "z"]
    # The .npy clip's rate file is part of that clip; only the text file is a stray.
    assert "1 file(s) in clips/ have no reader" in err and "notes.txt" in err
    assert "y.json" not in err


def test_name_order_sorts_by_clip_key_as_text(capsys, tmp_path):
    keys = ["b", "a-2", "a-10", "C"]
    d = make(tmp_path, keys)
    assert run(capsys, "queue", "--dir", d, "--order", "name")[0] == 0
    assert list(queued(d)["clip_key"]) == ["C", "a-10", "a-2", "b"]
    assert json.loads((d / QUEUE_RECORD).read_text())["seed"] is None


def test_the_same_seed_gives_the_same_queue_and_another_seed_another(capsys, tmp_path):
    orders = {}
    for name, seed in (("s5a", 5), ("s5b", 5), ("s6", 6)):
        d = make(tmp_path, KEYS, name=name)
        assert run(capsys, "queue", "--dir", d, "--seed", seed)[0] == 0
        orders[name] = list(queued(d)["clip_key"])
        assert json.loads((d / QUEUE_RECORD).read_text())["seed"] == seed
    assert orders["s5a"] == orders["s5b"]
    assert orders["s5a"] != orders["s6"]
    assert orders["s5a"] != sorted(KEYS)
    assert orders["s5a"] == queue_order(KEYS, "random", 5)


def test_without_seed_the_configured_queue_seed_is_used(capsys, tmp_path):
    d = make(tmp_path, KEYS)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    cfg["assignment"]["queue_seed"] = 9
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    code, out, _ = run(capsys, "queue", "--dir", d)
    assert code == 0 and "seed 9" in out
    assert list(queued(d)["clip_key"]) == queue_order(KEYS, "random", 9)
    assert queue_order(KEYS, "random", 9) != queue_order(KEYS, "random", 0)


def test_a_clip_added_later_keeps_the_others_in_their_order():
    before = queue_order(KEYS, "random", 3)
    after = queue_order([*KEYS, "clip-new"], "random", 3)
    assert [k for k in after if k != "clip-new"] == before


def test_the_record_holds_the_order_seed_count_and_the_queue_hash(capsys, tmp_path):
    d = make(tmp_path, KEYS)
    assert run(capsys, "queue", "--dir", d, "--seed", "4")[0] == 0
    rec = json.loads((d / QUEUE_RECORD).read_text())
    assert rec["order"] == "random" and rec["seed"] == 4 and rec["clips"] == 12
    assert rec["queue_sha256"] == hashlib.sha256((d / QUEUE_FILE).read_bytes()).hexdigest()
    assert rec["drosomark"] and re.match(r"\d{4}-\d\d-\d\dT", rec["written_utc"])


def test_a_header_only_queue_is_filled_and_a_missing_one_is_made(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    assert (d / QUEUE_FILE).read_text() == "order,clip_key\n"
    assert run(capsys, "queue", "--dir", d)[0] == 0
    (d / QUEUE_FILE).unlink()
    (d / QUEUE_RECORD).unlink()
    assert run(capsys, "queue", "--dir", d, "--order", "name")[0] == 0
    assert list(queued(d)["clip_key"]) == KEYS[:3]


def test_a_prefix_of_the_random_queue_is_what_prefix_assignment_gives(capsys, tmp_path):
    d = make(tmp_path, KEYS)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    cfg["assignment"].update(rule="prefix:4", coverage_annotator="a1")
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert run(capsys, "queue", "--dir", d)[0] == 0
    c = load_config(d / "config.yaml")
    q = list(queued(d)["clip_key"])
    assert assigned_from_config(c, d / QUEUE_FILE, "a2", cli.clip_files(d)) == q[:4]
    assert assigned_from_config(c, d / QUEUE_FILE, "a1", cli.clip_files(d)) == q
    code, out, _ = run(capsys, "progress", "--dir", d, "--annotator", "a2")
    assert code == 0 and "0 of 4 signed off" in out and f"next in queue order: {q[0]}" in out


def test_the_help_says_why_random_is_the_default(capsys):
    with pytest.raises(SystemExit):
        cli.main(["queue", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "prefix:N" in text and "random sample" in text and "default" in text


# ----------------------------------------------------------------------------------- refusals

def unchanged(d, before):
    assert (d / QUEUE_FILE).read_text() == before
    assert not (d / QUEUE_RECORD).exists()


def test_a_queue_that_lists_clips_is_never_replaced(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    text = "order,clip_key\n1,clip-02\n2,clip-00\n3,clip-01\n"
    (d / QUEUE_FILE).write_text(text)
    code, out, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and out == ""
    assert "already lists 3 clip(s)" in err and f"delete it and {QUEUE_RECORD} yourself" in err
    unchanged(d, text)


def test_a_queue_with_one_row_and_no_header_counts_as_listing_clips(capsys, tmp_path):
    d = make(tmp_path, KEYS[:1])
    (d / QUEUE_FILE).write_text("1,clip-00\n")
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "already lists 1 clip(s)" in err


def test_an_empty_clips_folder_is_refused(capsys, tmp_path):
    d = make(tmp_path, [])
    (d / "clips" / "notes.txt").write_text("not a clip")
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "holds no clip file" in err and ".wav" in err
    unchanged(d, "order,clip_key\n")


def test_a_project_with_no_clips_folder_is_refused(capsys, tmp_path):
    d = make(tmp_path, [])
    (d / "clips").rmdir()
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "has no clips/ folder" in err
    unchanged(d, "order,clip_key\n")


def test_one_clip_key_in_two_formats_is_refused(capsys, tmp_path):
    d = make(tmp_path, ["a", "b"])
    np.savez(d / "clips" / "a.npz", data=np.zeros((FS, 2)), samplerate=FS)
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "clip a has two files, a.npz and a.wav" in err
    unchanged(d, "order,clip_key\n")


@pytest.mark.parametrize("name, match", [("bad key", "whitespace"), ("CON", "device name"),
                                         ("a,b", "may hold only")])
def test_a_clip_key_the_tools_refuse_is_refused(capsys, tmp_path, name, match):
    d = make(tmp_path, ["fine"])
    wav(d / "clips", name)
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and match in err
    unchanged(d, "order,clip_key\n")


def test_a_seed_with_name_order_is_a_usage_error(capsys, tmp_path):
    d = make(tmp_path, KEYS[:2])
    code, _, err = run(capsys, "queue", "--dir", d, "--order", "name", "--seed", "1")
    assert code == cli.EXIT_USAGE and "--seed" in err
    unchanged(d, "order,clip_key\n")


@pytest.mark.parametrize("argv", [["--seed", "-1"], ["--seed", "x"], ["--order", "date"], []])
def test_a_bad_command_line_exits_2(capsys, tmp_path, argv):
    d = make(tmp_path, KEYS[:2])
    with pytest.raises(SystemExit) as exc:
        cli.main(["queue", *(["--dir", str(d)] if argv else []), *argv])
    assert exc.value.code == 2
    unchanged(d, "order,clip_key\n")


def test_a_missing_folder_is_refused(capsys, tmp_path):
    code, _, err = run(capsys, "queue", "--dir", tmp_path / "nope")
    assert code == 1 and "is not a folder" in err


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_a_bad_queue_seed_setting_is_refused(tmp_path, bad):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"assignment": {"queue_seed": bad}}))
    with pytest.raises(ValueError, match="assignment.queue_seed"):
        load_config(p)


def test_queue_order_refuses_what_it_cannot_order():
    with pytest.raises(ValueError, match="seed"):
        queue_order(["a"], "random", None)
    with pytest.raises(ValueError, match="only to the random"):
        queue_order(["a"], "name", 1)
    with pytest.raises(ValueError, match="must be one of"):
        queue_order(["a"], "date")


# ------------------------------------------------------------------------- the app opens on it

def test_the_marking_app_opens_on_the_queue_it_writes(capsys, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    d = make(tmp_path, KEYS[:3])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    w = tmp_path / "wrapper.py"
    w.write_text("from drosomark.apps.mark import main\n"
                 f"main({['--dir', str(d), '--annotator', 'a1']!r})\n")
    at = AppTest.from_file(str(w), default_timeout=60).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    first = queued(d)["clip_key"][0]
    assert any(first in s.value for s in at.subheader), [s.value for s in at.subheader]


# ---------------------------------------------------------------------------- init --review

def test_init_review_writes_a_review_project(capsys, tmp_path):
    d = tmp_path / "rev"
    code, out, _ = run(capsys, "init", "--review", d, "--annotators", "r1")
    assert code == 0 and "created a drosomark review project" in out
    assert sorted(p.name for p in d.iterdir()) == ["README.txt", CANDIDATES_FILE, "clips",
                                                   "config.yaml", "proposals"]
    assert (d / CANDIDATES_FILE).read_text() == "clip_key\n"
    assert load_config(d / "config.yaml")["assignment"]["annotators"] == ["r1"]
    readme = (d / "README.txt").read_text()
    for part in ("proposals/<clip_key>_proposals.csv", "name,start_seconds,stop_seconds,channel",
                 "clip_key", "drosomark review --dir . --reviewer <id>", ".wav",
                 "--rate <your sample rate>", cli.GUIDE_URL):
        assert part in readme, part
    assert "docs/" not in readme.replace(cli.GUIDE_URL, "") and "{" not in readme
    assert "assignment.annotators" not in readme and "10000" not in readme
    code, out, _ = run(capsys, "audit-report", "--dir", d)
    assert code == 0 and "lists no clip" in out


def test_init_review_then_a_detector_gives_a_project_the_review_opens(capsys, tmp_path):
    from drosomark.protocol.review.project import ReviewProject

    d = tmp_path / "rev"
    assert run(capsys, "init", d, "--review", "--annotators", "r1")[0] == 0
    wav(d / "clips", "c1")
    (d / "proposals" / "c1_proposals.csv").write_text(
        "name,start_seconds,stop_seconds,channel\npulse,0.5,0.5,1\n")
    (d / CANDIDATES_FILE).write_text("clip_key\nc1\n")
    rp = ReviewProject.open(load_config(d / "config.yaml"), d, cli.clip_files(d))
    assert rp.cands.keys == ["c1"]
    code, out, _ = run(capsys, "audit-report", "--dir", d)
    assert code == 0 and "1 candidate(s)" in out


@pytest.mark.parametrize("taken", ["config.yaml", CANDIDATES_FILE, "README.txt"])
def test_init_review_never_replaces_a_file(capsys, tmp_path, taken):
    d = tmp_path / "rev"
    d.mkdir()
    (d / taken).write_text("mine\n")
    code, out, err = run(capsys, "init", d, "--review")
    assert code == 1 and out == "" and taken in err and "Nothing was written" in err
    assert (d / taken).read_text() == "mine\n"
    assert [p.name for p in d.iterdir()] == [taken]


def test_init_review_refuses_a_file_where_proposals_goes(capsys, tmp_path):
    d = tmp_path / "rev"
    d.mkdir()
    (d / "proposals").write_text("")
    code, _, err = run(capsys, "init", d, "--review")
    assert code == 1 and "already holds proposals" in err
    assert [p.name for p in d.iterdir()] == ["proposals"]


def test_plain_init_says_to_write_the_queue(capsys, tmp_path):
    assert run(capsys, "init", tmp_path / "p")[0] == 0
    readme = (tmp_path / "p" / "README.txt").read_text()
    assert "drosomark queue --dir ." in readme
    assert "list every one in annotation_queue.csv" not in readme


# ------------------------------------------------------------------- the READMEs init writes

def test_the_readmes_ask_for_the_roster_only_when_init_was_not_given_one(capsys, tmp_path):
    for review in ([], ["--review"]):
        given, bare = tmp_path / f"g{len(review)}", tmp_path / f"b{len(review)}"
        assert run(capsys, "init", given, "--annotators", "a1", *review)[0] == 0
        assert run(capsys, "init", bare, *review)[0] == 0
        assert "assignment.annotators" not in (given / "README.txt").read_text()
        assert "assignment.annotators" in (bare / "README.txt").read_text()


def test_the_marking_readme_names_the_convention_the_guide_and_no_fixed_rate(capsys, tmp_path):
    assert run(capsys, "init", tmp_path / "p", "--annotators", "a1")[0] == 0
    readme = (tmp_path / "p" / "README.txt").read_text()
    assert "convention.md" in readme and "convention.path" in readme
    assert "--rate <your sample rate>" in readme and "10000" not in readme
    assert cli.GUIDE_URL in readme and "docs/" not in readme.replace(cli.GUIDE_URL, "")


def test_the_guide_url_points_at_the_guide_in_this_repository():
    import tomllib
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    urls = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["urls"]
    assert any(cli.GUIDE_URL.startswith(u.rstrip("/") + "/blob/main/") for u in urls.values())
    rel = cli.GUIDE_URL.split("/blob/main/", 1)[1]
    assert (repo / rel).is_file()


# --------------------------------------------------------- the queue once marking has started

def started(tmp_path, capsys):
    """A project whose queue is made and whose a2 has signed off one clip."""
    d = make(tmp_path, KEYS[:4])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    (d / "annotations" / "a2").mkdir()
    (d / "annotations" / "a2" / "clip-00_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\n")
    assert run(capsys, "sign-off", "--dir", d, "--annotator", "a2", "clip-00")[0] == 0
    return d


def test_queue_refuses_once_the_ledger_has_a_row_even_with_the_queue_deleted(capsys, tmp_path):
    d = started(tmp_path, capsys)
    for f in (d / "annotations" / "a2").iterdir():
        f.unlink()
    (d / QUEUE_FILE).unlink()
    (d / QUEUE_RECORD).unlink()
    code, out, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and out == ""
    assert "marking has started here" in err and "reviewed.csv holds 1 sign-off row(s)" in err
    assert "move clips between annotators" in err
    assert not (d / QUEUE_FILE).exists() and not (d / QUEUE_RECORD).exists()


def test_queue_refuses_once_an_annotator_folder_holds_a_file(capsys, tmp_path):
    d = make(tmp_path, KEYS[:4])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    (d / QUEUE_FILE).unlink()
    (d / QUEUE_RECORD).unlink()
    (d / "annotations" / "a1" / "sub").mkdir(parents=True)
    (d / "annotations" / "a1" / ".DS_Store").write_text("")
    assert run(capsys, "queue", "--dir", d)[0] == 0, "a hidden file alone is not marking"
    (d / QUEUE_FILE).unlink()
    (d / QUEUE_RECORD).unlink()
    (d / "annotations" / "a1" / "sub" / "notes.md").write_text("x\n")
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "annotations/a1 holds files (e.g. notes.md)" in err
    assert not (d / QUEUE_FILE).exists() and not (d / QUEUE_RECORD).exists()


def test_a_ledger_with_only_its_header_is_not_marking(capsys, tmp_path):
    d = make(tmp_path, KEYS[:2])
    (d / "annotations" / "reviewed.csv").write_text(
        "clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n")
    assert run(capsys, "queue", "--dir", d)[0] == 0


def test_an_existing_record_is_never_replaced(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    record = (d / QUEUE_RECORD).read_bytes()
    (d / QUEUE_FILE).unlink()
    code, _, err = run(capsys, "queue", "--dir", d, "--seed", "7")
    assert code == 1 and f"{QUEUE_RECORD} already exists" in err and "never replaced" in err
    assert (d / QUEUE_RECORD).read_bytes() == record
    assert not (d / QUEUE_FILE).exists()


def test_the_queue_is_written_before_its_record(capsys, tmp_path, monkeypatch):
    d = make(tmp_path, KEYS[:3])
    real = cli._write_new

    def fail_on_queue(path, text):
        if path.name == QUEUE_FILE:
            raise OSError("disk full")
        real(path, text)

    monkeypatch.setattr(cli, "_write_new", fail_on_queue)
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "disk full" in err
    assert not (d / QUEUE_RECORD).exists()


# ---------------------------------------------------------------- an edited queue is refused

def swapped(d):
    """Swap the clips of the first two rows, as a hand edit would; return the new text."""
    rows = (d / QUEUE_FILE).read_text().splitlines()
    a, b = rows[1].split(","), rows[2].split(",")
    rows[1], rows[2] = f"{a[0]},{b[1]}", f"{b[0]},{a[1]}"
    text = "\n".join(rows) + "\n"
    (d / QUEUE_FILE).write_text(text)
    return text


@pytest.mark.parametrize("argv", [["progress", "--annotator", "a2"],
                                  ["sign-off", "--annotator", "a2", "clip-01"],
                                  ["pack", "--annotator", "a2"],
                                  ["mark", "--annotator", "a2"]])
def test_every_command_an_annotator_runs_refuses_a_queue_edited_after_it_was_made(
        capsys, tmp_path, argv, monkeypatch):
    d = started(tmp_path, capsys)
    led = (d / "annotations" / "reviewed.csv").read_bytes()
    (d / "annotations" / "a2" / "clip-01_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\n")
    swapped(d)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("the app started"))
    code, out, err = run(capsys, argv[0], "--dir", d, *argv[1:])
    assert code == 1, (out, err)
    assert "was edited after `drosomark queue` wrote it" in err
    assert f"delete {QUEUE_RECORD}" in err and "Restore the queue" in err
    assert (d / "annotations" / "reviewed.csv").read_bytes() == led
    assert not (d / "returns").exists()


def test_the_marking_app_refuses_an_edited_queue_too(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    swapped(d)
    with pytest.raises(ValueError, match="was edited after"):
        assigned_from_config(load_config(d / "config.yaml"), d / QUEUE_FILE, "a1",
                             cli.clip_files(d))


def test_a_queue_made_by_hand_or_with_its_record_deleted_is_accepted(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    (d / QUEUE_FILE).write_text("order,clip_key\n1,clip-02\n2,clip-00\n3,clip-01\n")
    code, out, _ = run(capsys, "progress", "--dir", d, "--annotator", "a1")
    assert code == 0 and "next in queue order: clip-02" in out
    e = make(tmp_path, KEYS[:3], name="e")
    assert run(capsys, "queue", "--dir", e)[0] == 0
    swapped(e)
    (e / QUEUE_RECORD).unlink()
    assert run(capsys, "progress", "--dir", e, "--annotator", "a1")[0] == 0


def test_an_unreadable_record_is_refused(capsys, tmp_path):
    d = make(tmp_path, KEYS[:3])
    assert run(capsys, "queue", "--dir", d)[0] == 0
    (d / QUEUE_RECORD).write_text("{not json")
    code, _, err = run(capsys, "progress", "--dir", d, "--annotator", "a1")
    assert code == 1 and "cannot be read" in err


# ------------------------------------------------------------- keys that differ only in case

def test_clip_files_refuses_two_keys_that_differ_only_in_case(capsys, tmp_path):
    d = make(tmp_path, ["Fly_1", "b"])
    np.savez(d / "clips" / "fly_1.npz", data=np.zeros((FS, 2)), samplerate=FS)
    code, _, err = run(capsys, "queue", "--dir", d)
    assert code == 1 and "Fly_1.wav and fly_1.npz" in err and "differ only in case" in err
    unchanged(d, "order,clip_key\n")


def test_queue_order_refuses_two_keys_that_differ_only_in_case():
    for order, seed in (("random", 0), ("name", None)):
        with pytest.raises(ValueError, match="Clip_1 and clip_1 differ only in case"):
            queue_order(["clip_1", "x", "Clip_1"], order, seed)


def test_candidates_refuse_two_keys_that_differ_only_in_case_by_row(tmp_path):
    from drosomark.protocol.review.candidates import read_candidates

    path = tmp_path / CANDIDATES_FILE
    path.write_text("clip_key\nx\nFly_1\nfly_1\n")
    with pytest.raises(ValueError, match="rows 3 and 4 hold clip keys that differ only in case"):
        read_candidates(path, load_config(), {"x", "Fly_1", "fly_1"})
