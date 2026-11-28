"""The walkthrough in docs/your-own-data.md runs as written, and every error and output it quotes
is what the tools print.

The walkthrough test follows the page from top to bottom: it saves each file the page says to
save, merges each settings block into the file it names, and runs each shell line. `drosomark
mark` and `drosomark review` open the app headless, with the argument list the command line
would pass it, and make one mark or one decision.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.io import wavfile

from drosomark import cli
from drosomark.config import load_config
from drosomark.protocol.review.candidates import screen_key, seeded_order

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs" / "your-own-data.md"
FS = 10_000
N_CH = 4
RECORDING_S = 65
PULSE_EVERY_S = 0.5

_BLOCK = re.compile(r"```(\w+)\n(.*?)```", re.S)
_SAVE = re.compile(r"Save\s+this\s+as\s+`([^`]+)`")
_ADD = re.compile(r"change\s+the\s+existing\s+`\w+:`\s+block\s+in\s+`([^`]+)`\s+to:", re.I)
_QUOTED = re.compile(r"<!-- (error|output):([\w-]+) -->\n```text\n(.*?)\n```", re.S)


def guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def write_recording(path: Path, seed: int = 1) -> None:
    """Four channels of noise, with a pulse every half second on channel 2."""
    rng = np.random.default_rng(seed)
    n = RECORDING_S * FS
    x = 0.01 * rng.standard_normal((n, N_CH))
    half = int(0.006 * FS)
    t = np.arange(-half, half + 1) / FS
    pulse = 0.3 * np.exp(-t ** 2 / (2 * 0.0015 ** 2)) * np.cos(2 * np.pi * 300 * t)
    for c in np.arange(PULSE_EVERY_S, RECORDING_S - 1, PULSE_EVERY_S):
        i = round(c * FS)
        x[i - half:i + half + 1, 2] += pulse
    wavfile.write(path, FS, x.astype(np.float32))


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# ---------------------------------------------------------------------------- the page's steps

def steps(text: str) -> list[tuple]:
    """The page's actions in order: ("save", path, body), ("add", path, body) or ("shell", line).
    Quoted errors and outputs are skipped; a code block with no action is refused."""
    out, last = [], 0
    for m in _BLOCK.finditer(text):
        lang, body = m.group(1), m.group(2)
        before = text[last:m.start()]
        last = m.end()
        if lang == "text":
            continue
        if lang == "bash":
            out += [("shell", ln) for ln in body.splitlines() if ln.strip()]
            continue
        save, add = _SAVE.findall(before), _ADD.findall(before)
        if save:
            out.append(("save", save[-1], body))
        elif add and lang == "yaml":
            out.append(("add", add[-1], body))
        else:
            raise AssertionError(f"a {lang} block that says neither where to save it nor what "
                                 f"to add it to: {body[:60]!r}")
    return out


def test_the_page_has_the_steps_in_order():
    heads = re.findall(r"^## (\d+)\. ", guide(), re.M)
    assert heads == [str(i) for i in range(1, 10)]
    shell = [s[1] for s in steps(guide()) if s[0] == "shell"]
    used = [shlex.split(ln)[1] for ln in shell if ln.startswith("drosomark ")]
    for cmd in ("init", "check-config", "queue", "mark", "progress", "pack", "review",
                "audit-report", "export"):
        assert cmd in used, cmd
    assert used.index("queue") < used.index("mark") < used.index("progress")
    assert used.index("init") < used.index("check-config") < used.index("queue")


# ------------------------------------------------------------------------------ the two apps

def app_argv(words: list[str], project: Path) -> list[str]:
    """The arguments `drosomark mark` or `drosomark review` passes to its app."""
    args = cli.build_parser().parse_args(words)
    path = cli.config_path(args.config, project)
    if args.command == "mark":
        cmd = cli.mark_command(Path("mark.py"), project, args.annotator, path, None)
    else:
        cmd = cli.app_command(Path("review.py"), project, ["--reviewer", args.reviewer], path,
                              None)
    return cmd[cmd.index("--") + 1:]


def app_test(module: str, argv: list[str], where: Path):
    from streamlit.testing.v1 import AppTest

    w = where / f"wrapper_{uuid.uuid4().hex[:8]}.py"
    w.write_text(f"from drosomark.apps.{module} import main\nmain({argv!r})\n", encoding="utf-8")
    return AppTest.from_file(str(w), default_timeout=120)


def ok(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def mark_one_and_sign_off(project: Path, argv: list[str], clicks: list) -> str:
    """Open the marking app as the command line would, mark one pulse at the view's centre and
    sign the clip off. Returns the clip's key."""
    at = ok(app_test("mark", argv, project.parent).run())
    key = pd.read_csv(project / cli.QUEUE_FILE, dtype=str)["clip_key"].iloc[0]
    assert any(key in s.value for s in at.subheader), [s.value for s in at.subheader]
    at.button(key="mode_P").click().run()
    n = round(float(at.number_input(key=f"centre_{key}").value) * FS)
    clicks.append({"pick_w": [n]})
    ok(at.run())
    ok(at.run())
    marks = pd.read_csv(project / "annotations" / "a1" / f"{key}_annotations.csv")
    assert list(marks["name"]) == ["pulse"] and marks["start_seconds"].iloc[0] == n / FS
    for c in ("pulse", "sine"):
        at.checkbox(key=f"done_{c}_{key}").check().run()
    at.button(key="sign_off").click().run()
    if "sign_anyway" in [b.key for b in at.button]:
        at.button(key="sign_anyway").click().run()
    ok(at)
    return key


def decide_one(project: Path, argv: list[str]) -> str:
    """Open the review app as the command line would and accept the first clip."""
    at = ok(app_test("review", argv, project.parent).run())
    keys = pd.read_csv(project / "candidates.csv", dtype=str)["clip_key"].tolist()
    cfg = yaml.safe_load((project / "config.yaml").read_text())
    seed = int(cfg["audit"]["review_seed"])
    key = seeded_order(keys, seed)[0]
    sk = screen_key(key, seed)
    at.button(key=f"accept_{sk}").click().run()
    if f"accept_anyway_{sk}" in [str(b.key) for b in at.button]:
        # A second press sooner than the decision gap is read as a double press.
        time.sleep(float(cfg["review"]["min_decision_gap_s"]) + 0.1)
        at.button(key=f"accept_anyway_{sk}").click().run()
    ok(at)
    return key


# ------------------------------------------------------------------------------ the walkthrough

def shell(line: str, cwd: Path, capsys, apps: dict[str, Callable]) -> str:
    """Run one shell line from the page; return what a drosomark command printed."""
    words = shlex.split(line, comments=True)
    if words[0] == "drosomark":
        globbed = []
        for w in words:       # the shell expands a pattern into the files it matches
            found = sorted(str(f.relative_to(cwd)) for f in cwd.glob(w)) if "*" in w else [w]
            assert found, (line, w, "matches nothing")
            globbed += found
        words = globbed
        if words[1] in apps:
            apps[words[1]](words[1:])
            return ""
        capsys.readouterr()
        code = cli.main(words[1:])
        out = capsys.readouterr()
        assert code == 0, (line, out.err)
        return out.out
    if words[0] == "python":
        subprocess.run([sys.executable, *words[1:]], cwd=cwd, check=True, capture_output=True)
    elif words[0] == "cp":
        src, dst = words[1:]
        found = sorted(cwd.glob(src))
        assert found, (line, "copies nothing")
        for f in found:
            shutil.copy2(f, cwd / dst)
    elif words[:2] == ["mkdir", "-p"]:
        (cwd / words[2]).mkdir(parents=True, exist_ok=True)
    else:
        raise AssertionError(f"the walkthrough cannot run {line!r}")
    return ""


def test_the_walkthrough_runs_from_a_recording_to_a_signed_off_and_a_reviewed_clip(
        tmp_path, monkeypatch, capsys, clicks):
    pytest.importorskip("streamlit")
    monkeypatch.chdir(tmp_path)
    write_recording(tmp_path / "long_recording.wav")
    write_recording(tmp_path / "second_recording.wav", seed=2)
    done: dict[str, str] = {}

    def mark(words):
        where = tmp_path / words[words.index("--dir") + 1]
        done["marked_in"] = where
        done["marked"] = mark_one_and_sign_off(where, app_argv(words, where), clicks)

    def review(words):
        done["decided"] = decide_one(tmp_path / "my_review",
                                     app_argv(words, tmp_path / "my_review"))

    printed = []
    for step in steps(guide()):
        if step[0] == "save":
            (tmp_path / step[1]).write_text(step[2], encoding="utf-8", newline="\n")
        elif step[0] == "add":
            path = tmp_path / step[1]
            cfg = _merge(yaml.safe_load(path.read_text()), yaml.safe_load(step[2]))
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        else:
            printed.append((step[1], shell(step[1], tmp_path, capsys,
                                           {"mark": mark, "review": review})))

    clips = sorted(p.name for p in (tmp_path / "my_clips").glob("*.wav"))
    assert clips == [f"long_recording_{s * FS:010d}.wav" for s in (0, 20, 40)]
    for c in clips:
        rate, x = wavfile.read(tmp_path / "my_clips" / c)
        assert rate == FS and x.shape == (20 * FS, N_CH)
    _, first = wavfile.read(tmp_path / "long_recording.wav")
    np.testing.assert_array_equal(wavfile.read(tmp_path / "my_clips" / clips[1])[1],
                                  first[20 * FS:40 * FS])

    project = tmp_path / "my_project"
    led = pd.read_csv(project / "annotations" / "reviewed.csv", dtype=str, keep_default_na=False)
    assert list(led["clip_key"]) == [done["marked"]] and list(led["convention_version"]) == ["v1"]
    progress = [out for line, out in printed if line.startswith("drosomark progress")]
    assert progress[0].startswith("a1: 1 of 3 signed off, 2 to go")
    assert progress[-1].startswith("a1: 1 of 3 signed off, 2 to go")
    # The annotator marked in their hand-out; the owner's copy has the marks by collecting them.
    assert done["marked_in"] == tmp_path / "handout_a1"
    assert list((tmp_path / "handout_a1" / "returns").glob("return_a1_*.zip"))
    assert (project / "annotations" / "a1" / f"{done['marked']}_annotations.csv").is_file()

    review = tmp_path / "my_review"
    proposed = pd.read_csv(review / "proposals" / f"{done['decided']}_proposals.csv")
    assert len(proposed) >= 30 and set(proposed["channel"]) == {2}
    cands = pd.read_csv(review / "candidates.csv", dtype=str)
    assert list(cands.columns) == ["clip_key", "channel"] and set(cands["channel"]) == {"2"}
    review_clips = sorted(p.name for p in (tmp_path / "my_review_clips").glob("*.wav"))
    assert review_clips == [f"second_recording_{s * FS:010d}.wav" for s in (0, 20, 40)]
    assert sorted(cands["clip_key"]) == [c.removesuffix(".wav") for c in review_clips]
    # The test set and the training set share no recording.
    marked = set(pd.read_csv(project / cli.QUEUE_FILE, dtype=str)["clip_key"])
    assert marked and not marked & set(cands["clip_key"])
    assert load_config(review / "config.yaml")["channels"]["count"] == N_CH
    dec = pd.read_csv(review / "review" / "decisions.csv", dtype=str)
    assert list(dec["clip_key"]) == [done["decided"]]
    manifest = pd.read_csv(tmp_path / "my_training_set" / "manifest.csv", dtype=str)
    assert sorted(manifest["clip_key"]) == sorted(cands["clip_key"])
    row = manifest.set_index("clip_key").loc[done["decided"]]
    assert row["decision"] == "accept" and row["status"] == "held" and row["trains"] == "False"
    assert not (manifest["trains"] == "True").any()
    # Each project's clips.csv names its own recording, and the hand-out is one annotator's.
    table = pd.read_csv(project / "clips.csv", dtype=str)
    assert set(table["recording"]) == {"long_recording.wav"}
    assert set(pd.read_csv(review / "clips.csv", dtype=str)["recording"]) == \
        {"second_recording.wav"}
    assert (tmp_path / "handout_a1" / "config.yaml").is_file()


def test_collecting_a_return_into_another_copy_restores_the_sign_off(tmp_path, monkeypatch,
                                                                     capsys):
    """`collect`, as the page runs it, brings one return into a fresh copy of the project."""
    (line,) = [s[1] for s in steps(guide())
               if s[0] == "shell" and s[1].startswith("drosomark collect")]
    assert shlex.split(line)[1:4] == ["collect", "--dir", "my_project"]
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "theirs"
    assert cli.main(["init", str(src), "--annotators", "a1"]) == 0
    for k in ("k1", "k2"):
        wavfile.write(src / "clips" / f"{k}.wav", FS, np.zeros((FS, 2), dtype=np.float32))
    assert cli.main(["queue", "--dir", str(src)]) == 0
    (src / "annotations" / "a1").mkdir()
    (src / "annotations" / "a1" / "k1_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\npulse,0.5,0.5,1\n")
    assert cli.main(["sign-off", "--dir", str(src), "--annotator", "a1", "k1"]) == 0
    assert cli.main(["pack", "--dir", str(src), "--annotator", "a1", "--out", "returned"]) == 0
    shutil.copytree(src, tmp_path / "my_project",
                    ignore=shutil.ignore_patterns("annotations", "returns"))
    (tmp_path / "my_project" / "annotations").mkdir()
    zips = [str(z) for z in sorted((tmp_path / "returned").glob("return_a1_*.zip"))]
    assert len(zips) == 1
    for _ in range(2):        # collecting twice adds nothing
        assert cli.main(["collect", "--dir", "my_project", *zips]) == 0
    capsys.readouterr()
    assert cli.main(["progress", "--dir", "my_project", "--annotator", "a1"]) == 0
    assert capsys.readouterr().out.startswith("a1: 1 of 2 signed off, 1 to go")
    led = pd.read_csv(tmp_path / "my_project" / "annotations" / "reviewed.csv", dtype=str)
    assert len(led) == 1
    assert (tmp_path / "my_project" / "annotations" / "a1" / "k1_annotations.csv").is_file()


def saved(name: str) -> str:
    (code,) = [s[2] for s in steps(guide()) if s[:2] == ("save", name)]
    return code


def test_the_cutting_recipe_gives_every_short_window_its_own_file(tmp_path):
    """Windows under a second each get a file of their own, named by their first sample."""
    code = saved("cut_clips.py")
    assert "window_s = 20.0" in code
    (tmp_path / "cut_clips.py").write_text(code.replace("window_s = 20.0", "window_s = 0.5"))
    rate = 8_000
    x = np.arange(3 * rate * 2, dtype=np.int16).reshape(-1, 2)
    wavfile.write(tmp_path / "long_recording.wav", rate, x)
    run = subprocess.run([sys.executable, "cut_clips.py", "long_recording.wav", "my_clips"],
                         cwd=tmp_path, check=True, capture_output=True, text=True)
    printed = run.stdout.split()
    files = sorted(p.name for p in (tmp_path / "my_clips").glob("*.wav"))
    n = rate // 2
    assert len(printed) == len(set(printed)) == len(files) == 6
    assert files == sorted(printed) == [f"long_recording_{i * n:010d}.wav" for i in range(6)]
    for i, f in enumerate(files):
        np.testing.assert_array_equal(wavfile.read(tmp_path / "my_clips" / f)[1],
                                      x[i * n:(i + 1) * n])
    table = pd.read_csv(tmp_path / "my_clips" / "clips.csv", dtype=str)
    assert list(table["clip_key"]) == [f.removesuffix(".wav") for f in files]
    assert list(table["start_sample"]) == [str(i * n) for i in range(6)]
    assert set(table["n_samples"]) == {str(n)} and set(table["recording"]) == {"long_recording.wav"}


def test_the_look_over_counts_in_step_2_follow_from_the_defaults():
    cfg = load_config()
    window = float(re.search(r"window_s = ([\d.]+)", saved("cut_clips.py")).group(1))
    text = " ".join(guide().split())
    pages = window / float(cfg["marking"]["context_strip_s"])
    views = window / float(cfg["review"]["sweep_max_view_s"])
    assert f"{pages:g} pages for a {window:g} s clip at the defaults" in text
    assert f"{views:g} of them for a {window:g} s clip at the defaults" in text
    assert max(float(s) for s in cfg["marking"]["spans_s"]) == window


def test_collect_takes_two_annotators_and_ignores_an_older_zip_after_a_newer(
        tmp_path, monkeypatch, capsys):
    from drosomark.protocol.returns import package_return

    monkeypatch.chdir(tmp_path)
    p = _project(Path("my_project"), ("k1", "k2"))
    assert cli.main(["queue", "--dir", str(p)]) == 0
    head = "clip_key,annotator,classes,reviewed_utc,convention_version,convention_sha256\n"
    empty = "name,start_seconds,stop_seconds,channel\n"

    def zip_from(who, stamp, files, rows):
        src = tmp_path / f"src_{who}_{stamp}" / "annotations"
        (src / who).mkdir(parents=True)
        for name, text in files.items():
            (src / who / name).write_text(text)
        (src / "reviewed.csv").write_text(head + "".join(
            f"{k},{who},pulse|sine,{when},,\n" for k, when in rows))
        return package_return(src / who, src / "reviewed.csv", tmp_path / "returned", who,
                              stamp)[0]

    old = zip_from("a1", "20261101T100000Z", {"k1_annotations.csv": empty},
                   [("k1", "2026-11-01T10:00:00+00:00")])
    hidden = old.rename(tmp_path / old.name)
    zip_from("a1", "20261102T100000Z", {"k1_annotations.csv": empty + "pulse,0.5,0.5,1\n"},
             [("k1", "2026-11-02T10:00:00+00:00"), ("k2", "2026-11-02T10:00:00+00:00")])
    zip_from("a2", "20261101T120000Z", {"k2_annotations.csv": empty},
             [("k2", "2026-11-01T12:00:00+00:00")])

    def collect() -> str:
        capsys.readouterr()
        zips = [str(z) for z in sorted((tmp_path / "returned").glob("return_*.zip"))]
        assert cli.main(["collect", "--dir", str(p), *zips]) == 0
        return capsys.readouterr().out

    collect()
    hidden.rename(tmp_path / "returned" / hidden.name)     # the older zip arrives last
    out = collect()
    assert f"{hidden.name}: not newer than the last return collected from a1" in out
    marks = (p / "annotations" / "a1" / "k1_annotations.csv").read_text()
    assert marks.endswith("pulse,0.5,0.5,1\n")
    led = pd.read_csv(p / "annotations" / "reviewed.csv", dtype=str)
    got = sorted(zip(led["clip_key"], led["annotator"], led["reviewed_utc"], strict=True))
    assert got == [("k1", "a1", "2026-11-02T10:00:00+00:00"),
                   ("k2", "a1", "2026-11-02T10:00:00+00:00"),
                   ("k2", "a2", "2026-11-01T12:00:00+00:00")]


# ------------------------------------------------------------------- the errors the page quotes

def _err(capsys, *argv) -> str:
    capsys.readouterr()
    assert cli.main([str(a) for a in argv]) == cli.EXIT_REFUSED
    return capsys.readouterr().err.strip()


def _project(root: Path, keys=("long_recording_0000000000", "long_recording_0000200000",
                               "long_recording_0000400000")) -> Path:
    assert cli.main(["init", str(root), "--annotators", "a1,a2"]) == 0
    for k in keys:
        wavfile.write(root / "clips" / f"{k}.wav", FS, np.zeros((FS, N_CH), dtype=np.float32))
    return root


def e_transposed(tmp, capsys):
    from drosomark.readers import load_clip

    np.savez(tmp / "c.npz", data=np.zeros((N_CH, 20 * FS)), samplerate=FS)
    with pytest.raises(ValueError) as exc:
        load_clip(tmp / "c.npz")
    return str(exc.value)


def e_clip_key(tmp, capsys):
    p = _project(Path("my_project"), ())
    wavfile.write(p / "clips" / "long recording_0000000000.wav", FS, np.zeros((FS, 1)))
    return _err(capsys, "queue", "--dir", p)


def e_init_exists(tmp, capsys):
    assert cli.main(["init", "my_project"]) == 0
    return _err(capsys, "init", "my_project", "--annotators", "a1,a2")


def e_nyquist(tmp, capsys):
    _project(Path("my_project"))
    return _err(capsys, "check-config", "my_project/config.yaml", "--rate", "1000")


def e_queue_exists(tmp, capsys):
    p = _project(Path("my_project"))
    assert cli.main(["queue", "--dir", str(p)]) == 0
    return _err(capsys, "queue", "--dir", p)


def e_queue_started(tmp, capsys):
    p = _project(Path("my_project"))
    assert cli.main(["queue", "--dir", str(p)]) == 0
    (p / "annotations" / "a1").mkdir()
    (p / "annotations" / "a1" / "long_recording_0000000000_annotations.csv").write_text(
        "name,start_seconds,stop_seconds,channel\n")
    (p / cli.QUEUE_FILE).unlink()
    (p / cli.QUEUE_RECORD).unlink()
    return _err(capsys, "queue", "--dir", p)


def e_queue_edited(tmp, capsys):
    p = _project(Path("my_project"))
    assert cli.main(["queue", "--dir", str(p)]) == 0
    rows = (p / cli.QUEUE_FILE).read_text().splitlines()
    rows[1], rows[2] = rows[1].split(",")[0] + "," + rows[2].split(",")[1], \
        rows[2].split(",")[0] + "," + rows[1].split(",")[1]
    (p / cli.QUEUE_FILE).write_text("\n".join(rows) + "\n")
    return _err(capsys, "progress", "--dir", p, "--annotator", "a1")


def e_two_files(tmp, capsys):
    p = _project(Path("my_project"))
    np.savez(p / "clips" / "long_recording_0000000000.npz", data=np.zeros((FS, 2)),
             samplerate=FS)
    return _err(capsys, "queue", "--dir", p)


def e_convention(tmp, capsys):
    p = _project(Path("my_project"))
    (p / "convention.md").write_text("# Marking rules\n", newline="\n")
    cfg = _merge(yaml.safe_load((p / "config.yaml").read_text()),
                 {"convention": {"path": "convention.md"}})
    (p / "config.yaml").write_text(yaml.safe_dump(cfg))
    return _err(capsys, "check-config", p / "config.yaml")


def e_unknown_annotator(tmp, capsys):
    p = _project(Path("my_project"))
    assert cli.main(["queue", "--dir", str(p)]) == 0
    return _err(capsys, "mark", "--dir", p, "--annotator", "a3")


def e_queue_mismatch(tmp, capsys):
    pytest.importorskip("streamlit")
    from drosomark.apps import mark

    p = _project(Path("my_project"))
    with pytest.raises(mark.LaunchRefused) as exc:
        mark.launch(["--dir", str(p), "--annotator", "a1"])
    return str(exc.value)


def e_pack_empty(tmp, capsys):
    p = _project(Path("my_project"))
    return _err(capsys, "pack", "--dir", p, "--annotator", "a2")


def e_candidate_no_clip(tmp, capsys):
    assert cli.main(["init", "my_review", "--review", "--annotators", "r1"]) == 0
    (Path("my_review") / "candidates.csv").write_text("clip_key\nlong_recording_0000000000\n")
    return _err(capsys, "audit-report", "--dir", "my_review")


def o_queue(tmp, capsys):
    p = _project(Path("my_project"))
    capsys.readouterr()
    assert cli.main(["queue", "--dir", str(p)]) == 0
    return "\n".join(capsys.readouterr().out.splitlines())


PRODUCERS = {("error", "transposed"): e_transposed, ("error", "clip-key"): e_clip_key,
             ("error", "init-exists"): e_init_exists, ("error", "nyquist"): e_nyquist,
             ("error", "queue-exists"): e_queue_exists, ("error", "two-files"): e_two_files,
             ("error", "queue-started"): e_queue_started, ("error", "queue-edited"): e_queue_edited,
             ("error", "convention"): e_convention,
             ("error", "unknown-annotator"): e_unknown_annotator,
             ("error", "queue-mismatch"): e_queue_mismatch, ("error", "pack-empty"): e_pack_empty,
             ("error", "candidate-no-clip"): e_candidate_no_clip, ("output", "queue"): o_queue}


def quoted() -> dict[tuple[str, str], str]:
    return {(kind, name): body for kind, name, body in _QUOTED.findall(guide())}


def test_every_quoted_error_and_output_has_a_check_and_every_check_a_quote():
    assert set(quoted()) == set(PRODUCERS)
    assert guide().count("<!-- error:") + guide().count("<!-- output:") == len(PRODUCERS)


def matches(shown: str, real: str) -> bool:
    """Whether `real` is `shown` with each `…` standing for some text."""
    parts = [re.escape(" ".join(p.split())) for p in shown.split("…")]
    return re.fullmatch(".*?".join(parts), " ".join(real.split()), re.S) is not None


@pytest.mark.parametrize("which", list(PRODUCERS), ids=lambda w: f"{w[0]}:{w[1]}")
def test_every_quoted_error_and_output_is_what_the_tool_prints(which, tmp_path, monkeypatch,
                                                                capsys):
    monkeypatch.chdir(tmp_path)
    real = PRODUCERS[which](tmp_path, capsys)
    shown = quoted()[which]
    if os.sep == "\\":     # the guide writes paths with /, Windows prints them with \\
        shown, real = shown.replace("\\", "/"), real.replace("\\", "/")
    assert matches(shown, real), f"\nguide: {shown}\ntool:  {real}"


def test_the_matcher_needs_every_fixed_part():
    assert matches("a … c", "a b c")
    assert not matches("a … c", "a b d")
    assert not matches("x a … c", "a b c")
    assert not matches("a … c", "a b c and more")
