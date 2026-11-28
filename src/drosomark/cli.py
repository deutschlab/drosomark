"""The `drosomark` command line.

A project is one folder:

    config.yaml               the settings (optional; the packaged defaults apply without it)
    clips/                    one file per clip, named <clip_key>.<ext>
    annotation_queue.csv      the clips in marking order: `order,clip_key`
    annotations/<id>/         each annotator's marks, one <clip_key>_annotations.csv per clip
    annotations/reviewed.csv  the sign-off ledger, shared by every annotator

`drosomark queue` writes the queue from the clips, and records how it ordered them in
`annotation_queue.json`.

A project reviewed from a detector's proposals holds `clips/`, `candidates.csv` (the clips to
review), `proposals/<clip_key>_proposals.csv` (written by the detector) and `review/` (written by
`drosomark review`). `drosomark init --review` starts one.

Exit status: 0 done, 1 refused or failed, 2 the command line itself is wrong, 130 stopped with
Ctrl+C.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import traceback
import warnings
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import numpy as np
import yaml

from drosomark import __version__
from drosomark._io import is_lock_file
from drosomark.config import Config, default_config_text, load_config
from drosomark.protocol.convention import configured_convention, stamp_from_config
from drosomark.protocol.gold import clip_origins, export_gold, read_gold_export
from drosomark.protocol.ledger import (
    ANNOTATION_SHA256,
    CHANGED,
    CLASS_SEPARATOR,
    CURRENT,
    REVIEW_LEDGER,
    UNVERIFIED,
    SignOffRefused,
    read_ledger_from_config,
    sign_off_from_config,
    sign_off_state,
)
from drosomark.protocol.marks import (
    ANNOTATION_SUFFIX,
    annotation_path,
    marked_classes,
    read_annotation,
)
from drosomark.protocol.names import case_clash, check_annotator_id, check_clip_key
from drosomark.protocol.queue import (
    QUEUE_COLUMNS,
    QUEUE_FILE,
    QUEUE_ORDERS,
    QUEUE_RECORD,
    assigned_clip_keys,
    check_queue_record,
    queue_order,
    queue_text,
    read_queue,
)
from drosomark.protocol.returns import (
    collect_return,
    make_handout,
    new_pack_stamp,
    package_return,
)
from drosomark.protocol.review.candidates import (
    CANDIDATES_FILE,
    CHANNEL_COLUMN,
    PROPOSAL_COLUMNS,
    PROPOSALS_DIR,
    PROPOSALS_SUFFIX,
)
from drosomark.protocol.score import cluster_bootstrap, point_offsets, score_pairs, totals
from drosomark.readers import (
    import_readers,
    load_clip,
    reader_for,
    registered_extensions,
)
from drosomark.stats.bootstrap import MIN_CLUSTERS

CONFIG_FILE = "config.yaml"
CLIPS_DIR = "clips"
ANNOTATIONS_DIR = "annotations"
README_FILE = "README.txt"
RETURNS_DIR = "returns"
PRACTICE_MARKER = "PRACTICE.txt"   # a folder holding this file is a practice set
ANSWERS_FILE = "answers.csv"       # the practice set's true marks
APP_EXTRA = 'python -m pip install ".[app]" in the drosomark folder'
# How many clip keys a progress line lists before it says "and N more".
SHOWN = 5

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
# The app listens on this address only, so it is not reachable from other computers.
DEFAULT_HOST = "localhost"


class Refused(Exception):
    """An expected refusal: printed as one message, without a traceback."""


# ------------------------------------------------------------------------------- the project

def _project(path: str | Path) -> Path:
    d = Path(path).expanduser()
    if not d.is_dir():
        raise Refused(f"{d} is not a folder. Create a project with `drosomark init {d}`.")
    return d.resolve()


def config_path(given: str | None, project: Path | None) -> Path | None:
    """The settings file: `given` if set, else `<project>/config.yaml` if it exists, else None
    (the packaged defaults). A relative `given` is taken from the current folder."""
    if given is not None:
        return Path(given).expanduser().absolute()
    if project is not None and (project / CONFIG_FILE).is_file():
        return project / CONFIG_FILE
    return None


def _load(path: Path | None) -> Config:
    """The configuration at `path` (None: the packaged defaults), its warnings sent to stderr."""
    where = str(path) if path is not None else "the packaged defaults"
    if path is not None and not path.is_file():
        raise Refused(f"no settings file at {path}.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cfg = load_config(path)
        except yaml.YAMLError as exc:
            raise Refused(f"{where} is not valid YAML: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            raise Refused(f"{where}: {msg}") from exc
        try:
            import_readers(cfg["readers"], None if path is None else path.parent)
        except ValueError as exc:
            raise Refused(f"{where}: {exc}") from exc
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    return cfg


def _annotator(value: str, cfg: Config, flag: str = "--annotator") -> str:
    try:
        annotator = check_annotator_id(value)
    except ValueError as exc:
        raise Refused(f"{flag}: {exc}") from exc
    roster = cfg["assignment"]["annotators"]
    if not roster:
        where = cfg.source or "the packaged defaults"
        raise Refused(f"no annotators are configured in {where}. List the ids allowed to sign off "
                      "under assignment.annotators.")
    if annotator not in roster:
        raise Refused(unknown_id(flag.lstrip("-"), annotator, roster))
    return annotator


def unknown_id(role: str, given: str, roster: Sequence[str]) -> str:
    """The refusal for an id not in the roster."""
    return (f"unknown {role} {given!r}. Allowed ids (assignment.annotators): "
            f"{', '.join(roster)}. Check --{role}, or add the id to the settings.")


def clip_files(project: Path, folder: Path | None = None) -> dict[str, Path]:
    """`{clip_key: file}` for every clip in `<project>/clips` (or in `folder`), by the registered
    readers' suffixes.

    Hidden files are skipped. Two files for one key, two keys that differ only in case, and a
    name that cannot be a clip key are refused.
    """
    folder = project / CLIPS_DIR if folder is None else folder
    if not folder.is_dir():
        raise Refused(f"{project} has no {CLIPS_DIR}/ folder, so it holds no clips."
                      if folder == project / CLIPS_DIR else f"{folder} is not a folder.")
    known = set(registered_extensions())
    out: dict[str, Path] = {}
    for f in sorted(folder.iterdir()):
        if f.name.startswith(".") or not f.is_file() or f.suffix.lower() not in known:
            continue
        key = f.stem
        try:
            check_clip_key(key)
        except ValueError as exc:
            raise Refused(f"{f}: {exc}") from exc
        if key in out:
            raise Refused(f"clip {key} has two files, {out[key].name} and {f.name}. Keep one.")
        out[key] = f
    clash = case_clash(out)
    if clash:
        a, b = sorted((out[clash[0]], out[clash[1]]), key=lambda f: f.name)
        raise Refused(f"clips {a.name} and {b.name} have keys that differ only in case. On macOS "
                      "and Windows their marks files are one file, so one clip's marks would "
                      "overwrite the other's. Rename one of them.")
    return out


def check_queue(project: Path) -> None:
    """Refuse a queue edited after `drosomark queue` wrote it (see `check_queue_record`)."""
    try:
        check_queue_record(project / QUEUE_FILE)
    except (OSError, ValueError) as exc:
        raise Refused(str(exc)) from exc


def _queue(project: Path, clips: dict[str, Path]) -> list[str]:
    try:
        return read_queue(project / QUEUE_FILE, clips)
    except (OSError, ValueError) as exc:
        raise Refused(str(exc)) from exc


def _marked(path: Path, cfg: Config) -> set[str] | None:
    """The classes the file marks; None when it cannot be read."""
    if path.stat().st_size == 0:
        return set()
    try:
        return marked_classes(path, cfg.schema)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------- init

GUIDE_URL = "https://github.com/deutschlab/drosomark/blob/main/docs/your-own-data.md"

_README = """\
drosomark project
=================

  config.yaml               the settings; change only what differs for your rig
  clips/                    one file per clip, named <clip_key>.<ext>
                            ({extensions}; .npy takes a .json sidecar for the rate)
  annotation_queue.csv      the clips in marking order, one row each: order,clip_key
  annotations/<id>/         each annotator's marks: <clip_key>_annotations.csv per clip
  annotations/reviewed.csv  the sign-off ledger: one row per clip and annotator

Before marking, put the clips in clips/{roster}. Write your marking rules in
convention.md, with a line CONVENTION VERSION: `v1`, and set convention.path: convention.md in
config.yaml, so each sign-off records the rules it was made under. Check the settings at your
sample rate, then write the queue from the clips:

  drosomark check-config config.yaml --rate <your sample rate>
  drosomark queue --dir .

Marking, from this folder:

  drosomark mark --dir . --annotator <id>
  drosomark progress --dir . --annotator <id>
  drosomark sign-off --dir . --annotator <id> [--convention-version <v>] <clip_key> ...
  drosomark pack --dir . --annotator <id>

`pack` writes one zip with your annotations/<id>/ folder and your own ledger rows, to send back.

The step-by-step guide, from long recordings to a first signed-off clip:
{guide}
"""


def readme(annotators: Sequence[str] = ()) -> str:
    """The README written by `init`, listing the clip formats this install can read. It asks for
    the annotator roster only when `annotators` is empty."""
    roster = "" if annotators else " and set assignment.annotators in config.yaml"
    return _README.format(extensions=", ".join(registered_extensions()), roster=roster,
                          guide=GUIDE_URL)


_REVIEW_README = """\
drosomark review project
========================

  config.yaml       the settings; change only what differs for your rig
  clips/            one file per clip, named <clip_key>.<ext>
                    ({extensions}; .npy takes a .json sidecar for the rate)
  {candidates:<17} the clips to review, written by your detector
  {proposals:<17} the proposed events, written by your detector, one file per clip
  review/           written by the review app: decisions, spot-check and log

What your detector writes
-------------------------

{candidates} has a clip_key column and one row per clip to review. A clip key is the
clip's file name without its extension. An optional `channel` column names the channel shown
first (0 is the first channel). Other columns, such as a group, can be named in config.yaml
under `audit`.

{proposals}<clip_key>{suffix} is one file per clip in {candidates}, with the header

  {header}

`name` is one of the classes in config.yaml. Times are seconds from the start of the clip. A
point has its stop equal to its start; an interval stops after it starts. `channel` is optional.
A clip with nothing proposed still gets a file, with just the header.

{roster}Then, from this folder:

  drosomark check-config config.yaml --rate <your sample rate>
  drosomark review --dir . --reviewer <id>
  drosomark audit-report --dir .
  drosomark export --dir . --out <a new folder>

The step-by-step guide, step 9 for a review:
{guide}
"""


def review_readme(annotators: Sequence[str] = ()) -> str:
    """The README written by `init --review`: the layout and what a detector writes. It asks for
    the reviewer roster only when `annotators` is empty."""
    roster = "" if annotators else "Set assignment.annotators in config.yaml to the reviewer ids. "
    return _REVIEW_README.format(
        extensions=", ".join(registered_extensions()), candidates=CANDIDATES_FILE,
        proposals=f"{PROPOSALS_DIR}/", suffix=PROPOSALS_SUFFIX,
        header=",".join([*PROPOSAL_COLUMNS, CHANNEL_COLUMN]), roster=roster, guide=GUIDE_URL)


def _starter_config(annotators: list[str]) -> str:
    text = default_config_text()
    if not annotators:
        return text
    line = re.compile(r"^(  annotators: )\[\](.*)$", re.MULTILINE)
    if len(line.findall(text)) != 1:
        raise RuntimeError("the packaged default.yaml has no single `annotators: []` line")
    return line.sub(lambda m: m.group(1) + "[" + ", ".join(annotators) + "]" + m.group(2), text)


def review_starter_config(annotators: list[str]) -> str:
    """The config `init --review` writes: the starter config with training gates on, so a
    stratum's clips train only once it is clean. The gates hold every rejected clip and every
    `absent:<class>` stratum of the default classes; turning a gate off is a choice to write."""
    text = _starter_config(annotators)
    names = load_config().schema.names
    gates = {"hold_strata": "[" + ", ".join(f"absent:{c}" for c in names) + "]",
             "hold_rejects": "true"}
    for key, value in gates.items():
        line = re.compile(rf"^(  {key}: )\S+(.*)$", re.MULTILINE)
        if len(line.findall(text)) != 1:
            raise RuntimeError(f"the packaged default.yaml has no single `{key}:` line")
        text = line.sub(lambda m, v=value: m.group(1) + v + m.group(2), text, count=1)
    return text


def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.dir).expanduser()
    if root.exists() and not root.is_dir():
        raise Refused(f"{root} exists and is not a folder.")
    ids = [a.strip() for a in (args.annotators or "").split(",") if a.strip()]
    for a in ids:
        try:
            check_annotator_id(a)
        except ValueError as exc:
            raise Refused(f"--annotators: {exc}") from exc
    if len(set(ids)) != len(ids):
        raise Refused(f"--annotators repeats an id: {ids}")
    if args.review:
        files = {CONFIG_FILE: review_starter_config(ids), CANDIDATES_FILE: "clip_key\n",
                 README_FILE: review_readme(ids)}
        folders = [CLIPS_DIR, PROPOSALS_DIR]
    else:
        files = {CONFIG_FILE: _starter_config(ids),
                 QUEUE_FILE: ",".join(QUEUE_COLUMNS) + "\n",
                 README_FILE: readme(ids)}
        folders = [CLIPS_DIR, ANNOTATIONS_DIR]
    taken = [n for n in files if (root / n).exists()]
    taken += [n for n in folders if (root / n).exists() and not (root / n).is_dir()]
    if taken:
        raise Refused(f"{root} already holds {', '.join(sorted(taken))}. Nothing was written; "
                      "init never replaces a file. Choose an empty folder, or move them first.")
    root.mkdir(parents=True, exist_ok=True)
    for name in folders:
        (root / name).mkdir(exist_ok=True)
    for name, text in files.items():
        with (root / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    kind = "review project" if args.review else "project"
    print(f"created a drosomark {kind} in {root}:")
    for name in (CONFIG_FILE, *(f"{n}/" for n in folders), *list(files)[1:]):
        print(f"  {name}")
    print(f"Next: read {root / README_FILE}.")
    return EXIT_OK


# ------------------------------------------------------------------------------------ queue

def _queue_rows(path: Path) -> int:
    """The rows a queue file lists below its header; 0 when there is no file."""
    if not path.is_file():
        return 0
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if lines and lines[0].strip() == ",".join(QUEUE_COLUMNS):
        lines = lines[1:]
    return len(lines)


def _write_new(path: Path, text: str) -> None:
    """Write `path` whole or not at all."""
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def marking_started(project: Path) -> str | None:
    """What shows that marking has started in `project`, or None: a sign-off row in the ledger,
    or a file in an annotator's folder."""
    ann = project / ANNOTATIONS_DIR
    ledger = ann / REVIEW_LEDGER
    if ledger.is_file():
        rows = [ln for ln in ledger.read_text(encoding="utf-8-sig").splitlines()[1:] if ln.strip()]
        if rows:
            return f"{ledger} holds {len(rows)} sign-off row(s)"
    if ann.is_dir():
        for folder in sorted(p for p in ann.iterdir() if p.is_dir()):
            files = sorted(f for f in folder.rglob("*")
                           if f.is_file() and not f.name.startswith(".") and not is_lock_file(f))
            if files:
                return (f"{folder.relative_to(project).as_posix()} holds files (e.g. "
                        f"{files[0].name})")
    return None


def cmd_queue(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    if args.order == "name" and args.seed is not None:
        print("drosomark queue: error: --seed orders the clips at random, so it does not go "
              "with --order name.", file=sys.stderr)
        return EXIT_USAGE
    started = marking_started(project)
    if started:
        raise Refused(f"marking has started here: {started}. Nothing was written. Each annotator "
                      "is assigned a part of the queue, so a new queue would move clips between "
                      "annotators. Keep the queue you have.")
    path = project / QUEUE_FILE
    record = project / QUEUE_RECORD
    listed = _queue_rows(path)
    if listed:
        raise Refused(f"{path} already lists {listed} clip(s). The queue is the assignment, so "
                      "it is never replaced. Nothing was written. To start over before anyone "
                      f"marks, delete it and {QUEUE_RECORD} yourself, then run this again.")
    if record.exists():
        raise Refused(f"{record} already exists, so a queue was made here before. Nothing was "
                      "written; the record is never replaced. To start over before anyone marks, "
                      "delete it yourself, then run this again.")
    clips = clip_files(project)
    if not clips:
        raise Refused(f"{project / CLIPS_DIR} holds no clip file. Put one file per clip there, "
                      f"ending in {', '.join(registered_extensions())}, then run this again.")
    known = set(registered_extensions())
    # A reader's sidecar, such as the rate file beside a .npy clip, belongs to its clip.
    sidecars = {side(f).name for f in clips.values()
                if (side := getattr(reader_for(f), "sidecar_path", None)) is not None}
    skipped = sorted(f.name for f in (project / CLIPS_DIR).iterdir() if f.is_file()
                     and not f.name.startswith(".") and f.suffix.lower() not in known
                     and f.name not in sidecars)
    if skipped:
        print(f"warning: {len(skipped)} file(s) in {CLIPS_DIR}/ have no reader and are left out "
              f"of the queue (e.g. {skipped[0]}).", file=sys.stderr)
    seed = None
    if args.order == "random":
        seed = args.seed if args.seed is not None else int(cfg["assignment"]["queue_seed"])
    try:
        keys = queue_order(clips, args.order, seed)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    text = queue_text(keys)
    rec = {"order": args.order, "seed": seed, "clips": len(keys),
           "queue_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "drosomark": __version__}
    # The queue first, so the record never describes a queue that is not there.
    _write_new(path, text)
    with record.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=2) + "\n")
    read_queue(path, clips)
    how = f"random order, seed {seed}" if seed is not None else "name order"
    print(f"wrote {QUEUE_FILE}: {len(keys)} clip(s) in {how}. This is recorded in "
          f"{QUEUE_RECORD}.")
    print(f"first in the queue: {_listed(keys)}")
    return EXIT_OK


# ------------------------------------------------------------------------------------- mark

def _app_path() -> Path:
    return Path(str(resources.files("drosomark.apps").joinpath("mark.py")))


def _review_path() -> Path:
    return Path(str(resources.files("drosomark.apps").joinpath("review.py")))


def free_port(host: str, start: int = 8501, tries: int = 50) -> int:
    """The first port from `start` that `host` can listen on."""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
            except OSError:
                continue
            return port
    raise Refused(f"no free port between {start} and {start + tries - 1}; pass one with --port.")


def mark_command(app: Path, project: Path, annotator: str, config: Path | None,
                 port: int | None, host: str = DEFAULT_HOST) -> list[str]:
    """The `streamlit run` command that opens the marking app. It uses the light theme, listens
    on `host` only, and turns off the developer menu, usage statistics, start-up banner, tool
    prompts and source reloading."""
    return app_command(app, project, ["--annotator", annotator], config, port, host)


def app_command(app: Path, project: Path, who: list[str], config: Path | None,
                port: int | None, host: str = DEFAULT_HOST) -> list[str]:
    """The `streamlit run` command for an app, with the launch settings of `mark_command` and
    `who` (such as `["--reviewer", "r1"]`) passed to the app."""
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--theme.base", "light",
           "--client.toolbarMode", "viewer",
           "--browser.gatherUsageStats", "false",
           "--logger.hideWelcomeMessage", "true",
           "--server.fileWatcherType", "none",
           "--server.address", host]
    if port is not None:
        cmd += ["--server.port", str(port)]
    cmd += ["--", "--dir", str(project), *who]
    if config is not None:
        cmd += ["--config", str(config.resolve())]
    return cmd


def cmd_mark(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    path = config_path(args.config, project)
    cfg = _load(path)
    annotator = _annotator(args.annotator, cfg)
    if not (project / QUEUE_FILE).is_file():
        raise Refused(f"{project} has no {QUEUE_FILE}, so there is nothing to mark. Create a "
                      f"project with `drosomark init`.")
    check_queue(project)
    _check_app_modules("the marking app")
    app = _app_path()
    if not app.is_file():
        raise Refused(f"this drosomark install has no marking app at {app}.")
    port = args.port if args.port is not None else free_port(args.host)
    cmd = mark_command(app, project, annotator, path, port, args.host)
    print(f"Marking as {annotator}. Open http://{args.host}:{port} if no browser window opens.\n"
          "Leave this window open while you mark. Press Ctrl+C here to stop.", flush=True)
    try:
        return subprocess.run(cmd, check=False).returncode
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


def _check_app_modules(what: str) -> None:
    for module in ("streamlit", "altair"):
        if importlib.util.find_spec(module) is None:
            raise Refused(f"{what} needs {module}, which is not installed for "
                          f"{sys.executable}. Install it with: {APP_EXTRA}")


# ----------------------------------------------------------------------------------- review

def _review_dir(path: str | Path) -> Path:
    d = Path(path).expanduser()
    if not d.is_dir():
        raise Refused(f"{d} is not a folder. --dir is the folder holding {CLIPS_DIR}/, "
                      f"{CANDIDATES_FILE} and proposals/.")
    return d.resolve()


def cmd_review(args: argparse.Namespace) -> int:
    project = _review_dir(args.dir)
    path = config_path(args.config, project)
    cfg = _load(path)
    reviewer = _annotator(args.reviewer, cfg, "--reviewer")
    if (project / ANNOTATIONS_DIR / REVIEW_LEDGER).is_file():
        raise Refused(f"{project} is a marking project: it holds "
                      f"{ANNOTATIONS_DIR}/{REVIEW_LEDGER}. A review project is a separate folder, "
                      "so hand marks and reviewed proposals never share a folder. Start one with "
                      "`drosomark init --review`.")
    if not (project / CANDIDATES_FILE).is_file():
        raise Refused(f"{project} has no {CANDIDATES_FILE}, so there is nothing to review. It "
                      "lists the clips to review, one clip_key per row.")
    _check_app_modules("the review app")
    app = _review_path()
    if not app.is_file():
        raise Refused(f"this drosomark install has no review app at {app}.")
    port = args.port if args.port is not None else free_port(args.host)
    cmd = app_command(app, project, ["--reviewer", reviewer], path, port, args.host)
    print(f"Reviewing as {reviewer}. Open http://{args.host}:{port} if no browser window opens.\n"
          "Leave this window open while you review. Press Ctrl+C here to stop.", flush=True)
    try:
        return subprocess.run(cmd, check=False).returncode
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


def audit_report_lines(cfg: Config, project: Path, show_groups: bool = False) -> list[str]:
    """The spot-check of every stratum and what trains, as lines of text.

    By default it follows the review app's rule: no group is named while any group is short of
    its first checkpoint, and a group column listed in `audit.blind_columns` is named `group 1`,
    `group 2`, ... `show_groups` names every group and shows each one's result throughout.
    """
    rp, rs = _open_review(cfg, project)
    return rp.audit_lines(rs, show_groups)


def _open_review(cfg: Config, project: Path):
    """The review project in `project` and its live state. A failure to open it is raised as
    `Refused`."""
    from drosomark.protocol.review.project import ReviewProject

    try:
        rp = ReviewProject.open(cfg, project, clip_files(project))
        return rp, rp.state()
    except (OSError, ValueError) as exc:
        raise Refused(str(exc)) from exc


def _candidates_listed(project: Path, what: str) -> bool:
    """Whether `candidates.csv` lists any clip; refused when there is no such file."""
    path = project / CANDIDATES_FILE
    if not path.is_file():
        raise Refused(f"{project} has no {CANDIDATES_FILE}, so there is no review to {what}.")
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) > 1


def cmd_audit_report(args: argparse.Namespace) -> int:
    project = _review_dir(args.dir)
    cfg = _load(config_path(args.config, project))
    if not _candidates_listed(project, "report on"):
        print(f"{CANDIDATES_FILE} lists no clip, so there is nothing to report yet.")
        return EXIT_OK
    print("\n".join(audit_report_lines(cfg, project, args.show_groups)))
    return EXIT_OK


def cmd_export(args: argparse.Namespace) -> int:
    project = _review_dir(args.dir)
    cfg = _load(config_path(args.config, project))
    if not _candidates_listed(project, "export"):
        raise Refused(f"{CANDIDATES_FILE} lists no clip, so there is nothing to export.")
    rp, rs = _open_review(cfg, project)
    manifest = rp.export_training(Path(args.out).expanduser(), rs)
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n = sum(r["trains"] == "True" for r in rows)
    for line in rp.gate_lines(rs) + rp.unclean_lines(rs, rp.training_table(rs)):
        print(line)
    print(f"exported {n} clip(s) that train to {manifest.parent}; {manifest.name} lists all "
          f"{len(rows)} candidate(s), with a trains column.")
    return EXIT_OK


# --------------------------------------------------------------------------------- sign-off

def _clip_shape(clips: dict[str, Path], cfg: Config
                ) -> tuple[Callable[[str], int], Callable[[str], int], Callable[[str], str]]:
    """Functions giving each clip's sample rate, length in samples and file sha256. Each clip
    is read once."""
    seen: dict[str, tuple[int, int, str]] = {}

    def shape(key: str) -> tuple[int, int, str]:
        if key not in seen:
            try:
                sha = hashlib.sha256(clips[key].read_bytes()).hexdigest()
                data, fs = load_clip(clips[key], cfg.n_channels)
            except (OSError, ValueError) as exc:
                raise SignOffRefused(f"cannot read clip {key} to find its sample rate and length: "
                                     f"{exc} Nothing was written.") from exc
            seen[key] = (fs, int(data.shape[0]), sha)
        return seen[key]

    return (lambda k: shape(k)[0]), (lambda k: shape(k)[1]), (lambda k: shape(k)[2])


def _check_strays(project: Path, ann_dir: Path, keys: Sequence[str], cfg: Config) -> None:
    """Refuse when marks sit beside the clip in `clips/` but the annotator's own file holds
    none. Signing off would record real song as a clip with no song."""
    found = []
    for k in keys:
        stray = project / CLIPS_DIR / f"{k}{ANNOTATION_SUFFIX}"
        mine = annotation_path(ann_dir, k)
        if not stray.is_file() or not mine.is_file():
            continue
        if _marked(stray, cfg) == set():
            continue
        if _marked(mine, cfg) == set():
            found.append((stray, mine))
    if found:
        stray, mine = found[0]
        raise Refused(f"{len(found)} clip(s) have marks saved next to the audio instead of in "
                      f"your own folder (e.g. {stray}), while your own {mine.name} holds none. "
                      f"Nothing was written. Move each of those files into {ann_dir}/ and sign "
                      "off again.")


def cmd_sign_off(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    try:
        conv_path, _ = configured_convention(cfg)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if conv_path is not None and not (args.convention_version or "").strip():
        raise Refused(f"--convention-version is required: this project marks under the "
                      f"convention at {conv_path}. Pass the version that file states, as it "
                      "stood while you marked. Nothing was written.")
    if not args.clips:
        raise Refused("name at least one clip to sign off. `drosomark progress` shows the next "
                      "one in the queue. Nothing was written.")
    try:
        annotator = check_annotator_id(args.annotator)
    except ValueError as exc:
        raise Refused(f"--annotator: {exc} Nothing was written.") from exc
    check_queue(project)
    clips = clip_files(project)
    ann_dir = project / ANNOTATIONS_DIR / annotator
    known = [k for k in args.clips if k in clips]
    _check_strays(project, ann_dir, known, cfg)
    rate, samples, audio = _clip_shape(clips, cfg)
    result = sign_off_from_config(
        cfg, project / ANNOTATIONS_DIR / REVIEW_LEDGER, annotator, args.clips,
        queue_path=project / QUEUE_FILE, clip_set=clips, annotator_dir=ann_dir,
        clip_rate=rate, clip_samples=samples, clip_sha256=audio, classes=args.classes,
        convention_version=args.convention_version)
    lines = result.lines()
    print("\n".join(lines[:-1]))
    for k in result.rows["clip_key"]:
        ann = marked_counts(annotation_path(ann_dir, k), cfg)
        shown = ", ".join(f"{n} {c}" for c, n in ann.items()) or "no marks: signed off as empty"
        print(f"  {k}: {shown}")
    print(lines[-1])
    return EXIT_OK


def marked_counts(path: Path, cfg: Config) -> dict[str, int]:
    """Marks per class in one annotation file, in schema order, classes with none left out."""
    ann = read_annotation(path, cfg.schema)
    if ann.empty:
        return {}
    counts = ann["name"].astype(str).value_counts()
    return {c: int(counts[c]) for c in cfg.schema.names if c in counts}


# --------------------------------------------------------------------------------- progress

def _listed(keys: Sequence[str]) -> str:
    more = f" and {len(keys) - SHOWN} more" if len(keys) > SHOWN else ""
    return ", ".join(keys[:SHOWN]) + more


def cmd_progress(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    annotator = _annotator(args.annotator, cfg)
    check_queue(project)
    clips = clip_files(project)
    queue = _queue(project, clips)
    a = cfg["assignment"]
    assigned = assigned_clip_keys(queue, annotator, a["rule"], a["coverage_annotator"])
    stamp = stamp_from_config(cfg)
    ledger = read_ledger_from_config(cfg, project / ANNOTATIONS_DIR / REVIEW_LEDGER)

    ann_dir = project / ANNOTATIONS_DIR / annotator
    marked, unreadable = set(), []
    for k in assigned:
        f = annotation_path(ann_dir, k)
        if not f.is_file():
            continue
        got = _marked(f, cfg)
        if got is None:
            unreadable.append(k)
        elif got:
            marked.add(k)

    rows = ledger[ledger["annotator"] == annotator] if ledger is not None else None
    current = set()
    if rows is not None and len(rows):
        same = ((rows["convention_version"] == stamp.version)
                & (rows["convention_sha256"] == stamp.sha256))
        stale = rows[~same]
        if len(stale):
            r = stale.iloc[0]
            now = f"the convention at {stamp.path}" if stamp.configured else "no convention"
            print(f"warning: {len(stale)} sign-off(s) by {annotator} were made under a different "
                  f"convention than {now} (e.g. {r['clip_key']}, version "
                  f"{r['convention_version'] or 'none'!r}). They are not counted below. Do not "
                  "edit or delete the ledger; ask before marking more.", file=sys.stderr)
        states = {k: sign_off_state(r, annotation_path(ann_dir, k))
                  for k, r in rows[same].set_index("clip_key", drop=False).iterrows()}
        changed = [k for k in assigned if states.get(k) == CHANGED]
        unverified = [k for k in assigned if states.get(k) == UNVERIFIED]
        if changed:
            print(f"warning: {len(changed)} signed-off clip(s) were changed after their sign-off "
                  f"and are not counted below: {_listed(changed)}. Check each one and sign it "
                  "off again.", file=sys.stderr)
        if unverified:
            print(f"warning: {len(unverified)} sign-off(s) record no annotation_sha256, so "
                  f"whether their marks changed since cannot be told: {_listed(unverified)}. "
                  "They are counted below; sign them off again to record it.", file=sys.stderr)
        current = {k for k, v in states.items() if v in (CURRENT, UNVERIFIED)}
    done = [k for k in assigned if k in current]
    left = [k for k in assigned if k not in current]

    print(f"{annotator}: {len(done)} of {len(assigned)} signed off, {len(left)} to go")
    nxt = left[0] if left else "(none, every assigned clip is signed off)"
    print(f"next in queue order: {nxt}")
    if ledger is None:
        print("There is no sign-off ledger yet. Your first sign-off creates it.")
    started = [k for k in left if k in marked]
    if started:
        print(f"marked but not signed off: {len(started)}: {_listed(started)}")
        print("  Sign a clip off once every class is marked on it. Until then it reads as a clip "
              "nobody opened.")
    if unreadable:
        print(f"warning: {len(unreadable)} annotation file(s) cannot be read (e.g. "
              f"{annotation_path(ann_dir, unreadable[0])}); sign-off will refuse them.",
              file=sys.stderr)
    outside = sorted(current - set(assigned))
    if outside:
        print(f"warning: {len(outside)} signed-off clip(s) are outside your assignment (e.g. "
              f"{outside[0]}). Ask before marking more.", file=sys.stderr)
    return EXIT_OK


# ------------------------------------------------------------------------------------- pack

def check_not_practice(project: Path) -> None:
    """Refuse a practice set: its work is never sent back."""
    if (project / PRACTICE_MARKER).is_file():
        raise Refused(f"{project} is a practice set ({PRACTICE_MARKER} is there), so its work is "
                      f"never sent back. Compare your marks with {ANSWERS_FILE} instead. Nothing "
                      "was written.")


def cmd_pack(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    check_not_practice(project)
    try:
        annotator = check_annotator_id(args.annotator)
    except ValueError as exc:
        raise Refused(f"--annotator: {exc}") from exc
    check_queue(project)
    out = Path(args.out).expanduser() if args.out else project / RETURNS_DIR
    stamp = new_pack_stamp(out, annotator)
    archive, names = package_return(project / ANNOTATIONS_DIR / annotator,
                                    project / ANNOTATIONS_DIR / REVIEW_LEDGER, out, annotator,
                                    stamp)
    n_rows = next((n for n in names if n == f"reviewed_{annotator}.csv"), None)
    print(f"packed {len(names) - (n_rows is not None)} file(s) from "
          f"{ANNOTATIONS_DIR}/{annotator}/" + (" and your sign-off rows" if n_rows else
                                               " (no sign-off rows yet)"))
    print(f"send this file back: {archive}")
    return EXIT_OK


# ---------------------------------------------------------------------------------- handout

def cmd_handout(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    annotator = _annotator(args.annotator, cfg)
    check_queue(project)
    try:
        h = make_handout(project, annotator, Path(args.out), cfg)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    print(f"wrote a hand-out for {annotator} to {Path(args.out).expanduser()}, holding only:")
    print(f"  {len(h.clips)} clip file(s) from {CLIPS_DIR}/")
    for label, paths in (("settings, convention and queue", h.settings),
                         ("reader modules", h.readers), ("notes", h.texts)):
        if paths:
            print(f"  {label}: {', '.join(paths)}")
    print(f"  {len(h.marks)} file(s) from {ANNOTATIONS_DIR}/{annotator}/ and "
          f"{h.ledger_rows} of {annotator}'s own sign-off row(s)")
    return EXIT_OK


# ------------------------------------------------------------------------------ gold-export

def cmd_gold_export(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    try:
        man = export_gold(project, cfg, Path(args.out).expanduser())
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    every = CLASS_SEPARATOR.join(cfg.schema.names)
    part = man[man["classes_examined"] != every]
    print(f"exported {len(man)} signed-off file(s) of {man['clip_key'].nunique()} clip(s) by "
          f"{man['annotator'].nunique()} annotator(s) to {Path(args.out).expanduser()}, listed in "
          "manifest.csv.")
    if len(part):
        print(f"{len(part)} of them were signed off for some classes only (e.g. "
              f"{part['clip_key'].iloc[0]}: {part['classes_examined'].iloc[0]}); they hold only "
              "those classes' marks, and classes_examined says which.")
    _saved_lines(man)
    return EXIT_OK


def _saved_lines(man) -> None:
    """Say how many gold files the marking app's log does not show it saving."""
    not_app = man[man["saved_by_app"] != "true"]
    if len(not_app):
        empty = int((not_app["header_only"] == "true").sum())
        print(f"warning: {len(not_app)} gold file(s) were not saved by the marking app as "
              f"signed off (e.g. {not_app['clip_key'].iloc[0]} ({not_app['annotator'].iloc[0]})); "
              f"{empty} of them are header-only files written at sign-off. The rest were written "
              "or changed outside the app.", file=sys.stderr)


# ------------------------------------------------------------------------- agreement, score

def _fmt(x: object) -> str:
    return "n/a" if x is None or x != x else f"{float(x):.3f}"


def score_lines(tot, ref: str, other: str, tol_ms: float, min_iou: float) -> list[str]:
    """One line per class of a `totals` frame, counts first."""
    out = []
    for _, r in tot.iterrows():
        head = f"{r['class']} ({r['kind']}, {r['clips']} clip(s)):"
        if r["kind"] == "point":
            out.append(f"{head} {r['n_ref']} {ref}, {r['n_other']} {other}, {r['matched']} "
                       f"matched within {tol_ms:g} ms; recall {_fmt(r['recall'])}, precision "
                       f"{_fmt(r['precision'])}, F1 {_fmt(r['f1'])}")
        else:
            out.append(f"{head} {r['ref_s']:.3f} s {ref}, {r['other_s']:.3f} s {other}, "
                       f"{r['overlap_s']:.3f} s both; frame recall {_fmt(r['frame_recall'])}, "
                       f"precision {_fmt(r['frame_precision'])}, F1 {_fmt(r['frame_f1'])}. "
                       f"Bouts: {r['n_ref']} {ref}, {r['n_other']} {other}, {r['matched']} "
                       f"matched at IoU >= {min_iou:g}; recall {_fmt(r['recall'])}, precision "
                       f"{_fmt(r['precision'])}, F1 {_fmt(r['f1'])}")
    return out


def _tolerances(args: argparse.Namespace, sc: dict) -> tuple[float, float]:
    tol = sc["point_tol_ms"] if args.tol_ms is None else args.tol_ms
    iou = sc["bout_min_iou"] if args.min_iou is None else args.min_iou
    if not (tol == tol and 0 <= tol < float("inf")):
        raise Refused(f"--tol-ms must be a number >= 0, got {tol!r}")
    if not 0 < iou <= 1:
        raise Refused(f"--min-iou must lie in (0, 1], got {iou!r}")
    return float(tol), float(iou)


def _new_out(out: str | None) -> Path | None:
    """The `--out` file. Refused before anything is computed when it exists or its folder does
    not."""
    if out is None:
        return None
    path = Path(out).expanduser()
    if path.exists():
        raise Refused(f"{path} already exists; the per-clip scores are never written over it. "
                      "Nothing was computed.")
    if not path.parent.is_dir():
        raise Refused(f"{path.parent} is not a folder, so {path.name} cannot be written there. "
                      "Nothing was computed.")
    return path


def _write_scores(per_clip, path: Path | None) -> None:
    if path is None:
        return
    with path.open("x", encoding="utf-8", newline="\n") as f:
        per_clip.to_csv(f, index=False, lineterminator="\n")
    print(f"per-clip counts and scores: {path}")


def _settings_line(tol_ms: float, min_iou: float, where: str) -> str:
    return f"settings: points match within {tol_ms:g} ms, bouts at IoU >= {min_iou:g} ({where})"


def _with_origins(per_clip, origins) -> object:
    """`per_clip` with each clip's `recording` and `group` (blank when unknown)."""
    if origins is None or not len(per_clip):
        return per_clip.assign(recording="", group="")
    o = origins.set_index("clip_key")
    return per_clip.assign(recording=per_clip["clip_key"].map(o["recording"]).fillna(""),
                           group=per_clip["clip_key"].map(o["group"]).fillna(""))


def _report(per_clip, pairs, cfg: Config, sc: dict, args: argparse.Namespace, ref: str,
            other: str, tol_ms: float, min_iou: float) -> None:
    """Print the totals, the units they rest on, per-group totals, point offsets and, with
    --boot-by, a cluster bootstrap."""
    print("\n".join(score_lines(totals(per_clip), ref, other, tol_ms, min_iou)))
    clips = per_clip.drop_duplicates("clip_key")
    for col, label in (("recording", "recording(s)"), ("group", "group(s)")):
        known = clips.loc[clips[col] != "", col]
        unknown = len(clips) - len(known)
        tail = f"; {unknown} clip(s) list none" if unknown and len(known) else ""
        print(f"{known.nunique() if len(known) else 'no'} {label}"
              + ("" if len(known) else " known (clips.csv lists none)") + tail)
    groups = sorted(set(clips["group"]) - {""})
    if len(groups) > 1:
        print("per group (descriptive; clips of one group are not independent):")
        for g in groups:
            sub = per_clip[per_clip["group"] == g]
            for line in score_lines(totals(sub), ref, other, tol_ms, min_iou):
                print(f"  {g}: {line}")
    off = point_offsets(pairs, cfg.schema, tol_ms / 1000.0)
    for name, d in off.items():
        if len(d):
            q1, med, q3 = np.percentile(d * 1000.0, [25, 50, 75])
            print(f"{name}: signed offset {other} - {ref} of {len(d)} matched pair(s): median "
                  f"{med:+.3f} ms, IQR {q1:+.3f} to {q3:+.3f} ms")
    if args.boot_by is None:
        return
    n_boot = sc["boot_n"] if args.boot_n is None else args.boot_n
    seed, conf = int(sc["boot_seed"]), float(sc["boot_conf"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            boot = cluster_bootstrap(per_clip, args.boot_by, n_boot, seed, conf)
        except ValueError as exc:
            raise Refused(f"--boot-by {args.boot_by}: {exc}") from exc
    n_clusters = int(per_clip[args.boot_by].nunique())
    note = (f"; descriptive only: fewer than {MIN_CLUSTERS} clusters, so the interval "
            "undercovers" if n_clusters < MIN_CLUSTERS else "")
    print(f"cluster bootstrap over {n_clusters} {args.boot_by}(s), {n_boot} replicates, seed "
          f"{seed}, {conf:.0%} percentile intervals of the summed ratios{note}:")
    for _, r in boot.iterrows():
        print(f"  {r['class']} {r['score']}: {_fmt(r['value'])} [{_fmt(r['lo'])}, "
              f"{_fmt(r['hi'])}]")


def _parse_marks(data: bytes, where: Path, cfg: Config):
    try:
        return read_annotation(where, cfg.schema, data=data)
    except ValueError as exc:
        raise Refused(str(exc)) from exc


def cmd_agreement(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    a, b = _annotator(args.a, cfg, "--a"), _annotator(args.b, cfg, "--b")
    if a == b:
        raise Refused("--a and --b name the same annotator.")
    out = _new_out(args.out)
    tol_ms, min_iou = _tolerances(args, cfg["score"])
    person_of = cfg["assignment"]["person_of"]
    same_person = person_of.get(a, a) == person_of.get(b, b)
    led = read_ledger_from_config(cfg, project / ANNOTATIONS_DIR / REVIEW_LEDGER)
    if led is None:
        raise Refused(f"{project} has no sign-off ledger, so no clip is signed off by both.")
    signed: dict[str, dict[str, tuple[set[str], bytes]]] = {}
    left_out: list[str] = []
    for who in (a, b):
        signed[who] = {}
        for _, r in led[led["annotator"] == who].iterrows():
            f = annotation_path(project / ANNOTATIONS_DIR / who, r["clip_key"])
            data = f.read_bytes() if f.is_file() else None
            if data is not None and r[ANNOTATION_SHA256] and \
                    hashlib.sha256(data).hexdigest() == r[ANNOTATION_SHA256]:
                signed[who][r["clip_key"]] = (set(r["classes"].split(CLASS_SEPARATOR)), data)
            else:
                left_out.append(f"{r['clip_key']} ({who})")
    if left_out:
        print(f"warning: {len(left_out)} sign-off(s) are left out, their marks having changed "
              f"since or recording no annotation_sha256: {_listed(left_out)}.", file=sys.stderr)
    pairs = {}
    for k in sorted(set(signed[a]) & set(signed[b])):
        classes = signed[a][k][0] & signed[b][k][0]
        if not classes:
            continue
        frames = [_parse_marks(signed[w][k][1],
                               annotation_path(project / ANNOTATIONS_DIR / w, k), cfg)
                  for w in (a, b)]
        pairs[k] = (frames[0], frames[1], classes)
    if not pairs:
        raise Refused(f"no clip is signed off by both {a} and {b} for a class they share.")
    try:
        origins = clip_origins(project)
        per_clip = _with_origins(score_pairs(pairs, cfg.schema, tol_ms / 1000.0, min_iou),
                                 origins)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    kind = ("test-retest (same person, "
            f"{person_of.get(a, a)})" if same_person else "inter-annotator")
    print(f"{a} against {b}, {kind}: {len(pairs)} clip(s) signed off by both, each scored on "
          "the classes both examined. Counts are summed over clips.")
    src = "command line" if args.tol_ms is not None or args.min_iou is not None else \
        f"score settings of {cfg.source or 'the packaged defaults'}"
    print(_settings_line(tol_ms, min_iou, src))
    _report(per_clip, pairs, cfg, cfg["score"], args, a, b, tol_ms, min_iou)
    _write_scores(per_clip, out)
    return EXIT_OK


def _gold_settings(args: argparse.Namespace, cfg: Config,
                   stored: dict) -> tuple[float, float, str]:
    """The tolerances to score with and where they come from: the gold export's own unless
    overridden, and an override refused without --force-settings."""
    if not stored:
        where = str(cfg.source or "the packaged defaults")
        print(f"warning: this gold export records no score settings; using {where}.",
              file=sys.stderr)
        return (*_tolerances(args, cfg["score"]), where)
    want = (float(stored["point_tol_ms"]), float(stored["bout_min_iou"]))
    asked = []
    if args.tol_ms is not None and args.tol_ms != want[0]:
        asked.append(f"--tol-ms {args.tol_ms:g} (the export: {want[0]:g})")
    if args.min_iou is not None and args.min_iou != want[1]:
        asked.append(f"--min-iou {args.min_iou:g} (the export: {want[1]:g})")
    if args.config is not None:
        mine = (float(cfg["score"]["point_tol_ms"]), float(cfg["score"]["bout_min_iou"]))
        if mine != want and args.tol_ms is None and args.min_iou is None:
            asked.append(f"{cfg.source} sets point_tol_ms {mine[0]:g}, bout_min_iou {mine[1]:g} "
                         f"(the export: {want[0]:g}, {want[1]:g})")
    if not asked:
        return (*want, "the gold export's")
    text = "; ".join(asked)
    if not args.force_settings:
        raise Refused(f"these score settings differ from the ones the gold export was made "
                      f"with: {text}. A score under other settings does not compare with scores "
                      "against this gold. Pass --force-settings to score under them anyway.")
    tol, iou = _tolerances(args, {"point_tol_ms": want[0], "bout_min_iou": want[1]}
                           if args.config is None else cfg["score"])
    print(f"WARNING: scoring under settings other than the gold export's: {text}. These scores "
          "do not compare with scores made under the export's settings.", file=sys.stderr)
    return tol, iou, "overriding the gold export's"


def _check_pred_on_clip(pred, key: str, row, points: set[str]) -> bool:
    """Refuse predicted times before 0 s or past the clip's end. Returns False when the clip's
    length is not recorded, so only the start is checked."""
    if pred.empty:
        return True
    start = pred["start_seconds"].astype(float)
    stop = pred["stop_seconds"].astype(float)
    if (start < 0).any():
        raise Refused(f"the prediction for clip {key} has a mark at {start.min():g} s, before the "
                      "clip starts.")
    if not (row["samplerate"] and row["n_samples"]):
        return False
    dur = int(row["n_samples"]) / int(row["samplerate"])
    is_point = pred["name"].astype(str).isin(points)
    late = (is_point & (start >= dur)) | (~is_point & (stop > dur))
    if late.any():
        t = float(stop[late].max())
        raise Refused(f"the prediction for clip {key} has a mark ending at {t:g} s, past the "
                      f"clip's end at {dur:g} s ({row['n_samples']} samples at "
                      f"{row['samplerate']} Hz).")
    return True


def cmd_score(args: argparse.Namespace) -> int:
    out = _new_out(args.out)
    cfg = _load(Path(args.config).expanduser().absolute() if args.config else None)
    gold = Path(args.gold).expanduser()
    try:
        g = read_gold_export(gold)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    man, side = g.manifest, g.sidecar
    kinds = {c.name: c.kind for c in cfg.schema.classes}
    theirs = {c["name"]: c["kind"] for c in side.get("classes", [])}
    if theirs != kinds:
        raise Refused(f"the gold export was made with the classes {theirs}, but these settings "
                      f"have {kinds}. Pass the settings the export was made with (--config).")
    stored = side.get("score") or {}
    tol_ms, min_iou, where = _gold_settings(args, cfg, stored)
    sc = {**cfg["score"], **{k: v for k, v in stored.items() if k.startswith("boot_")}}
    if args.annotator is not None:
        man = man[man["annotator"] == args.annotator]
        if man.empty:
            raise Refused(f"the gold export holds no file by {args.annotator!r}.")
    twice = man[man["clip_key"].duplicated(keep=False)]
    if len(twice):
        raise Refused(f"clip {twice['clip_key'].iloc[0]} is in the gold export for "
                      f"{sorted(set(twice['annotator']))}. Choose whose marks are the gold with "
                      "--annotator.")
    pred = Path(args.pred).expanduser()
    if not pred.is_dir():
        raise Refused(f"{pred} is not a folder of predicted marks.")
    points = {c.name for c in cfg.schema.points}
    gap_ms = float(cfg["marking"]["duplicate_warn_ms"])
    pairs, missing, unchecked, close = {}, [], [], []
    for _, r in man.iterrows():
        k = r["clip_key"]
        f = annotation_path(pred, k)
        if not f.is_file():
            missing.append(k)
            continue
        theirs_frame = _parse_marks(f.read_bytes(), f, cfg)
        if not _check_pred_on_clip(theirs_frame, k, r, points):
            unchecked.append(k)
        for name in points:
            t = np.sort(theirs_frame.loc[theirs_frame["name"].astype(str) == name,
                                         "start_seconds"].astype(float).to_numpy()) \
                if len(theirs_frame) else np.array([])
            if len(t) > 1 and (np.diff(t) * 1000.0 < gap_ms).any():
                close.append(f"{k} ({name})")
        pairs[k] = (_parse_marks(g.data[r["file"]], gold / r["file"], cfg), theirs_frame,
                    set(r["classes_examined"].split(CLASS_SEPARATOR)))
    if missing:
        raise Refused(f"{len(missing)} gold clip(s) have no predicted marks file in {pred} (e.g. "
                      f"{annotation_path(pred, missing[0]).name}). A clip with no predicted events "
                      "needs a file with just the header, so a missing file is not read as one.")
    extra = sorted(f.name[:-len(ANNOTATION_SUFFIX)] for f in pred.glob(f"*{ANNOTATION_SUFFIX}")
                   if not f.name.startswith(".")
                   and f.name[:-len(ANNOTATION_SUFFIX)] not in set(g.manifest["clip_key"]))
    if extra:
        print(f"warning: {len(extra)} prediction file(s) in {pred} have no gold clip and are not "
              f"scored: {_listed(extra)}.", file=sys.stderr)
    if unchecked:
        print(f"warning: {len(unchecked)} gold clip(s) record no length, so predictions past "
              f"their end could not be checked: {_listed(unchecked)}.", file=sys.stderr)
    if close:
        print(f"warning: {len(close)} prediction file(s) hold point marks closer than "
              f"{gap_ms:g} ms (marking.duplicate_warn_ms), so one event may be predicted twice; "
              f"one row per event is expected: {_listed(close)}.", file=sys.stderr)
    try:
        per_clip = score_pairs(pairs, cfg.schema, tol_ms / 1000.0, min_iou)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    o = man.drop_duplicates("clip_key").set_index("clip_key")
    per_clip = per_clip.assign(recording=per_clip["clip_key"].map(o["recording"]).fillna(""),
                               group=per_clip["clip_key"].map(o["group"]).fillna(""))
    print(f"predictions in {pred} against the gold in {gold}: {len(pairs)} clip(s), each scored "
          "on the classes its gold annotator signed off. Counts are summed over clips.")
    used = man[man["clip_key"].isin(pairs)]
    who = []
    for (a, person), n in used.groupby(["annotator", "person"]).size().items():
        who.append(f"{a} ({n} clip(s))" if a == person else f"{a}, person {person} ({n} clip(s))")
    print(f"the gold rests on {', '.join(who)}")
    print(_settings_line(tol_ms, min_iou, where))
    _saved_lines(used)
    _report(per_clip, pairs, cfg, sc, args, "gold", "predicted", tol_ms, min_iou)
    _write_scores(per_clip, out)
    return EXIT_OK


# ---------------------------------------------------------------------------------- collect

def cmd_collect(args: argparse.Namespace) -> int:
    project = _project(args.dir)
    cfg = _load(config_path(args.config, project))
    failed = 0
    for z in args.zips:
        path = Path(z).expanduser()
        if not path.is_file():
            print(f"drosomark collect: error: {path} is not a file.", file=sys.stderr)
            failed += 1
            continue
        try:
            res = collect_return(path, project, cfg)
        except (ValueError, OSError) as exc:
            print(f"drosomark collect: error: {path.name}: {exc}", file=sys.stderr)
            failed += 1
            continue
        print(res.line())
        if res.changed or res.unverified:
            print(f"warning: {path.name}: {len(res.changed)} signed-off clip(s) changed since "
                  f"their sign-off and {len(res.unverified)} record no annotation_sha256; see "
                  "above.", file=sys.stderr)
    if failed:
        print(f"{failed} of {len(args.zips)} return(s) were refused and left out; the rest were "
              "collected.", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


# ---------------------------------------------------------------------------------- example

EXAMPLES = ("practice", "review_demo", "other_rig")
# What working in an example writes; a fresh copy leaves it out.
_WRITTEN_DIRS = frozenset({ANNOTATIONS_DIR, "review", RETURNS_DIR, "__pycache__"})
_WRITTEN_SUFFIXES = (".log", ".tmp")


def examples_dir() -> Path:
    """The folder of examples shipped inside the drosomark package."""
    return Path(str(resources.files("drosomark").joinpath("examples")))


def cmd_example(args: argparse.Namespace) -> int:
    src = examples_dir() / args.name
    if not src.is_dir():
        raise Refused(f"the {args.name} example is not at {src}: this install of drosomark "
                      "has no examples. Install it again from a release or the source folder.")
    dest = Path(args.dest).expanduser()
    if dest.exists():
        raise Refused(f"{dest} already exists. Nothing was written; choose a new folder.")

    def skip(folder: str, names: list[str]) -> set[str]:
        top = Path(folder).resolve() == src.resolve()
        return {n for n in names
                if (top and n in _WRITTEN_DIRS) or n == "__pycache__" or n.startswith(".")
                or n.endswith(_WRITTEN_SUFFIXES) or is_lock_file(n)}

    tmp = dest.with_name(f".{dest.name}.tmp")
    if tmp.exists():
        raise Refused(f"{tmp} is left from an earlier copy; delete it, then try again.")
    try:
        shutil.copytree(src, tmp, ignore=skip)
        os.replace(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"copied the {args.name} example to {dest}. Next: read {dest / PRACTICE_MARKER}.")
    return EXIT_OK


# ------------------------------------------------------------------------------ check-config

def _hz(band: tuple[float, float] | None) -> str:
    return "unused" if band is None else f"{band[0]:g}-{band[1]:g} Hz"


def _settings_lines(cfg: Config) -> list[str]:
    a = cfg["assignment"]
    ch = cfg["channels"]
    out = [f"settings: {cfg.source or 'the packaged defaults'}", "classes:"]
    for c in cfg.schema.classes:
        out.append(f"  {c.name:<12} {c.kind:<8} hotkey {c.hotkey}  view {c.span_s:g} s  "
                   f"{c.colour}")
    out.append(f"channels: {ch['count'] if ch['count'] is not None else 'read from each clip'}"
               + (f" ({', '.join(ch['names'])})" if ch["names"] else ""))
    out.append(f"mains: {cfg['mains_fundamental_hz']:g} Hz")
    stamp = stamp_from_config(cfg)
    if stamp.configured:
        out.append(f"convention: {stamp.path}, version {stamp.version!r}, "
                   f"sha256 {stamp.sha256[:12]}")
    else:
        out.append("convention: none (sign-offs carry no convention stamp)")
    roster = ", ".join(a["annotators"]) or "none (no one can sign off yet)"
    out.append(f"annotators: {roster}")
    rule = a["rule"] + (f", coverage annotator {a['coverage_annotator']}"
                        if a["coverage_annotator"] else "")
    out.append(f"assignment: {rule}")
    from drosomark.protocol.review.audit import audit_checkpoints, checkpoint_rule
    from drosomark.stats.bounds import false_clean_probability

    au_ = cfg["audit"]
    rungs = audit_checkpoints(cfg)
    out.append("spot-check: " + checkpoint_rule(
        rungs, float(au_["tolerance"]), float(au_["conf"]),
        false_clean_probability(rungs, float(au_["tolerance"])), 1))
    return out


def _rate_lines(cfg: Config, rate: int) -> list[str]:
    from drosomark.display.settings import resolve_display, resolve_review

    try:
        d = resolve_display(cfg, rate)
        r = resolve_review(cfg, rate)
    except ValueError as exc:
        raise Refused(f"at {rate} Hz: {exc}") from exc
    out = [f"at {rate} Hz:"]
    if d.point_band_hz is not None:
        out.append(f"  band-pass {_hz(d.point_band_hz)}, order {d.butter_n}, padding {d.padlen} "
                   f"samples (settles in {d.settling_s * 1000:.1f} ms)")
    for name, p in (("point", d.point), ("interval", d.interval)):
        if p is not None:
            out.append(f"  {name} spectrogram: {p.nperseg}-sample window, {p.noverlap} overlap, "
                       f"{p.fmin_hz:g}-{p.fmax_hz:g} Hz in {p.n_bins} bins of {p.bin_hz:.1f} Hz")
    out.append(f"  view widths: {', '.join(str(n) for n in d.spans_samples)} samples")
    out.append(f"  audio plays at {d.audio_rate} Hz")
    out.append(f"  review envelopes: point {_hz(r.envelope_point_band_hz)}, "
               f"interval {_hz(r.envelope_interval_band_hz)}; "
               f"spectrogram up to {r.spectrogram_ceiling_hz:g} Hz")
    return out


def _clip_set(path: str | Path, label: str, flag: str, clips: str | None = None):
    """One side of check-disjoint: a project folder, or a bare clips.csv with an optional folder
    of its audio (`clips`)."""
    from drosomark.protocol.review.disjoint import CLIPS_TABLE, ClipSet, read_clips_table

    p = Path(path).expanduser()
    notes: list[str] = []
    if p.is_file():
        table = read_clips_table(p, notes)
        files = clip_files(p.parent, Path(clips).expanduser()) if clips else {}
        return ClipSet(label, files, table, str(p), listed=True), notes
    if clips:
        raise Refused(f"{flag}-clips goes with a clips.csv given as {flag}, not a folder.")
    if not p.is_dir():
        raise Refused(f"{p} is neither a project folder nor a clips.csv file.")
    p = p.resolve()
    return ClipSet(label, clip_files(p), read_clips_table(p, notes), str(p / CLIPS_TABLE)), notes


def _by(value: str) -> str:
    from drosomark.protocol.review.disjoint import check_by

    try:
        return check_by([value])[0]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def cmd_check_disjoint(args: argparse.Namespace) -> int:
    from drosomark.protocol.review.disjoint import check_disjoint

    gold, gnotes = _clip_set(args.gold, "the test set", "--gold")
    train, tnotes = _clip_set(args.train, "the training set", "--train", args.train_clips)
    if gold.where == train.where:
        raise Refused("--gold and --train are the same.")
    res = check_disjoint(gold, train, args.by or ["recording"], SHOWN)
    for line in gnotes + tnotes:
        print(f"note: {line}")
    for line in res.compared:
        print(f"compared: {line}")
    for line in res.not_compared:
        print(f"not compared: {line}")
    for line in res.overlaps:
        print(f"overlap: {line}")
    if res.overlaps:
        raise Refused("the test set and the training set are not disjoint.")
    if res.not_compared:
        print("drosomark check-disjoint: no overlap in what was compared, but not everything "
              "asked for could be compared (see above).", file=sys.stderr)
        return EXIT_USAGE
    print("disjoint in everything compared.")
    return EXIT_OK


def cmd_check_config(args: argparse.Namespace) -> int:
    path = config_path(args.config, None)
    cfg = _load(path)
    from drosomark.apps.keys import hotkey_problem
    problem = hotkey_problem(cfg.schema)
    if problem is not None:
        raise Refused(problem)
    try:
        lines = _settings_lines(cfg)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if args.rate is not None:
        lines += _rate_lines(cfg, args.rate)
    else:
        lines.append("pass --rate <Hz> to check the display settings at your sample rate")
    if args.full:
        lines += ["", "# every setting, defaults included", yaml.safe_dump(
            cfg.raw, sort_keys=False, default_flow_style=None).rstrip()]
    print("\n".join(lines))
    print("ok")
    return EXIT_OK


# ------------------------------------------------------------------------------------ parser

def _positive_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {n}")
    return n


def _seed(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected a whole number >= 0, got {n}")
    return n


def _port(text: str) -> int:
    n = _positive_int(text)
    if n > 65535:
        raise argparse.ArgumentTypeError(f"a port is at most 65535, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for every subcommand."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show the full traceback when a command is refused")

    def project_args(p: argparse.ArgumentParser, annotator_help: str) -> None:
        p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
        p.add_argument("--annotator", required=True, metavar="ID", help=annotator_help)
        p.add_argument("--config", metavar="FILE",
                       help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                            "packaged defaults)")

    ap = argparse.ArgumentParser(
        prog="drosomark",
        description="Hand-mark, review and sign off multichannel Drosophila song clips.",
        epilog="Run `drosomark <command> --help` for the options of one command.")
    ap.add_argument("--version", action="version", version=f"drosomark {__version__}")
    ap.add_argument("--debug", action="store_true",
                    help="show the full traceback when a command is refused")
    sub = ap.add_subparsers(dest="command", metavar="<command>", required=True)

    p = sub.add_parser("init", parents=[common], help="start a project folder",
                       description="Write a starter project: config.yaml, an empty queue, "
                                   "clips/ and annotations/ folders, and a README. With "
                                   "--review, a review project instead: config.yaml, clips/ "
                                   "and proposals/ folders, a candidates.csv with just its "
                                   "header, and a README saying what a detector writes. Never "
                                   "replaces a file.")
    p.add_argument("dir", nargs="?", default=".", metavar="DIR",
                   help="the folder to create or fill (default: the current folder)")
    p.add_argument("--annotators", metavar="IDS",
                   help="comma-separated annotator or reviewer ids to write into the roster, "
                        "e.g. a1,a2")
    p.add_argument("--review", action="store_true",
                   help="start a project for reviewing a detector's proposals")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("queue", parents=[common], help="write the marking queue from the clips",
                       description="Write annotation_queue.csv listing every clip in clips/, "
                                   "numbered from 1, and record the order and seed in "
                                   "annotation_queue.json. Refuses once marking has started, "
                                   "and never replaces a queue that lists clips or its record: "
                                   "to start over before anyone marks, delete both yourself.",
                       epilog="Random order is the default because under assignment.rule "
                              "prefix:N everyone but the coverage annotator gets the first N "
                              "rows. In random order those rows are a random sample of the "
                              "clips; in name order they are whichever clips sort first.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--order", choices=QUEUE_ORDERS, default="random",
                   help="random (default): a seeded shuffle; name: sorted by clip key, as text")
    p.add_argument("--seed", type=_seed, metavar="N",
                   help="seed for the random order (default: assignment.queue_seed)")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.set_defaults(func=cmd_queue)

    p = sub.add_parser("mark", parents=[common], help="open the marking app",
                       description="Open the marking app in the browser for one annotator.")
    project_args(p, "who is marking; one of assignment.annotators")
    p.add_argument("--port", type=_port, metavar="PORT",
                   help="local port for the app (default: the first free one from 8501)")
    p.add_argument("--host", default=DEFAULT_HOST, metavar="ADDRESS",
                   help=f"address the app listens on (default: {DEFAULT_HOST}, so only this "
                        "computer can open it; 0.0.0.0 opens it to the network)")
    p.set_defaults(func=cmd_mark)

    p = sub.add_parser("sign-off", parents=[common], help="record finished clips in the ledger",
                       description="Record that you finished marking these clips. Every check "
                                   "runs before anything is written, so a refused sign-off "
                                   "changes nothing.")
    project_args(p, "who made this pass; also the annotations/ subfolder holding the marks")
    p.add_argument("clips", nargs="*", metavar="CLIP", help="clip keys, as in the queue")
    p.add_argument("--classes", metavar="NAMES",
                   help="comma-separated classes this pass covers (default: every class)")
    p.add_argument("--convention-version", metavar="V",
                   help="the version the marking convention states, as it stood while you "
                        "marked; required when a convention is configured")
    p.set_defaults(func=cmd_sign_off)

    p = sub.add_parser("progress", parents=[common], help="show where an annotator stands",
                       description="Show how many assigned clips are signed off, the next one "
                                   "in the queue, and clips marked but not signed off. Counts "
                                   "only sign-offs under the current convention. Writes "
                                   "nothing.")
    project_args(p, "whose progress to show")
    p.set_defaults(func=cmd_progress)

    p = sub.add_parser("pack", parents=[common], help="zip an annotator's work to send back",
                       description="Write one zip with the annotator's folder and only their "
                                   "own sign-off rows.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--annotator", required=True, metavar="ID", help="whose work to pack")
    p.add_argument("--out", metavar="FOLDER",
                   help=f"where to write the zip (default: DIR/{RETURNS_DIR})")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("review", parents=[common], help="open the proposal-review app",
                       description="Open the review app in the browser: decide each candidate "
                                   "clip from a detector's proposals, and spot-check the "
                                   "decisions.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--reviewer", required=True, metavar="ID",
                   help="who is reviewing; one of assignment.annotators")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.add_argument("--port", type=_port, metavar="PORT",
                   help="local port for the app (default: the first free one from 8501)")
    p.add_argument("--host", default=DEFAULT_HOST, metavar="ADDRESS",
                   help=f"address the app listens on (default: {DEFAULT_HOST}, so only this "
                        "computer can open it; 0.0.0.0 opens it to the network)")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("audit-report", parents=[common], help="print the spot-check result",
                       description="Print each spot-check stratum's current round, its checked "
                                   "counts, each group's state at its checkpoints with its exact "
                                   "upper bound (or its exact share, when checked in full), how "
                                   "many clips train, and the training gates. Writes nothing.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.add_argument("--show-groups", action="store_true",
                   help="name every group and show each one's result while the check is still "
                        "open; for whoever runs the project, not for a reviewer still deciding")
    p.set_defaults(func=cmd_audit_report)

    p = sub.add_parser("export", parents=[common], help="copy the clips that train to a folder",
                       description="Copy the marks of every clip that trains into an empty "
                                   "folder, with manifest.csv listing them. The manifest carries "
                                   "the group, cluster and bucket columns, blind ones included. "
                                   "All or nothing: a refused export writes nothing.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--out", required=True, metavar="OUT",
                   help="the folder to write; it must not exist or be empty")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("check-config", parents=[common], help="validate a settings file",
                       description="Load and validate a settings file and print the effective "
                                   "settings. With --rate, also resolve the display at that "
                                   "sample rate.")
    p.add_argument("config", nargs="?", metavar="FILE",
                   help="settings file (default: the packaged defaults)")
    p.add_argument("--rate", type=_positive_int, metavar="HZ",
                   help="sample rate to check the display settings at, e.g. 10000")
    p.add_argument("--full", action="store_true", help="also print every setting as YAML")
    p.set_defaults(func=cmd_check_config)

    p = sub.add_parser("check-disjoint", parents=[common],
                       help="check a test set and a training set share no clip",
                       description="Compare a hand-marked project with a training set and "
                                   "refuse when they share a clip key, identical audio under "
                                   "any name, a recording, or a group value. Recordings and "
                                   "groups come from a clips.csv in each (clip_key, recording, "
                                   "optional start_sample, n_samples, sha256 and group "
                                   "columns), which must list every clip. Exit 0: disjoint in "
                                   "everything; 1: they overlap; 2: something asked for could "
                                   "not be compared. Writes nothing.")
    p.add_argument("--gold", required=True, metavar="DIR", help="the hand-marked project")
    p.add_argument("--train", required=True, metavar="DIR_OR_CSV",
                   help="the review project, or the clips.csv of a set trained outside "
                        "drosomark")
    p.add_argument("--train-clips", metavar="DIR",
                   help="with a clips.csv as --train: the folder of its audio, so it is hashed")
    p.add_argument("--by", action="append", metavar="WHAT", type=_by,
                   help="key: clip keys and audio only; recording (default): also any shared "
                        "recording; group:<column>: also any shared value of that clips.csv "
                        "column (give --by more than once for several)")
    p.set_defaults(func=cmd_check_disjoint)

    p = sub.add_parser("handout", parents=[common], help="copy a project for one annotator",
                       description="Copy into an empty folder only what one annotator needs: "
                                   "the clips and their sidecars, the settings, convention, "
                                   "queue and its record, the project's reader modules, "
                                   "README.txt and PRACTICE.txt, and their own marks and "
                                   "sign-off rows. Nothing else is copied. Refuses a review "
                                   "project. All or nothing.")
    project_args(p, "who the hand-out is for; one of assignment.annotators")
    p.add_argument("--out", required=True, metavar="FOLDER",
                   help="the folder to write; it must not exist or be empty")
    p.set_defaults(func=cmd_handout)

    p = sub.add_parser("gold-export", parents=[common], help="export the signed-off marks",
                       description="Copy every signed-off marks file into an empty folder, as "
                                   "<annotator>/<clip>_annotations.csv holding only the classes "
                                   "signed off, with manifest.csv (one row per file: "
                                   "classes_examined, both sha256s, the clip's audio sha256, "
                                   "rate and length, its recording and group from clips.csv, "
                                   "and whether the marking app saved it) and "
                                   "gold_export.json (the settings' sha256, the score "
                                   "settings, the manifest's sha256). The folder must lie "
                                   "outside the project. "
                                   "Refuses the whole export when a signed-off clip changed "
                                   "since its sign-off or its row records no sha256.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--out", required=True, metavar="OUT",
                   help="the folder to write; it must not exist or be empty")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.set_defaults(func=cmd_gold_export)

    def score_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--tol-ms", type=float, metavar="MS",
                       help="point marks this close match (default: score.point_tol_ms)")
        p.add_argument("--min-iou", type=float, metavar="X",
                       help="bouts with overlap / union this large match (default: "
                            "score.bout_min_iou)")
        p.add_argument("--out", metavar="FILE",
                       help="also write the per-clip counts and scores to this new CSV file")
        p.add_argument("--boot-by", choices=("recording", "group"),
                       help="also print a cluster bootstrap interval of each score, resampling "
                            "whole recordings or groups from clips.csv")
        p.add_argument("--boot-n", type=_positive_int, metavar="N",
                       help="bootstrap replicates (default: score.boot_n)")

    p = sub.add_parser("agreement", parents=[common], help="score two annotators' marks",
                       description="Match two annotators' marks on the clips both signed off, "
                                   "on the classes both examined, and print the counts and "
                                   "scores per class. Sign-offs whose marks changed since are "
                                   "left out, with a warning. Writes nothing unless --out.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--a", required=True, metavar="ID", help="the reference annotator")
    p.add_argument("--b", required=True, metavar="ID", help="the other annotator")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    score_args(p)
    p.set_defaults(func=cmd_agreement)

    p = sub.add_parser("score", parents=[common], help="score predicted marks against gold",
                       description="Match the marks in a folder of predictions "
                                   "(<clip>_annotations.csv, one per gold clip) against a "
                                   "gold-export folder, on the classes each gold clip was "
                                   "signed off for, under the score settings the export "
                                   "records, and print the counts and scores per class, the "
                                   "recordings and groups they rest on, and the offsets of "
                                   "matched points. Refuses a prediction before 0 s or past "
                                   "its clip's end.")
    p.add_argument("--gold", required=True, metavar="FOLDER", help="a gold-export folder")
    p.add_argument("--pred", required=True, metavar="FOLDER", help="the predicted marks")
    p.add_argument("--annotator", metavar="ID",
                   help="whose gold marks to use, when the export holds a clip for several")
    p.add_argument("--config", metavar="FILE",
                   help="settings file with the classes the export was made with (default: "
                        "the packaged defaults)")
    p.add_argument("--force-settings", action="store_true",
                   help="score under --tol-ms, --min-iou or --config score settings that differ "
                        "from the gold export's")
    score_args(p)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("collect", parents=[common], help="take annotators' return zips in",
                       description="Collect return zips, as `drosomark pack` writes them, into "
                                   "the project: each annotator's marks when the zip is newer "
                                   "than the last one taken from them, and their sign-off rows, "
                                   "the newer of each kept. A refused zip writes nothing and "
                                   "the others are still collected.")
    p.add_argument("--dir", required=True, metavar="DIR", help="the project folder")
    p.add_argument("--config", metavar="FILE",
                   help=f"settings file (default: DIR/{CONFIG_FILE} if it exists, else the "
                        "packaged defaults)")
    p.add_argument("zips", nargs="+", metavar="ZIP", help="return zips to collect")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("example", parents=[common], help="copy an example project",
                       description="Copy one of the synthetic example projects to a new folder, "
                                   "without anything written while working in it (annotations/, "
                                   "review/, returns/, logs).")
    p.add_argument("name", choices=EXAMPLES, help="which example")
    p.add_argument("dest", metavar="DEST", help="the folder to create; it must not exist")
    p.set_defaults(func=cmd_example)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print(f"drosomark {args.command}: stopped.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except (Refused, ValueError, OSError) as exc:
        if args.debug:
            traceback.print_exc()
        print(f"drosomark {args.command}: error: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())

