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
import socket
import subprocess
import sys
import traceback
import warnings
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import yaml

from drosomark import __version__
from drosomark.config import Config, default_config_text, load_config
from drosomark.protocol.convention import configured_convention, stamp_from_config
from drosomark.protocol.ledger import (
    REVIEW_LEDGER,
    SignOffRefused,
    read_ledger_from_config,
    sign_off_from_config,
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
from drosomark.protocol.returns import PACK_STAMP, package_return
from drosomark.protocol.review.candidates import (
    CANDIDATES_FILE,
    CHANNEL_COLUMN,
    PROPOSAL_COLUMNS,
    PROPOSALS_DIR,
    PROPOSALS_SUFFIX,
)
from drosomark.readers import load_clip, registered_extensions

CONFIG_FILE = "config.yaml"
CLIPS_DIR = "clips"
ANNOTATIONS_DIR = "annotations"
README_FILE = "README.txt"
RETURNS_DIR = "returns"
PRACTICE_MARKER = "PRACTICE.txt"   # a folder holding this file is a practice set
ANSWERS_FILE = "answers.csv"       # the practice set's true marks
APP_EXTRA = 'pip install "drosomark[app]"'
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


def clip_files(project: Path) -> dict[str, Path]:
    """`{clip_key: file}` for every clip in `<project>/clips`, by the registered readers' suffixes.

    Hidden files are skipped. Two files for one key, two keys that differ only in case, and a
    name that cannot be a clip key are refused.
    """
    folder = project / CLIPS_DIR
    if not folder.is_dir():
        raise Refused(f"{project} has no {CLIPS_DIR}/ folder, so it holds no clips.")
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
        a, b = out[clash[0]], out[clash[1]]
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
        files = {CONFIG_FILE: _starter_config(ids), CANDIDATES_FILE: "clip_key\n",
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
                           if f.is_file() and not f.name.startswith("."))
            if files:
                return f"{folder} holds files (e.g. {files[0].name})"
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
    skipped = sorted(f.name for f in (project / CLIPS_DIR).iterdir() if f.is_file()
                     and not f.name.startswith(".") and f.suffix.lower() not in known)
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
    """The `streamlit run` command that opens the marking app: light theme, no developer menu,
    no usage statistics, no start-up banner, tool prompts or source reloading, listening on
    `host` only."""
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
    for module in ("streamlit", "altair", "matplotlib"):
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
    from drosomark.protocol.review.audit import report_lines
    from drosomark.protocol.review.training import STATUS_WORDS

    rp, rs = _open_review(cfg, project)
    out = [f"review of {project}: {len(rp.cands.keys)} candidate(s), {len(rs.decisions)} with a "
           f"live decision, {len(rs.verdicts)} with a live spot-check verdict"]
    if rs.stale_decisions or rs.stale_verdicts:
        out.append(f"ignored as stale: {rs.stale_decisions} decision(s) and {rs.stale_verdicts} "
                   "verdict(s) made on files that have since changed")
    for stratum in rp.strata():
        rep = rp.report(stratum, rs)
        if not rep.n_pool:
            continue
        out.append("")
        name = rp.group_name(reveal=show_groups, cands=rp.view(stratum, rs))
        out += report_lines(rep, name, reveal_open=show_groups)
    table = rp.training_table(rs)
    counts = table["status"].value_counts()
    out.append("")
    out.append("training: " + ", ".join(f"{int(counts.get(s, 0))} {w}"
                                        for s, w in STATUS_WORDS.items()))
    out.append(f"{int(table['trains'].sum())} clip(s) train (accepted and negative).")
    out += rp.gate_lines(rs)
    return out


def _open_review(cfg: Config, project: Path):
    """The review project in `project` and its live state, refused as Refused."""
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
        n = sum(1 for _ in csv.reader(f)) - 1
    print(f"exported {n} clip(s) that train to {manifest.parent}, listed in {manifest.name}.")
    return EXIT_OK


# --------------------------------------------------------------------------------- sign-off

def _rate_of(clips: dict[str, Path], cfg: Config) -> Callable[[str], int]:
    def rate(key: str) -> int:
        try:
            return load_clip(clips[key], cfg.n_channels)[1]
        except (OSError, ValueError) as exc:
            raise SignOffRefused(f"cannot read clip {key} to find its sample rate: {exc} "
                                 "Nothing was written.") from exc
    return rate


def _check_strays(project: Path, ann_dir: Path, keys: Sequence[str], cfg: Config) -> None:
    """Refuse when marks sit beside the clip, in `clips/`, while the annotator's own file holds
    none: signing off would record real song as a clip holding none."""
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
    result = sign_off_from_config(
        cfg, project / ANNOTATIONS_DIR / REVIEW_LEDGER, annotator, args.clips,
        queue_path=project / QUEUE_FILE, clip_set=clips, annotator_dir=ann_dir,
        clip_rate=_rate_of(clips, cfg), classes=args.classes,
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
        current = set(rows.loc[same, "clip_key"])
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
    stamp = datetime.now(UTC).strftime(PACK_STAMP)
    archive, names = package_return(project / ANNOTATIONS_DIR / annotator,
                                    project / ANNOTATIONS_DIR / REVIEW_LEDGER, out, annotator,
                                    stamp)
    n_rows = next((n for n in names if n == f"reviewed_{annotator}.csv"), None)
    print(f"packed {len(names) - (n_rows is not None)} file(s) from "
          f"{ANNOTATIONS_DIR}/{annotator}/" + (" and your sign-off rows" if n_rows else
                                               " (no sign-off rows yet)"))
    print(f"send this file back: {archive}")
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


def cmd_check_config(args: argparse.Namespace) -> int:
    path = config_path(args.config, None)
    cfg = _load(path)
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
                   help="local port for the app (default: Streamlit's, 8501)")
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

