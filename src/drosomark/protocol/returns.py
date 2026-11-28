"""Package what an annotator sends back into one zip, and collect such zips into a project.

The zip holds the annotator's folder as `annotations/<annotator>/...` and only their own ledger
rows as `reviewed_<annotator>.csv`, so returns merge without one replacing another and without
shared rows appearing twice.

`collect_return` takes one zip into a project. It writes the marks only when the zip is newer than
the last return collected from that annotator, which `annotations/collected.csv` records with the
zip's sha256, and it merges the ledger rows keeping the newer row of each clip. So an older zip
that arrives late never rolls back newer work. The pack time in a zip's name has microseconds and,
when that name is taken, a counter, so two packs never share a name.

`make_handout` copies only what one annotator needs to mark a project: the clips, the settings,
the convention, the queue, the project's reader modules, its notes, and their own marks and
ledger rows. Nothing else is copied, so no one marks with another's work or the answers in view.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from drosomark._io import (
    atomic_bytes,
    atomic_csv,
    default_file_mode,
    file_lock,
    is_lock_file,
    staged_folder,
)
from drosomark.config import Config
from drosomark.protocol.convention import configured_convention
from drosomark.protocol.ledger import (
    CHANGED,
    REQUIRED_COLUMNS,
    REVIEW_COLUMNS,
    REVIEW_LEDGER,
    UNVERIFIED,
    check_ledger_rows,
    own_ledger_rows,
    sign_off_state,
)
from drosomark.protocol.marks import annotation_path, folder_lock
from drosomark.protocol.names import case_clash, check_annotator_id
from drosomark.protocol.queue import QUEUE_FILE, QUEUE_RECORD
from drosomark.protocol.review.candidates import CANDIDATES_FILE
from drosomark.readers import registered_extensions

ANNOTATIONS_DIR = "annotations"
RETURNS_DIR = "returns"
COLLECTED_FILE = "collected.csv"     # in annotations/: the newest return taken from each annotator
COLLECTED_COLUMNS = ("annotator", "packed_utc", "archive", "archive_sha256")
PACK_STAMP = "%Y%m%dT%H%M%S_%fZ"     # the time in a return's file name, UTC, to the microsecond
# The stamp, then `-N` when a zip of that name is already there. Whole-second stamps are read too.
_STAMP_PARTS = re.compile(r"^(?P<time>\d{8}T\d{6})(?:_(?P<us>\d{6}))?Z(?:-(?P<n>[1-9]\d*))?$")
_ARCHIVE = re.compile(r"^return_(?P<annotator>.+)_(?P<stamp>\d{8}T\d{6}(?:_\d{6})?Z(?:-[1-9]\d*)?)"
                      r"\.zip$")

# No ':' (Windows refuses it in a file name, and macOS shows it as '/'), no leading dot.
_STAMP = re.compile(r"^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$")


def archive_name(annotator: str, stamp: str) -> str:
    """The file name of a return zip."""
    return f"return_{annotator}_{stamp}.zip"


def new_pack_stamp(out_dir: str | Path, annotator: str, now: datetime | None = None) -> str:
    """A `PACK_STAMP` time for a return from `annotator`, with `-2`, `-3`, ... added while a zip
    of that name is already in `out_dir`."""
    base = (now or datetime.now(UTC)).astimezone(UTC).strftime(PACK_STAMP)
    stamp, n = base, 1
    while (Path(out_dir) / archive_name(annotator, stamp)).exists():
        n += 1
        stamp = f"{base}-{n}"
    return stamp


def stamp_order(stamp: str) -> tuple[datetime, int]:
    """The order of a return's stamp: its time, then its counter (1 without one)."""
    m = _STAMP_PARTS.match(str(stamp))
    if not m:
        raise ValueError(f"{stamp!r} is not a pack time as `drosomark pack` writes it")
    t = datetime.strptime(m["time"] + (m["us"] or "000000"), "%Y%m%dT%H%M%S%f")
    return t, int(m["n"] or 1)


def package_return(annotator_dir: str | Path, ledger: str | Path, out_dir: str | Path,
                   annotator: str, stamp: str) -> tuple[Path, list[str]]:
    """Write `<out_dir>/return_<annotator>_<stamp>.zip`; return its path and member names.

    Members are the files under `annotator_dir`, sorted, lock files left out, then
    `reviewed_<annotator>.csv` when the ledger holds any of their rows. Refused: a missing or empty
    folder, an output folder inside it, a stamp unfit for a file name, and a zip of that name
    already there. The zip is written atomically.
    """
    annotator = check_annotator_id(annotator)
    if not _STAMP.match(str(stamp)):
        raise ValueError(f"stamp {stamp!r} must be letters, digits or _ . + -, not starting with "
                         "a dot (it is part of the file name)")
    annotator_dir, ledger, out_dir = Path(annotator_dir), Path(ledger), Path(out_dir)
    if not annotator_dir.is_dir():
        raise ValueError(f"{annotator_dir} is not a folder, so there is nothing to send back.")
    if out_dir.resolve().is_relative_to(annotator_dir.resolve()):
        raise ValueError(f"the output folder {out_dir} is inside {annotator_dir}, so the archive "
                         "would be packed into the next return. Choose a folder outside it.")
    files = sorted((f for f in annotator_dir.rglob("*") if f.is_file() and not is_lock_file(f)),
                   key=lambda f: f.relative_to(annotator_dir).as_posix())
    if not files:
        raise ValueError(f"{annotator_dir} holds no files, so there is nothing to send back.")
    members: list[tuple[Path | bytes, str]] = [
        (f, f"annotations/{annotator}/{f.relative_to(annotator_dir).as_posix()}") for f in files]
    rows = own_ledger_rows(ledger, annotator) if ledger.is_file() else None
    if rows is not None:
        members.append((rows, f"reviewed_{annotator}.csv"))
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / archive_name(annotator, stamp)
    if archive.exists():
        raise ValueError(f"{archive} is already there, and a return is never replaced. Pack "
                         "again for a new time.")
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{archive.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    os.chmod(tmp, default_file_mode())
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for src, name in members:
                if isinstance(src, bytes):
                    z.writestr(name, src)
                else:
                    z.write(src, name)
        os.replace(tmp, archive)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return archive, [name for _, name in members]


@dataclass(frozen=True)
class Collected:
    """What `collect_return` did with one zip."""

    archive: str
    annotator: str
    newer: bool          # newer than the last return collected from this annotator
    files: int           # annotation files written
    rows_added: int      # ledger rows added or brought up to date
    rows_kept: int       # ledger rows left as they were, the project's copy being as new or newer
    changed: tuple[str, ...] = ()      # their signed clips whose marks differ from the row
    unverified: tuple[str, ...] = ()   # their signed clips whose row records no hash

    def line(self) -> str:
        if self.newer:
            head = f"{self.archive}: {self.files} file(s) from {self.annotator}"
        else:
            head = (f"{self.archive}: not newer than the last return collected from "
                    f"{self.annotator}, so its marks were left as they are")
        kept = f", {self.rows_kept} kept as the newer here" if self.rows_kept else ""
        out = f"{head}; {self.rows_added} sign-off row(s) added{kept}"
        if self.changed:
            out += (f". warning: {len(self.changed)} signed-off clip(s) changed since their "
                    f"sign-off (e.g. {self.changed[0]}); they must be signed off again")
        if self.unverified:
            out += (f". warning: {len(self.unverified)} sign-off(s) record no annotation_sha256 "
                    f"(e.g. {self.unverified[0]}), so their marks cannot be verified")
        return out


def _members(z: zipfile.ZipFile, annotator: str, where: str) -> tuple[dict[str, str], str | None]:
    """`{path in the annotator's folder: member}` and the ledger member, or ValueError for any
    other member."""
    prefix = f"{ANNOTATIONS_DIR}/{annotator}/"
    rows_name = f"reviewed_{annotator}.csv"
    files: dict[str, str] = {}
    rows = None
    for name in z.namelist():
        if name == rows_name:
            rows = name
            continue
        rel = name[len(prefix):] if name.startswith(prefix) else None
        if rel is not None and (rel == "" or name.endswith("/")):
            continue
        if rel is None or any(p in ("", ".", "..") for p in rel.split("/")):
            raise ValueError(f"{where} holds {name!r}, which is not in {annotator}'s folder. A "
                             f"return carries only {prefix} and {rows_name}. Nothing was "
                             "written.")
        files[rel] = name
    clash = case_clash(files)
    if clash:
        raise ValueError(f"{where} holds {clash[0]} and {clash[1]}, which differ only in case. On "
                         "macOS and Windows they are one file, so one would overwrite the other. "
                         "Nothing was written.")
    return files, rows


def _utc(cell: str, where: str) -> datetime:
    try:
        return datetime.fromisoformat(cell)
    except ValueError:
        raise ValueError(f"{where}: reviewed_utc {cell!r} is not an ISO time, so which row is "
                         "newer cannot be told. Nothing was written.") from None


def collect_return(archive: str | Path, project: str | Path, cfg: Config) -> Collected:
    """Take one return zip, as `package_return` writes it, into `project`.

    Only the annotator named in the zip's file name is taken: a member outside their folder, or a
    ledger row of anyone else, refuses the whole zip. The marks are written only when the zip is
    newer than the last return collected from that annotator. Each ledger row is added, or
    replaces the project's row for the same clip and annotator when its `reviewed_utc` is later.
    The ledger is checked as `read_ledger` checks it before it is written. The annotator folder's
    lock (`folder_lock`) and the ledger's lock are held throughout, in the order `sign_off` takes
    them, so no marks file is written while the app or a sign-off holds it.
    Afterwards the annotator's signed-off clips whose marks differ from their row, or whose
    row records no hash, are listed in the result. Refused, with nothing written: a file name not
    as `drosomark pack` writes it, two members that differ only in case, a file in the project
    whose name differs from a member's only in case, and a zip with the same pack time as one
    collected before but other content.
    """
    archive, project = Path(archive), Path(project)
    m = _ARCHIVE.match(archive.name)
    if not m:
        raise ValueError(f"{archive.name} is not named return_<annotator>_<time>.zip, as "
                         "`drosomark pack` names it, so whose return it is cannot be told.")
    annotator = check_annotator_id(m["annotator"])
    stamp = m["stamp"]
    order = stamp_order(stamp)
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    ann = project / ANNOTATIONS_DIR
    ledger = ann / REVIEW_LEDGER
    record = ann / COLLECTED_FILE
    with zipfile.ZipFile(archive) as z:
        files, rows_name = _members(z, annotator, archive.name)
        data = {rel: z.read(name) for rel, name in files.items()}
        theirs = (pd.read_csv(io.BytesIO(z.read(rows_name)), dtype=str, keep_default_na=False)
                  if rows_name else None)
    if theirs is not None:
        missing = [c for c in REQUIRED_COLUMNS if c not in theirs.columns]
        if missing:
            raise ValueError(f"{archive.name}: its ledger rows have no {missing} column(s). "
                             "Nothing was written.")
        others = sorted(set(theirs["annotator"]) - {annotator})
        if others:
            raise ValueError(f"{archive.name} carries ledger rows of {others}, not only of "
                             f"{annotator}. Nothing was written.")
        conv_path, _ = configured_convention(cfg)
        try:
            check_ledger_rows(theirs.copy(), archive.name, cfg.schema,
                              cfg["assignment"]["annotators"], conv_path is not None)
        except ValueError as exc:
            raise ValueError(f"{exc} Nothing was written.") from exc

    ann.mkdir(parents=True, exist_ok=True)
    folder = ann / annotator
    # The annotator's folder, then the ledger: the order every writer takes them in.
    with folder_lock(folder), file_lock(ledger):
        done = (pd.read_csv(record, dtype=str, keep_default_na=False) if record.is_file()
                else pd.DataFrame(columns=list(COLLECTED_COLUMNS), dtype=str))
        done = done.reindex(columns=list(COLLECTED_COLUMNS), fill_value="")
        last = done[done["annotator"] == annotator]
        orders = [stamp_order(t) for t in last["packed_utc"]]
        same = last[[o == order for o in orders]]
        if len(same) and any(h not in ("", archive_sha) for h in same["archive_sha256"]):
            raise ValueError(f"{archive.name} has the same pack time as "
                             f"{same['archive'].iloc[0]}, collected before, but other content. "
                             "Two different returns cannot share a time, so one was renamed or "
                             "edited. Nothing was written.")
        newer = not orders or order > max(orders)

        led = (pd.read_csv(ledger, dtype=str, keep_default_na=False) if ledger.is_file()
               else pd.DataFrame(columns=list(REVIEW_COLUMNS), dtype=str))
        added = kept = 0
        if theirs is not None:
            for _, row in theirs.iterrows():
                at = led.index[(led["clip_key"] == row["clip_key"])
                               & (led["annotator"] == annotator)]
                if len(at) and (_utc(led.at[at[0], "reviewed_utc"], str(ledger))
                                >= _utc(row["reviewed_utc"], archive.name)):
                    kept += 1
                    continue
                led = pd.concat([led.drop(index=at), row.to_frame().T], ignore_index=True)
                added += 1
            led = led.fillna("")
            conv_path, _ = configured_convention(cfg)
            check_ledger_rows(led, str(ledger), cfg.schema, cfg["assignment"]["annotators"],
                              conv_path is not None)
            led = led[list(REVIEW_COLUMNS) + [c for c in led.columns if c not in REVIEW_COLUMNS]]

        if newer:
            here = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
                    if not is_lock_file(p)} if folder.is_dir() else {}
            for rel in data:
                same = [h for h in here if h.casefold() == rel.casefold() and h != rel]
                if same:
                    raise ValueError(f"{archive.name} holds {rel}, and {folder} holds {same[0]}, "
                                     "which differ only in case. On macOS and Windows they are one "
                                     "file. Nothing was written.")
            for rel, content in data.items():
                dest = folder / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                atomic_bytes(content, dest)
        if added:
            atomic_csv(led, ledger)
        if newer:
            done = pd.concat([done[done["annotator"] != annotator], pd.DataFrame(
                [{"annotator": annotator, "packed_utc": stamp, "archive": archive.name,
                  "archive_sha256": archive_sha}])], ignore_index=True)
            atomic_csv(done[list(COLLECTED_COLUMNS)], record)
        changed, unverified = _states(led, folder, annotator)
    return Collected(archive=archive.name, annotator=annotator, newer=newer,
                     files=len(data) if newer else 0, rows_added=added, rows_kept=kept,
                     changed=changed, unverified=unverified)


def _states(led: pd.DataFrame, folder: Path,
            annotator: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The annotator's signed clips whose marks changed since, and those with no hash."""
    changed, unverified = [], []
    for _, row in led[led["annotator"] == annotator].iterrows():
        state = sign_off_state(row, annotation_path(folder, row["clip_key"]))
        if state == CHANGED:
            changed.append(row["clip_key"])
        elif state == UNVERIFIED:
            unverified.append(row["clip_key"])
    return tuple(sorted(changed)), tuple(sorted(unverified))


HANDOUT_TEXTS = ("README.txt", "PRACTICE.txt")   # project notes a hand-out carries
CLIPS_DIR = "clips"
REVIEW_DIR = "review"


@dataclass(frozen=True)
class Handout:
    """What `make_handout` copied, by kind; each a tuple of paths relative to the hand-out."""

    clips: tuple[str, ...]
    settings: tuple[str, ...]      # the settings file, the convention, the queue and its record
    readers: tuple[str, ...]
    texts: tuple[str, ...]
    marks: tuple[str, ...]         # the annotator's own folder
    ledger_rows: int               # the annotator's own sign-off rows

    @property
    def paths(self) -> list[str]:
        out = [*self.clips, *self.settings, *self.readers, *self.texts, *self.marks]
        return out + ([f"{ANNOTATIONS_DIR}/{REVIEW_LEDGER}"] if self.ledger_rows else [])


def _inside(path: Path, project: Path, what: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"the {what} {path} is not there, so a hand-out cannot carry it. "
                         "Nothing was written.")
    if not path.is_relative_to(project):
        raise ValueError(f"the {what} {path} lies outside the project {project}, so a hand-out "
                         "cannot carry it. Move it into the project and name it from there. "
                         "Nothing was written.")
    return path.relative_to(project)


def _reader_files(cfg: Config, project: Path) -> list[Path]:
    """The project's files of the reader modules `readers` names; modules installed elsewhere
    are left to the annotator's installation."""
    out: list[Path] = []
    for name in cfg["readers"]:
        mod = sys.modules.get(str(name).strip())
        where = getattr(mod, "__file__", None)
        if where is None:
            continue
        f = Path(where).resolve()
        if not f.is_relative_to(project):
            continue
        files = sorted(f.parent.rglob("*.py")) if f.name == "__init__.py" else [f]
        out += [g.relative_to(project) for g in files if "__pycache__" not in g.parts]
    return out


def _clip_files(project: Path) -> list[Path]:
    """`clips/` files that are a clip in a registered format, or share a clip's stem (a reader's
    sidecar, such as `<clip>.json` beside a `.npy`)."""
    folder = project / CLIPS_DIR
    if not folder.is_dir():
        return []
    files = [f for f in sorted(folder.iterdir())
             if f.is_file() and not f.name.startswith(".") and not is_lock_file(f)]
    known = set(registered_extensions())
    stems = {f.stem for f in files if f.suffix.lower() in known}
    return [f.relative_to(project) for f in files if f.stem in stems]


def make_handout(project: str | Path, annotator: str, out: str | Path, cfg: Config) -> Handout:
    """Copy into the empty folder `out` what `annotator` needs to mark `project`, and nothing else.

    Copied: the clip files in `clips/` and their readers' sidecars, the settings file, the
    convention, the queue and its record, the project's reader modules named in `readers`,
    `README.txt` and `PRACTICE.txt`, the annotator's own `annotations/<annotator>/` folder
    (lock files left out) and their own ledger rows. Anything else (other annotators' work, a
    gold export, a practice set's answers, returns) is not. All or nothing: a refused or failed
    copy leaves `out` as it was. Refused: an `out` that is not empty or lies inside the project, a
    review project, and a settings file, convention or clip outside the project.
    """
    annotator = check_annotator_id(annotator)
    project, out = Path(project).resolve(), Path(out).expanduser().absolute()
    if out.resolve().is_relative_to(project):
        raise ValueError(f"{out} is inside the project {project}, so the hand-out would copy "
                         "itself. Choose a folder outside it. Nothing was written.")
    if (project / REVIEW_DIR).exists() or (project / CANDIDATES_FILE).is_file():
        raise ValueError(f"{project} is a review project (it holds {REVIEW_DIR}/ or "
                         f"{CANDIDATES_FILE}), and a hand-out is for hand-marking. Nothing was "
                         "written.")
    settings: list[Path] = []
    if cfg.source is not None:
        settings.append(_inside(Path(cfg.source), project, "settings file"))
    conv, _ = configured_convention(cfg)
    if conv is not None:
        settings.append(_inside(conv, project, "convention"))
    settings += [Path(n) for n in (QUEUE_FILE, QUEUE_RECORD) if (project / n).is_file()]
    readers = [r for r in _reader_files(cfg, project) if r not in settings]
    texts = [Path(n) for n in HANDOUT_TEXTS if (project / n).is_file()]
    own = project / ANNOTATIONS_DIR / annotator
    marks = sorted(f.relative_to(project) for f in own.rglob("*")
                   if f.is_file() and not is_lock_file(f)) if own.is_dir() else []
    ann = project / ANNOTATIONS_DIR
    rows = own_ledger_rows(ann / REVIEW_LEDGER, annotator) if (ann / REVIEW_LEDGER).is_file() \
        else None
    clips = _clip_files(project)
    with staged_folder(out) as tmp:
        (tmp / ANNOTATIONS_DIR).mkdir()
        for rel in dict.fromkeys([*clips, *settings, *readers, *texts, *marks]):
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(project / rel, tmp / rel)
        if rows is not None:
            (tmp / ANNOTATIONS_DIR / REVIEW_LEDGER).write_bytes(rows)
    n_rows = 0 if rows is None else len(rows.splitlines()) - 1

    def posix(paths: list[Path]) -> tuple[str, ...]:
        return tuple(r.as_posix() for r in paths)

    return Handout(clips=posix(clips), settings=posix(settings), readers=posix(readers),
                   texts=posix(texts), marks=posix(marks), ledger_rows=n_rows)
