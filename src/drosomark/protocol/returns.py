"""Package what an annotator sends back into one zip, and collect such zips into a project.

The zip holds the annotator's folder as `annotations/<annotator>/...` and only their own ledger
rows as `reviewed_<annotator>.csv`, so returns merge without one replacing another and without
shared rows appearing twice.

`collect_return` takes one zip into a project. It writes the marks only when the zip is newer than
the last return collected from that annotator, which `annotations/collected.csv` records, and it
merges the ledger rows keeping the newer row of each clip. So an older zip that arrives late
never rolls back newer work.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from drosomark._io import atomic_bytes, atomic_csv, default_file_mode, file_lock
from drosomark.config import Config
from drosomark.protocol.convention import configured_convention
from drosomark.protocol.ledger import (
    REVIEW_COLUMNS,
    REVIEW_LEDGER,
    check_ledger_rows,
    own_ledger_rows,
)
from drosomark.protocol.names import case_clash, check_annotator_id

ANNOTATIONS_DIR = "annotations"
COLLECTED_FILE = "collected.csv"     # in annotations/: the newest return taken from each annotator
COLLECTED_COLUMNS = ("annotator", "packed_utc", "archive")
PACK_STAMP = "%Y%m%dT%H%M%SZ"        # the time in a return's file name, UTC
_ARCHIVE = re.compile(r"^return_(?P<annotator>.+)_(?P<stamp>\d{8}T\d{6}Z)\.zip$")

# No ':' (Windows refuses it in a file name, and macOS shows it as '/'), no leading dot.
_STAMP = re.compile(r"^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$")


def package_return(annotator_dir: str | Path, ledger: str | Path, out_dir: str | Path,
                   annotator: str, stamp: str) -> tuple[Path, list[str]]:
    """Write `<out_dir>/return_<annotator>_<stamp>.zip`; return its path and member names.

    Members are the files under `annotator_dir`, sorted, then `reviewed_<annotator>.csv` when the
    ledger holds any of their rows. Refused: a missing or empty folder, an output folder inside it,
    and a stamp unfit for a file name. The zip is written atomically.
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
    files = sorted((f for f in annotator_dir.rglob("*") if f.is_file()),
                   key=lambda f: f.relative_to(annotator_dir).as_posix())
    if not files:
        raise ValueError(f"{annotator_dir} holds no files, so there is nothing to send back.")
    members: list[tuple[Path | bytes, str]] = [
        (f, f"annotations/{annotator}/{f.relative_to(annotator_dir).as_posix()}") for f in files]
    rows = own_ledger_rows(ledger, annotator) if ledger.is_file() else None
    if rows is not None:
        members.append((rows, f"reviewed_{annotator}.csv"))
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"return_{annotator}_{stamp}.zip"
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

    def line(self) -> str:
        if self.newer:
            head = f"{self.archive}: {self.files} file(s) from {self.annotator}"
        else:
            head = (f"{self.archive}: not newer than the last return collected from "
                    f"{self.annotator}, so its marks were left as they are")
        kept = f", {self.rows_kept} kept as the newer here" if self.rows_kept else ""
        return f"{head}; {self.rows_added} sign-off row(s) added{kept}"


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
    The ledger is checked as `read_ledger` checks it before it is written, under its file lock.
    Refused, with nothing written: a file name not as `drosomark pack` writes it, two members that
    differ only in case, and a file in the project whose name differs from a member's only in
    case.
    """
    archive, project = Path(archive), Path(project)
    m = _ARCHIVE.match(archive.name)
    if not m:
        raise ValueError(f"{archive.name} is not named return_<annotator>_<time>.zip, as "
                         "`drosomark pack` names it, so whose return it is cannot be told.")
    annotator = check_annotator_id(m["annotator"])
    stamp = m["stamp"]
    ann = project / ANNOTATIONS_DIR
    ledger = ann / REVIEW_LEDGER
    record = ann / COLLECTED_FILE
    with zipfile.ZipFile(archive) as z:
        files, rows_name = _members(z, annotator, archive.name)
        data = {rel: z.read(name) for rel, name in files.items()}
        theirs = (pd.read_csv(io.BytesIO(z.read(rows_name)), dtype=str, keep_default_na=False)
                  if rows_name else None)
    if theirs is not None:
        missing = [c for c in REVIEW_COLUMNS if c not in theirs.columns]
        if missing:
            raise ValueError(f"{archive.name}: its ledger rows have no {missing} column(s). "
                             "Nothing was written.")
        others = sorted(set(theirs["annotator"]) - {annotator})
        if others:
            raise ValueError(f"{archive.name} carries ledger rows of {others}, not only of "
                             f"{annotator}. Nothing was written.")

    ann.mkdir(parents=True, exist_ok=True)
    with file_lock(ledger):
        done = (pd.read_csv(record, dtype=str, keep_default_na=False) if record.is_file()
                else pd.DataFrame(columns=list(COLLECTED_COLUMNS), dtype=str))
        last = done.loc[done["annotator"] == annotator, "packed_utc"]
        newer = last.empty or stamp > max(last)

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

        folder = ann / annotator
        if newer:
            here = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")} \
                if folder.is_dir() else {}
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
                [{"annotator": annotator, "packed_utc": stamp, "archive": archive.name}])],
                ignore_index=True)
            atomic_csv(done[list(COLLECTED_COLUMNS)], record)
    return Collected(archive=archive.name, annotator=annotator, newer=newer,
                     files=len(data) if newer else 0, rows_added=added, rows_kept=kept)
