"""Package what an annotator sends back into one zip.

The zip holds the annotator's folder as `annotations/<annotator>/...` and only their own ledger
rows as `reviewed_<annotator>.csv`, so returns merge without one replacing another and without
shared rows appearing twice.
"""
from __future__ import annotations

import os
import re
import tempfile
import zipfile
from pathlib import Path

from drosomark._io import default_file_mode
from drosomark.protocol.ledger import own_ledger_rows
from drosomark.protocol.names import check_annotator_id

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
