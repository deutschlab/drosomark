"""Which decided clips enter training, and the export that hands them on.

A human decision is the only way in: a clip with no live decision is left out whatever its
proposals say. An uncertain clip is left out. An accept trains with its marks and a reject trains
as a negative example, unless a live spot-check verdict says it would teach something wrong (it
is left out until it is decided again) or the clip is held: a training gate holds it until its
stratum is clean, or a verdict found its marks wrong and they are unchanged. A verdict can only
keep a clip out, never let one in.
"""
from __future__ import annotations

import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from drosomark._io import atomic_csv, atomic_text
from drosomark.protocol.marks import ANNOTATION_SUFFIX, read_annotation
from drosomark.protocol.review.candidates import Candidates
from drosomark.protocol.review.ledger import ReviewPaths, file_stamp
from drosomark.protocol.review.vocabulary import (
    ACCEPT,
    REJECT,
    UNCERTAIN,
    Decision,
    contaminates,
    join,
)
from drosomark.schema import LabelSchema

MANIFEST_FILE = "manifest.csv"
TRAINS = {"accepted": True, "negative": True, "undecided": False, "uncertain": False,
          "spot_check_failed": False, "held": False}
# Each status in words, for printing.
STATUS_WORDS = {"accepted": "accepted", "negative": "negative", "undecided": "undecided",
                "uncertain": "uncertain", "spot_check_failed": "failed spot-check",
                "held": "held"}


def training_status(decision: Decision | None, verdict: str | None, held: bool = False) -> str:
    """One of `accepted`, `negative`, `undecided`, `uncertain`, `spot_check_failed` and `held`;
    the first two train."""
    if decision is None:
        return "undecided"
    if decision.kind == UNCERTAIN:
        return "uncertain"
    if verdict is not None and contaminates(verdict, decision):
        return "spot_check_failed"
    if held:
        return "held"
    return "accepted" if decision.kind == ACCEPT else "negative"


def training_table(cands: Candidates, decisions: Mapping[str, Decision],
                   decision_rows: Mapping[str, Mapping], verdicts: Mapping[str, str],
                   schema: LabelSchema, *, held: Mapping[str, str]) -> pd.DataFrame:
    """One row per candidate: its status, whether it trains, its decision and live verdict, why a
    held clip is held, and its group, cluster and bucket columns when set (blind ones too).
    `held` maps each held clip to the reason; it is required, so no table is built without the
    gates (`ReviewProject.training_table` passes them)."""
    rows = []
    for k in cands.keys:
        d = decisions.get(k)
        status = training_status(d, verdicts.get(k), k in held)
        row = {"clip_key": k, "status": status,
               "decision": d.kind if d else "", "accepted": join(d.accepted) if d else "",
               "hand": join(d.hand) if d else "",
               "examined": join(d.examined(schema)) if d else "",
               "verdict": verdicts.get(k, ""),
               "held_because": held[k] if status == "held" else "",
               "annotation_stamp": str(decision_rows[k]["annotation_stamp"]) if d else ""}
        for col in (cands.group_column, cands.cluster_column, cands.bucket_column):
            if col:
                row[col] = str(cands.table.at[k, col])
        row["trains"] = TRAINS[row["status"]]
        rows.append(row)
    return pd.DataFrame(rows)


def export_training(paths: ReviewPaths, table: pd.DataFrame, schema: LabelSchema,
                    out_dir: str | Path) -> Path:
    """Copy the marks of every clip that trains into `out_dir` and write `manifest.csv` beside
    them; return the manifest's path.

    The manifest has one row per clip that trains, with its status, decision and verdict and the
    group, cluster and bucket columns, blind ones included: it is for training, not for the
    reviewer. All or nothing: the files are written to a temporary folder beside `out_dir` and
    moved into place at the end. Refused, before anything is written: a folder that is not
    empty, and a clip whose marks file is missing, changed since its decision wrote it, or
    carries other classes than its decision names (a reject carries none).
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"{out_dir} is not empty. An export goes into an empty folder, so no file "
                         "from an earlier export can sit beside it and train by mistake.")
    keep = table[table["trains"]]
    files = {}
    for _, r in keep.iterrows():
        src = paths.annotation(str(r["clip_key"]))
        if not src.is_file():
            raise ValueError(f"{src.name}: the marks a decision wrote are missing, so this clip "
                             "cannot train. Decide it again.")
        if file_stamp(src) != r["annotation_stamp"]:
            raise ValueError(f"{src.name} changed since its decision wrote it. Marks are changed "
                             "only through the review app; decide the clip again.")
        ann = read_annotation(src, schema)
        have = set() if ann.empty else {str(n) for n in ann["name"]}
        want = set(str(r["accepted"]).split("|")) - {""} if r["decision"] != REJECT else set()
        if have != want:
            raise ValueError(f"{src.name} carries {sorted(have)}, but its decision names "
                             f"{sorted(want)}. Decide the clip again.")
        files[str(r["clip_key"])] = src.read_bytes()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.parent / f".{out_dir.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.mkdir()
    try:
        for k, data in files.items():
            atomic_text(data.decode("utf-8"), tmp / f"{k}{ANNOTATION_SUFFIX}")
        atomic_csv(keep.drop(columns=["trains", "annotation_stamp", "held_because"]),
                   tmp / MANIFEST_FILE)
        if out_dir.exists():
            out_dir.rmdir()
        tmp.rename(out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir / MANIFEST_FILE
