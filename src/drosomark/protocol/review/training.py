"""Which decided clips enter training, and the export that hands them on.

A human decision is the only way in: a clip with no live decision is left out whatever its proposals
say, and so is an uncertain clip. An accept trains with its marks and a reject trains as a negative
example, with two exceptions. A clip a live spot-check verdict says would teach something wrong is
left out until it is decided again. A held clip waits: a training gate holds it until its stratum is
clean, and a clip whose marks a verdict found wrong is held while they are unchanged. A verdict can
only keep a clip out, never let one in.

The export writes the marks of every clip that trains, `manifest.csv` with one row per candidate
(whether it trains, why not, and where its decision came from) and `export.json` with what the
export rests on.
"""
from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from drosomark._io import atomic_bytes, atomic_csv, atomic_text
from drosomark.protocol.marks import ANNOTATION_SUFFIX, read_annotation
from drosomark.protocol.review.candidates import Candidates
from drosomark.protocol.review.editing import ORIGINS
from drosomark.protocol.review.ledger import ORIGIN_COLUMN, ReviewPaths, bytes_stamp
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
EXPORT_RECORD = "export.json"
TRAINS = {"accepted": True, "negative": True, "undecided": False, "uncertain": False,
          "spot_check_failed": False, "held": False}
# Each status in words, for printing.
STATUS_WORDS = {"accepted": "accepted", "negative": "negative", "undecided": "undecided",
                "uncertain": "uncertain", "spot_check_failed": "failed spot-check",
                "held": "held"}
# The decision row's columns a manifest row carries, as the ledger wrote them.
DECISION_FIELDS = ("decision_id", "reviewer", "decided_utc", "swept", "proposed", "written",
                   "added", "dropped", "clip_stamp", "proposal_stamp", "annotation_stamp",
                   "detector_stamp")
# The manifest's own columns, in order; candidate columns follow (see `manifest_table`).
MANIFEST_COLUMNS = ("clip_key", "status", "trains", "held_because", "annotation_file",
                    "decision", "accepted", "hand", "examined", "verdict", "audit_stratum",
                    "audit_round", "covered_by_clean_round", "clean_strata", *DECISION_FIELDS)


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
                   schema: LabelSchema, *, held: Mapping[str, str],
                   verdict_rows: Mapping[str, Mapping] | None = None) -> pd.DataFrame:
    """One row per candidate: its status, whether it trains, its decision and live verdict (with the
    stratum and round it came from), why a held clip is held, the decision row's provenance
    (`DECISION_FIELDS`), and its group, cluster and bucket columns when set (blind ones too).

    `held` maps each held clip to the reason. It is required, so no table is built without the
    gates (`ReviewProject.training_table` passes them)."""
    vrows = verdict_rows or {}
    rows = []
    for k in cands.keys:
        d = decisions.get(k)
        status = training_status(d, verdicts.get(k), k in held)
        drow = decision_rows.get(k, {}) if d else {}
        vrow = vrows.get(k, {}) if k in verdicts else {}
        row = {"clip_key": k, "status": status,
               "decision": d.kind if d else "", "accepted": join(d.accepted) if d else "",
               "hand": join(d.hand) if d else "",
               "examined": join(d.examined(schema)) if d else "",
               "verdict": verdicts.get(k, ""),
               "audit_stratum": str(vrow.get("stratum", "")),
               "audit_round": str(vrow.get("round", "")),
               "held_because": held[k] if status == "held" else ""}
        row.update({f: str(drow.get(f, "")) for f in DECISION_FIELDS})
        for col in (cands.group_column, cands.cluster_column, cands.bucket_column):
            if col:
                row[col] = str(cands.table.at[k, col])
        row["trains"] = TRAINS[row["status"]]
        rows.append(row)
    return pd.DataFrame(rows)


def origin_counts(path: Path, schema: LabelSchema) -> dict[str, str]:
    """Per class, how many of a marks file's marks were proposed, moved and added, as columns
    `<class>_proposed`, `<class>_moved`, `<class>_added`; blank when the file has no `origin`
    column."""
    cols = [f"{c}_{s}" for c in schema.names for s in ORIGINS]
    if not path.is_file():
        return dict.fromkeys(cols, "")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if ORIGIN_COLUMN not in df.columns:
        return dict.fromkeys(cols, "")
    n = df.groupby(["name", ORIGIN_COLUMN]).size() if len(df) else {}
    return {f"{c}_{s}": str(int(n.get((c, s), 0)) if len(df) else 0)
            for c in schema.names for s in ORIGINS}


def manifest_table(table: pd.DataFrame, cands: Candidates, schema: LabelSchema,
                   paths: ReviewPaths, covered: Mapping[str, Sequence[str]],
                   strata_of: Mapping[str, Sequence[str]],
                   keep_columns: Sequence[str] | None) -> pd.DataFrame:
    """The manifest: `table` with the marks file each clip that trains is exported as, the strata
    whose clean round covers it (`clean_strata`), whether that is every stratum holding it
    (`covered_by_clean_round`), per-class counts of proposed, moved and added marks, and the
    candidates.csv columns in `keep_columns` (None: every one). Refused: a candidate column
    whose name the manifest already uses for something else."""
    out = table.copy()
    out["annotation_file"] = [f"{k}{ANNOTATION_SUFFIX}" if t else ""
                              for k, t in zip(out["clip_key"], out["trains"], strict=True)]
    out["clean_strata"] = ["|".join(covered.get(k, ())) for k in out["clip_key"]]
    out["covered_by_clean_round"] = [
        bool(strata_of.get(k)) and set(strata_of[k]) <= set(covered.get(k, ()))
        for k in out["clip_key"]]
    counts = [origin_counts(paths.annotation(k), schema) if d == ACCEPT
              else {f"{c}_{s}": "" for c in schema.names for s in ORIGINS}
              for k, d in zip(out["clip_key"], out["decision"], strict=True)]
    out = pd.concat([out, pd.DataFrame(counts, index=out.index)], axis=1)
    own = set(MANIFEST_COLUMNS) | set(out.columns)
    grouping = {cands.group_column, cands.cluster_column, cands.bucket_column} - {None}
    cols = [c for c in (keep_columns if keep_columns is not None else cands.table.columns)
            if c != "clip_key"]
    missing = [c for c in cols if c not in cands.table.columns]
    if missing:
        raise ValueError(f"export.keep_columns names {missing}, which candidates.csv does not "
                         f"have (its columns are {list(cands.table.columns)})")
    clash = [c for c in cols if c in own and c not in grouping]
    if clash:
        raise ValueError(f"candidates.csv has the column(s) {clash}, which the manifest uses for "
                         "its own fields. Rename them, or leave them out with "
                         "export.keep_columns.")
    for c in cols:
        if c not in grouping:
            out[c] = [str(cands.table.at[k, c]) for k in out["clip_key"]]
    first = [c for c in MANIFEST_COLUMNS if c in out.columns]
    return out[first + [c for c in out.columns if c not in first]]


def export_training(paths: ReviewPaths, table: pd.DataFrame, schema: LabelSchema,
                    out_dir: str | Path, record: Mapping[str, object] | None = None) -> Path:
    """Copy the marks of every clip that trains into `out_dir`, write `manifest.csv` (every row of
    `table`) and `export.json` (`record`, with the count of each status) beside them, and return the
    manifest's path.

    The manifest is for training, not for the reviewer: it carries the blind columns. A consumer
    keeps the rows whose `trains` is true; their marks file is `annotation_file`. All or nothing:
    the files are written to a temporary folder beside `out_dir` and moved into place at the end.

    Refused, before anything is written: a folder that is not empty, and a clip that trains whose
    marks file is missing, changed since its decision wrote it, or carries other classes than its
    decision names (a reject carries none).
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"{out_dir} is not empty. An export goes into an empty folder, so no file "
                         "from an earlier export can sit beside it and train by mistake.")
    keep = table[table["trains"]]
    files = {}
    for _, r in keep.iterrows():
        src = paths.annotation(str(r["clip_key"]))
        try:
            data = src.read_bytes()
        except FileNotFoundError:
            raise ValueError(f"{src.name}: the marks a decision wrote are missing, so this clip "
                             "cannot train. Decide it again.") from None
        # The same bytes are stamp-checked, parsed and copied, so an edit landing meanwhile
        # cannot slip past the checks.
        if bytes_stamp(data) != r["annotation_stamp"]:
            raise ValueError(f"{src.name} changed since its decision wrote it. Marks are changed "
                             "only through the review app; decide the clip again.")
        ann = read_annotation(src, schema, data=data)
        have = set() if ann.empty else {str(n) for n in ann["name"]}
        want = set(str(r["accepted"]).split("|")) - {""} if r["decision"] != REJECT else set()
        if have != want:
            raise ValueError(f"{src.name} carries {sorted(have)}, but its decision names "
                             f"{sorted(want)}. Decide the clip again.")
        files[str(r["clip_key"])] = data
    counts = {s: int((table["status"] == s).sum()) for s in TRAINS}
    meta = {**(record or {}), "counts": counts, "trains": int(table["trains"].sum())}
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.parent / f".{out_dir.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.mkdir()
    try:
        for k, data in files.items():
            atomic_bytes(data, tmp / f"{k}{ANNOTATION_SUFFIX}")
        atomic_csv(table, tmp / MANIFEST_FILE)
        atomic_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", tmp / EXPORT_RECORD)
        if out_dir.exists():
            out_dir.rmdir()
        tmp.rename(out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir / MANIFEST_FILE
