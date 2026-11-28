"""The signed-off gold set: every clip an annotator signed off, with the marks the sign-off vouches
for, and its export to a folder.

A sign-off row vouches for the classes it lists, on the marks file whose sha256 it records. A row is
refused when its file has another sha256 (edited after sign-off) or is gone, or when it records
none: the marks it vouches for cannot be told apart from later edits. Sign such clips off again.

The export writes `<annotator>/<clip_key>_annotations.csv` for each signed-off clip, with only the
rows of the classes signed off, plus `manifest.csv` (one row per file) and `gold_export.json`. The
manifest carries the audio each clip's marks were made on (`clip_sha256`, `samplerate`, `n_samples`,
from the sign-off row), the clip's `recording` and `group` from the project's `clips.csv` when there
is one, and `saved_by_app`: whether the marking app's log records saving the very bytes signed off.
The sidecar records the settings file's name, the sha256 of the settings in force, the `score`
settings, the classes, the manifest's sha256 and the file count.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from drosomark import __version__
from drosomark._io import csv_bytes, is_lock_file, staged_folder
from drosomark.config import Config
from drosomark.protocol.ledger import (
    ANNOTATION_SHA256,
    CHANGED,
    CLASS_SEPARATOR,
    CLIP_SHA256,
    CURRENT,
    N_SAMPLES,
    REVIEW_LEDGER,
    SAMPLERATE,
    read_ledger_from_config,
)
from drosomark.protocol.marks import (
    ANNOTATION_SUFFIX,
    annotation_path,
    empty_marks_bytes,
    sha256_of,
)
from drosomark.protocol.provenance import TOOL_LOG, read_log, resolved_config_sha256

ANNOTATIONS_DIR = "annotations"
MANIFEST = "manifest.csv"
SIDECAR = "gold_export.json"
CLIPS_TABLE = "clips.csv"     # optional, in the project: where each clip came from
# `recording` names the recording a clip was cut from; `source` is read as its older name.
RECORDING_COLUMNS = ("recording", "source")
GROUP_COLUMN = "group"
MANIFEST_COLUMNS = ("clip_key", "annotator", "person", "classes_examined", "reviewed_utc",
                    "annotation_sha256", "exported_sha256", "convention_version",
                    "convention_sha256", "clip_sha256", "samplerate", "n_samples", "recording",
                    "group", "saved_by_app", "header_only", "file")


@dataclass(frozen=True)
class SignedClip:
    """One sign-off and the bytes of the marks file it vouches for."""

    clip_key: str
    annotator: str
    person: str
    classes: tuple[str, ...]
    reviewed_utc: str
    annotation_sha256: str
    convention_version: str
    convention_sha256: str
    data: bytes
    clip_sha256: str = ""
    samplerate: str = ""
    n_samples: str = ""


def signed_off_marks(project: str | Path, cfg: Config) -> list[SignedClip]:
    """Every sign-off in `project`'s ledger with its marks, in ledger order.

    Refused (ValueError), naming the clips: a row whose marks file changed or is gone since the
    sign-off, and a row that records no `annotation_sha256`. No ledger gives an empty list.
    """
    ann = Path(project) / ANNOTATIONS_DIR
    led = read_ledger_from_config(cfg, ann / REVIEW_LEDGER)
    if led is None:
        return []
    person_of = cfg["assignment"]["person_of"]
    out, changed, unverified = [], [], []
    for _, r in led.iterrows():
        key, who, want = r["clip_key"], r["annotator"], r[ANNOTATION_SHA256]
        f = annotation_path(ann / who, key)
        if not want:
            unverified.append(f"{key} ({who})")
            continue
        data = f.read_bytes() if f.is_file() else None
        state = CURRENT if data is not None and sha256_of(data) == want else CHANGED
        if state == CHANGED:
            changed.append(f"{key} ({who})")
            continue
        out.append(SignedClip(clip_key=key, annotator=who, person=person_of.get(who, who),
                              classes=tuple(r["classes"].split(CLASS_SEPARATOR)),
                              reviewed_utc=r["reviewed_utc"], annotation_sha256=want,
                              convention_version=r["convention_version"],
                              convention_sha256=r["convention_sha256"], data=data,
                              clip_sha256=r[CLIP_SHA256], samplerate=r[SAMPLERATE],
                              n_samples=r[N_SAMPLES]))
    problems = []
    if changed:
        problems.append(f"{len(changed)} signed-off clip(s) changed since their sign-off or lost "
                        f"their marks file (e.g. {changed[0]})")
    if unverified:
        problems.append(f"{len(unverified)} sign-off(s) record no annotation_sha256, so the marks "
                        f"they vouch for cannot be checked (e.g. {unverified[0]})")
    if problems:
        raise ValueError("; ".join(problems) + ". Have each annotator open those clips, check "
                         "them and sign them off again. Nothing was written.")
    return out


def _examined_only(clip: SignedClip, all_classes: tuple[str, ...]) -> bytes:
    """The marks file with only the rows of the classes signed off; the same bytes when every
    class was, or when the file holds no rows."""
    if set(all_classes) <= set(clip.classes):
        return clip.data
    df = pd.read_csv(io.BytesIO(clip.data), dtype=str, keep_default_na=False)
    if df.empty:
        return clip.data
    if "name" not in df.columns:
        raise ValueError(f"the marks of {clip.clip_key} ({clip.annotator}) have no `name` "
                         "column, so the classes signed off cannot be picked out. Nothing was "
                         "written.")
    return csv_bytes(df[df["name"].isin(clip.classes)])


def clip_origins(project: str | Path) -> pd.DataFrame | None:
    """`clip_key, recording, group` from the project's `clips.csv`, or None when there is none.

    `recording` is read from a `recording` column, else from `source`; a missing column reads as
    blank. Refused: no `clip_key` column and a repeated key.
    """
    path = Path(project) / CLIPS_TABLE
    if not path.is_file():
        return None
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "clip_key" not in t.columns:
        raise ValueError(f"{path} has no `clip_key` column")
    twice = t.loc[t["clip_key"].duplicated(), "clip_key"]
    if len(twice):
        raise ValueError(f"{path} lists clip_key {twice.iloc[0]!r} twice")
    rec = next((c for c in RECORDING_COLUMNS if c in t.columns), None)
    return pd.DataFrame({"clip_key": t["clip_key"],
                         "recording": t[rec] if rec else "",
                         GROUP_COLUMN: t[GROUP_COLUMN] if GROUP_COLUMN in t.columns else ""})


def _last_saves(folder: Path) -> dict[str, str]:
    """`{clip: sha256}` of the last save line per clip in the folder's marking-tool log; empty
    when there is no log or it cannot be read."""
    log = folder / TOOL_LOG
    if not log.is_file():
        return {}
    try:
        records = read_log(log)["records"]
    except ValueError:
        return {}
    return {r["clip"]: r.get("sha256", "") for r in records
            if r["kind"] == "save" and "clip" in r}


def export_gold(project: str | Path, cfg: Config, out: str | Path,
                utc: datetime | None = None) -> pd.DataFrame:
    """Write the signed-off gold set into the empty folder `out`; return the manifest.

    All or nothing: refused when `signed_off_marks` refuses, when nothing is signed off, when
    `out` lies inside the project or is not empty, and a failed write leaves `out` as it was.
    """
    project = Path(project).resolve()
    if Path(out).expanduser().resolve().is_relative_to(project):
        raise ValueError(f"{out} is inside the project {project}, so the export would sit beside "
                         "the marks and travel with every copy of the project. Choose a folder "
                         "outside it. Nothing was written.")
    clips = signed_off_marks(project, cfg)
    if not clips:
        raise ValueError(f"nothing in {project} is signed off, so there is no gold set to export. "
                         "Nothing was written.")
    origins = clip_origins(project)
    where = {} if origins is None else origins.set_index("clip_key").to_dict("index")
    saves = {w: _last_saves(project / ANNOTATIONS_DIR / w) for w in {c.annotator for c in clips}}
    empty_sha = sha256_of(empty_marks_bytes())
    names = cfg.schema.names
    rows = []
    with staged_folder(out) as tmp:
        for c in clips:
            rel = f"{c.annotator}/{c.clip_key}{ANNOTATION_SUFFIX}"
            data = _examined_only(c, names)
            (tmp / c.annotator).mkdir(exist_ok=True)
            (tmp / rel).write_bytes(data)
            origin = where.get(c.clip_key, {})
            rows.append({"clip_key": c.clip_key, "annotator": c.annotator, "person": c.person,
                         "classes_examined": CLASS_SEPARATOR.join(c.classes),
                         "reviewed_utc": c.reviewed_utc,
                         "annotation_sha256": c.annotation_sha256,
                         "exported_sha256": sha256_of(data),
                         "convention_version": c.convention_version,
                         "convention_sha256": c.convention_sha256,
                         "clip_sha256": c.clip_sha256, "samplerate": c.samplerate,
                         "n_samples": c.n_samples, "recording": origin.get("recording", ""),
                         "group": origin.get(GROUP_COLUMN, ""),
                         "saved_by_app": str(saves[c.annotator].get(c.clip_key)
                                             == c.annotation_sha256).lower(),
                         "header_only": str(c.annotation_sha256 == empty_sha).lower(),
                         "file": rel})
        manifest = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
        man_bytes = csv_bytes(manifest)
        (tmp / MANIFEST).write_bytes(man_bytes)
        settings = json.loads(json.dumps(cfg.raw))
        side = {"drosomark": __version__,
                "config": {"file": cfg.source.name if cfg.source is not None else None,
                           "sha256": resolved_config_sha256(settings)},
                "score": settings["score"],
                "exported_utc": (utc or datetime.now(UTC)).isoformat(timespec="seconds"),
                "classes": [{"name": c.name, "kind": c.kind} for c in cfg.schema.classes],
                "clips": int(manifest["clip_key"].nunique()), "files": len(manifest),
                "manifest_sha256": sha256_of(man_bytes)}
        (tmp / SIDECAR).write_text(json.dumps(side, indent=2) + "\n", encoding="utf-8",
                                    newline="\n")
    return manifest


@dataclass(frozen=True)
class GoldExport:
    """A gold export as read and checked: its manifest, its sidecar, and each listed file's
    bytes by its `file` path."""

    manifest: pd.DataFrame
    sidecar: dict
    data: dict[str, bytes] = field(default_factory=dict)


def _edited(folder: Path, what: str) -> ValueError:
    return ValueError(f"{what}, so the export {folder} was edited after it was written. Export "
                      "it again.")


def read_gold_export(folder: str | Path) -> GoldExport:
    """A gold export, every file read once and checked.

    Refused (ValueError):

    - a missing manifest or sidecar;
    - a manifest whose sha256 or row count differs from the sidecar's;
    - a listed file that is missing, lies outside the folder, differs from its `exported_sha256`, or
      holds marks of a class not in its `classes_examined`;
    - a file signed off for every class whose bytes differ from its `annotation_sha256`;
    - a file in the folder the manifest does not list (hidden files and lock files aside).
    """
    folder = Path(folder)
    for name in (MANIFEST, SIDECAR):
        if not (folder / name).is_file():
            raise ValueError(f"{folder} has no {name}, so it is not a folder `drosomark "
                             "gold-export` wrote.")
    side = json.loads((folder / SIDECAR).read_text(encoding="utf-8"))
    man_bytes = (folder / MANIFEST).read_bytes()
    if side.get("manifest_sha256") != sha256_of(man_bytes):
        raise _edited(folder, f"{MANIFEST} differs from the sha256 {SIDECAR} records")
    man = pd.read_csv(io.BytesIO(man_bytes), dtype=str, keep_default_na=False)
    missing = [c for c in MANIFEST_COLUMNS if c not in man.columns]
    if missing:
        raise ValueError(f"{folder / MANIFEST} has no {missing} column(s).")
    if side.get("files") != len(man):
        raise _edited(folder, f"{MANIFEST} lists {len(man)} file(s) and {SIDECAR} says "
                              f"{side.get('files')}")
    every = {c["name"] for c in side.get("classes", [])}
    root = folder.resolve()
    data: dict[str, bytes] = {}
    for _, r in man.iterrows():
        f = (folder / r["file"]).resolve()
        if not f.is_relative_to(root):
            raise _edited(folder, f"{MANIFEST} lists {r['file']!r}, which lies outside the "
                                  "export")
        if not f.is_file():
            raise _edited(folder, f"{f} is missing")
        b = f.read_bytes()
        if sha256_of(b) != r["exported_sha256"]:
            raise _edited(folder, f"{f} differs from the sha256 {folder / MANIFEST} records")
        examined = set(r["classes_examined"].split(CLASS_SEPARATOR))
        if examined >= every and r["annotation_sha256"] != r["exported_sha256"]:
            raise _edited(folder, f"{f} was signed off for every class but its sha256 differs "
                                  "from the one signed off")
        rows = pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False)
        if len(rows) and "name" in rows.columns:
            extra = sorted(set(rows["name"]) - examined)
            if extra:
                raise _edited(folder, f"{f} holds {extra} marks, but its sign-off examined only "
                                      f"{sorted(examined)}")
        data[r["file"]] = b
    listed = {(folder / x).resolve() for x in data} | {(folder / MANIFEST).resolve(),
                                                        (folder / SIDECAR).resolve()}
    strays = sorted(f.relative_to(root).as_posix() for f in root.rglob("*")
                    if f.is_file() and f.resolve() not in listed and not is_lock_file(f)
                    and not any(p.startswith(".") for p in f.relative_to(root).parts))
    if strays:
        raise _edited(folder, f"{len(strays)} file(s) are in it that {MANIFEST} does not list "
                              f"(e.g. {strays[0]})")
    return GoldExport(manifest=man, sidecar=side, data=data)
