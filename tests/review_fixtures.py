"""Synthetic review projects for the review tests: clips, candidates, proposals and settings."""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FS = 10_000
DUR_S = 2.0
N_CH = 9
TIMES = [0.40, 0.44, 0.48, 0.52]
# Clip keys and group values chosen so a leak onto the screen is easy to find.
KEY_PULSE, KEY_EMPTY = "secretsession-111115-pulse", "secretsession-111115-window"
THREE = [{"name": "tick", "kind": "point", "hotkey": "T", "span_s": 0.03125, "colour": "#d55e00"},
         {"name": "hum", "kind": "interval", "hotkey": "H", "span_s": 0.125, "colour": "#009e73"},
         {"name": "buzz", "kind": "interval", "hotkey": "B", "span_s": 0.25,
          "colour": "#cc79a7"}]
HEADER = "name,start_seconds,stop_seconds,channel\n"


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def pulse(n: int, at: int, amp: float, fs: int = FS, hz: float = 300.0) -> np.ndarray:
    half = int(0.006 * fs)
    t = np.arange(-half, half + 1) / fs
    p = amp * np.exp(-t ** 2 / (2 * 0.0015 ** 2)) * np.cos(2 * np.pi * hz * t)
    x = np.zeros(n)
    x[at - half:at + half + 1] = p
    return x


def write_clip(folder: Path, key: str, x: np.ndarray, fs: int, fmt: str = "npz") -> Path:
    if fmt == "npz":
        p = folder / f"{key}.npz"
        np.savez(p, data=x, samplerate=np.int64(fs))
    else:
        from scipy.io import wavfile
        p = folder / f"{key}.wav"
        wavfile.write(p, fs, np.asarray(x, dtype=np.float32))
    return p


def write_proposals(root: Path, key: str, rows: list[tuple]) -> Path:
    p = root / "proposals" / f"{key}_proposals.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = ["name", "start_seconds", "stop_seconds", "channel"][:max([3] + [len(r) for r in rows])]
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    return p


def make_project(tmp_path: Path, *, name: str = "proj", keys=(KEY_PULSE, KEY_EMPTY),
                 fs: int = FS, n_ch: int = N_CH, dur_s: float = DUR_S, fmt: str = "npz",
                 settings: dict | None = None, classes: list | None = None,
                 proposals: dict | None = None, candidates: dict | None = None,
                 seed: int = 0) -> Path:
    """Clips of noise, a train of four clicks on channel 2 of the first clip, the proposals of
    those four clicks, `candidates.csv` with a blind group column and settings with no gap
    between decisions."""
    root = tmp_path / name
    (root / "clips").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n = int(dur_s * fs)
    for i, key in enumerate(keys):
        x = 0.01 * rng.standard_normal((n, n_ch))
        if i == 0:
            for t in TIMES:
                if (t + 0.01) * fs < n:
                    x[:, min(2, n_ch - 1)] += pulse(n, int(t * fs), 0.3, fs)
        write_clip(root / "clips", key, x.astype(np.float32), fs, fmt)
    props = proposals if proposals is not None else {
        keys[0]: [("pulse", t, t, min(2, n_ch - 1)) for t in TIMES]}
    for key in keys:
        write_proposals(root, key, props.get(key, []))
    table = {"clip_key": list(keys), "channel": [min(2, n_ch - 1)] * len(keys),
             "genotype": ["GENOTYPE_HIDDEN_ALPHA", "GENOTYPE_HIDDEN_BETA"][:len(keys)]
             + ["GENOTYPE_HIDDEN_ALPHA"] * max(0, len(keys) - 2),
             "rig_day": [f"rigday{i % 2}" for i in range(len(keys))]}
    table.update(candidates or {})
    pd.DataFrame(table).to_csv(root / "candidates.csv", index=False)
    cfg = {"assignment": {"annotators": ["r1", "r2"]},
           "review": {"min_decision_gap_s": 0.0},
           # A fixed order seed, so a test can name the order; the drawn seed has its own tests.
           "audit": {"group_column": "genotype", "cluster_column": "rig_day",
                     "blind_columns": ["genotype", "rig_day"], "draw_seed": False}}
    if classes is not None:
        cfg["classes"] = classes
    cfg = merge(cfg, settings or {})
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root


def wrapper(root: Path, reviewer: str = "r1", extra: tuple[str, ...] = ()) -> Path:
    w = root.parent / f"wrapper_{uuid.uuid4().hex[:8]}.py"
    argv = ["--dir", str(root), "--reviewer", reviewer, *extra]
    w.write_text(f"from drosomark.apps.review import main\nmain({argv!r})\n", encoding="utf-8")
    return w
