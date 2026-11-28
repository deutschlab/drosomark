"""Write a tiny synthetic practice set for a rig unlike the default one.

    python src/drosomark/examples/make_other_rig.py [folder]   # default: beside this script

One channel at 44.1 kHz, mains at 60 Hz, and two label classes of its own: `click`, a point
class (short 4 kHz transients, key L), and `trill`, an interval class (a 2 kHz tone, key T).
The folder works with both apps: it holds the marking queue and a convention for
`drosomark mark`, and candidates and a detector's proposals for `drosomark review`:

    drosomark mark --dir <folder> --annotator trainee --convention-version other-rig-1
    drosomark review --dir <folder> --reviewer trainee

The proposals carry two errors: a missed click in other-01 and a trill whose end is late in
other-02. Everything comes from a fixed seed, so the files are the same on every run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

FS = 44_100
SECONDS = 0.75
SEED = 3
NOISE = 0.01                          # noise level, as a fraction of full scale
CLICK_HZ, CLICK_MS = 4000.0, 0.3      # click carrier and Gaussian envelope width
TRILL_HZ = 2000.0
ANNOTATOR = "trainee"
# Per clip: click times (s), trill bouts (start s, stop s), and what the detector proposed.
CLIPS = {
    "other-01": {"clicks": [0.10, 0.18, 0.26, 0.34], "trills": [],
                 "proposed": {"drop": [2], "trills": "true"}},
    "other-02": {"clicks": [], "trills": [(0.20, 0.55)],
                 "proposed": {"drop": [], "trills": [(0.20, 0.62)]}},
    "other-03": {"clicks": [], "trills": [],
                 "proposed": {"drop": [], "trills": "true"}},
}
CONVENTION = """# Marking rules for the other-rig practice set

CONVENTION VERSION: `other-rig-1`

- Mark each click at its largest excursion.
- Mark each trill from where the tone starts to where it stops.
- A clip with neither is signed off with no marks.
"""
CONFIG = """# Settings for a one-channel, 44.1 kHz rig with its own label classes.
classes:
  - {name: click, kind: point,    hotkey: L, span_s: 0.01, colour: "#0072b2"}
  - {name: trill, kind: interval, hotkey: T, span_s: 0.1,  colour: "#cc79a7"}
channels:
  count: 1
  names: [mic]
mains_fundamental_hz: 60.0
convention:
  path: convention.md
assignment:
  annotators: [trainee]
marking:
  spans_s: [0.75, 0.25, 0.1, 0.05, 0.01]
  context_strip_s: 0.25
  interval_context_strip_s: 0.75
  audio_context_s: 0.5
display:
  point_band_hz: [2000.0, 8000.0]
  axis_ticks_hz: [1000.0, 2000.0, 4000.0, 8000.0]
  spectrogram:
    point:    {window_s: 0.002, overlap_frac: 0.75, fmin_hz: 1000.0, fmax_hz: 10000.0}
    interval: {window_s: 0.008, overlap_frac: 0.75, fmin_hz: 500.0,  fmax_hz: 5000.0}
review:
  spectrogram_ceiling_hz: 12000.0
  interval_panel_hz: [1000.0, 4000.0]
  envelope:
    point_band_hz: [3000.0, 6000.0]
    interval_band_hz: [1500.0, 2500.0]
# Small so that three clips are enough for the spot-check to reach a result. A real project
# keeps the default audit settings.
audit:
  conf: 0.8
  tolerance: 0.5
  min_audited: 1
"""
MARKER = ("This folder is a practice set for a one-channel, 44.1 kHz rig. Its classes, click and "
          "trill, are made-up test signals, not fly song. Mark or review it, then compare your "
          "marks with answers.csv. Nothing here is sent back.\n")
COLUMNS = ["name", "start_seconds", "stop_seconds", "channel"]


def _clip(spec: dict, rng: np.random.Generator) -> tuple[np.ndarray, list[dict], list[dict]]:
    n = int(SECONDS * FS)
    t = np.arange(n) / FS
    x = NOISE * rng.standard_normal(n)
    answers, clicks = [], []
    sigma = CLICK_MS / 1000 / 2
    for s in spec["clicks"]:
        centre = round(s * FS)
        tc = t - centre / FS
        x += 0.4 * np.exp(-0.5 * (tc / sigma) ** 2) * np.cos(2 * np.pi * CLICK_HZ * tc)
        clicks.append(centre)
        answers.append({"name": "click", "start_seconds": centre / FS,
                        "stop_seconds": centre / FS, "channel": 0})
    for a, b in spec["trills"]:
        ramp = np.minimum(1.0, np.minimum(t - a, b - t) / 0.01).clip(0)
        x += 0.1 * ramp * np.sin(2 * np.pi * TRILL_HZ * t) * ((t >= a) & (t <= b))
        answers.append({"name": "trill", "start_seconds": round(a * FS) / FS,
                        "stop_seconds": round(b * FS) / FS, "channel": 0})
    p = spec["proposed"]
    proposed = [{"name": "click", "start_seconds": c / FS, "stop_seconds": c / FS, "channel": 0}
                for i, c in enumerate(clicks) if i not in p["drop"]]
    bouts = spec["trills"] if p["trills"] == "true" else p["trills"]
    proposed += [{"name": "trill", "start_seconds": round(a * FS) / FS,
                  "stop_seconds": round(b * FS) / FS, "channel": 0} for a, b in bouts]
    return x, answers, proposed


def make_other_rig(folder: Path) -> Path:
    """Write the practice set into `folder` and return it."""
    rng = np.random.default_rng(SEED)
    for sub in ("clips", "proposals"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for key, spec in CLIPS.items():
        x, answers, proposed = _clip(spec, rng)
        pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
        wavfile.write(folder / "clips" / f"{key}.wav", FS, pcm)
        rows += ([{"clip_key": key, "decision": "accept", **a} for a in answers] if answers
                 else [{"clip_key": key, "decision": "reject"}])
        pd.DataFrame(proposed, columns=COLUMNS).to_csv(
            folder / "proposals" / f"{key}_proposals.csv", index=False, lineterminator="\n")
    keys = list(CLIPS)
    pd.DataFrame({"order": range(1, len(keys) + 1), "clip_key": keys}).to_csv(
        folder / "annotation_queue.csv", index=False, lineterminator="\n")
    pd.DataFrame({"clip_key": keys}).to_csv(folder / "candidates.csv", index=False,
                                            lineterminator="\n")
    answers = pd.DataFrame(rows, columns=["clip_key", "decision", *COLUMNS])
    answers["channel"] = answers["channel"].astype("Int64")
    answers.to_csv(folder / "answers.csv", index=False, lineterminator="\n")
    for name, text in (("convention.md", CONVENTION), ("config.yaml", CONFIG),
                       ("PRACTICE.txt", MARKER)):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


if __name__ == "__main__":
    out = (Path(sys.argv[1]) if len(sys.argv) > 1
           else Path(__file__).resolve().parent / "other_rig")
    print(f"other-rig practice set written to {make_other_rig(out)}")
