"""Write a small synthetic practice set for the review app.

    python src/drosomark/examples/make_review_demo.py [folder]   # default: beside this script

The folder gets eight short four-channel WAV clips of synthetic song (pulse trains and sine tones
in noise, louder on the channels nearer the singer), `candidates.csv` with a group, a cluster and
a bucket column, proposals from an imaginary detector with deliberate errors, `answers.csv` with
the right decision for each clip and its true marks (a reject has one row with no mark),
`config.yaml` and the `PRACTICE.txt` marker. Then review it with:

    drosomark review --dir <folder> --reviewer trainee

The errors in the proposals: a missed pulse and a false one, sine edges off, a sine bout not
proposed, pulses proposed in plain noise, and a sine proposed over a pulse train. Everything comes
from a fixed seed, so the files are the same on every run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

FS = 10_000
SECONDS = 1.5
N_CHANNELS = 4
SEED = 11
NOISE = 0.01                       # noise level, as a fraction of full scale
PULSE_HZ, PULSE_MS = 250.0, 3.0    # pulse carrier and Gaussian envelope width
REVIEWER = "trainee"

# Per clip: the channel nearest the singer, the line (group), rig and day (cluster), where the
# candidate came from (bucket), the true song, and what the detector proposed.
# Trains are (start s, count, interval ms, sign: a pulse's sign depends on where the fly
# stands); true bouts are (start s, stop s, carrier Hz), each
# with its own carrier between 130 and 170 Hz; proposed bouts are (start s, stop s).
CLIPS = {
    "demo-01": {"near": 1, "line": "L1", "rig_day": "rig1-day1", "source": "detector",
                "trains": [(0.30, 10, 35.0, 1)], "sines": [],
                "proposed": {"drop": [], "extra": [], "sines": "true"}},
    "demo-02": {"near": 2, "line": "L2", "rig_day": "rig2-day1", "source": "detector",
                "trains": [(0.40, 8, 36.0, -1)], "sines": [],
                "proposed": {"drop": [3], "extra": [1.20], "sines": "true"}},
    "demo-03": {"near": 0, "line": "L1", "rig_day": "rig1-day2", "source": "detector",
                "trains": [], "sines": [(0.40, 0.90, 138.0)],
                "proposed": {"drop": [], "extra": [], "sines": [(0.50, 1.10)]}},
    "demo-04": {"near": 3, "line": "L2", "rig_day": "rig2-day2", "source": "detector",
                "trains": [(0.20, 6, 34.0, 1)], "sines": [(0.80, 1.25, 156.0)],
                "proposed": {"drop": [], "extra": [], "sines": []}},
    "demo-05": {"near": 1, "line": "L1", "rig_day": "rig1-day1", "source": "random",
                "trains": [], "sines": [],
                "proposed": {"drop": [], "extra": [0.31, 0.77, 1.12], "sines": "true"}},
    "demo-06": {"near": 2, "line": "L2", "rig_day": "rig2-day1", "source": "random",
                "trains": [], "sines": [],
                "proposed": {"drop": [], "extra": [], "sines": "true"}},
    "demo-07": {"near": 0, "line": "L1", "rig_day": "rig1-day2", "source": "detector",
                "trains": [], "sines": [(0.55, 1.05, 167.0)],
                "proposed": {"drop": [], "extra": [], "sines": "true"}},
    "demo-08": {"near": 3, "line": "L2", "rig_day": "rig2-day2", "source": "detector",
                "trains": [(0.50, 9, 35.0, -1)], "sines": [],
                "proposed": {"drop": [], "extra": [], "sines": [(0.45, 0.85)]}},
}
CONFIG = """# Settings for the review practice set.
channels:
  count: 4
assignment:
  annotators: [trainee]
review:
  unmarked_pointer: {enabled: true}
# A real project keeps the default audit settings. These are small, so that this set's eight
# clips are enough for the spot-check to reach a result.
audit:
  conf: 0.8
  tolerance: 0.5
  min_audited: 3
  group_column: line
  cluster_column: rig_day
  bucket_column: source
  blind_columns: [line, rig_day]
"""
MARKER = ("This folder is a practice set for the review app. The proposals carry deliberate "
          "errors. Review every clip, then compare what review/accepted/ holds with "
          "answers.csv: each saved file is named by its clip_key, as in answers.csv, not by the "
          "key on screen. Nothing here is sent back.\n")


def _clip(spec: dict, rng: np.random.Generator) -> tuple[np.ndarray, list[dict], list[dict]]:
    n = int(SECONDS * FS)
    t = np.arange(n) / FS
    song = np.zeros(n)
    answers, pulses = [], []
    sigma = PULSE_MS / 1000 / 2
    for start, count, ipi_ms, sign in spec["trains"]:
        for k in range(count):
            centre = round((start + k * ipi_ms / 1000) * FS)
            tc = t - centre / FS
            song += (sign * 0.3 * np.exp(-0.5 * (tc / sigma) ** 2)
                     * np.cos(2 * np.pi * PULSE_HZ * tc))
            pulses.append(centre)
            answers.append({"name": "pulse", "start_seconds": centre / FS,
                            "stop_seconds": centre / FS, "channel": spec["near"]})
    for a, b, hz in spec["sines"]:
        ramp = np.minimum(1.0, np.minimum(t - a, b - t) / 0.02).clip(0)
        song += 0.08 * ramp * np.sin(2 * np.pi * hz * t) * ((t >= a) & (t <= b))
        answers.append({"name": "sine", "start_seconds": round(a * FS) / FS,
                        "stop_seconds": round(b * FS) / FS, "channel": spec["near"]})
    gain = 1.0 / (1.0 + np.abs(np.arange(N_CHANNELS) - spec["near"]))
    x = song[:, None] * gain[None, :] + NOISE * rng.standard_normal((n, N_CHANNELS))
    p = spec["proposed"]
    proposed = [{"name": "pulse", "start_seconds": c / FS, "stop_seconds": c / FS,
                 "channel": spec["near"]} for i, c in enumerate(pulses) if i not in p["drop"]]
    proposed += [{"name": "pulse", "start_seconds": s, "stop_seconds": s,
                  "channel": spec["near"]} for s in p["extra"]]
    bouts = [(a, b) for a, b, _ in spec["sines"]] if p["sines"] == "true" else p["sines"]
    proposed += [{"name": "sine", "start_seconds": a, "stop_seconds": b, "channel": spec["near"]}
                 for a, b in bouts]
    return x, answers, proposed


def make_review_demo(folder: Path) -> Path:
    """Write the practice set into `folder` and return it."""
    rng = np.random.default_rng(SEED)
    for sub in ("clips", "proposals"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    rows, cands = [], []
    cols = ["name", "start_seconds", "stop_seconds", "channel"]
    for key, spec in CLIPS.items():
        x, answers, proposed = _clip(spec, rng)
        pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
        wavfile.write(folder / "clips" / f"{key}.wav", FS, pcm)
        rows += ([{"clip_key": key, "decision": "accept", **a} for a in answers] if answers
                 else [{"clip_key": key, "decision": "reject"}])
        pd.DataFrame(proposed, columns=cols).to_csv(
            folder / "proposals" / f"{key}_proposals.csv", index=False, lineterminator="\n")
        cands.append({"clip_key": key, "channel": spec["near"], "line": spec["line"],
                      "rig_day": spec["rig_day"], "source": spec["source"]})
    pd.DataFrame(cands).to_csv(folder / "candidates.csv", index=False, lineterminator="\n")
    answers = pd.DataFrame(rows, columns=["clip_key", "decision", *cols])
    answers["channel"] = answers["channel"].astype("Int64")
    answers.to_csv(folder / "answers.csv", index=False, lineterminator="\n")
    for name, text in (("config.yaml", CONFIG), ("PRACTICE.txt", MARKER)):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


if __name__ == "__main__":
    out = (Path(sys.argv[1]) if len(sys.argv) > 1
           else Path(__file__).resolve().parent / "review_demo")
    print(f"review practice set written to {make_review_demo(out)}")
